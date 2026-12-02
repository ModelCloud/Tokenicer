# SPDX-License-Identifier: Apache-2.0
import os
import sys
import sysconfig
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaConfig, PreTrainedTokenizerFast

from tokenicer import Tokenicer
from tokenicer.engines import Encoding, SentencePieceProcessor, _jit, _kernels, tiktoken
from tokenicer.engines.sentencepiece_model_pb2 import ModelProto, SentencePiece, TrainerSpec


def model(words, model_type):
    proto = ModelProto()
    proto.trainer_spec.model_type = model_type
    proto.normalizer_spec.add_dummy_prefix = False
    proto.pieces.add(piece="<unk>", type=SentencePiece.UNKNOWN)
    for word in words:
        proto.pieces.add(piece=word, score=float(len(word) ** 2))
    return proto.SerializeToString()


def test_shared_engines_during_reload_and_cache_eviction(monkeypatch):
    raw = (model(["a", "b", "ab"], TrainerSpec.BPE), model(["ab", "b", "a"], TrainerSpec.UNIGRAM))
    processor = SentencePieceProcessor(model_proto=raw[0])
    encoding = Encoding("test", pat_str=r".+", mergeable_ranks={b"a": 0, b"b": 1, b"ab": 2}, special_tokens={})
    monkeypatch.setattr(tiktoken, "_CACHE_LIMIT", 2)
    workers = 6
    start = Barrier(workers)

    def exercise(worker):
        start.wait(timeout=30)
        for i in range(100):
            if worker == 0:
                processor.LoadFromSerializedProto(raw[i % 2])
                continue
            count = (worker + i) % 9 + 1
            assert encoding.encode("ab" * count) == [2] * count
            assert encoding.decode([2] * count) == "ab" * count
            batch = processor.encode(["ab"] * 10)
            assert batch in ([[1]] * 10, [[3]] * 10)
            decoded = processor.decode([[1]] * 10)
            assert decoded in (["a"] * 10, ["ab"] * 10)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(exercise, range(workers)))
    if os.getenv("TOKENICER_JIT") == "1":
        assert _jit.kernels() is not _kernels
    if sysconfig.get_config_var("Py_GIL_DISABLED") and os.getenv("PYTHON_GIL") != "1":
        assert not sys._is_gil_enabled()


def test_compiler_failure_and_explicit_modes(monkeypatch):
    def unavailable():
        raise OSError("no compiler")

    monkeypatch.setattr(_jit, "_backend", None)
    monkeypatch.setattr(_jit, "_native", unavailable)
    monkeypatch.setenv("TOKENICER_JIT", "1")
    with pytest.raises(OSError, match="no compiler"):
        _jit.kernels()
    monkeypatch.setenv("TOKENICER_JIT", "auto")
    assert _jit.kernels() is _kernels
    monkeypatch.setattr(_jit, "_backend", None)
    monkeypatch.setenv("TOKENICER_JIT", "0")
    monkeypatch.setattr(_jit, "_native", lambda: pytest.fail("compiler called in Python mode"))
    assert _jit.kernels() is _kernels


def test_wrappers_sharing_provider_keep_per_call_padding():
    backend = Tokenizer(WordLevel({"x": 0, "?": 1}, unk_token="?"))
    provider = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="?")
    wrappers = [Tokenicer.load(provider, model_config=LlamaConfig(pad_token_id=1)) for _ in range(2)]
    start = Barrier(6)

    def encode(worker):
        wrapped = wrappers[worker % 2]
        length = worker + 2
        start.wait(timeout=30)
        for _ in range(100):
            kwargs = {"padding": "max_length", "max_length": length}
            assert wrapped("x", **kwargs)["input_ids"] == [0] + [1] * (length - 1)
            assert wrapped.encode("x", **kwargs) == [0] + [1] * (length - 1)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(encode, range(6)))


def test_unigram_rounds_viterbi_scores_like_sentencepiece():
    # These mT5 pieces have a segmentation tie after binary32 rounding.
    proto = ModelProto()
    proto.pieces.add(piece="<unk>", type=SentencePiece.UNKNOWN)
    for piece, score in [("▁", -2.32035947), ("a", -4.59451246), ("aaa", -11.96974659),
                         ("aaaa", -13.01285839), ("aaaaa", -13.75344944), ("aaaaaa", -13.58113956),
                         ("a" * 10, -14.52010345), ("a" * 16, -14.62978268)]:
        proto.pieces.add(piece=piece, score=score)
    processor = SentencePieceProcessor(model_proto=proto.SerializeToString())
    assert processor.encode("a" * 25, out_type=str) == ["▁", "aaa", "a" * 16, "aaaaaa"]
