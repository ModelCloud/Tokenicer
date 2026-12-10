# SPDX-License-Identifier: Apache-2.0
import multiprocessing
import os
import pickle
import sys
import sysconfig
from concurrent.futures import ThreadPoolExecutor
from importlib.machinery import ExtensionFileLoader
from threading import Barrier

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaConfig, PreTrainedTokenizerFast

from tokenicer import EngineConfig, Tokenicer
from tokenicer.engines import Encoding, SentencePieceProcessor, _jit, _kernels, tiktoken
from tokenicer.engines.sentencepiece_model_pb2 import (
    ModelProto,
    SentencePiece,
    TrainerSpec,
)


def model(words, model_type):
    proto = ModelProto()
    proto.trainer_spec.model_type = model_type
    proto.normalizer_spec.add_dummy_prefix = False
    proto.pieces.add(piece="<unk>", type=SentencePiece.UNKNOWN)
    for word in words:
        proto.pieces.add(piece=word, score=float(len(word) ** 2))
    return proto.SerializeToString()


@pytest.mark.parametrize("jit", [False, True])
def test_shared_engines_during_reload_and_cache_eviction(monkeypatch, jit):
    config = EngineConfig(jit=jit)
    raw = (
        model(["a", "b", "ab"], TrainerSpec.BPE),
        model(["ab", "b", "a"], TrainerSpec.UNIGRAM),
    )
    processor = SentencePieceProcessor(model_proto=raw[0], engine_config=config)
    encoding = Encoding(
        "test",
        pat_str=r".+",
        mergeable_ranks={b"a": 0, b"b": 1, b"ab": 2},
        special_tokens={},
        engine_config=config,
    )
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
    assert (_jit.kernels(config) is not _kernels) == jit
    if sysconfig.get_config_var("Py_GIL_DISABLED") and os.getenv("PYTHON_GIL") != "1":
        assert not sys._is_gil_enabled()


def test_compiler_failure_and_explicit_modes(monkeypatch):
    calls = []

    def unavailable():
        calls.append(1)
        raise OSError("no compiler")

    monkeypatch.setattr(_jit, "_backend", None)
    monkeypatch.setattr(_jit, "_native", unavailable)
    assert _jit.kernels(EngineConfig(jit=False)) is _kernels
    assert not calls
    assert _jit.kernels(EngineConfig()) is _kernels
    assert _jit.kernels(EngineConfig()) is _kernels
    assert len(calls) == 1


def test_python_engine_after_native_initialization():
    assert EngineConfig().jit is True
    assert isinstance(_jit.kernels(EngineConfig()).__loader__, ExtensionFileLoader)
    config = EngineConfig(jit=False)
    raw = model(["a", "b", "ab"], TrainerSpec.BPE)
    processor = SentencePieceProcessor(model_proto=raw, engine_config=config)
    encoding = Encoding(
        "test",
        pat_str=r".+",
        mergeable_ranks={b"a": 0, b"b": 1},
        special_tokens={},
        engine_config=config,
    )
    for obj in (processor, pickle.loads(pickle.dumps(processor))):
        obj.LoadFromSerializedProto(raw)
        assert type(obj._model.encoder) is _kernels._BPEEncoder
        assert obj.encode("ab") == [3]
    for obj in (encoding, pickle.loads(pickle.dumps(encoding))):
        assert obj._merge is _kernels.byte_pair_encode
        assert obj.encode("ab") == [0, 1]


def test_wrappers_sharing_provider_keep_per_call_padding():
    backend = Tokenizer(WordLevel({"x": 0, "?": 1}, unk_token="?"))
    provider = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="?")
    wrappers = [
        Tokenicer.load(provider, model_config=LlamaConfig(pad_token_id=1))
        for _ in range(2)
    ]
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
    for piece, score in [
        ("▁", -2.32035947),
        ("a", -4.59451246),
        ("aaa", -11.96974659),
        ("aaaa", -13.01285839),
        ("aaaaa", -13.75344944),
        ("aaaaaa", -13.58113956),
        ("a" * 10, -14.52010345),
        ("a" * 16, -14.62978268),
    ]:
        proto.pieces.add(piece=piece, score=score)
    processor = SentencePieceProcessor(model_proto=proto.SerializeToString())
    assert processor.encode("a" * 25, out_type=str) == ["▁", "aaa", "a" * 16, "aaaaaa"]


def test_batch_results_and_errors_with_automatic_and_explicit_workers():
    sp = SentencePieceProcessor(model_proto=model(["a", "b", "ab"], TrainerSpec.BPE))
    encoding = Encoding(
        "test",
        pat_str=".+",
        mergeable_ranks={b"a": 0, b"b": 1, b"ab": 2},
        special_tokens={"<s>": 3},
    )
    texts = ["ab" * (i % 3 + 1) for i in range(65)] + [""]
    for threads in (0, 1, 4):
        ids = sp.encode(texts, threads=threads)
        assert ids == [sp.encode(t) for t in texts]
        assert sp.decode(ids, threads=threads) == texts
        ids = encoding.encode_ordinary_batch(texts, threads=threads)
        assert ids == [encoding.encode_ordinary(t) for t in texts]
        assert encoding.decode_batch(ids, threads=threads) == texts
        assert encoding.encode_batch(
            texts + ["<s>"], allowed_special="all", threads=threads
        ) == ids + [[3]]
        with pytest.raises(ValueError, match="disallowed special token"):
            encoding.encode_batch(texts + ["<s>"], threads=threads)


def _wait_for_build_lock(path, started, acquired, finish):
    started.set()
    with _jit._build_lock(path):
        acquired.set()
        finish.wait(30)


def test_build_lock_survives_holder_termination(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    path = tmp_path / "build.lock"
    held, waiting, acquired, finish = (ctx.Event() for _ in range(4))
    holder_started, holder_finish = ctx.Event(), ctx.Event()
    holder = ctx.Process(
        target=_wait_for_build_lock, args=(path, holder_started, held, holder_finish)
    )
    waiter = ctx.Process(
        target=_wait_for_build_lock, args=(path, waiting, acquired, finish)
    )
    holder.start()
    try:
        assert held.wait(30)
        original = path.stat()
        waiter.start()
        assert waiting.wait(30)
        assert not acquired.wait(0.2)
        holder.kill()
        holder.join(10)
        assert acquired.wait(30)
        finish.set()
        waiter.join(10)
        assert waiter.exitcode == 0
        assert os.path.samestat(original, path.stat())
    finally:
        for process in (holder, waiter):
            if process.is_alive():
                process.kill()
            if process.pid is not None:
                process.join(10)
