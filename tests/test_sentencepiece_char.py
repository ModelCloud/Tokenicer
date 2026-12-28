# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import io
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from tokenicer.engines import EngineConfig
from tokenicer.engines.sentencepiece import SentencePieceProcessor


@pytest.mark.parametrize("byte_fallback", [False, True])
@pytest.mark.parametrize("jit", [False, True])
def test_character_segmentation_matches_sentencepiece(byte_fallback, jit):
    spm = pytest.importorskip("sentencepiece")
    model = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(
            ["on année 東京 😀", "hello you're <hi> <higher> there"]
        ),
        model_writer=model,
        model_type="char",
        vocab_size=300 if byte_fallback else 40,
        hard_vocab_limit=False,
        user_defined_symbols=["<hi>", "<hi>er", "<higher>"],
        byte_fallback=byte_fallback,
        minloglevel=2,
    )
    payload = model.getvalue()
    oracle = spm.SentencePieceProcessor(model_proto=payload)
    actual = SentencePieceProcessor(
        model_proto=payload, engine_config=EngineConfig(jit=jit)
    )
    if jit:
        assert type(actual._model.encoder).__name__ == "_NativeCharEncoder"
    rows = [
        "",
        "  on\n année \t",
        "東京😀",
        "unknown 🐧😀🦔~# CJK上下",
        "hello <hi>er<higher><hi> <s> you'reＸ",
        "a b ",
        "é e\u0301",
    ]
    for text in rows:
        ids = oracle.encode(text)
        assert actual.encode(text) == ids
        assert actual.encode(text, out_type=str) == oracle.encode(text, out_type=str)
        assert actual.decode(ids) == oracle.decode(ids)
    expected = oracle.encode(rows * 8)
    assert actual.encode(rows * 8, threads=4) == expected
    ready = Barrier(4)

    def encode_shared(_):
        ready.wait(timeout=10)
        return [actual.encode(text) for text in rows * 8]

    with ThreadPoolExecutor(max_workers=4) as workers:
        assert list(workers.map(encode_shared, range(4))) == [expected] * 4
