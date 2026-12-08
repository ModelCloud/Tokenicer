# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from functools import partial

import pytest


@pytest.fixture(scope="module")
def corpus():
    pytest.importorskip("datashoal")
    from benchmarks.engine_corpus import corpus_rows

    return corpus_rows()


@pytest.mark.parametrize("model", ["t5", "llama", "qwen"])
def test_native_codec_corpus_accuracy(model, corpus):
    from benchmarks.engine_corpus import QWEN_PATTERN, codec, compare_codec, model_path

    if model == "qwen":
        tiktoken = pytest.importorskip("tiktoken", reason="independent Qwen tokenizer oracle")
        from tiktoken.load import load_tiktoken_bpe

        path = model_path(model, None)
        reference = tiktoken.Encoding(
            "qwen", pat_str=QWEN_PATTERN, mergeable_ranks=load_tiktoken_bpe(path),
            special_tokens={"<|endoftext|>": 151643},
        )
        encode = partial(reference.encode, allowed_special="all")
    else:
        sentencepiece = pytest.importorskip("sentencepiece", reason="independent SentencePiece tokenizer oracle")
        path = model_path(model, None)
        reference = sentencepiece.SentencePieceProcessor(model_file=path)
        encode = reference.encode

    ids = [encode(text) for _, text in corpus]
    decoded = [reference.decode(tokens) for tokens in ids]
    for mode in ("python", "jit"):
        compare_codec(model, mode, corpus, codec(model, path, mode), ids, decoded)
