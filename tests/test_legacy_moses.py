# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from tokenicer.legacy_moses import (
    ROMANIAN_TRANSLATION,
    MosesBPE,
    moses_detokenize,
    moses_normalize,
    moses_tokenize,
    moses_tools,
)


def test_moses_helpers_round_trip():
    pytest.importorskip("sacremoses")
    normalized = moses_normalize("“Hello” — world…")
    assert normalized == '"Hello" - world...'
    tokens = moses_tokenize("Hello, world!", aggressive_dash_splits=True)
    assert tokens == ["Hello", ",", "world", "!"]
    assert moses_detokenize(tokens) == "Hello, world!"
    assert moses_tools("en") is moses_tools("en")


def test_romanian_translation_table():
    assert "ȘșŞşȚțŢţĂăÎîÂâ".translate(ROMANIAN_TRANSLATION) == "SsSsTtTtAaIiAa"


def test_moses_bpe_pieces_and_decode(tmp_path):
    vocab = {"<unk>": 0, "a": 1, "b": 2, "ab": 3, "c</w>": 4, "abc</w>": 5}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (tmp_path / "merges.txt").write_text("#version: 0.2\na b\nab c</w>\n", encoding="utf-8")
    bpe = MosesBPE(tmp_path / "vocab.json", tmp_path / "merges.txt")
    assert bpe.vocab_size == 6
    assert bpe.get_vocab() == vocab
    assert bpe.pieces(["abc", "a", "🦊"]) == ["abc</w>", "a</w>", "🦊</w>"]
    assert bpe.convert_tokens_to_string(["a", "b</w>", "c</w>"]) == "ab c"
