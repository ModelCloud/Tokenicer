# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from tokenicer.legacy_moses import (
    ROMANIAN_TRANSLATION,
    MosesBPE,
    biogpt_words,
    moses_detokenize,
    moses_normalize,
    moses_tokenize,
    moses_tools,
    xlm_words,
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


def test_biogpt_words_and_xlm_bypass(monkeypatch):
    assert biogpt_words("a  b", bypass_tokenizer=True) == ["a", "b"]
    monkeypatch.setattr(
        "tokenicer.legacy_moses.moses_tools",
        lambda _language: pytest.fail("bypass must not load Moses"),
    )
    assert xlm_words("a b", "fr", bypass_tokenizer=True) == ["a", "b"]


def test_xlm_words_language_normalization(monkeypatch):
    class Normalizer:
        def normalize(self, text):
            return text

    class Tokenizer:
        def tokenize(self, text, *, escape):
            assert escape is False
            return text.split()

    monkeypatch.setattr(
        "tokenicer.legacy_moses.moses_tools",
        lambda _language: (Normalizer(), Tokenizer(), None),
    )
    assert xlm_words("Café Ș", "ro") == ["cafe", "s"]
    assert xlm_words("Café Ș", "ro", do_lowercase_and_remove_accent=False) == [
        "Café",
        "S",
    ]


def test_xlm_words_japanese_uses_supplied_segmenter(monkeypatch):
    class Normalizer:
        def normalize(self, text):
            return text

    class Japanese:
        def getWS(self, text):
            return [text[:2], text[2:]]

    monkeypatch.setattr(
        "tokenicer.legacy_moses.moses_tools",
        lambda _language: (Normalizer(), None, None),
    )
    assert xlm_words(
        "日本語",
        "ja",
        ja_word_tokenizer=Japanese(),
        do_lowercase_and_remove_accent=False,
    ) == ["日本", "語"]
