# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from tokenicer.engines import EngineConfig
from tokenicer.engines._jit import native
from tokenicer.legacy_japanese import JapaneseVocabulary


_VOCAB_LINES = [
    "<|endoftext|>",
    "<|startoftext|>",
    "<SP>",
    "<BR>",
    "<TAB>",
    "<BLOCK>",
    "<KIGOU>",
    "<U2000U2BFF>",
    "<EMOJI_CAT>",
    "<EMOJI_SPARK>",
    "<URL>",
    "<EMAIL>",
    "<DATE>",
    "<PRICE>",
    "東京,トウキョウ",
    "天気",
    "は",
    "晴れ",
    "hello",
    "world",
    "?",
    ".",
    "!",
    "ー",
    *(f"<|byte{b}|>" for b in range(256)),
]


@pytest.fixture
def vocabulary(tmp_path):
    (tmp_path / "vocab.txt").write_text("\n".join(_VOCAB_LINES) + "\n", encoding="utf-8")
    (tmp_path / "emoji.json").write_text(
        json.dumps(
            {
                "emoji": {"🐱": "<EMOJI_CAT>", "✨": "<EMOJI_SPARK>"},
                "emoji_inv": {"<EMOJI_CAT>": "🐱", "<EMOJI_SPARK>": "✨"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return JapaneseVocabulary(tmp_path / "vocab.txt", tmp_path / "emoji.json")


def test_japanese_vocabulary_loads_aliases_and_emoji(vocabulary):
    index = vocabulary.ids["東京"]
    assert index == vocabulary.ids["トウキョウ"]
    assert vocabulary.canonical[index] == "東京"
    assert vocabulary.raw["東京,トウキョウ"] == index
    assert vocabulary.emoji_by_initial["🐱"] == ["🐱"]
    assert vocabulary.render_id(index) == "東京"
    assert vocabulary.render_token("<EMOJI_CAT>") == "🐱"


def test_japanese_vocabulary_tokenizes_aliases_emoji_and_byte_fallback(vocabulary):
    assert vocabulary.tokenize("東京 の 晴れ 🐱!") == [
        "東京",
        "<SP>",
        "<|byte227|>",
        "<|byte129|>",
        "<|byte174|>",
        "<SP>",
        "晴れ",
        "<SP>",
        "<EMOJI_CAT>",
        "!",
    ]
    assert vocabulary.tokenize("<BR>") == ["<BR>"]
    assert vocabulary.tokenize("—−") == ["ー", "ー"]


def test_japanese_vocabulary_clean_mode(vocabulary):
    assert vocabulary.tokenize("https://example.com 1,000円", clean=True) == [
        "<URL>",
        "<SP>",
        "<PRICE>",
    ]
    assert vocabulary.tokenize("user@example.com 2024年1月2日", clean=True) == [
        "<EMAIL>",
        "<SP>",
        "<DATE>",
    ]


def test_japanese_vocabulary_renders_byte_tokens_and_decoder_markers(vocabulary):
    assert vocabulary.render_token("<|byte65|>") == "A"
    assert vocabulary.render_token("<|byte195|>") == "\ufffd"
    assert vocabulary.render_token("<SP>") == " "
    assert vocabulary.render_token("<BR>") == "\n"
    assert vocabulary.render_token("<TAB>") == "\t"
    assert vocabulary.render_token("<BLOCK>") == "▀"
    assert vocabulary.render_token("<KIGOU>") == "ǀ"
    assert vocabulary.render_token("<U2000U2BFF>") == "‖"


def test_japanese_vocabulary_native_decoder(vocabulary):
    if native(EngineConfig()) is None:
        pytest.skip("requires the native Tokenicer engine")
    decoder, rendered = vocabulary.native_decoder()
    assert decoder is not None
    assert rendered[vocabulary.ids["東京"]] == "東京"
    assert rendered[vocabulary.ids["<EMOJI_CAT>"]] == "🐱"
    assert decoder.decode_str([vocabulary.ids["東京"], vocabulary.ids["<EMOJI_CAT>"]]) == "東京🐱"

    vocabulary.emoji_inv["<EMOJI_CAT>"] = "🐶"
    assert vocabulary.render_token("<EMOJI_CAT>") == "🐶"
    _, rendered = vocabulary.native_decoder()
    assert rendered[vocabulary.ids["<EMOJI_CAT>"]] == "🐶"


def test_japanese_vocabulary_invalid_byte_token_disables_native_decoder(vocabulary):
    vocabulary.canonical[vocabulary.ids["<|byte0|>"]] = "<|bytex|>"
    assert vocabulary.native_decoder() == (None, None)
