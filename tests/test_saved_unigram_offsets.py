# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor

import pytest
from tokenizers import (
    AddedToken,
    Regex,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
)

from tokenicer.engines import EngineConfig
from tokenicer.engines._jit import native
from tokenicer.local_asset import load_serialized

_FIELDS = (
    "ids",
    "tokens",
    "offsets",
    "word_ids",
    "sequence_ids",
    "type_ids",
    "special_tokens_mask",
    "attention_mask",
)


def _saved_unigram(path, *, byte_fallback=True, metaspace=True):
    pieces = ["<unk>", "<s>", "▁", "▁▁", "a", "b", "▁a", "ab", "é"]
    if byte_fallback:
        pieces.extend(f"<0x{byte:02X}>" for byte in range(256))
    tokenizer = Tokenizer(
        models.Unigram(
            [(piece, -1.0) for piece in pieces], unk_id=0, byte_fallback=byte_fallback
        )
    )
    if metaspace:
        tokenizer.normalizer = normalizers.Sequence(
            [normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")]
        )
    tokenizer.decoder = decoders.Fuse()
    tokenizer.add_special_tokens([AddedToken("<s>", normalized=False, special=True)])
    tokenizer.add_tokens([AddedToken("★", normalized=False)])
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<s> $A",
        pair="<s> $A <s>:1 $B:1",
        special_tokens=[("<s>", 1)],
    )
    tokenizer.save(str(path))
    return tokenizer


@pytest.mark.parametrize("byte_fallback", [True, False])
def test_saved_unigram_metaprefix_alignment(tmp_path, byte_fallback):
    if not hasattr(native(EngineConfig()), "SavedUnigram"):
        pytest.skip("native saved Unigram engine unavailable")
    path = tmp_path / "tokenizer.json"
    reference = _saved_unigram(path, byte_fallback=byte_fallback)
    tokenizer = load_serialized(path)
    texts = (
        "",
        " ",
        "  a",
        "\x00",
        "é🙂漢字a",
        "\u0378\u0379",
        "a<s>★b",
        "<s><s>",
        "a🙂🙂<s>b",
        "e\u0301\t\r\n",
        "é" * 513,
    )
    samples = [(text, special) for text in texts for special in (False, True)]

    def check(sample):
        text, special = sample
        observed = tokenizer.encode_with_offsets(text, special_tokens=special)
        expected = reference.encode(text, add_special_tokens=special)
        assert [getattr(observed, field) for field in _FIELDS] == [
            getattr(expected, field) for field in _FIELDS
        ]
        assert observed.ids == tokenizer.encode(text, special_tokens=special)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(check, samples * 3))
    row = tokenizer.encode_with_offsets("🙂漢", special_tokens=False)
    assert row.offsets == [(0, 1)] + [(0, 2)] * (7 if byte_fallback else 1)


def test_saved_unigram_identity_alignment_and_qualification(tmp_path, monkeypatch):
    if not hasattr(native(EngineConfig()), "SavedUnigram"):
        pytest.skip("native saved Unigram engine unavailable")
    path = tmp_path / "tokenizer.json"
    reference = _saved_unigram(path, metaspace=False)
    tokenizer = load_serialized(path)
    text = "aé★a<s>b"
    expected = reference.encode(text)
    row = tokenizer.encode_with_offsets(text)
    assert [getattr(row, field) for field in _FIELDS] == [
        getattr(expected, field) for field in _FIELDS
    ]

    with pytest.raises(NotImplementedError, match="offsets are unavailable"):
        tokenizer.encode_with_offsets("a", "b")
    with pytest.raises(NotImplementedError, match="offsets are unavailable"):
        tokenizer.encode_with_offsets(["a"], is_pretokenized=True)
    monkeypatch.setattr(tokenizer._backend.encode_piece, "_native", None)
    with pytest.raises(NotImplementedError, match="offsets are unavailable"):
        tokenizer.encode_with_offsets("a")


def test_saved_unigram_literal_isolated_metaspace_alignment(tmp_path):
    if not hasattr(native(EngineConfig()), "SavedUnigram"):
        pytest.skip("native saved Unigram engine unavailable")
    path = tmp_path / "tokenizer.json"
    reference = _saved_unigram(path)
    reference.normalizer = normalizers.Sequence([normalizers.Replace(" ", "▁")])
    reference.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Metaspace(
                replacement="▁", prepend_scheme="first", split=False
            ),
            pre_tokenizers.Split(Regex("▁▁|▁|ab|aba"), behavior="isolated"),
        ]
    )
    reference.add_special_tokens([AddedToken("<s>", normalized=True, special=True)])
    reference.add_tokens([AddedToken("★", normalized=True)])
    reference.save(str(path))
    tokenizer = load_serialized(path)
    for text in ("", "ababa", "a<s>b", "a★b", "  🙂 b  ", "aé★\u0378\u0379", "<s> a"):
        for special in (False, True):
            row = tokenizer.encode_with_offsets(text, special_tokens=special)
            expected = reference.encode(text, add_special_tokens=special)
            assert [getattr(row, field) for field in _FIELDS] == [
                getattr(expected, field) for field in _FIELDS
            ]
            assert row.ids == tokenizer.encode(text, special_tokens=special)

    reference.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Metaspace(
                replacement="▁", prepend_scheme="first", split=False
            ),
            pre_tokenizers.Split(Regex(r"\p{L}+"), behavior="isolated"),
        ]
    )
    reference.save(str(path))
    with pytest.raises(NotImplementedError, match="offsets are unavailable"):
        load_serialized(path).encode_with_offsets("ab")
