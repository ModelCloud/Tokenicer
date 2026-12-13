# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from tokenizers import (
    AddedToken,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
)

from tokenicer.engines import EngineConfig
from tokenicer.engines._jit import native
from tokenicer.lean import _bytes_to_unicode
from tokenicer.local_asset import load_serialized


def _bytelevel_graph(*, digits=False, processor=None, missing=(), prefix=False):
    alphabet = _bytes_to_unicode()
    vocab = {
        char: index
        for index, char in enumerate(
            char for byte, char in alphabet.items() if byte not in missing
        )
    }
    merges = [("A", alphabet[0xC3]), (alphabet[32], "a"), ("1", "2")]
    for piece in ["".join(pair) for pair in merges] + ["<s>", "</s>"]:
        vocab[piece] = len(vocab)
    tokenizer = Tokenizer(models.BPE(vocab, merges))
    bytelevel = pre_tokenizers.ByteLevel(add_prefix_space=prefix)
    tokenizer.pre_tokenizer = (
        pre_tokenizers.Sequence(
            [pre_tokenizers.Digits(individual_digits=True), bytelevel]
        )
        if digits
        else bytelevel
    )
    tokenizer.decoder = decoders.ByteLevel()
    if processor == "bytelevel":
        tokenizer.post_processor = processors.ByteLevel(
            trim_offsets=True, add_prefix_space=True
        )
    elif processor == "roberta":
        tokenizer.post_processor = processors.RobertaProcessing(
            ("</s>", vocab["</s>"]),
            ("<s>", vocab["<s>"]),
            trim_offsets=True,
            add_prefix_space=False,
        )
    tokenizer.add_special_tokens(
        [AddedToken("<mask>", lstrip=True, rstrip=True, normalized=True, special=True)]
    )
    tokenizer.add_tokens([AddedToken("<ordinary>", normalized=False)])
    return tokenizer


def test_saved_single_word_added_token_uses_unicode_word_boundaries(tmp_path):
    reference = _bytelevel_graph()
    reference.add_tokens([AddedToken("[ADD]", single_word=True)])
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    actual = load_serialized(path)
    token_id = reference.token_to_id("[ADD]")
    boundaries = "²¾😀-"
    word_characters = "A中Ⅲ٠_⁀\u0301\u200c\u200dⒶ🄰\U000105c9"

    for neighbor in boundaries + word_characters:
        for text in (f"{neighbor}[ADD]", f"[ADD]{neighbor}"):
            expected = reference.encode(text)
            assert (token_id in expected.ids) == (neighbor in boundaries)
            assert actual.encode(text) == expected.ids
            if native(EngineConfig()) is not None:
                row = actual.encode_with_offsets(text)
                assert row.ids == expected.ids
                assert row.tokens == expected.tokens
                assert row.offsets == expected.offsets
                assert row.word_ids == expected.word_ids


@pytest.mark.parametrize("digits", [False, True])
@pytest.mark.parametrize("processor", [None, "bytelevel", "roberta"])
def test_saved_bytelevel_offsets_match_reference(tmp_path, digits, processor):
    if native(EngineConfig()) is None:
        pytest.skip("requires native BPE")
    reference = _bytelevel_graph(digits=digits, processor=processor)
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    actual = load_serialized(path)
    cases = [
        ("Aé😀中e\u0301Z", None, False),
        (" a\t\n\xa0\u2028 <mask>  \u1680a <ordinary> 12", "ñ 😀", False),
        ("", "a", False),
        ("", "", False),
        (["a", "", "  a", "é-a", "  <mask>  "], ["😀", " ", "中"], True),
        (["", ""], None, True),
    ]

    def check(case):
        text, pair, pretokenized = case
        for specials in (False, True):
            result = actual.encode_with_offsets(
                text, pair, special_tokens=specials, is_pretokenized=pretokenized
            )
            expected = reference.encode(
                text, pair, add_special_tokens=specials, is_pretokenized=pretokenized
            )
            for field in (
                "ids",
                "tokens",
                "offsets",
                "word_ids",
                "sequence_ids",
                "type_ids",
                "special_tokens_mask",
                "attention_mask",
            ):
                assert getattr(result, field) == getattr(expected, field), field

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(check, cases))


def test_saved_bytelevel_offsets_reject_unrepresentable_bytes(tmp_path):
    if native(EngineConfig()) is None:
        pytest.skip("requires native BPE")
    reference = _bytelevel_graph(missing=[0])
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    actual = load_serialized(path)
    assert actual.encode_with_offsets("Aé").offsets == [(0, 2), (1, 2)]
    with pytest.raises(NotImplementedError, match="input bytes absent"):
        actual.encode_with_offsets("a\0bc")
    assert actual.encode("a\0bc") == reference.encode("a\0bc").ids


def test_saved_bytelevel_offsets_accept_raw_alignment_binding(tmp_path):
    if native(EngineConfig()) is None:
        pytest.skip("requires native BPE")
    path = tmp_path / "tokenizer.json"
    _bytelevel_graph().save(str(path))
    actual = load_serialized(path)
    actual._backend._native_bpe = SimpleNamespace(
        encode_aligned=actual._backend._native_bpe.encode_aligned
    )
    result = actual.encode_with_offsets("Aé😀")
    assert result.offsets == [(0, 2), (1, 2)] + [(2, 3)] * 4


@pytest.mark.parametrize(
    "unsupported",
    ["padding", "truncation", "normalizer", "prefix", "template", "old-native"],
)
def test_saved_bytelevel_offsets_reject_unqualified_graph(tmp_path, unsupported):
    reference = _bytelevel_graph(prefix=unsupported == "prefix")
    if unsupported == "padding":
        reference.enable_padding(length=8, pad_id=0)
    elif unsupported == "truncation":
        reference.enable_truncation(max_length=8)
    elif unsupported == "normalizer":
        reference.normalizer = normalizers.NFC()
    elif unsupported == "template":
        reference.post_processor = processors.TemplateProcessing(
            single="<s> $A", special_tokens=[("<s>", reference.token_to_id("<s>"))]
        )
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    actual = load_serialized(path)
    if unsupported == "old-native" and actual._backend._native_bpe is not None:
        bpe = actual._backend._native_bpe
        actual._backend._native_bpe = SimpleNamespace(
            encode_ordinary=bpe.encode_ordinary,
            encode_single_piece=bpe.encode_single_piece,
        )
    with pytest.raises(NotImplementedError, match="offsets are unavailable"):
        actual.encode_with_offsets("Aé")
    assert actual.encode("Aé") == reference.encode("Aé").ids
