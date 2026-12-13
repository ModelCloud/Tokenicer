# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor
from json import dumps, loads
from types import SimpleNamespace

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
from tokenicer.lean import _bytes_to_unicode
from tokenicer.local_asset import _QWEN4_PRETOKENIZE, _QWEN_PRETOKENIZE, load_serialized

_METADATA_FIELDS = (
    "ids",
    "tokens",
    "offsets",
    "word_ids",
    "sequence_ids",
    "type_ids",
    "special_tokens_mask",
    "attention_mask",
)


def _bytelevel_graph(
    *, digits=False, processor=None, missing=(), prefix=False, exact=False
):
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
    if exact:
        vocab["ab"] = len(vocab)
    tokenizer = Tokenizer(models.BPE(vocab, merges, ignore_merges=exact))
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


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("lstrip", [False, True])
def test_saved_added_token_strip_preserves_literal_matches(
    tmp_path, normalized, lstrip
):
    reference = _bytelevel_graph()
    reference.add_tokens(
        [
            AddedToken("<left>", rstrip=True, normalized=normalized),
            AddedToken(" b", lstrip=lstrip, normalized=normalized),
            AddedToken("\u00a0c", lstrip=lstrip, normalized=normalized),
            AddedToken("\t", lstrip=lstrip, rstrip=True, normalized=normalized),
        ]
    )
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    actual = load_serialized(path)
    for text in ("<left> b", "é<left>\t  b <ordinary> <left>\u00a0c🙂", "<left>\t"):
        expected = reference.encode(text)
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
            for field in _METADATA_FIELDS:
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


def _qwen_graph(path, *, exact, include_marks=False):
    reference = _bytelevel_graph(exact=exact)
    pattern = _QWEN4_PRETOKENIZE if exact or include_marks else _QWEN_PRETOKENIZE
    reference.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    reference.post_processor = processors.ByteLevel(
        trim_offsets=False, add_prefix_space=False
    )
    if not exact:
        reference.normalizer = normalizers.NFC()
    reference.save(str(path))
    return reference


@pytest.mark.parametrize(
    "exact,include_marks", [(False, False), (False, True), (True, True)]
)
def test_saved_qwen_offsets_match_reference(tmp_path, exact, include_marks):
    if native(EngineConfig()) is None:
        pytest.skip("requires native BPE")
    path = tmp_path / "tokenizer.json"
    reference = _qwen_graph(path, exact=exact, include_marks=include_marks)
    actual = load_serialized(path)
    cases = [
        ("ab 12!  <mask>  <ordinary> ", "", False),
        (["ab", "", "  <mask>  "], ["yes", " 12"], True),
    ]
    if actual._backend._native_scan in ("unicode", "qwen-system", "qwen-system-marks"):
        cases.extend(
            [
                ("Aé 😀 中\u0301 's\u180e", " B\t", False),
                (["", "é à", "😀! ", "中\u0301"], ["😀😀", "中"], True),
            ]
        )
    if exact:
        cases.append(("e\u0301 ab", "é", False))
    for text, pair, words in cases:
        for specials in (False, True):
            expected = reference.encode(
                text, pair, is_pretokenized=words, add_special_tokens=specials
            )
            actual_row = actual.encode_with_offsets(
                text, pair, is_pretokenized=words, special_tokens=specials
            )
            for field in _METADATA_FIELDS:
                assert getattr(actual_row, field) == getattr(expected, field), field


@pytest.mark.parametrize("include_marks", [False, True])
def test_saved_qwen_offsets_refuse_reordered_nfc_and_unqualified_scanner(
    tmp_path, monkeypatch, include_marks
):
    if native(EngineConfig()) is None:
        pytest.skip("requires native BPE")
    from tokenicer.engines import _saved_graph

    monkeypatch.setattr(_saved_graph, "_host_has_saved_categories", lambda: False)
    path = tmp_path / "tokenizer.json"
    reference = _qwen_graph(path, exact=False, include_marks=include_marks)
    actual = load_serialized(path)
    with pytest.raises(NotImplementedError, match="NFC"):
        actual.encode_with_offsets(["ab"], ["a\u0315\u0300"], is_pretokenized=True)
    with pytest.raises(NotImplementedError, match="NFC"):
        actual.encode_with_offsets("A", "\u0344")
    assert actual.encode_with_offsets("é").offsets == reference.encode("é").offsets
    monkeypatch.setattr(
        _saved_graph, "_qwen_unicode_span_qualifies", lambda *_args, **_kwargs: False
    )
    with pytest.raises(NotImplementedError, match="native Unicode split"):
        actual.encode_with_offsets("é")
    assert actual.encode_with_offsets(" A").offsets == reference.encode(" A").offsets
    assert actual.encode("e\u0301") == reference.encode("e\u0301").ids


def test_saved_qwen_offsets_remap_nfc_contractions(tmp_path):
    if native(EngineConfig()) is None:
        pytest.skip("requires native BPE")
    path = tmp_path / "tokenizer.json"
    reference = _qwen_graph(path, exact=False)
    reference.add_tokens([AddedToken("à", normalized=True, lstrip=True, rstrip=True)])
    reference.save(str(path))
    actual = load_serialized(path)
    for text, pair, words in (
        (" Cafe\u0301 noir é 🫧", None, False),
        ("e\u0301 <mask> a\u0300  b", "K \u1100\u1161\u11a8", False),
        (["", "e\u0301", "a\u0300 b"], ["\u1100\u1161", "K"], True),
    ):
        for specials in (False, True):
            expected = reference.encode(
                text, pair, is_pretokenized=words, add_special_tokens=specials
            )
            row = actual.encode_with_offsets(
                text, pair, is_pretokenized=words, special_tokens=specials
            )
            for field in _METADATA_FIELDS:
                assert getattr(row, field) == getattr(expected, field), field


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
            single="<s> $A:2",
            special_tokens=[("<s>", reference.token_to_id("<s>"))],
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


def test_saved_qwen_offsets_accept_identity_template(tmp_path):
    if native(EngineConfig()) is None:
        pytest.skip("requires native BPE")
    path = tmp_path / "tokenizer.json"
    reference = _qwen_graph(path, exact=False)
    reference.post_processor = processors.TemplateProcessing(
        single="$A:0", pair="$A:0 $B:1"
    )
    reference.save(str(path))
    actual = load_serialized(path)
    cases = [
        (" ab <mask>  hi", "cd <ordinary>", False),
        ("", "a", False),
        ("a", "", False),
        ("", "", False),
        ("", None, False),
        (["", "ab", " <ordinary> "], ["", " z"], True),
    ]
    if actual._backend._native_scan == "unicode":
        cases.append((["é😀", " 中"], [" 𠮷", "à"], True))
    for text, pair, words in cases:
        for special_tokens in (False, True):
            expected = reference.encode(
                text, pair, is_pretokenized=words, add_special_tokens=special_tokens
            )
            result = actual.encode_with_offsets(
                text, pair, is_pretokenized=words, special_tokens=special_tokens
            )
            for field in _METADATA_FIELDS:
                assert getattr(result, field) == getattr(expected, field), field


@pytest.mark.parametrize(
    ("single", "pair", "invalid_type"),
    [
        ("$A:0 $A:0", "$A:0 $B:1", False),
        ("$A:0", "$B:1 $A:0", False),
        ("$A:2", "$A:0 $B:1", False),
        ("$A:0", "$A:0 $B:0", False),
        ("$A:0", "$A:0 $B:1", True),
    ],
)
def test_saved_offsets_reject_reordered_or_custom_type_template(
    tmp_path, single, pair, invalid_type
):
    if native(EngineConfig()) is None:
        pytest.skip("requires native BPE")
    path = tmp_path / "tokenizer.json"
    reference = _qwen_graph(path, exact=False)
    reference.post_processor = processors.TemplateProcessing(single=single, pair=pair)
    reference.save(str(path))
    if invalid_type:
        graph = loads(path.read_bytes())
        graph["post_processor"]["pair"][1]["Sequence"]["type_id"] = True
        path.write_text(dumps(graph), encoding="utf-8")
    actual = load_serialized(path)
    with pytest.raises(NotImplementedError, match="offsets are unavailable"):
        actual.encode_with_offsets(" a", " b")


def _special_template_graph(path):
    reference = _bytelevel_graph()
    reference.post_processor = processors.TemplateProcessing(
        single="<s>:0 $A:0 </s>:0",
        pair="<s>:0 $A:0 </s>:0 $B:1 </s>:1",
        special_tokens=[
            (token, reference.token_to_id(token)) for token in ("<s>", "</s>")
        ],
    )
    reference.save(str(path))
    return reference


def test_saved_offsets_match_ordered_template_specials(tmp_path):
    if native(EngineConfig()) is None:
        pytest.skip("requires native BPE")
    path = tmp_path / "tokenizer.json"
    reference = _special_template_graph(path)
    actual = load_serialized(path)
    for text, pair, words in (
        ("Aé😀", None, False),
        (" a<mask>  😀", " é", False),
        ("", "test", False),
        ("hi", "", False),
        ("", "", False),
        (["é", "", "中 <ordinary> "], [" ", "😀"], True),
    ):
        for specials in (True, False):
            expected = reference.encode(
                text, pair, add_special_tokens=specials, is_pretokenized=words
            )
            row = actual.encode_with_offsets(
                text, pair, special_tokens=specials, is_pretokenized=words
            )
            for field in _METADATA_FIELDS:
                assert getattr(row, field) == getattr(expected, field), field


def test_saved_offsets_reject_composite_template_special(tmp_path):
    if native(EngineConfig()) is None:
        pytest.skip("requires native BPE")
    path = tmp_path / "tokenizer.json"
    reference = _special_template_graph(path)
    graph = loads(path.read_bytes())
    declaration = graph["post_processor"]["special_tokens"]["<s>"]
    declaration["ids"].append(reference.token_to_id("</s>"))
    declaration["tokens"].append("</s>")
    path.write_text(dumps(graph), encoding="utf-8")
    actual = load_serialized(path)
    with pytest.raises(NotImplementedError, match="offsets are unavailable"):
        actual.encode_with_offsets(" a", " b")
