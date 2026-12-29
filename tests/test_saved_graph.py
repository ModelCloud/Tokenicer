# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import Barrier, Event

import pytest
from tokenizers import (
    AddedToken,
    Regex,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
)

from tokenicer import load
from tokenicer.engines import Encoding, EngineConfig
from tokenicer.engines._jit import native
from tokenicer.lean import _bytes_to_unicode
from tokenicer.local_asset import _QWEN4_PRETOKENIZE, _QWEN_PRETOKENIZE, load_serialized


@pytest.mark.parametrize(
    "pre_tokenizer", [pre_tokenizers.FixedLength(3), pre_tokenizers.UnicodeScripts()]
)
def test_saved_graph_preserves_word_boundaries(tmp_path, pre_tokenizer):
    words = ["one", "two", "世界", "or ", "かな"]
    reference = Tokenizer(
        models.WordLevel(
            {piece: i for i, piece in enumerate(["[UNK]", *words])}, "[UNK]"
        )
    )
    reference.pre_tokenizer = pre_tokenizer
    reference.save(str(tmp_path / "tokenizer.json"))
    actual = load(tmp_path)
    for text in ("onetwo", "one世界", "or かな", "  世界🦊", "one𐐀 two"):
        assert actual.encode(text) == reference.encode(text).ids


@pytest.mark.parametrize(
    "pre_tokenizer, texts",
    [
        (pre_tokenizers.WhitespaceSplit(), ("a\u180eb", "\u180e", "a\x85b")),
        (pre_tokenizers.Whitespace(), ("aⒶ", "Ⓐ²", "🄰a", "a\u200db")),
    ],
)
def test_saved_whitespace_pre_tokenizers_match_unicode_properties(
    tmp_path, pre_tokenizer, texts
):
    pieces = ("[UNK]", "a", "b", "a\u180eb", "\u180e", "aⒶ", "Ⓐ", "²", "🄰a", "a\u200db")
    vocab = {piece: index for index, piece in enumerate(pieces)}
    reference = Tokenizer(models.WordLevel(vocab, "[UNK]"))
    reference.pre_tokenizer = pre_tokenizer
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    actual = load_serialized(path)
    for text in texts:
        assert actual.encode(text) == reference.encode(text).ids


def test_saved_split_preserves_order_for_large_literal_alternation(tmp_path):
    ordinary = [
        "[UNK]",
        "a",
        "ab",
        "b",
        "ba",
        "X",
        "東京",
        "東京駅",
        "|tag|",
        "A+B",
        "word",
    ]
    branches = [r"a", r"ab", r"ba", r"東京", r"東京駅", r"\|tag\|", r"A\+B"]
    branches.extend(f"unused{index:06d}" for index in range(24000))
    vocab = {piece: index for index, piece in enumerate(ordinary + ["unused023999"])}
    reference = Tokenizer(models.WordLevel(vocab, "[UNK]"))
    reference.pre_tokenizer = pre_tokenizers.Split(
        Regex("|".join(branches)), behavior="isolated"
    )
    reference.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load(tmp_path)
    rows = [
        "abX",
        "baab",
        "東京駅",
        "X|tag|A+B",
        "unused023999",
        "word",
        "",
    ]
    expected = [reference.encode(row).ids for row in rows]
    assert expected[:4] == [[1, 0], [4, 1, 3], [6, 0], [5, 8, 9]]
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(tokenizer.encode, rows * 10)) == expected * 10


@pytest.mark.parametrize(
    "accent_normalizer",
    [
        normalizers.BertNormalizer(
            clean_text=False,
            handle_chinese_chars=False,
            strip_accents=True,
            lowercase=False,
        ),
        normalizers.StripAccents(),
    ],
)
def test_saved_accent_normalizers_keep_reference_mark_boundaries(
    tmp_path, accent_normalizer
):
    texts = ("a\u0301b", "a\u093eb", "a\u0488b", "a\U0001e013b", "a\U0001e4ecb", "é")
    normalized = [accent_normalizer.normalize_str(text) for text in texts]
    vocab = {
        piece: index
        for index, piece in enumerate(dict.fromkeys(("[UNK]", *normalized)))
    }
    reference = Tokenizer(models.WordLevel(vocab, "[UNK]"))
    reference.normalizer = accent_normalizer
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    actual = load_serialized(path)
    for text in texts:
        assert actual.encode(text) == reference.encode(text).ids


@pytest.mark.parametrize("clean", [False, True])
@pytest.mark.parametrize("lower", [False, True])
@pytest.mark.parametrize("strip", [None, False, True])
@pytest.mark.parametrize("chinese", [False, True])
def test_saved_bert_normalizer_matches_reference_for_ascii(
    clean, lower, strip, chinese
):
    from tokenicer.engines._saved_text import normalizer

    node = {
        "clean_text": clean,
        "lowercase": lower,
        "strip_accents": strip,
        "handle_chinese_chars": chinese,
    }
    reference = normalizers.BertNormalizer(**node)
    actual = normalizer({"type": "BertNormalizer", **node})
    text = "".join(map(chr, range(128)))
    for case in ("", text, text[::-1], text * 64):
        assert actual(case) == reference.normalize_str(case)


@pytest.mark.parametrize("literal", ["aa", " ", "東京", "|tag|", "\n"])
def test_saved_literal_replace_does_not_build_a_matcher(literal, monkeypatch):
    from tokenicer.engines import _saved_text

    reference = normalizers.Replace(literal, "▁")
    texts = ("", "aaaaa", "  a b  ", "東京東京", "|tag||tag|", "a\n\nb")

    def unexpected_spans(_pattern):
        pytest.fail("saved literal replacement should not compile a matcher")

    monkeypatch.setattr(_saved_text, "_spans", unexpected_spans)
    actual = _saved_text.normalizer(
        {"type": "Replace", "pattern": {"String": literal}, "content": "▁"}
    )
    assert [actual(text) for text in texts] == [
        reference.normalize_str(text) for text in texts
    ]


def test_saved_replace_keeps_regex_semantics():
    from tokenicer.engines._saved_text import normalizer

    reference = normalizers.Replace(Regex("a+"), "▁")
    node = json.loads(reference.__getstate__())
    actual = normalizer(node)
    rows = ("", "aaaa", "a b", "東京 🦊", "a\n\na")
    assert [actual(text) for text in rows] == [
        reference.normalize_str(text) for text in rows
    ]


def test_saved_precompiled_normalizer_matches_grapheme_prefix_rules(tmp_path):
    from test_sentencepiece_native import darts

    rules = {
        "e\u0301": "é",
        "a": "A",
        "a\u0301": "á",
        "\u200d": " ",
        "\r": "R",
        "\r\n": "N",
    }
    cases = {
        "e\u0301": "é",
        "e\u0301\u200d": "e\u0301 ",
        "a\u0301": "A",
        "e\u0301\U0001e6e3": "e\u0301\U0001e6e3",
        "\r\n": "R",
        "\x00a": "\x00A",
        "aa": "AA",
    }
    vocab = {piece: i for i, piece in enumerate(["[UNK]", *cases.values()])}
    reference = Tokenizer(models.WordLevel(vocab, "[UNK]"))
    reference.normalizer = normalizers.Precompiled(
        darts({key.encode(): value.encode() for key, value in rules.items()})
    )
    reference.save(str(tmp_path / "tokenizer.json"))
    actual = load(tmp_path)

    for text, expected in cases.items():
        assert reference.normalizer.normalize_str(text) == expected
        assert actual.encode(text) == reference.encode(text).ids
    inputs = list(cases) * 32
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(actual.encode, inputs)) == [
            reference.encode(text).ids for text in inputs
        ]


def test_saved_ctc_decodes_repeated_and_padding_tokens(tmp_path):
    reference = Tokenizer(
        models.WordLevel({"[UNK]": 0, "<pad>": 1, "|": 2, "a": 3, "b": 4}, "[UNK]")
    )
    reference.decoder = decoders.CTC()
    reference.save(str(tmp_path / "tokenizer.json"))
    actual = load(tmp_path)
    ids = [1, 3, 3, 1, 3, 2, 2, 4, 4]
    assert actual.decode(ids) == reference.decode(ids) == "aa b"


def test_saved_byte_fallback_requires_ascii_hexadecimal(tmp_path):
    cases = [
        (("<0x 1>",), "<0x 1>"),
        (("<0x\t1>",), "<0x\t1>"),
        (("<0x1\n>",), "<0x1\n>"),
        (("<0x١١>",), "<0x١١>"),
        (("<0xＦＦ>",), "<0xＦＦ>"),
        (("<0x-1>",), "<0x-1>"),
        (("<0x1+>",), "<0x1+>"),
        (("<0X41>",), "<0X41>"),
        (("<0x+1>",), "\x01"),
        (("<0x0a>",), "\n"),
        (("<0x41>",), "A"),
        (("<0xC3>", "<0xA9>"), "é"),
        (("<0x41>", "<0xFF>"), "\ufffd\ufffd"),
        (("<0xC3>", "<0x 1>", "<0xA9>"), "\ufffd<0x 1>\ufffd"),
        (("<0xC3>", "<0xA9>", "▁x", "<0x41>"), "é xA"),
    ]
    pieces = dict.fromkeys(piece for tokens, _ in cases for piece in tokens)
    vocab = {piece: index for index, piece in enumerate(pieces)}
    reference = Tokenizer(models.BPE(vocab, []))
    reference.decoder = decoders.Sequence(
        [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()]
    )
    reference.save(str(tmp_path / "tokenizer.json"))
    actual = load(tmp_path)

    for tokens, expected in cases:
        ids = [vocab[token] for token in tokens]
        assert reference.decode(ids) == expected
        assert actual.decode(ids) == expected


@pytest.mark.parametrize("byte_fallback", [False, True])
def test_saved_unigram_keeps_double_precision_scores(tmp_path, byte_fallback):
    vocab = [("<unk>", -12), ("a", -1.0), ("b", -1.0), ("ab", -2.00000001)]
    vocab.extend((f"<0x{byte:02X}>", -20.0) for byte in range(256))
    reference = Tokenizer(models.Unigram(vocab, unk_id=0, byte_fallback=byte_fallback))
    reference.save(str(tmp_path / "tokenizer.json"))
    actual = load(tmp_path)
    if native(EngineConfig()) is not None:
        assert actual._backend._backend.encode_piece._native is not None
    assert actual.encode("ab") == reference.encode("ab").ids == [1, 2]
    texts = ["a😀世b", "", "abab" * 100, "👩‍💻", "x💬b"]
    with ThreadPoolExecutor(4) as pool:
        encoded = list(pool.map(actual.encode, texts))
    assert encoded == [reference.encode(text).ids for text in texts]
    assert [actual.decode(ids) for ids in encoded] == [
        reference.decode(ids, skip_special_tokens=False) for ids in encoded
    ]


def test_saved_unigram_keeps_long_branch_ids_when_the_trie_grows(tmp_path):
    prefix = "prefix中" * 256
    suffix = "XYZé" * 128
    early = prefix + suffix
    late = prefix + "\x00" + suffix
    vocab = [("<unk>", -20), ("a", -5), (early, -6), (late, -7), (early, -1)]
    reference = Tokenizer(models.Unigram(vocab, unk_id=0))
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    actual = load_serialized(path)
    if native(EngineConfig()) is not None:
        assert actual._backend.encode_piece._native is not None
    texts = (early, late, "a" + early + late + "a", prefix + suffix[:-1], "🦊" + late)
    with ThreadPoolExecutor(4) as pool:
        encoded = list(pool.map(actual.encode, texts))
    assert encoded == [reference.encode(text).ids for text in texts]
    assert encoded[:2] == [[4], [3]]


@pytest.mark.parametrize("scheme", ["always", "first", "never"])
def test_saved_unigram_metaspace_decode_matches_reference(tmp_path, scheme):
    vocab = [
        ("<unk>", -10),
        ("▁hello", -1),
        ("▁", -1),
        ("", -1),
        ("▁marked▁twice", -1),
        ("inside▁mark", -1),
        (" space", -1),
        ("<0x61>", -1),
    ]
    reference = Tokenizer(models.Unigram(vocab, unk_id=0, byte_fallback=True))
    reference.decoder = decoders.Metaspace(prepend_scheme=scheme)
    reference.add_special_tokens([AddedToken("<special>", special=True)])
    reference.save(str(tmp_path / "tokenizer.json"))
    actual = load(tmp_path)
    if scheme != "never":
        assert actual._backend._backend._metaspace_unigram_decoder is None
    for skip in (True, False):
        for ids in ([4, 1], [2, 1], [5, 1], [3, 1], [6, 1], [8, 1], [7, 0], []):
            assert actual.decode(ids, skip_special_tokens=skip) == reference.decode(
                ids, skip_special_tokens=skip
            )


@pytest.mark.parametrize("mode", ["always", "never", "fuse"])
def test_saved_unigram_runs_simple_decoder_natively(tmp_path, mode):
    vocab = [
        ("<unk>", -10),
        ("▁hello", -1),
        ("▁", -1),
        ("", -1),
        (" space", -1),
        ("<0x61>", -1),
        ("🦊", -1),
    ]
    reference = Tokenizer(models.Unigram(vocab, unk_id=0, byte_fallback=True))
    reference.decoder = (
        decoders.Fuse() if mode == "fuse" else decoders.Metaspace(prepend_scheme=mode)
    )
    reference.add_special_tokens([AddedToken("<special>", special=True)])
    reference.add_tokens([AddedToken("é")])
    reference.save(str(tmp_path / "tokenizer.json"))
    actual = load(tmp_path)
    if native(EngineConfig()) is not None:
        saved = actual._backend._backend
        assert (
            saved._fused_unigram_decoder
            if mode == "fuse"
            else saved._metaspace_unigram_decoder
        ) is not None
    rows = ([7, 1, 6], [5, 0, 8], [1000, 1], [3, 1], [4, 1], [2, 1], [])
    for skip in (False, True):
        expected = [reference.decode(ids, skip_special_tokens=skip) for ids in rows]
        with ThreadPoolExecutor(4) as pool:
            decode = partial(actual.decode, skip_special_tokens=skip)
            assert list(pool.map(decode, rows)) == expected
        assert [
            actual.decode(iter(ids), skip_special_tokens=skip) for ids in rows
        ] == expected
    with pytest.raises(OverflowError):
        actual.decode([0x100000000])


@pytest.mark.parametrize("force_python", [False, True])
def test_saved_unigram_decodes_every_duplicate_spelling_id(
    tmp_path, monkeypatch, force_python
):
    from tokenicer.engines import _saved_graph

    vocab = [("<unk>", -8), ("a", 0), ("b", -1), ("b", -2)]
    reference = Tokenizer(models.Unigram(vocab, unk_id=0))
    reference.decoder = decoders.Fuse()
    reference.add_special_tokens([AddedToken("b", special=True)])
    reference.save(str(tmp_path / "tokenizer.json"))
    if force_python:
        monkeypatch.setattr(_saved_graph, "_native_piece_decoder", lambda *_: None)

    actual = load(tmp_path)
    saved = actual._backend._backend
    if force_python:
        assert saved._fused_unigram_decoder is None
    elif native(EngineConfig()) is not None:
        assert saved._fused_unigram_decoder is not None
    for ids in ([2], [3], [1, 2, 3], [3, 1, 2]):
        for skip in (False, True):
            assert actual.decode(ids, skip_special_tokens=skip) == reference.decode(
                ids, skip_special_tokens=skip
            )


@pytest.mark.parametrize("delimiter", [" ", "|"])
@pytest.mark.parametrize("byte_fallback", [False, True])
def test_saved_unigram_fuses_literal_split(tmp_path, delimiter, byte_fallback):
    vocab = [
        ("<unk>", -10),
        ("a", -1),
        ("b", -1),
        (delimiter, -1),
        (delimiter + "a", -1),
        ("ab", -1),
        ("世", -1),
    ]
    vocab.extend((f"<0x{byte:02X}>", -20) for byte in range(256))
    reference = Tokenizer(models.Unigram(vocab, unk_id=0, byte_fallback=byte_fallback))
    reference.pre_tokenizer = pre_tokenizers.Split(
        delimiter, behavior="merged_with_next"
    )
    reference.add_special_tokens(
        [AddedToken("<control>", normalized=False, special=True)]
    )
    reference.save(str(tmp_path / "tokenizer.json"))
    actual = load_serialized(tmp_path / "tokenizer.json")
    saved = actual._backend
    rows = (
        "",
        delimiter * 4,
        delimiter + "ab",
        delimiter * 2 + "a" + delimiter * 3 + "b" + delimiter,
        f"世{delimiter}a{delimiter}🦊🌎b{delimiter}",
        f"a{delimiter}<control>{delimiter}ab",
        f"a{delimiter}aba{delimiter}🦊{delimiter}" * 120,
    )
    expected = [reference.encode(row, add_special_tokens=False).ids for row in rows]
    with ThreadPoolExecutor(4) as pool:
        encode = partial(actual.encode, special_tokens=False)
        assert list(pool.map(encode, rows * 8)) == expected * 8
    if native(EngineConfig()) is not None:
        assert saved._unigram_merged_next is not None
        saved._unigram_merged_next = None
        assert [actual.encode(row, special_tokens=False) for row in rows] == expected


def test_saved_unigram_keeps_composed_byte_fallback_decoder(tmp_path):
    vocab = [("<unk>", -10), ("<0xC3>", -1), ("<0xA9>", -1), ("<0xFF>", -1)]
    reference = Tokenizer(models.Unigram(vocab, unk_id=0, byte_fallback=True))
    reference.decoder = decoders.Sequence([decoders.ByteFallback(), decoders.Fuse()])
    reference.save(str(tmp_path / "tokenizer.json"))
    actual = load(tmp_path)
    saved = actual._backend._backend
    assert saved._fused_unigram_decoder is None
    assert saved._metaspace_unigram_decoder is None
    for row in ([1, 2], [1, 3, 2], [0, 1, 2, 0]):
        assert actual.decode(row) == reference.decode(row, skip_special_tokens=False)


def test_saved_unigram_preserves_surrogate_introduced_by_normalizer():
    from tokenicer.engines._saved_graph import SavedGraph

    graph = {
        "model": {"type": "Unigram", "vocab": [("<unk>", -10), ("a", -1)], "unk_id": 0},
        "normalizer": {
            "type": "Replace",
            "pattern": {"String": "b"},
            "content": "\ud800",
        },
    }
    tokenizer = SavedGraph(graph, apply_batch_defaults=False)
    assert tokenizer.encode("aba", add_special_tokens=False).ids == [1, 0, 1]


def test_saved_split_supports_nested_positive_character_classes(tmp_path):
    vocab = {char: byte for byte, char in _bytes_to_unicode().items()}
    reference = Tokenizer(models.BPE(vocab, []))
    reference.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                Regex(r" ?[^(\s|[.,!?…。，、।۔،])]+"), behavior="removed"
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    reference.save(str(tmp_path / "tokenizer.json"))
    actual = load(tmp_path)
    for text in ("one, two!", " x (世界)۔۔۔", "  🙂\t"):
        assert actual.encode(text) == reference.encode(text).ids


def test_added_tokens_skip_search_only_when_shared_initial_absent(monkeypatch):
    from tokenicer.engines._saved_graph import _AddedTokens

    tokens = _AddedTokens(
        [{"content": "界a", "id": 1}, {"content": "界abc", "id": 2}], str
    )

    class UnexpectedSearch:
        def finditer(self, text):
            pytest.fail("searched for an absent added-token initial")

    with monkeypatch.context() as patch:
        patch.setattr(tokens, "start_chars", UnexpectedSearch())
        assert tokens.split("🙂abc") == [("🙂abc", None, 0)]
        assert tokens.split("") == []

    class CustomText(str):
        def __contains__(self, value):
            return False

    assert tokens.split(CustomText("界x界abc")) == [("界x", None, 0), ("界abc", 2, 2)]


def test_delimited_added_tokens_match_trie():
    from tokenicer.engines._saved_graph import _AddedTokens

    entries = [
        {"id": 1, "content": "<a>", "lstrip": True},
        {"id": 2, "content": "<界>", "rstrip": True},
        {"id": 3, "content": "<ab>", "single_word": True},
        {"id": 4, "content": "<A>", "normalized": True},
    ]
    fast = _AddedTokens(entries, str.lower)
    slow = _AddedTokens(entries, str.lower)
    assert fast.delimited is not None
    slow.delimited = None
    for text in (
        "",
        "<",
        "<unknown>",
        "<<" * 1000,
        "<bad<a><界>  <a>",
        "x<ab> <ab> y",
        "<界>  <a><A>",
        "🙂 <a>  <界>   <ab>",
    ):
        assert fast.split(text) == slow.split(text)
        expected_ids = [
            (piece if number is None else None, number, start)
            for piece, number, start in slow.split(text)
        ]
        assert fast.split_candidates(text, ids_only=True) == expected_ids
        assert slow.split_candidates(text, ids_only=True) == expected_ids
    assert fast.split("<a>") == [("<a>", 1, 0)]

    # Plain markers can bypass boundary handling on either lookup path.
    plain = _AddedTokens([{"id": 1, "content": "<a>"}, {"id": 2, "content": "<界>"}], str.lower)
    text = "x<a><界> <bad<a>!"
    expected = [("x", None, 0), ("<a>", 1, 1), ("<界>", 2, 4),
                (" <bad", None, 7), ("<a>", 1, 12), ("!", None, 15)]
    assert plain.split(text) == expected
    plain.delimited = None
    assert plain.split(text) == expected

    # An interior terminator makes the first possible end ambiguous.
    nested = _AddedTokens(entries + [{"id": 5, "content": "<a>b>"}], str.lower)
    assert nested.delimited is None
    assert nested.split("<a>b>") == [("<a>b>", 5, 0)]


def test_delimited_prefix_filter_preserves_late_matches():
    from tokenicer.engines._saved_graph import _AddedTokens

    pieces = ["<tool>", "<|a|>", "<|b|>", "</tool>", "<|界|>"]
    entries = [{"id": i, "content": piece} for i, piece in enumerate(pieces)]
    fast = _AddedTokens(entries, str)
    oracle = _AddedTokens(entries, str)
    oracle.delimited = None
    for length in (63, 64, 4096):
        markup = ("<b>x</b>" * 512)[:length]
        for suffix in ("", "<|unknown|>", *pieces):
            text = markup + suffix
            assert fast.split(text) == oracle.split_candidates(text)


def test_saved_added_tokens_scale_past_regex_size_limit(tmp_path):
    reference = Tokenizer(models.WordLevel({"[UNK]": 0}, "[UNK]"))
    reference.add_special_tokens(
        [AddedToken(f"<shared_prefix_{i:05d}>", normalized=False) for i in range(8000)]
    )
    reference.save(str(tmp_path / "tokenizer.json"))
    actual = load(tmp_path)
    text = "<shared_prefix_07999><shared_prefix_00010>"
    assert actual.encode(text) == reference.encode(text).ids == [8000, 11]
    assert actual.decode([8000, 11], skip_special_tokens=True) == ""


def test_saved_regex_keeps_unicode_categories_with_older_pcre(tmp_path, monkeypatch):
    from tokenicer.engines import _saved_text

    monkeypatch.setattr(_saved_text, "_host_has_saved_categories", lambda: False)
    vocab = {char: byte for byte, char in _bytes_to_unicode().items()}
    ref = Tokenizer(models.BPE(vocab, []))
    ref.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(r"[\p{L}\p{M}]+"), behavior="removed"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    ref.save(str(tmp_path / "tokenizer.json"))
    text = "\U000105c9\u0307.\U00016ea0"
    assert load(tmp_path).encode(text) == ref.encode(text).ids


def test_saved_nfc_skips_unicode9_scan_for_normalized_text(monkeypatch):
    from tokenicer.engines import _saved_text

    def reject_unicode9_scan(*args):
        pytest.fail("already normalized text should bypass the Unicode 9 scan")

    monkeypatch.setattr(_saved_text, "_in_ranges", reject_unicode9_scan)
    text = "Café 世界 🦊\u1abf"
    assert _saved_text.normalizer({"type": "NFC"})(text) == text


def test_saved_nfc_normalizes_across_unicode9_runs_only():
    from tokenicer.engines._saved_text import normalizer

    text = "a\u0315\u1abf\u0300 Cafe\u0301\u1abfA\u030a"
    expected = "a\u0315\u1abf\u0300 Café\u1abfÅ"
    assert normalizers.NFC().normalize_str(text) == expected
    assert normalizer({"type": "NFC"})(text) == expected


def test_saved_native_bpe_skips_interpreter_merge_table(monkeypatch):
    from tokenicer.engines import _saved_graph

    if native(EngineConfig()) is None:
        pytest.skip("native encoder unavailable")
    graph = {
        "model": {
            "type": "BPE",
            "vocab": {"a": 0, "b": 1, "ab": 2},
            "merges": [["a", "b"]],
        },
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
        "decoder": {"type": "ByteLevel"},
    }

    def unexpected(*args):
        pytest.fail("the native encoder should not construct the Python pair table")

    monkeypatch.setattr(_saved_graph, "_BPE", unexpected)
    tokenizer = _saved_graph.SavedGraph(graph, apply_batch_defaults=False)
    assert tokenizer.encode("ab", add_special_tokens=False).ids == [2]


def test_native_saved_bpe_still_rejects_missing_merge_token():
    from tokenicer.engines._saved_graph import SavedGraph

    graph = {
        "model": {
            "type": "BPE",
            "vocab": {"a": 0, "b": 1},
            "merges": [["a", "b"]],
        },
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
        "decoder": {"type": "ByteLevel"},
    }
    with pytest.raises(ValueError, match="BPE merge token missing.*ab"):
        SavedGraph(graph, apply_batch_defaults=False)


@pytest.mark.parametrize("merge_rightmost", [False, True])
def test_saved_bpe_native_rank_validation_respects_leftmost_ties(
    tmp_path, monkeypatch, merge_rightmost
):
    from tokenicer import lean

    backend = native(EngineConfig())
    if backend is None or not hasattr(backend.Encoder, "_validate_bpe_splits"):
        pytest.skip("native BPE split validation unavailable")
    final = ("a", "aa") if merge_rightmost else ("aa", "a")
    reference = Tokenizer(models.BPE({"a": 0, "aa": 1, "aaa": 2}, [("a", "a"), final]))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.decoder = decoders.ByteLevel()
    reference.save(str(tmp_path / "tokenizer.json"))

    def unexpected(*args):
        pytest.fail("saved native BPE should validate ranks without Python replay")

    monkeypatch.setattr(lean, "_can_flatten_bpe_merges", unexpected)
    tokenizer = load(tmp_path)
    saved = tokenizer._backend._backend
    assert (saved._native_bpe is None) == merge_rightmost
    for text in ("a", "aa", "aaa", "aaaa", "aaaaaaa"):
        assert tokenizer.encode(text) == reference.encode(text).ids


def test_native_bpe_splits_match_rank_replay_concurrently():
    from random import Random

    from tokenicer.engines._kernels import _byte_pair_merge_small
    from tokenicer.engines.tiktoken import _pack_vocabulary

    backend = native(EngineConfig())
    if backend is None or not hasattr(backend.Encoder, "_validate_bpe_splits"):
        pytest.skip("native BPE split validation unavailable")
    random = Random(328)
    pieces = [b"a", b"b", b"aa", b"ab", b"ba", b"aaa", b"aba", b"aaba", b"aaaa"]
    ids = {piece: i for i, piece in enumerate(pieces)}
    for _ in range(8):
        ranks = {piece: random.randrange(len(pieces)) for piece in pieces}
        encoder = backend.Encoder(r"(?!)", *_pack_vocabulary(ranks, ids))
        cases = [
            bytes((0, 0, 1, 1, 1, *cuts))
            for cuts in ((1, 1, 1, 1), (2, 2, 2, 2), (2, 1, 3, 3), (1, 2, 3, 3))
        ]
        expected = [
            all(
                piece[:split] in ranks
                and piece[split:] in ranks
                and _byte_pair_merge_small(
                    piece, ranks, minimum_parts=2, output_ids=ids
                )
                == [ids[piece[:split]], ids[piece[split:]]]
                for piece, split in zip(pieces[2:], cuts[2:])
            )
            for cuts in cases
        ]
        with ThreadPoolExecutor(4) as pool:
            assert list(pool.map(encoder._validate_bpe_splits, cases)) == expected


def test_native_bpe_splits_accept_maximum_ranked_span():
    from tokenicer.engines.tiktoken import _pack_vocabulary

    backend = native(EngineConfig())
    if backend is None or not hasattr(backend.Encoder, "_validate_bpe_splits"):
        pytest.skip("native BPE split validation unavailable")
    lengths = [1 << power for power in range(9)]
    ranks = {b"a" * length: rank for rank, length in enumerate(lengths)}
    cuts = bytes(length // 2 for length in lengths)
    encoder = backend.Encoder(r"(?!)", *_pack_vocabulary(ranks))
    assert encoder._validate_bpe_splits(cuts)

    ranks[b"a" * 257] = len(ranks)
    encoder = backend.Encoder(r"(?!)", *_pack_vocabulary(ranks))
    with pytest.raises(ValueError, match="invalid BPE split table"):
        encoder._validate_bpe_splits(cuts + b"\x01")


def test_saved_qwen_graph_runs_native_bpe_with_normalization_and_added_tokens(tmp_path):
    vocab = {char: byte for byte, char in _bytes_to_unicode().items()}
    vocab.update({"ab": 256, "abc": 257})
    reference = Tokenizer(models.BPE(vocab, [("a", "b"), ("ab", "c")]))
    reference.normalizer = normalizers.NFC()
    reference.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(_QWEN_PRETOKENIZE), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    reference.decoder = decoders.ByteLevel()
    reference.add_tokens([AddedToken("café", normalized=True)])
    reference.add_special_tokens([AddedToken("<raw>", normalized=False, special=True)])
    reference.save(str(tmp_path / "tokenizer.json"))

    actual = load(tmp_path)
    with pytest.raises(UnicodeEncodeError):
        actual.encode("Café\ud800")
    if native(EngineConfig()) is not None:
        assert actual._backend._backend._native_bpe is not None
        assert actual._backend._backend._native_decode
        serialized = load_serialized(
            tmp_path / "tokenizer.json", require_native_bpe=True
        )
        assert serialized.encode("abc") == [257]
        assert serialized.decode([257]) == "abc"
    for text in (
        "abc abc",
        "  abc isn't 1!",
        "abc café cafe\u0301<raw>世界😀",
        "ab中abc",
    ):
        ids = reference.encode(text, add_special_tokens=False).ids
        assert actual.encode(text, special_tokens=False) == ids
        for skip in (False, True):
            assert actual.decode(ids, skip_special_tokens=skip) == reference.decode(
                ids, skip_special_tokens=skip
            )


@pytest.mark.parametrize("saved_categories", [True, False])
def test_saved_qwen_graph_uses_unicode_white_space(
    tmp_path, monkeypatch, saved_categories
):
    monkeypatch.setattr(
        "tokenicer.engines._saved_graph._host_has_saved_categories",
        lambda: saved_categories,
    )
    alphabet = _bytes_to_unicode()
    vocab = {char: byte for byte, char in alphabet.items()}
    space = alphabet[0x20]
    lead, middle, end = (alphabet[byte] for byte in "\u202f".encode())
    prefix = lead + middle
    narrow_space = prefix + end
    merged = space + narrow_space
    vocab.update({prefix: 256, narrow_space: 257, merged: 258})
    reference = Tokenizer(
        models.BPE(vocab, [(lead, middle), (prefix, end), (space, narrow_space)])
    )
    reference.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(_QWEN_PRETOKENIZE), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    reference.decoder = decoders.ByteLevel()
    reference.save(str(tmp_path / "tokenizer.json"))

    actual = load(tmp_path)
    text = " \u202f\u180e\u2028字"
    expected = reference.encode(text).ids
    assert expected[:2] == [0x20, 257]
    assert actual.encode(text) == expected

    graph = actual._backend._backend
    if native(EngineConfig()) is not None:
        assert graph._native_scan == ("unicode" if saved_categories else "qwen-system")
        graph._native_scan = None
        assert actual.encode(text) == expected


@pytest.mark.parametrize("include_marks", [False, True])
def test_saved_qwen_allows_qualified_unicode_on_old_pcre(
    tmp_path, monkeypatch, include_marks
):
    from tokenicer.engines import _saved_graph, _saved_text

    backend = native(EngineConfig())
    if backend is None:
        pytest.skip("native encoder unavailable")
    monkeypatch.setattr(_saved_graph, "_host_has_saved_categories", lambda: False)
    reference = Tokenizer(
        models.BPE({c: b for b, c in _bytes_to_unicode().items()}, [])
    )
    pattern = _QWEN4_PRETOKENIZE if include_marks else _QWEN_PRETOKENIZE
    reference.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    reference.decoder = decoders.ByteLevel()
    reference.save(str(tmp_path / "tokenizer.json"))
    actual = load_serialized(tmp_path / "tokenizer.json", require_native_bpe=True)
    saved = actual._backend

    def unexpected(*args):
        pytest.fail("ASCII and compatible Unicode must not use the saved splitter")

    original_split = saved.pre_tokenize
    saved.pre_tokenize = unexpected
    for text in ("ascii", "café 世界𐐷!", "isn't 'ſ 世", "a\u0301 ‼️"):
        assert actual.encode(text) == reference.encode(text).ids

    saved.pre_tokenize = original_split
    probe = _saved_text._build_qwen_unicode_guard(include_marks=include_marks)
    for text in ("a\U000105c9x", "é\U00016ea0世界", "a\U0001e4ecx"):
        assert actual.encode(text) == reference.encode(text).ids
        assert saved._can_encode_native_span(text) == (probe.search(text) is None)


def test_unicode_guard_rechecks_gaps_and_match_positions():
    from tokenicer.engines import _saved_text

    ranges = [(0x897, 0x898), (0x1C89, 0x1C8B)]
    ranges.extend((point, point + 2) for point in range(0x10000, 0x20000, 4096))
    guard = _saved_text._compile_unicode_guard(ranges)
    gaps = "".join(chr(start - 1) + chr(stop) for start, stop in ranges)
    assert guard.search(gaps) is None
    for start, stop in ranges:
        for point in (start, stop - 1):
            match = guard.search(gaps + chr(point) + gaps)
            assert match.span() == (len(gaps), len(gaps) + 1)


def test_saved_qwen_unicode_probe_fails_closed_and_caches_failure(monkeypatch):
    from tokenicer.engines import _saved_text

    calls = []

    def build(*, include_marks):
        calls.append(include_marks)
        if include_marks:
            raise _saved_text.pcre.error("unsupported mark probe")
        return _saved_text.pcre.compile(r"(?!)")

    monkeypatch.setattr(_saved_text, "_qwen_unicode_guards", {})
    monkeypatch.setattr(_saved_text, "_build_qwen_unicode_guard", build)
    with ThreadPoolExecutor(4) as pool:
        probe = partial(_saved_text._qwen_unicode_span_qualifies, include_marks=True)
        qualified = list(pool.map(probe, ["字"] * 8))
    assert qualified == [False] * 8
    assert _saved_text._qwen_unicode_span_qualifies("字")
    assert calls == [True, False]


@pytest.mark.parametrize("older_native", [False, True])
def test_qwen4_checkpoint_uses_compatibility_graph(tmp_path, monkeypatch, older_native):
    backend = native(EngineConfig())
    if older_native and backend is not None:

        class OlderBackend:
            @staticmethod
            def abi_version():
                return 6

            @staticmethod
            def Encoder(pattern, blob, offsets, ranks, ids=None):
                args = () if ids is None else (ids,)
                return backend.Encoder(pattern, blob, offsets, ranks, *args)

        monkeypatch.setattr(
            "tokenicer.engines._jit.native", lambda config: OlderBackend()
        )

    vocab = {char: byte for byte, char in _bytes_to_unicode().items()}
    vocab.update({"ab": 256, "中": 257})
    reference = Tokenizer(models.BPE(vocab, [], ignore_merges=True))
    pattern = _QWEN_PRETOKENIZE.replace(r"\p{L}+", r"[\p{L}\p{M}]+").replace(
        r"[^\s\p{L}\p{N}]", r"[^\s\p{L}\p{M}\p{N}]"
    )
    reference.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    reference.decoder = decoders.ByteLevel()
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "Qwen4Tokenizer"}), encoding="utf-8"
    )
    directory = tmp_path / "tokenizer-compat"
    directory.mkdir()
    reference.save(str(directory / "tokenizer.json"))

    actual = load(tmp_path)
    graph = actual._backend._backend
    if backend is not None:
        assert graph._native_bpe is not None
    if older_native:
        assert graph._native_scan is None
    elif backend is not None:
        assert graph._native_scan == "unicode"
        assert graph._native_bpe.encode_ordinary("ab") == [256]
        assert graph._native_bpe.encode_ordinary("abc") == [97, 98, 99]
        block = "ab\nabc\n"
        expected = reference.encode(block).ids * 12_000
        assert graph._native_bpe.encode_batch([block * 12_000], 4) == [expected]
    assert actual.encode("ab") == [256]
    assert actual.encode("abc") == [ord("a"), ord("b"), ord("c")]
    for text in ("ab ab", "e\u0301 你好 😀", "中", "a\U000105c9x", "ab\U0001e4ec"):
        expected = reference.encode(text, add_special_tokens=False)
        ids = expected.ids
        assert actual.encode(text, special_tokens=False) == ids
        assert actual.decode(ids) == reference.decode(ids, skip_special_tokens=False)
        if not older_native and backend is not None:
            aligned = actual._backend.encode_with_offsets(text, special_tokens=False)
            assert aligned.ids == ids
            assert aligned.offsets == expected.offsets
    assert actual.decode([256]) == "ab"
    assert actual.decode([257]) == "中"


def test_saved_bytelevel_decoder_runs_native_for_distinct_ids_and_added_tokens():
    from tokenicer.engines._saved_graph import SavedGraph

    # IDs 1 and 4 both spell NUL after byte decoding. IDs 2 and 3
    # reconstruct one UTF-8 scalar across the token boundary.
    alphabet = _bytes_to_unicode()
    graph = {
        "model": {
            "type": "BPE",
            "vocab": {alphabet[0]: 1, alphabet[195]: 2, alphabet[169]: 3, "\x00": 4},
            "merges": [],
        },
        "decoder": {"type": "ByteLevel"},
        "added_tokens": [{"id": 10, "content": "世界", "special": True}],
    }
    tokenizer = SavedGraph(graph, apply_batch_defaults=False)
    if native(EngineConfig()) is not None:
        assert tokenizer._bytelevel_decoder is not None
    ids = [1, 2, 8, 3, 10, 4]
    assert tokenizer.decode(iter(ids), skip_special_tokens=False) == "\x00é世界\x00"
    assert tokenizer.decode(ids, skip_special_tokens=True) == "\x00é\x00"
    assert tokenizer.decode([2], skip_special_tokens=False) == "\ufffd"
    assert tokenizer.decode([], skip_special_tokens=False) == ""


def test_direct_ascii_respects_normalizer_and_recompiled_markers(monkeypatch):
    from tokenicer.engines._saved_graph import SavedGraph

    vocab = {c: b for b, c in _bytes_to_unicode().items()}
    vocab["ABC"] = 256  # Only available as a whole after registration.
    reference = Tokenizer(models.BPE(vocab, []))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.add_special_tokens(["<end>"])
    reference.normalizer = normalizers.NFC()
    graph = SavedGraph(json.loads(reference.to_str()), apply_batch_defaults=False)
    if not graph._native_scan:
        pytest.skip("native scanning unavailable")
    with monkeypatch.context() as patch:
        normalize = graph.normalize
        initial = graph._native_marker_initial
        reads = []
        patch.setattr(
            SavedGraph, "_native_marker_initial",
            property(lambda self: reads.append(self) or initial), raising=False,
        )
        turn = "<end>ABC<end>\n"
        assert graph.encode(turn).ids == reference.encode(turn).ids
        assert reads == [graph]

        class CustomText(str):
            def __contains__(self, value):
                return False

        assert graph.encode(CustomText(turn)).ids == reference.encode(turn).ids
        assert reads == [graph]
        patch.setattr(graph, "normalize", lambda _: pytest.fail("normalized ASCII"))
        for text in (
            "ABC", "ABC<end>", "<end>ABC", "<end>", "<end><end>", "<end>ABC<end>",
            "A<end>ABC", "<end><end>ABC", "ABC<end><end>\n", "<end><end><end>\n", "<end>ABC<end>\n\n",
            "ABC<end>" * 8, "ABC<end>DEF<end>" * 16,
        ):
            assert graph.encode(text).ids == reference.encode(text).ids

        class UnexpectedCache:
            def __bool__(self):
                raise AssertionError("set up span caching for a single chat turn")

        native = graph._native_bpe

        class GuardedEncoder:
            def encode_ordinary(self, text):
                assert text != "\n"
                self.result = native.encode_ordinary(text)
                return self.result

        encoder = GuardedEncoder()
        patch.setattr(graph, "_native_bpe", encoder)
        for text in ("ABC<end>", "<end>ABC", "<end>ABC<end>", "<end>ABC<end>\n"):
            ids = graph._content(text)
            assert ids == reference.encode(text).ids
            assert ids is encoder.result
            ids.clear()
            assert graph._content(text) == reference.encode(text).ids
        patch.setattr(graph, "cache_pieces", UnexpectedCache())
        turn = "<end>ABC<end>\n"
        assert graph.encode(turn).ids == reference.encode(turn).ids
        patch.setattr(graph, "normalize", normalize)
        for text in ("<end>Cafe\u0301 世界<end>", "世界<end>", "<end>🙂"):
            assert graph.encode(text).ids == reference.encode(text).ids
        turn = "<end>Cafe\u0301 世界<end>\n"
        assert graph.encode(turn).ids == reference.encode(turn).ids
    with monkeypatch.context() as patch:
        calls = []
        patch.setattr(graph, "normalize", lambda text: calls.append(text) or normalize(text))
        patch.setattr(graph, "_can_encode_native_span", lambda text: text.isascii())
        assert graph.encode(turn).ids == reference.encode(turn).ids
        assert calls == ["Cafe\u0301 世界", "\n"]
    for text in ("<end>" * 3, "界<end><end>", "<end><end>🙂", "界<end>語<end>\n"):
        assert graph.encode(text).ids == reference.encode(text).ids
    for mixed in ("Cafe\u0301 世界", "🙂<end>é", "✈ <unknown> 中国"):
        assert graph.encode(mixed).ids == reference.encode(mixed).ids
    graph.register_special_tokens({"ABC": {"normalized": False}})
    assert graph.encode("ABC").ids == [256]
    reference.normalizer = normalizers.Lowercase()
    lower = SavedGraph(json.loads(reference.to_str()), apply_batch_defaults=False)
    assert lower.encode("ABC").ids == reference.encode("ABC").ids


def test_saved_native_span_respects_normalization_and_added_tokens(monkeypatch):
    from tokenicer.engines._saved_graph import SavedGraph

    reference = Tokenizer(
        models.BPE({c: b for b, c in _bytes_to_unicode().items()}, [])
    )
    reference.normalizer = normalizers.NFC()
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.decoder = decoders.ByteLevel()
    reference.add_special_tokens([AddedToken("<end>", normalized=False, special=True)])
    graph = SavedGraph(json.loads(reference.to_str()), apply_batch_defaults=False)
    if not graph._native_scan:
        pytest.skip("native scanning unavailable")
    text = "e\u0301  日本語 🙂"
    with monkeypatch.context() as patch:

        def unexpected_split(_text):
            pytest.fail("split a single native span without a candidate")

        patch.setattr(graph.normalized_tokens, "split", unexpected_split)
        assert graph.encode(text).ids == reference.encode(text).ids
        marked = (text + "<end>") * 8 + "other<end>" + text
        assert graph.encode(marked).ids == reference.encode(marked).ids
        alternating = (text + "<end>assistant<end>") * 10
        qualify = graph._can_encode_native_span
        calls = []
        patch.setattr(graph, "_can_encode_native_span", lambda x: calls.append(x) or qualify(x))
        for _ in range(2):
            calls.clear()
            assert graph.encode(alternating).ids == reference.encode(alternating).ids
            assert len(calls) == 2
    for value in ("", "<", text + "<end>" + text, "<end><end>"):
        assert graph.encode(value).ids == reference.encode(value).ids

    # A failed qualification still applies the normalizer only once.
    calls = []
    normalize = graph.normalize
    monkeypatch.setattr(graph, "normalize", lambda x: calls.append(x) or normalize(x))
    monkeypatch.setattr(graph, "_can_encode_native_span", lambda _: False)
    assert graph.encode(text).ids == reference.encode(text).ids
    assert calls == [text]


def test_saved_bytelevel_prefix_probe_preserves_split_utf8():
    from tokenicer.engines._saved_graph import SavedGraph

    alphabet = _bytes_to_unicode()
    reference = Tokenizer(models.BPE({"a": 0, alphabet[195]: 1, alphabet[169]: 2}, []))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.decoder = decoders.ByteLevel()
    reference.add_special_tokens([AddedToken("<eos>", normalized=False, special=True)])
    tokenizer = SavedGraph(json.loads(reference.to_str()), apply_batch_defaults=False)
    for length in (63, 127, 255, 511):
        row = [0] * length + [1, 2, 3, 0, 0]
        for ids in (row, [0, 3] + row[2:]):
            assert tokenizer.decode(ids, skip_special_tokens=False) == reference.decode(
                ids, skip_special_tokens=False
            )


def test_saved_bytelevel_bpe_decodes_added_tokens_without_interpreting_row(monkeypatch):
    from tokenicer.engines._saved_graph import SavedGraph

    alphabet = _bytes_to_unicode()
    reference = Tokenizer(models.BPE({alphabet[195]: 0, "a": 1}, []))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    reference.decoder = decoders.ByteLevel()
    reference.add_tokens([AddedToken(alphabet[169], normalized=False)])
    reference.add_special_tokens([AddedToken("<eos>", normalized=False, special=True)])
    tokenizer = SavedGraph(json.loads(reference.to_str()), apply_batch_defaults=False)
    with monkeypatch.context() as patch:
        if native(EngineConfig()) is not None:
            assert tokenizer._native_decode

            def reject_interpreted_decode(_pieces):
                pytest.fail("interpreted a row containing only model and added IDs")

            patch.setattr(tokenizer, "decode_pieces", reject_interpreted_decode)

        for ids in (
            [3, 0, 2, 3] * 64,
            [0, 2, 1, 3, 0],
            [3, 3],
            [0, 2],
            [3, 1],
            [1, 3],
            [0, 1] * 512 + [3],
            [0, 3],  # Incomplete UTF-8 before an ASCII marker.
            [1, 3, 2],  # Non-ASCII last ID needs byte joining.
            [3],
            [1, 0, 2, 3],
        ):
            for skip in (False, True):
                assert tokenizer.decode(
                    ids, skip_special_tokens=skip
                ) == reference.decode(ids, skip_special_tokens=skip)

    if tokenizer._native_decode and tokenizer._compact_decode is not None:
        with monkeypatch.context() as patch:
            patch.setattr(
                tokenizer, "_decode_with_added_pieces",
                lambda _: pytest.fail("decoded a compact span in Python"),
            )
            assert tokenizer.decode((1, 3), skip_special_tokens=False) == "a<eos>"
            assert tokenizer.decode((3, 1), skip_special_tokens=False) == "<eos>a"
            for row in ([3, 1, 3], [3, 0, 3], [0, 3, 1], [1, 3, 1, 3, 1]):
                original = row.copy()
                assert tokenizer.decode(row, skip_special_tokens=False) == reference.decode(
                    original, skip_special_tokens=False
                )
                assert row == original
            with pytest.raises(OverflowError):
                tokenizer.decode([-1, 3], skip_special_tokens=False)

            with monkeypatch.context() as probe:
                def reject_general_decode(*args, **kwargs):
                    pytest.fail("routed ASCII markers through general decoding")

                probe.setattr(tokenizer, "_decode_remaining", reject_general_decode)
                for row in ([3], [3, 1, 3], (1, 3, 1)):
                    assert tokenizer.decode(row, skip_special_tokens=False) == reference.decode(
                        list(row), skip_special_tokens=False
                    )

            compact_decoder = tokenizer._compact_decode

            def reject_empty_span(row):
                assert row
                return compact_decoder(row)

            with monkeypatch.context() as probe:
                probe.setattr(tokenizer, "_compact_decode", reject_empty_span)
                for row in ([3], [3, 3], [3, 1, 3], (3,), (3, 3)):
                    assert tokenizer.decode(row, skip_special_tokens=False) == reference.decode(
                        list(row), skip_special_tokens=False
                    )

            class GuardedMarkers(dict):
                def __contains__(self, number):
                    if number == 0:
                        pytest.fail("scanned a verified compact prefix in Python")
                    return super().__contains__(number)

            class IndexedRow(list):
                def __iter__(self):
                    pytest.fail("iterated over an already verified prefix")

            long_row = [1] * 127 + [0] + [1] * 390 + [3] + [1] * 128
            assert tokenizer._decode_ascii_spans(
                IndexedRow(long_row), GuardedMarkers(tokenizer._native_added_pieces)
            ) == reference.decode(long_row, skip_special_tokens=False)

            # A long interior model span also contains blocks that need no
            # Python marker checks. Decoding still uses the complete span.
            interior = [1, 3] + [1] * 253 + [0] + [1] * 300 + [3, 1]
            assert tokenizer._decode_ascii_spans(
                interior.copy(), GuardedMarkers(tokenizer._native_added_pieces)
            ) == reference.decode(interior, skip_special_tokens=False)

            row = [1, 3] + [0, 1] * 256
            repeated = [1, 3] * 200 + [1, 1]
            original = repeated.copy()
            assert tokenizer.decode(repeated, skip_special_tokens=False) == reference.decode(
                original, skip_special_tokens=False
            )
            assert repeated == original
            snapshot = row.copy()
            compact = tokenizer._compact_decode

            with monkeypatch.context() as probe:
                probe_sizes = []

                def check_prefix(ids):
                    probe_sizes.append(len(ids))
                    return compact(ids)

                probe.setattr(tokenizer, "_compact_decode", check_prefix)
                assert tokenizer._decode_ascii_spans(
                    [1] * 512 + [3, 1], tokenizer._native_added_pieces
                ) == "a" * 512 + "<eos>a"
                assert probe_sizes[:2] == [256, 256]

            def check_snapshot(ids):
                if len(ids) == 512:
                    assert ids is snapshot
                return compact(ids)

            with monkeypatch.context() as probe:
                probe.setattr(tokenizer, "_compact_decode", check_snapshot)
                assert tokenizer._decode_ascii_spans(
                    snapshot, GuardedMarkers(tokenizer._native_added_pieces)
                ) == reference.decode(row, skip_special_tokens=False)
            assert tokenizer.decode(row, skip_special_tokens=False) == reference.decode(
                row, skip_special_tokens=False
            )
            for ending in ([3, 1, 1], [3, 1, 3, 1, 1]):
                late = [1] * 512 + ending
                snapshot = late.copy()
                with monkeypatch.context() as probe:
                    probe.setattr(tokenizer, "_compact_decode", check_snapshot)
                    assert tokenizer._decode_ascii_spans(
                        snapshot, tokenizer._native_added_pieces
                    ) == reference.decode(late, skip_special_tokens=False)
                assert snapshot == late
            patch.setattr(
                tokenizer, "_decode_ascii_spans",
                lambda *_: pytest.fail("scanned a model prefix for a penultimate marker"),
            )
            for row in ([1] * 512 + [3, 1], [0, 3, 0], [3, 1, 3, 1, 3]):
                assert tokenizer.decode(row, skip_special_tokens=False) == reference.decode(
                    row, skip_special_tokens=False
                )

    class Index:
        calls = 0

        def __index__(self):
            self.calls += 1
            return 1

    value = Index()
    assert tokenizer.decode(
        (3, value, 0), skip_special_tokens=False
    ) == reference.decode([3, 1, 0], skip_special_tokens=False)
    assert value.calls == 1
    with pytest.raises(OverflowError, match="unsigned 32-bit"):
        tokenizer.decode([3, 1 << 32], skip_special_tokens=False)

    missing = [1, 3, 0xFFFFFFFF]
    assert tokenizer.decode(missing, skip_special_tokens=False) == reference.decode(
        missing, skip_special_tokens=False
    )
    ids = [0, 2, 0xFFFFFFFF, 3, 0]
    assert tokenizer.decode(ids, skip_special_tokens=False) == reference.decode(
        ids, skip_special_tokens=False
    )
    with pytest.raises(OverflowError, match="unsigned 32-bit"):
        tokenizer.decode([3, -1], skip_special_tokens=False)


@pytest.mark.parametrize("digits", [False, True])
def test_saved_bytelevel_bpe_runs_native_after_pretokenization(tmp_path, digits):
    vocab = {char: byte for byte, char in _bytes_to_unicode().items()}
    alphabet = _bytes_to_unicode()
    del vocab[alphabet[0]]
    space, tab = alphabet[32], alphabet[9]
    vocab.update({"ab": 256, "12": 257, space + "1": 258, tab + space: 259})
    reference = Tokenizer(
        models.BPE(vocab, [("a", "b"), ("1", "2"), (space, "1"), (tab, space)])
    )
    bytelevel = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    reference.pre_tokenizer = (
        pre_tokenizers.Sequence(
            [pre_tokenizers.Digits(individual_digits=True), bytelevel]
        )
        if digits
        else bytelevel
    )
    reference.decoder = decoders.ByteLevel()
    reference.save(str(tmp_path / "tokenizer.json"))

    actual = load_serialized(
        tmp_path / "tokenizer.json",
        require_native_pretokenization=native(EngineConfig()) is not None,
    )
    backend = actual._backend
    fallback_parts = []
    pretokenize = backend.pre_tokenize

    def track_fallback(text, first):
        fallback_parts.append(text)
        return pretokenize(text, first)

    backend.pre_tokenize = track_fallback
    texts = ("ab12", "ab\t中文😀12", "12 ab12 123\n", "a\t 1", "a\t Ⅵ", "a\x00b")
    for text in texts:
        ids = reference.encode(text, add_special_tokens=False).ids
        if digits:
            assert 257 not in ids
        assert actual.encode(text, special_tokens=False) == ids
        assert actual.decode(ids) == reference.decode(ids, skip_special_tokens=False)
    if native(EngineConfig()) is not None:
        assert backend._native_bpe is not None
        assert fallback_parts == ["a\x00b"]


def test_saved_bytelevel_bpe_merges_across_dropped_symbols(tmp_path):
    reference = Tokenizer(models.BPE({"a": 0, "b": 1, "ab": 2}, [("a", "b")]))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    reference.decoder = decoders.ByteLevel()
    reference.save(str(tmp_path / "tokenizer.json"))

    actual = load(tmp_path)
    if native(EngineConfig()) is not None:
        assert actual._backend._backend._native_bpe is not None
    for text in ("axb", "a😀b", "x"):
        assert actual.encode(text) == reference.encode(text).ids
    with pytest.raises(NotImplementedError, match="native pre-tokenization"):
        load_serialized(
            tmp_path / "tokenizer.json",
            require_native_pretokenization=True,
        )


def test_saved_exact_match_precedes_dropping_unavailable_bytes(tmp_path):
    reference = Tokenizer(models.BPE({"a": 0, "b": 1, "ab": 2}, [], ignore_merges=True))
    reference.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(_QWEN_PRETOKENIZE), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    reference.decoder = decoders.ByteLevel()
    reference.save(str(tmp_path / "tokenizer.json"))

    actual = load(tmp_path)
    assert actual.encode("ab") == reference.encode("ab").ids == [2]
    assert actual.encode("axb") == reference.encode("axb").ids == [0, 1]


def test_serialized_native_bpe_requirement_rejects_wordlevel(tmp_path):
    reference = Tokenizer(models.WordLevel({"hello": 0}))
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    assert load_serialized(path).encode("hello") == [0]
    with pytest.raises(NotImplementedError, match="native BPE is unavailable"):
        load_serialized(path, require_native_bpe=True)


def test_saved_wordpiece_uses_native_segmentation(tmp_path):
    vocab = {"[UNK]": 0, "ab": 1, "##c": 2, "é": 3, "##🙂": 4, "##界": 5}
    reference = Tokenizer(models.WordPiece(vocab, max_input_chars_per_word=3))
    reference.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    reference.decoder = decoders.WordPiece()
    reference.save(str(tmp_path / "tokenizer.json"))
    actual = load(tmp_path)
    texts = ("é🙂界", "abc", "abcx", "abx", "  abc   é🙂界 ", "é🙂界🙂")
    expected = [reference.encode(text).ids for text in texts]
    assert expected == [[3, 4, 5], [1, 2], [0], [0], [1, 2, 3, 4, 5], [0]]
    saved = actual._backend._backend
    assert saved._wordpiece_batch is not None
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(actual.encode, texts * 4)) == expected * 4
    assert [actual.decode(ids) for ids in expected] == [
        reference.decode(ids) for ids in expected
    ]


@pytest.mark.parametrize("prefix, cleanup", [("##", True), ("µ", False), ("", True)])
def test_saved_wordpiece_decodes_native_surfaces(tmp_path, prefix, cleanup):
    pieces = [
        "[UNK]",
        "word",
        prefix + "continuation",
        prefix + " !",
        "!",
        "do not",
        "'m",
        "",
        "🦊",
    ]
    reference = Tokenizer(
        models.WordPiece(
            {piece: index for index, piece in enumerate(pieces)},
            continuing_subword_prefix=prefix,
        )
    )
    reference.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    reference.decoder = decoders.WordPiece(prefix=prefix, cleanup=cleanup)
    reference.add_special_tokens([AddedToken("<special>", special=True)])
    reference.save(str(tmp_path / "tokenizer.json"))
    actual = load(tmp_path)
    if native(EngineConfig()) is not None:
        assert actual._backend._backend._wordpiece_decoder[0] is not None

    rows = ([2, 1, 3, 4], [1, 2, 5, 6], [1000, 2, 8], [9, 2, 5], [7, 2], [0], [])
    for skip in (False, True):
        expected = [reference.decode(ids, skip_special_tokens=skip) for ids in rows]
        decode = partial(actual.decode, skip_special_tokens=skip)
        with ThreadPoolExecutor(4) as pool:
            assert list(pool.map(decode, rows)) == expected
        assert [decode(iter(ids)) for ids in rows] == expected
    with pytest.raises(OverflowError):
        actual.decode([0x100000000])


def test_saved_wordpiece_decodes_sparse_ids_without_remapping():
    from tokenicer.engines._saved_graph import SavedGraph

    graph = {
        "model": {
            "type": "WordPiece",
            "vocab": {"[UNK]": 0, "##a": 0x80000000, "word": 0xFFFFFFFE},
        },
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": True},
    }
    saved = SavedGraph(graph, apply_batch_defaults=False)
    assert saved._wordpiece_decoder[0] is None
    assert (
        saved.decode([0x80000000, 0xFFFFFFFE], skip_special_tokens=False) == "##a word"
    )


def test_saved_wordpiece_native_decode_handles_skip_and_invalid_ids(
    tmp_path, monkeypatch
):
    from tokenicer.engines import _saved_graph

    reference = Tokenizer(
        models.WordPiece(
            {"[UNK]": 0, "a": 1, "##b": 2, "[SEP]": 3}, unk_token="[UNK]"
        )
    )
    reference.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    reference.decoder = decoders.WordPiece()
    reference.add_special_tokens(
        [AddedToken("[SEP]", special=True, normalized=False)]
    )
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)
    saved = tokenizer._backend._backend
    if saved._wordpiece_decoder[0] is None:
        pytest.skip("native WordPiece decoder is unavailable")

    rows = (
        [3, 1, 2, 99, 1, 2, 3, 1, 2],
        [4, 1, 2, 0, 1, 2],
        [3, 1, 2] * 20,
    )

    def unexpected_validation(_value):
        pytest.fail("warm WordPiece decode validated IDs in Python")

    monkeypatch.setattr(_saved_graph, "_id", unexpected_validation)
    for skip in (False, True):
        for row in rows:
            expected = reference.decode(row, skip_special_tokens=skip)
            assert saved.decode(row, skip_special_tokens=skip) == expected
            assert saved.decode(tuple(row), skip_special_tokens=skip) == expected
            assert saved.decode(iter(row), skip_special_tokens=skip) == expected

    monkeypatch.undo()
    for skip in (False, True):
        with pytest.raises(OverflowError):
            saved.decode([-1], skip_special_tokens=skip)
        with pytest.raises(OverflowError):
            saved.decode([0x100000000], skip_special_tokens=skip)
    assert saved.decode([4, 5, 6], skip_special_tokens=False) == ""


def test_public_wordpiece_vocabulary_mutation_updates_encode():
    from tokenicer.engines.wordpiece import WordPieceProcessor

    processor = WordPieceProcessor({"[UNK]": 0, "abc": 1})
    assert processor.encode("abc") == [1]
    processor.vocab["abc"] = 2
    assert processor.encode("abc") == [2]


def test_saved_bytelevel_decode_uses_compact_ids_without_python_validation(monkeypatch):
    from tokenicer.engines import _saved_graph

    if sys.byteorder != "little" or not (3, 12) <= sys.version_info[:2] < (3, 15):
        pytest.skip("compact decode requires little-endian CPython 3.12–3.14")
    reference = Tokenizer(models.BPE({"a": 0, "b": 1}, []))
    reference.add_special_tokens(["<skip>"])
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(use_regex=False)
    reference.decoder = decoders.ByteLevel()
    tokenizer = _saved_graph.SavedGraph(
        json.loads(reference.to_str()), apply_batch_defaults=False
    )
    if not tokenizer._native_decode:
        pytest.skip("native BPE decode is unavailable")

    def reject_validation(_value):
        pytest.fail("compact IDs should decode without Python validation")

    with monkeypatch.context() as patch:
        patch.setattr(_saved_graph, "_id", reject_validation)
        for ids in ([0, 1], (0, 1)):
            assert tokenizer.decode(ids, skip_special_tokens=False) == "ab"
        for ids in ([0, 2, 1] * 6000, (0, 2, 1) * 6000):
            assert tokenizer.decode(ids, skip_special_tokens=True) == "ab" * 6000
        rows = [[0, 2, 1], [2, 2], [1, 2, 0], [1, 1]] * 16

        def decode_filtered(ids):
            return tokenizer.decode(ids, skip_special_tokens=True)

        with ThreadPoolExecutor(4) as pool:
            decoded = list(pool.map(decode_filtered, rows))
        assert decoded == ["ab", "", "ba", "bb"] * 16

    assert tokenizer.decode([0, 200, 2, 1], skip_special_tokens=True) == "ab"

    class CustomIndex:
        calls = 0

        def __index__(self):
            self.calls += 1
            ids[1] = 1
            return 0

    class IntSubclass(int):
        pass

    custom = CustomIndex()
    ids = [custom, 42, True, IntSubclass(0), 42]
    assert tokenizer.decode(ids, skip_special_tokens=False) == "abba"
    assert custom.calls == 1
    custom = CustomIndex()
    ids = [custom, 42, True, IntSubclass(0), 2]
    assert tokenizer.decode(ids, skip_special_tokens=True) == "abba"
    assert custom.calls == 1
    for skip in (False, True):
        for token_id in (-1, 0x100000000):
            with pytest.raises(OverflowError, match="unsigned 32-bit"):
                tokenizer.decode([0, token_id], skip_special_tokens=skip)

    class SkipFlag:
        def __bool__(self):
            raise AssertionError("an empty row does not consult the skip flag")

    assert tokenizer.decode([], skip_special_tokens=SkipFlag()) == ""


@pytest.mark.parametrize("virtual_id", [0, 0x100000000])
def test_lean_saved_skip_decode_combines_checkpoint_and_graph_ids(
    tmp_path, monkeypatch, virtual_id
):
    import pickle

    from tokenicer.engines import _saved_graph

    reference = Tokenizer(models.BPE({"a": 0, "b": 1}, []))
    reference.add_special_tokens(["<skip>"])
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(use_regex=False)
    reference.decoder = decoders.ByteLevel()
    reference.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"bos_token_id": virtual_id})
    )
    actual = load(tmp_path)
    graph = actual._backend._backend
    if getattr(graph, "_filtered_decode", None) is None:
        pytest.skip("compact decode requires little-endian CPython 3.12–3.14")

    ids = [0, 2, 1, virtual_id] * 3000
    expected = ("b" if virtual_id == 0 else "ab") * 3000

    def reject_validation(_value):
        pytest.fail("known compact IDs should skip without Python validation")

    if virtual_id == 0:
        with monkeypatch.context() as patch:
            patch.setattr(_saved_graph, "_id", reject_validation)
            assert actual.decode(ids, skip_special_tokens=True) == expected
    else:
        assert actual.decode(ids, skip_special_tokens=True) == expected

    class Index:
        def __index__(self):
            return virtual_id

    assert actual.decode([Index(), 1, 2, 200], skip_special_tokens=True) == "b"
    assert actual.decode(iter(ids), skip_special_tokens=True) == expected
    restored = pickle.loads(pickle.dumps(actual))
    assert restored.decode(tuple(ids), skip_special_tokens=True) == expected


def test_native_compact_decode_uses_one_snapshot_when_a_list_resizes():
    spellings = (b"a" * 40, b"b" * 40)
    encoding = Encoding(
        "compact-decode",
        pat_str=".",
        mergeable_ranks={piece: number for number, piece in enumerate(spellings)},
        special_tokens={},
    )
    decode = getattr(encoding._native_encoder, "_try_decode_compact", None)
    if decode is None:
        pytest.skip("compact decode requires little-endian CPython 3.12–3.14")

    rows = ([0] * 16384, [1] * 32768)
    expected = tuple(piece.decode() * len(row) for piece, row in zip(spellings, rows))
    ids = rows[0].copy()
    assert decode(ids) == expected[0]
    start = Barrier(2)
    stop = Event()

    def resize():
        start.wait(timeout=5)
        while not stop.is_set():
            ids[:] = rows[1]
            ids[:] = rows[0]

    with ThreadPoolExecutor(max_workers=1) as pool:
        writer = pool.submit(resize)
        try:
            start.wait(timeout=5)
            for _ in range(32):
                assert decode(ids) in (*expected, None)
        finally:
            stop.set()
        writer.result(timeout=5)
    assert decode(ids) == expected[0]


@pytest.mark.parametrize("shape", ["replace", "strip", "metaspace", "legacy-metaspace"])
def test_saved_byte_fallback_sequence_uses_native_decode_for_valid_utf8(
    tmp_path, monkeypatch, shape
):
    from tokenicer.engines import _saved_graph

    pieces = [
        "▁▁home",
        "<0xC3>",
        "<0xA9>",
        "<0xFF>",
        "<0x41>",
        "<skip>",
        "�",
        "▁<0x41>",
    ]
    vocab = {piece: index for index, piece in enumerate(pieces)}
    reference = Tokenizer(models.BPE(vocab, []))
    reference.add_special_tokens(["<skip>"])
    if shape in {"metaspace", "legacy-metaspace"}:
        stages = [decoders.Metaspace(prepend_scheme="never"), decoders.ByteFallback()]
    else:
        stages = [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()]
    if shape == "strip":
        stages.append(decoders.Strip(" ", 1, 0))
    reference.decoder = decoders.Sequence(stages)
    graph_path = tmp_path / "tokenizer.json"
    if shape == "legacy-metaspace":
        release_graph = json.loads(reference.to_str())
        release_graph["decoder"]["decoders"][0] = {
            "type": "Metaspace",
            "replacement": "▁",
            "add_prefix_space": False,
        }
        graph_path.write_text(json.dumps(release_graph), encoding="utf-8")
    else:
        reference.save(str(graph_path))
    actual = load(tmp_path)

    graph = actual._backend._backend
    if native(EngineConfig()) is None:
        pytest.skip("native TokeNicer required for this dispatch test")
    assert graph._byte_fallback_decoder[0] is not None
    original_decode = graph.decode_pieces
    reference_calls = []

    def record(pieces):
        reference_calls.append(pieces)
        return original_decode(pieces)

    graph.decode_pieces = record
    for ids, skip in [
        ([], False),
        ([0, 1, 2, 6, 7], False),
        ([1, 5, 2], True),
        ([1, 200, 2], False),
    ]:
        expected = reference.decode(ids, skip_special_tokens=skip)
        assert actual.decode(ids, skip_special_tokens=skip) == expected
        assert actual.decode(iter(ids), skip_special_tokens=skip) == expected
    assert not reference_calls

    if getattr(graph, "_filtered_decode", None) is not None:

        def reject_validation(_value):
            pytest.fail("known compact IDs should skip without Python validation")

        with monkeypatch.context() as patch:
            patch.setattr(_saved_graph, "_id", reject_validation)
            assert (
                actual.decode([1, 5, 2] * 9000, skip_special_tokens=True) == "é" * 9000
            )

    for ids in ([1, 5, 2], [4, 3], [3, 6]):
        expected = reference.decode(ids, skip_special_tokens=False)
        assert actual.decode(ids) == expected
        assert actual.decode(iter(ids)) == expected
    assert len(reference_calls) == 6

    malformed = [4, 5, 3]
    assert actual.decode(malformed, skip_special_tokens=True) == reference.decode(
        malformed, skip_special_tokens=True
    )
    assert len(reference_calls) == 7

    rows = [[0, 1, 2], [4, 3], [1, 2, 6], [1, 5, 2]] * 50
    expected = [reference.decode(ids, skip_special_tokens=False) for ids in rows]
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(actual.decode, rows)) == expected


def test_saved_byte_fallback_build_packs_pieces_in_one_pass():
    if native(EngineConfig()) is None:
        pytest.skip("native TokeNicer required for this dispatch test")

    from tokenicer.engines._saved_graph import _native_byte_fallback_decoder

    traversals = []

    class Vocabulary(dict):
        def values(self):
            traversals.append("values")
            return super().values()

        def items(self):
            traversals.append("items")
            return super().items()

    decoder = decoders.Sequence(
        [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()]
    )
    descriptor = json.loads(decoder.__getstate__())
    pieces = Vocabulary({0: "▁café", 1: "<0xC3>", 2: "<0xA9>"})
    decoder, strip = _native_byte_fallback_decoder(pieces, descriptor)
    assert decoder.decode_str([0, 1, 2], "strict") == " caféé"
    assert not strip
    assert traversals == ["items"]


def test_saved_byte_fallback_sequence_preserves_empty_token_boundaries(tmp_path):
    reference = Tokenizer(models.BPE({"<0xC3>": 0, "": 1, "<0xA9>": 2}, []))
    reference.decoder = decoders.Sequence(
        [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()]
    )
    reference.save(str(tmp_path / "tokenizer.json"))
    actual = load(tmp_path)

    assert actual._backend._backend._byte_fallback_decoder[0] is None
    assert actual.decode([0, 1, 2]) == reference.decode([0, 1, 2]) == "��"
    assert actual.decode([0, 2]) == reference.decode([0, 2]) == "é"


@pytest.mark.parametrize("prepend_scheme", ["always", "first"])
def test_saved_metaspace_byte_fallback_keeps_position_dependent_decoder(
    tmp_path, prepend_scheme
):
    reference = Tokenizer(models.BPE({"▁one▁two": 0, "<0x41>": 1}, []))
    reference.decoder = decoders.Sequence(
        [decoders.Metaspace(prepend_scheme=prepend_scheme), decoders.ByteFallback()]
    )
    reference.save(str(tmp_path / "tokenizer.json"))
    actual = load(tmp_path)

    assert actual._backend._backend._byte_fallback_decoder[0] is None
    assert actual.decode([0, 1, 0]) == reference.decode([0, 1, 0])


def test_saved_end_of_word_bpe_uses_native_pair_segmentation(tmp_path, monkeypatch):
    backend = native(EngineConfig())
    if getattr(backend, "PairBPE", None) is None:
        pytest.skip("native pair BPE engine unavailable")

    from tokenicer.engines._saved_graph import _BPE

    vocab = {
        "<unk>": 0,
        "a": 1,
        "b</w>": 2,
        "ab</w>": 3,
        "a</w>": 4,
        "!</w>": 5,
        "é</w>": 6,
        "؟</w>": 7,
        "b": 8,
    }
    reference = Tokenizer(
        models.BPE(
            vocab, [("a", "b</w>")], unk_token="<unk>", end_of_word_suffix="</w>"
        )
    )
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    reference.decoder = decoders.BPEDecoder()
    reference.add_special_tokens([AddedToken("<marker>", special=True)])
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    actual = load(path)

    def unexpected_python(*_args):
        pytest.fail("Eligible end-of-word pieces used the Python BPE segmenter")

    monkeypatch.setattr(_BPE, "__call__", unexpected_python)
    texts = [" ab!\r\na ", "é؟ab", "ab🦊", "🦊é", "ab<marker>a", "ab\u2007a\u001cb", ""]
    expected = [reference.encode(text).ids for text in texts]
    assert [actual.encode(text) for text in texts] == expected
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(actual.encode, texts * 8)) == expected * 8


def test_saved_end_of_word_bpe_keeps_backward_pair_dependencies(tmp_path):
    vocab = {"<unk>": 0, "a": 1, "b": 2, "c</w>": 3, "ab": 4, "aba": 5}
    reference = Tokenizer(
        models.BPE(
            vocab,
            [("ab", "a"), ("a", "b")],
            unk_token="<unk>",
            end_of_word_suffix="</w>",
        )
    )
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    actual = load(path)
    assert reference.encode("ababc").ids == [5, 2, 3]
    assert actual.encode("ababc") == [5, 2, 3]
    assert getattr(actual._backend._backend, "_native_pair_bpe", None) is None


def test_saved_pair_bpe_keeps_literal_one_character_suffix(tmp_path):
    vocab = {"<unk>": 0, "_": 1, "a_": 2}
    reference = Tokenizer(
        models.BPE(vocab, [], unk_token="<unk>", end_of_word_suffix="_")
    )
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    actual = load(path)
    assert reference.encode("_a").ids == [1, 2]
    assert actual.encode("_a") == [1, 2]


def test_bytelevel_marker_newline_uses_model_id(monkeypatch):
    from tokenicer.engines._saved_graph import SavedGraph

    reference = Tokenizer(models.BPE({"a": 0, _bytes_to_unicode()[10]: 1}, []))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.decoder = decoders.ByteLevel()
    reference.add_special_tokens([AddedToken("<end>", special=True)])
    graph = SavedGraph(json.loads(reference.to_str()), apply_batch_defaults=False)
    compact = graph._compact_decode
    if compact and graph._native_decode:
        class GuardedPieces(dict):
            def __getitem__(self, number):
                assert number != 2, "ASCII boundary text should already be available"
                return super().__getitem__(number)

        with monkeypatch.context() as probe:
            probe.setattr(graph, "id_to_piece", GuardedPieces(graph.id_to_piece))
            for ids in ([2, 0], [0, 2], [2, 0, 0, 2], [2, 0, 2, 1], [2, 0, 2, 1] * 3):
                assert graph.decode(ids, skip_special_tokens=False) == reference.decode(
                    ids, skip_special_tokens=False
                )

        def reject_newline_probe(row):
            assert row != [0, 0, 2, 1]
            assert row != (1,) and row != [1]
            return compact(row)

        monkeypatch.setattr(graph, "_compact_decode", reject_newline_probe)
    turn = [2, 0, 0, 2, 1]
    for size in (255, 256, 257, 375, 376, 377, 383, 384, 385, 511, 512):
        row = [2] + [0] * size + [2, 1] + turn
        assert graph.decode(row, skip_special_tokens=False) == reference.decode(
            row, skip_special_tokens=False
        )
    for row in (
        [0, 2, 1], [2, 0, 2, 1], [0, 2, 0], [0, 2, 198], [0, 2, 1, 2, 0, 0],
        [2, 0, 0, 1], turn, turn * 2, turn * 8, turn + [2] + [0] * 512 + [2, 1],
    ):
        assert graph.decode(row, skip_special_tokens=False) == reference.decode(
            row, skip_special_tokens=False
        )


def test_short_markup_rejects_missing_marker_prefixes():
    from tokenicer.engines._saved_graph import _AddedTokens

    entries = [{"id": i, "content": s} for i, s in enumerate(("<|a|>", "<|b|>", "<x>"))]
    tokens = _AddedTokens(entries, str)
    assert not tokens.may_match("<p>界</p>")
    assert tokens.may_match("<|a|>")
    assert tokens.may_match("<x>")


def test_delimited_id_spans_preserve_misses_and_offsets():
    from tokenicer.engines._saved_graph import _AddedTokens

    entries = [{"id": 0, "content": "<a>"}, {"id": 1, "content": "<界>"}]
    fast = _AddedTokens(entries, str)
    slow = _AddedTokens(entries, str)
    slow.delimited = None
    for text in ("", "<", "<<a>", "<a><界>", "<a> <bad>界<界>!", "<a>" * 256):
        assert fast.split_candidates(text, ids_only=True) == slow.split_candidates(
            text, ids_only=True
        )


def test_fixed_markers_resolve_ids_at_compile_time():
    from tokenicer.engines._saved_graph import _AddedTokens

    class Entry(dict):
        compiled = False

        def __getitem__(self, key):
            assert not self.compiled
            return super().__getitem__(key)

    entry = Entry(id=0, content="<a>")
    tokens = _AddedTokens([entry], str)
    entry.compiled = True
    assert tokens.split("<a>!") == [("<a>", 0, 0), ("!", None, 3)]
    assert tokens.split_candidates("<a>!", ids_only=True) == [(None, 0, 0), ("!", None, 3)]
