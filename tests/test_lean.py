# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""The lean loader reads checkpoint files without Transformers tokenizer APIs."""

import json
import pickle
import subprocess
import sys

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

from tokenicer.lean import _BYTE_ENCODER, _token_bytes, load


def test_bytelevel_vocabulary_packing_preserves_literal_pieces():
    alphabet = "".join(_BYTE_ENCODER[value] for value in range(256))
    assert _token_bytes(alphabet) == bytes(range(256))
    assert _token_bytes("") == b""
    assert _token_bytes("A\x00 b\t") == b"A\x00 b\t"
    assert _token_bytes("Ġword") == b" word"
    # ByteLevel converts the entire piece literally if any scalar is unmapped.
    for piece in ("Ġ\xad", "Ġ\x80", "Ġ😀", "Ġ中文", "Ġ ", "Ġ\u0144"):
        assert _token_bytes(piece) == piece.encode("utf-8")


def _write_checkpoint(root):
    graph = {
        "model": {
            "type": "BPE",
            "vocab": {"a": 0, "b": 1, "ab": 2, " ": 3, "c": 4},
            "merges": ["a b"],
        },
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"Regex": r"\S+|\s+"},
            "behavior": "Isolated",
        },
        "added_tokens": [{"id": 5, "content": "<|end|>", "special": True}],
    }
    (root / "tokenizer.json").write_text(json.dumps(graph))
    (root / "tokenizer_config.json").write_text(
        json.dumps({"add_bos_token": False, "add_eos_token": False})
    )


def test_lean_load_reads_hf_format_without_hf_apis(tmp_path):
    _write_checkpoint(tmp_path)
    tokenizer = load(tmp_path)
    assert tokenizer.encode("ab", special_tokens=False) == [2]
    assert tokenizer.encode("a b", special_tokens=False) == [0, 3, 1]
    assert tokenizer.decode([2, 3, 0, 1]) == "ab ab"
    assert tokenizer.encode("a<|end|>b", special_tokens=False) == [0, 5, 1]
    batch = tokenizer(["ab", "a b"], padding=True)
    assert batch["input_ids"] == [[2, 0, 0], [0, 3, 1]]
    assert batch["attention_mask"] == [[1, 0, 0], [1, 1, 1]]


def test_lean_loader_does_not_import_transformers_or_tokenizers(tmp_path):
    _write_checkpoint(tmp_path)
    code = (
        "import sys;"
        "from tokenicer.lean import load;"
        f"load({str(tmp_path)!r});"
        "print('transformers' in sys.modules, 'tokenizers' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "False False"


@pytest.mark.parametrize(
    "filename", ["tokenizer.json", "tokenizer_config.json", "config.json"]
)
@pytest.mark.parametrize("value", [None, [], "checkpoint"])
def test_checkpoint_json_requires_object(tmp_path, filename, value):
    _write_checkpoint(tmp_path)
    invalid = tmp_path / filename
    invalid.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(ValueError) as exc_info:
        load(tmp_path)

    assert str(invalid) in str(exc_info.value)
    assert "JSON object" in str(exc_info.value)


def test_wordpiece_checkpoint_normalization_unicode(tmp_path):
    vocab = {
        "[UNK]": 0,
        "ος": 1,
        "οσ": 2,
        "a": 3,
        "b": 4,
        "a\u0378b": 5,
        "ab": 6,
        "i\u0307": 7,
    }
    reference = Tokenizer(models.WordPiece(vocab))
    reference.normalizer = normalizers.BertNormalizer(strip_accents=False)
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    reference.decoder = decoders.WordPiece()
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    actual = load(path)
    for sample in ("ΟΣ", "İ", "a\u2028b", "a\u2029b", "a\u0378b", "a\u0085b"):
        assert actual.encode(sample) == reference.encode(sample).ids


@pytest.mark.parametrize("special", [False, True])
def test_wordpiece_checkpoint_added_token_matching(tmp_path, special):
    reference = Tokenizer(
        models.WordPiece({"[UNK]": 0, "x": 1, "foo": 2, "xfoo": 3, "foox": 4})
    )
    reference.normalizer = normalizers.BertNormalizer()
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    reference.decoder = decoders.WordPiece()
    if special:
        reference.add_special_tokens([AddedToken("foo", single_word=True)])
    else:
        reference.add_tokens(["<tag>"])
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    actual = load(path)
    for text in ("xfoo", "foox", "x foo", "x<tag>foo"):
        assert actual.encode(text) == reference.encode(text).ids


@pytest.mark.parametrize("inline", [False, True])
def test_checkpoint_discovers_standalone_chat_template(tmp_path, inline):
    (tmp_path / "vocab.txt").write_text("[UNK]\na\n", encoding="utf-8")
    if inline:
        (tmp_path / "tokenizer_config.json").write_text(
            json.dumps({"chat_template": "embedded"}), encoding="utf-8"
        )
    (tmp_path / "chat_template.jinja").write_text(
        "{{ messages[0].content }}", encoding="utf-8"
    )
    tokenizer = load(tmp_path)
    assert tokenizer.apply_chat_template([{"role": "user", "content": "hi"}]) == "hi"


def test_nonlean_graph_with_explicit_basename(tmp_path):
    reference = Tokenizer(models.WordLevel({"[UNK]": 0, "a": 1}, unk_token="[UNK]"))
    path = tmp_path / "custom.json"
    reference.save(str(path))
    assert load(path).encode("a") == [1]


@pytest.mark.parametrize("snapshot_links", [False, True])
def test_checkpoint_directory_reads_sole_declared_versioned_graph(
    tmp_path, snapshot_links
):
    root = tmp_path
    if snapshot_links:
        root = tmp_path / "snapshots" / ("1" * 40)
        root.mkdir(parents=True)
        blobs = tmp_path / "blobs"
        blobs.mkdir()

    reference = Tokenizer(models.WordLevel({"[UNK]": 0, "a": 1}, unk_token="[UNK]"))
    graph_path = root / "tokenizer.4.33.2.json"
    config_path = root / "tokenizer_config.json"
    assets = {
        graph_path: reference.to_str(),
        config_path: json.dumps(
            {"fast_tokenizer_files": [graph_path.name, "tokenizer.99.0.json"]}
        ),
    }
    for index, (path, content) in enumerate(assets.items()):
        if snapshot_links:
            blob = blobs / f"blob-{index}"
            blob.write_text(content, encoding="utf-8")
            try:
                path.symlink_to(f"../../blobs/{blob.name}")
            except OSError as exc:
                pytest.skip(f"Symlinks are unavailable: {exc}")
        else:
            path.write_text(content, encoding="utf-8")

    ids = reference.encode("a").ids
    assert load(graph_path).encode("a") == ids
    assert load(root).encode("a") == ids

    canonical = Tokenizer(
        models.WordLevel({"[UNK]": 0, "x": 1, "a": 2}, unk_token="[UNK]")
    )
    canonical.save(str(root / "tokenizer.json"))
    assert load(root).encode("a") == canonical.encode("a").ids
    assert load(graph_path).encode("a") == ids


@pytest.mark.parametrize("model_type", ["wordpiece", "wordlevel"])
@pytest.mark.parametrize(
    "extras",
    [["[USER]"], {"user_token": {"content": "[USER]", "single_word": True}}],
)
@pytest.mark.parametrize("ordinary", [None, "graph", "config"])
def test_saved_graph_respects_configured_extra_special_tokens(
    tmp_path, model_type, extras, ordinary
):
    vocab = {"[UNK]": 0, "[USER]": 1, "a": 2}
    if model_type == "wordpiece":
        reference = Tokenizer(models.WordPiece(vocab))
        reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        reference.decoder = decoders.WordPiece()
    else:
        reference = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    if ordinary == "graph":
        reference.add_tokens(["[USER]"])
    graph_path = tmp_path / "tokenizer.json"
    reference.save(str(graph_path))
    alternate_path = tmp_path / "export.json"
    alternate_path.write_bytes(graph_path.read_bytes())
    _write_sentencepiece_model(tmp_path / "spm.model", ["a"])
    config = {"extra_special_tokens": extras}
    if ordinary == "config":
        config["added_tokens_decoder"] = {"1": {"content": "[USER]", "special": False}}
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    if ordinary is None:
        reference.add_special_tokens(
            [AddedToken("[USER]", single_word=isinstance(extras, dict), special=True)]
        )

    for path in (tmp_path, graph_path, alternate_path):
        tokenizer = load(path)
        assert tokenizer.encode("a") == [2]
        if model_type == "wordpiece":
            for text in ("a [USER] a", "a[USER]a", "é [USER] a"):
                assert tokenizer.encode(text) == reference.encode(text).ids
        for skip in (True, False):
            assert tokenizer.decode(
                [1, 2], skip_special_tokens=skip
            ) == reference.decode([1, 2], skip_special_tokens=skip)


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "utf-32"])
def test_serialized_checkpoint_accepts_json_with_bom(tmp_path, encoding):
    from tokenicer.local_asset import load_serialized

    reference = Tokenizer(models.WordLevel({"[UNK]": 0, "é": 1}, unk_token="[UNK]"))
    path = tmp_path / "tokenizer.json"
    path.write_text(reference.to_str(), encoding=encoding)
    ids = reference.encode("é").ids
    for tokenizer in (load(tmp_path), load(path), load_serialized(path)):
        assert tokenizer.encode("é") == ids
        assert tokenizer.decode(ids) == reference.decode(ids)


@pytest.mark.parametrize(
    ("behavior", "sample"),
    [
        ("removed", "a.b"),
        ("merged_with_next", "a.b"),
        ("merged_with_previous", "a.b"),
        ("contiguous", "a..b"),
    ],
)
def test_bpe_checkpoint_split_uses_literal_and_behavior(tmp_path, behavior, sample):
    vocab = {"a": 0, "b": 1, ".": 2, "a.": 3, ".b": 4, "..": 5}
    reference = Tokenizer(models.BPE(vocab, [("a", "."), (".", "b"), (".", ".")]))
    reference.pre_tokenizer = pre_tokenizers.Split(".", behavior=behavior)
    reference.decoder = decoders.ByteLevel()
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    assert load(path).encode(sample) == reference.encode(sample).ids


@pytest.mark.parametrize("behavior", ["isolated", "removed"])
@pytest.mark.parametrize("pattern", [r"(?<=>)a", r"\Aa"])
def test_bpe_checkpoint_split_isolates_regex_context_at_special_tokens(
    tmp_path, behavior, pattern
):
    from tokenizers import Regex

    vocab = {"a": 0, "b": 1, ">": 2, "ab": 3}
    reference = Tokenizer(models.BPE(vocab, [("a", "b")]))
    reference.add_special_tokens(["<S>"])
    reference.pre_tokenizer = pre_tokenizers.Split(Regex(pattern), behavior=behavior)
    reference.decoder = decoders.ByteLevel()
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))

    tokenizer = load(path)
    subjects = [">ab", "<S>ab", "ab<S>ab", "<S><S>ab"]
    expected = [reference.encode(text).ids for text in subjects]
    assert [tokenizer.encode(text) for text in subjects] == expected
    assert tokenizer(subjects)["input_ids"] == expected


def test_bpe_checkpoint_whole_piece_lookup_keeps_declared_inner_merges(tmp_path):
    vocab = {"a": 0, "b": 1, "ab": 2}
    reference = Tokenizer(models.BPE(vocab, [], ignore_merges=True))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    reference.decoder = decoders.ByteLevel()
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    actual = load(path)
    for text in ("ab", "aba"):
        assert actual.encode(text) == reference.encode(text).ids


def test_bpe_checkpoint_uses_saved_unknown_and_decoder(tmp_path):
    reference = Tokenizer(
        models.BPE({"a": 0, "[UNK]": 1}, [], unk_token="[UNK]", fuse_unk=True)
    )
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.decoder = decoders.Sequence(
        [decoders.ByteLevel(), decoders.Replace("a", "X")]
    )
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    actual = load(path)
    assert actual.encode("abc") == reference.encode("abc").ids
    assert actual.decode([0]) == reference.decode([0]) == "X"


@pytest.mark.parametrize("strip", [False, True])
def test_bpe_graph_keeps_special_token_matching_options(tmp_path, strip):
    reference = Tokenizer(models.BPE({"a": 0, "Ġ": 1, "<": 2, "s": 3, ">": 4}, []))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    if strip:
        reference.add_special_tokens([AddedToken("<s>", lstrip=True, rstrip=True)])
        text = "a <s> a"
    else:
        reference.normalizer = normalizers.Lowercase()
        reference.add_special_tokens([AddedToken("<S>", normalized=False)])
        text = "A<S>A"
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    assert load(path).encode(text) == reference.encode(text).ids


@pytest.mark.parametrize(
    "model_options, second_token",
    [({"continuing_subword_prefix": "##"}, "##a"), ({"end_of_word_suffix": "</w>"}, "a</w>")],
)
def test_nfc_bpe_with_raw_specials_keeps_saved_model_options(tmp_path, model_options, second_token):
    reference = Tokenizer(models.BPE({"a": 0, second_token: 1}, [], **model_options))
    reference.normalizer = normalizers.NFC()
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.decoder = decoders.ByteLevel()
    reference.add_special_tokens([AddedToken("<x>", normalized=False)])
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    actual = load(path)
    for text in ("aa", "aa<x>\u0338aa"):
        assert actual.encode(text, special_tokens=False) == reference.encode(
            text, add_special_tokens=False
        ).ids


@pytest.mark.parametrize("behavior", ["removed", "isolated"])
@pytest.mark.parametrize("pattern", [r"(?=a)|a", r"\b|a", r"a*?"])
def test_saved_split_advances_after_empty_match(tmp_path, behavior, pattern):
    from tokenicer.lean import _bytes_to_unicode

    vocab = {char: byte for byte, char in _bytes_to_unicode().items()}
    vocab["ab"] = len(vocab)
    reference = Tokenizer(models.BPE(vocab, [("a", "b")]))
    reference.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior=behavior),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    reference.decoder = decoders.ByteLevel()
    reference.save(str(tmp_path / "tokenizer.json"))
    loaded = load(tmp_path)

    texts = ["", "a", "aab", "cab", " aab", "éab", "a😀ab"]
    expected = [row.ids for row in reference.encode_batch(texts)]
    assert [loaded.encode(text) for text in texts] == expected
    assert loaded(texts)["input_ids"] == expected
    assert [loaded.decode(ids) for ids in expected] == [
        reference.decode(ids) for ids in expected
    ]


@pytest.mark.parametrize(
    ("portable_pattern", "literal_newlines", "pattern_too_large"),
    [
        (False, False, False),
        (False, True, False),
        (True, True, False),
        (True, True, True),
    ],
)
def test_saved_sequence_splits_fold_into_native_pattern(
    tmp_path, monkeypatch, portable_pattern, literal_newlines, pattern_too_large
):
    """DeepSeek V4 style: digit/CJK/GPT splits plus ByteLevel, non-special added token."""
    from tokenicer import lean
    from tokenicer.engines import _saved_text

    if portable_pattern:
        monkeypatch.setattr(lean, "_pcre2_supports_class_intersection", lambda: False)
        monkeypatch.setattr(_saved_text, "_host_has_saved_categories", lambda: False)
    if pattern_too_large:
        compile_pattern = lean.pcre.compile

        def compile_with_limit(pattern, *args, **kwargs):
            if isinstance(pattern, str) and pattern.startswith("(?(DEFINE)"):
                raise lean.pcre.PcreErrorPatternTooLarge("compile", "pattern too large")
            return compile_pattern(pattern, *args, **kwargs)

        monkeypatch.setattr(lean.pcre, "compile", compile_with_limit)
        monkeypatch.setattr(
            lean, "_deepseek_split_pattern", lean._deepseek_split_pattern.__wrapped__
        )
    alphabet = lean._bytes_to_unicode()
    vocab = {char: byte for byte, char in alphabet.items()}
    zwj = "".join(alphabet[byte] for byte in "\u200d".encode())
    merges = [
        ("a", "b"),
        (".", "a"),
        (zwj[0], zwj[1]),
        (zwj[:2], zwj[2]),
        (zwj, zwj),
        (alphabet[ord(" ")], alphabet[0xE1]),
        (alphabet[ord(" ")], alphabet[0xF0]),
    ]
    for left, right in merges:
        vocab[left + right] = len(vocab)
    reference = Tokenizer(models.BPE(vocab, merges))
    reference.normalizer = normalizers.Sequence([])
    split_pattern = r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
    if literal_newlines:
        split_pattern = split_pattern.replace(r"\r\n", "\r\n")
    reference.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(r"\p{N}{1,3}"), behavior="isolated"),
            pre_tokenizers.Split(Regex(r"[一-龥぀-ゟ゠-ヿ]+"), behavior="isolated"),
            pre_tokenizers.Split(Regex(split_pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    reference.decoder = decoders.ByteLevel()
    reference.add_tokens([AddedToken(" thinking", special=False)])
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    reference = Tokenizer.from_file(str(path))
    tokenizer = load(path)

    if pattern_too_large:
        assert type(tokenizer._backend).__name__ == "_SerializedTokenizer"
    else:
        assert type(tokenizer._backend).__name__ == "Encoding"
        assert tokenizer._unicode_content is None
    if portable_pattern and not pattern_too_large:
        assert "(?[[" not in tokenizer._backend._pat_str
        assert "(?(DEFINE)" in tokenizer._backend._pat_str
        interpreted = lean.pcre.compile("(*NO_JIT)" + tokenizer._backend._pat_str)
        for gap, letter in (("\x00", "a"), ("\u3040", "あ")):
            text = gap * 2_000_000 + letter
            assert interpreted.match(text).end() == len(text) - 2
    texts = [
        "",
        "abc中文def",
        "e\u0301中文abカタカナab",
        "a\u180e中文\u00a0ab",
        "?・.a",
        "\u200d\u200de",
        " \U00011f04",
        "  \U00011f50",
        " \u180e",
        "12345",
        "  -",
        "\t\t-",
        "a\u200bb",
        "a 中",
        " thinkingx",
        "x\u200b].\n",
        "中文测试 123 abc",
    ]
    expected = [row.ids for row in reference.encode_batch(texts)]
    assert [tokenizer.encode(text, special_tokens=False) for text in texts] == expected
    assert [tokenizer.decode(ids) for ids in expected] == [
        reference.decode(ids) for ids in expected
    ]


@pytest.mark.parametrize(
    ("first_split", "second_split"),
    [("[b]+", "[ab]+"), ("[a]+|[b]+", r"[\p{L}\p{M}]+")],
)
def test_saved_sequence_keeps_split_boundaries(tmp_path, first_split, second_split):
    from tokenicer.lean import _bytes_to_unicode

    vocab = {char: byte for byte, char in _bytes_to_unicode().items()}
    vocab["ab"] = len(vocab)
    reference = Tokenizer(models.BPE(vocab, [("a", "b")]))
    reference.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(first_split), behavior="isolated"),
            pre_tokenizers.Split(Regex(second_split), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    reference.decoder = decoders.ByteLevel()
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    tokenizer = load(path)

    for text in ("abba", "ababxyz"):
        assert tokenizer.encode(text, special_tokens=False) == reference.encode(text).ids


def test_large_document_chunks_at_newline_piece_boundaries(tmp_path):
    """Multi-thread chunking must concatenate to the scalar encoding."""
    from tokenicer.lean import _bytes_to_unicode

    vocab = {char: byte for byte, char in _bytes_to_unicode().items()}
    vocab["ab"] = len(vocab)
    reference = Tokenizer(models.BPE(vocab, [("a", "b")]))
    reference.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(r"\p{N}{1,3}"), behavior="isolated"),
            pre_tokenizers.Split(
                Regex(r"[一-龥぀-ゟ゠-ヿ]+"), behavior="isolated"
            ),
            pre_tokenizers.Split(
                Regex(
                    r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
                ),
                behavior="isolated",
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    reference.decoder = decoders.ByteLevel()
    reference.add_tokens(
        [
            AddedToken("<|control|>", special=True),
            AddedToken("县人民政府", special=False),
        ]
    )
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    reference = Tokenizer.from_file(str(path))
    tokenizer = load(path)
    backend = tokenizer._backend

    assert backend._has_special_prefix("plain code") is False
    assert backend._has_special_prefix("x <|control|>") is True
    assert backend._has_special_prefix("县人民政府") is True

    text = (
        ("line one\n" * 5000)
        + "<|control|>"
        + ("县人民政府\n" * 1000)
        + ("tail 123\n" * 2000)
    )
    assert len(text) > 32768
    assert tokenizer.encode(text, special_tokens=False) == reference.encode(
        text, add_special_tokens=False
    ).ids

    rows = ["a\n" * 5000, "县人民政府\n" * 2000, "<|control|>\n" * 3000]
    flat = backend.encode_ordinary_batch_flat(rows, threads=3)
    assert flat == [
        token
        for row in backend.encode_ordinary_batch(rows, threads=3)
        for token in row
    ]


@pytest.mark.parametrize("versioned", [False, True])
@pytest.mark.parametrize(
    ("pattern", "text"),
    [("(?i)ss", "Straße und ẞ"), ("(?i)ff", "oﬀice"), ("(?i:ß)", "STRASSE")],
)
def test_saved_bpe_split_preserves_full_unicode_case_folding(
    tmp_path, versioned, pattern, text
):
    from tokenicer.lean import _bytes_to_unicode

    vocab = {char: byte for byte, char in _bytes_to_unicode().items()}
    reference = Tokenizer(models.BPE(vocab, []))
    reference.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="removed"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    reference.decoder = decoders.ByteLevel()
    graph = json.loads(reference.to_str())
    if not versioned:
        graph.pop("version")
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(graph), encoding="utf-8")
    reference = Tokenizer.from_file(str(path))

    tokenizer = load(path)
    texts = [text, f"مرحبا {text} 猫😀", "", "kein Treffer"]
    expected = [row.ids for row in reference.encode_batch(texts)]
    assert [tokenizer.encode(item) for item in texts] == expected
    assert tokenizer(texts)["input_ids"] == expected


@pytest.mark.parametrize("kind", ["Nmt", "StripAccents"])
@pytest.mark.parametrize("composed", [False, True])
def test_saved_bpe_normalizers_cover_localized_text(tmp_path, kind, composed):
    from tokenicer.lean import _bytes_to_unicode

    vocab = {char: byte for byte, char in _bytes_to_unicode().items()}
    reference = Tokenizer(models.BPE(vocab, []))
    stage = getattr(normalizers, kind)()
    reference.normalizer = (
        normalizers.Sequence([normalizers.Strip(), stage]) if composed else stage
    )
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    reference.decoder = decoders.ByteLevel()
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    reference = Tokenizer.from_file(str(path))

    tokenizer = load(path)
    texts = [" 中\u200b文 😀 ", "cafe\u0301 شُكْرًا", "שָׁלוֹם", " 👩‍💻 ", ""]
    expected = [row.ids for row in reference.encode_batch(texts)]
    assert [tokenizer.encode(text) for text in texts] == expected
    assert tokenizer(texts)["input_ids"] == expected
    assert [tokenizer.decode(ids) for ids in expected] == [
        reference.decode(ids) for ids in expected
    ]


def test_bpe_split_then_bytelevel_applies_prefix_space_per_piece(tmp_path):
    vocab = {"a": 0, "Ġ": 1, "Ġa": 2, "b": 3, "Ġb": 4, ".": 5, "Ġ.": 6}
    merges = [("Ġ", "a"), ("Ġ", "b"), ("Ġ", ".")]
    reference = Tokenizer(models.BPE(vocab, merges))
    reference.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(".", "isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=True, use_regex=False),
        ]
    )
    reference.decoder = decoders.ByteLevel()
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    assert load(path).encode("a.b") == reference.encode("a.b").ids


@pytest.mark.parametrize("configured", [False, True])
def test_vocab_only_wordpiece_keeps_bert_special_tokens(tmp_path, configured):
    from tokenizers import BertWordPieceTokenizer

    names = (
        ["<pad>", "<unk>", "<cls>", "<sep>", "<mask>"]
        if configured
        else ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    )
    config = dict(
        zip(("pad_token", "unk_token", "cls_token", "sep_token", "mask_token"), names)
    )
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("\n".join([*names, "hello"]) + "\n")
    if configured:
        (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))
    reference = BertWordPieceTokenizer(
        str(vocab_file), **(config if configured else {})
    )
    tokenizer = load(tmp_path)

    for text in ("hello", names[-1] + " hello", ""):
        for boundaries in (False, True):
            ids = reference.encode(text, add_special_tokens=boundaries).ids
            assert tokenizer.encode(text, special_tokens=boundaries) == ids
            assert tokenizer.decode(ids, skip_special_tokens=True) == reference.decode(
                ids, skip_special_tokens=True
            )


@pytest.mark.parametrize("modern_metadata", [False, True])
def test_vocab_only_wordpiece_reads_legacy_named_special_tokens(
    tmp_path, modern_metadata
):
    from tokenizers import BertWordPieceTokenizer

    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text(
        "[UNK]\n[CLS]\n[SEP]\n[PAD]\n<start>\n<end>\n<zero>\na\n[MASK]\n",
        encoding="utf-8",
    )
    roles = {"cls_token": "<start>", "sep_token": "<end>", "pad_token": "<zero>"}
    legacy_map = {**roles, "pad_token": {"content": "<zero>", "lstrip": True}}
    (tmp_path / "special_tokens_map.json").write_text(
        json.dumps(legacy_map), encoding="utf-8"
    )
    config = {"tokenizer_class": "BertTokenizer", "cls_token": "[CLS]"}
    if modern_metadata:
        config["added_tokens_decoder"] = {}
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )

    reference = BertWordPieceTokenizer(
        str(vocab_file), **({} if modern_metadata else roles)
    )
    reference.enable_padding(pad_id=3 if modern_metadata else 6)
    tokenizer = load(tmp_path)
    inputs = ["a", "a a"]
    expected = [row.ids for row in reference.encode_batch(inputs)]
    assert tokenizer(inputs, padding=True)["input_ids"] == expected
    assert tokenizer.decode(expected[0], skip_special_tokens=True) == "a"


@pytest.mark.parametrize(
    ("use_stale_name", "added_id"), [(False, "5"), (True, "5"), (True, "05")]
)
def test_vocab_only_wordpiece_resolves_boundary_role_to_added_id(
    tmp_path, use_stale_name, added_id
):
    from tokenizers import BertWordPieceTokenizer

    from tokenicer import render_chat

    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\nhello\n", encoding="utf-8")
    config = {
        "cls_token_id": 5,
        "added_tokens_decoder": {
            added_id: {"content": "<OPEN>", "special": True, "normalized": False}
        },
        "chat_template": "{{ cls_token }}{{ messages[0].content }}{{ sep_token }}",
    }
    if use_stale_name:
        config["cls_token"] = "[CLS]"
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )
    reference = BertWordPieceTokenizer(str(vocab_file))
    assert reference.add_special_tokens(["<OPEN>"]) == 1
    assert reference.token_to_id("<OPEN>") == 5
    reference._tokenizer.post_processor = processors.BertProcessing(
        ("[SEP]", 3), ("<OPEN>", 5)
    )
    actual = load(tmp_path)
    lines = ["hello", "", "你好", "<OPEN> hello"]
    expected = [row.ids for row in reference.encode_batch(lines)]
    assert actual(lines)["input_ids"] == expected
    for text, ids in zip(lines, expected, strict=True):
        assert actual.encode(text) == ids
        assert actual.decode(ids, skip_special_tokens=True) == reference.decode(
            ids, skip_special_tokens=True
        )
    messages = [{"role": "user", "content": "hello 世界"}]
    assert render_chat(actual, messages) == "<OPEN>hello 世界[SEP]"


@pytest.mark.parametrize("include_default_names", [False, True])
def test_vocab_only_wordpiece_resolves_special_roles_by_id(
    tmp_path, include_default_names
):
    from tokenizers import BertWordPieceTokenizer

    fields = ("unk_token", "cls_token", "sep_token")
    defaults = ("[UNK]", "[CLS]", "[SEP]")
    names = ("<unk>", "<cls>", "<sep>")
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("\n".join([*defaults, *names, "a", "[PAD]", "[MASK]"]) + "\n")
    config = dict(zip((f"{field}_id" for field in fields), (3, 4, 5), strict=True))
    if include_default_names:
        config.update(zip(fields, defaults, strict=True))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))
    reference = BertWordPieceTokenizer(
        str(vocab_file), **dict(zip(fields, names, strict=True))
    )
    tokenizer = load(tmp_path)

    assert tokenizer.encode("missing") == reference.encode("missing").ids == [4, 3, 5]
    assert tokenizer.encode("a") == reference.encode("a").ids == [4, 6, 5]
    assert tokenizer.decode([4, 3, 6, 5], skip_special_tokens=True) == "a"


@pytest.mark.parametrize("modern_metadata", [False, True])
def test_vocab_only_wordpiece_matches_legacy_added_tokens(tmp_path, modern_metadata):
    from tokenizers import BertWordPieceTokenizer

    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("[UNK]\n[CLS]\n[SEP]\n[PAD]\n[MASK]\na\n", encoding="utf-8")
    (tmp_path / "added_tokens.json").write_text(
        json.dumps({"<tag>": 6, "<special>": 7}), encoding="utf-8"
    )
    (tmp_path / "special_tokens_map.json").write_text(
        json.dumps({"extra_special_tokens": ["<special>"]}), encoding="utf-8"
    )
    config = {"added_tokens_decoder": {}} if modern_metadata else {}
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )
    reference = BertWordPieceTokenizer(str(vocab_file))
    if not modern_metadata:
        reference.add_tokens(["<tag>"])
        reference.add_special_tokens(["<special>"])

    tokenizer = load(tmp_path)
    for text in ("a", "a<tag>a", "a<special>a", "a<TAG>a"):
        ids = reference.encode(text).ids
        assert tokenizer.encode(text) == ids
        assert tokenizer.decode(ids, skip_special_tokens=True) == reference.decode(
            ids, skip_special_tokens=True
        )


@pytest.mark.parametrize("filename", ["tokenizer_config.json", "special_tokens_map.json"])
def test_legacy_wordpiece_added_ids_preserve_special_matching_flags(tmp_path, filename):
    from tokenizers import AddedToken, BertWordPieceTokenizer

    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\n", encoding="utf-8"
    )
    descriptors = [
        {"content": "[tag]", "normalized": True, "single_word": True},
        {"content": "<mask>", "normalized": True},
    ]
    (tmp_path / filename).write_text(
        json.dumps(
            {"additional_special_tokens": descriptors[:1], "mask_token": descriptors[1]}
        ),
        encoding="utf-8",
    )
    (tmp_path / "added_tokens.json").write_text(
        json.dumps({"[tag]": 6, "<mask>": 7}), encoding="utf-8"
    )
    reference = BertWordPieceTokenizer(str(vocab_file))
    reference.add_special_tokens(
        [AddedToken(**descriptor, special=True) for descriptor in descriptors]
    )
    actual = load(tmp_path)
    lines = ["hello [TAG]", "hello[tag]", "hello <MASK>", "こんにちは [TAG]"]
    expected = [row.ids for row in reference.encode_batch(lines)]
    assert actual(lines)["input_ids"] == expected
    for text, ids in zip(lines, expected, strict=True):
        assert actual.encode(text) == ids
        assert actual.decode(ids, skip_special_tokens=True) == reference.decode(
            ids, skip_special_tokens=True
        )


@pytest.mark.parametrize(
    ("filename", "metadata"),
    [
        ("tokenizer_config.json", "plain"),
        ("tokenizer_config.json", "flags"),
        ("tokenizer_config.json", "id-override"),
        ("special_tokens_map.json", "plain"),
        ("special_tokens_map.json", "flags"),
    ],
)
def test_vocab_only_wordpiece_honors_additional_special_tokens(
    tmp_path, filename, metadata
):
    from tokenizers import AddedToken, BertWordPieceTokenizer

    vocab = "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\n[unused0]\n[tag]\n"
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text(vocab, encoding="utf-8")
    config = {"additional_special_tokens": ["[unused0]"]}
    reference = BertWordPieceTokenizer(str(vocab_file))
    reference.add_special_tokens(["[unused0]"])
    if metadata != "plain":
        tag = {"content": "[tag]", "normalized": True, "single_word": True}
        config["additional_special_tokens"].append(tag)
        descriptor = tag | {"special": True}
        if metadata == "id-override":
            descriptor["single_word"] = False
            config["added_tokens_decoder"] = {"7": descriptor}
        reference.add_special_tokens([AddedToken(**descriptor)])
    (tmp_path / filename).write_text(json.dumps(config), encoding="utf-8")
    texts = ["hello [unused0] [TAG]", "hello[TAG]", "hello 你好 [unused0]"]
    tokenizer = load(tmp_path)

    expected = [row.ids for row in reference.encode_batch(texts)]
    assert tokenizer(texts)["input_ids"] == expected
    for text, ids in zip(texts, expected, strict=True):
        assert tokenizer.encode(text) == ids
        assert tokenizer.decode(ids, skip_special_tokens=True) == reference.decode(
            ids, skip_special_tokens=True
        )


@pytest.mark.parametrize(
    "named_extras", [["<extra>", "tag"], {"extra_token": "<extra>", "tag_token": "tag"}]
)
def test_vocab_only_wordpiece_matches_plain_configured_special_tokens(
    tmp_path, named_extras
):
    from tokenizers import AddedToken, BertWordPieceTokenizer

    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\n<Tag>\n<extra>\ntag\ntagging\n"
    )
    entries = {
        "6": {"content": "<Tag>", "special": True, "normalized": False},
        "8": {"content": "tag", "special": True, "single_word": True},
    }
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {"added_tokens_decoder": entries, "extra_special_tokens": named_extras}
        )
    )
    reference = BertWordPieceTokenizer(str(vocab_file))
    reference.add_special_tokens(
        [AddedToken(**entry) for entry in entries.values()] + ["<extra>"]
    )
    tokenizer = load(tmp_path)

    for text in ("hello <Tag> <extra> tagging", "hello <tag>"):
        assert tokenizer.encode(text) == reference.encode(text).ids
    ids = reference.encode("hello <Tag> <extra>").ids
    assert tokenizer.decode(ids, skip_special_tokens=True) == reference.decode(
        ids, skip_special_tokens=True
    )


def test_vocab_only_wordpiece_preserves_added_token_matching_and_ids(tmp_path):
    from tokenizers import AddedToken, BertWordPieceTokenizer

    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("[UNK]\n[CLS]\n[SEP]\nhello\n[PAD]\nword\nwords\n")
    entries = {
        "5": {"content": "word", "special": True, "single_word": True},
        "7": {
            "content": "<Tag>",
            "special": True,
            "normalized": True,
            "lstrip": True,
            "rstrip": True,
        },
        "8": {"content": "<ordinary>", "special": False, "normalized": False},
    }
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"added_tokens_decoder": entries})
    )
    reference = BertWordPieceTokenizer(str(vocab_file))
    for fields in entries.values():
        token = AddedToken(**fields)
        if token.special:
            reference.add_special_tokens([token])
        else:
            reference.add_tokens([token])
    tokenizer = load(tmp_path)
    texts = ["word words  <tag>  hello", "hello <ordinary>", "hello", "word 你好"]

    assert [reference.token_to_id(entry["content"]) for entry in entries.values()] == [
        5,
        7,
        8,
    ]
    for text in texts:
        for special_tokens in (True, False):
            ids = reference.encode(text, add_special_tokens=special_tokens).ids
            assert tokenizer.encode(text, special_tokens=special_tokens) == ids
            for skip in (True, False):
                assert tokenizer.decode(
                    ids, skip_special_tokens=skip
                ) == reference.decode(ids, skip_special_tokens=skip)

    reference.enable_truncation(5)
    reference.enable_padding(length=5, pad_id=4, pad_token="[PAD]")
    expected = reference.encode_batch(texts)
    restored = pickle.loads(pickle.dumps(tokenizer))
    assert restored(texts, padding="max_length", truncation=True, max_length=5) == {
        "input_ids": [row.ids for row in expected],
        "attention_mask": [row.attention_mask for row in expected],
    }


@pytest.mark.parametrize("field", ["bos_token", "mask_token"])
@pytest.mark.parametrize("override", [False, True])
def test_vocab_only_wordpiece_honors_named_added_token_flags(tmp_path, field, override):
    from tokenizers import BertWordPieceTokenizer

    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\ntag\ntagging\n")
    named = {"content": "tag", "single_word": True, "normalized": False}
    config = {field: named}
    reference_entry = named
    if override:
        reference_entry = {**named, "single_word": False, "special": True}
        config["added_tokens_decoder"] = {"5": reference_entry}
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))
    options = {"mask_token": "tag"} if field == "mask_token" else {}
    reference = BertWordPieceTokenizer(str(vocab_file), **options)
    reference.add_special_tokens([AddedToken(**reference_entry)])

    tokenizer = load(tmp_path)
    for text in ("tagging", "tag tagging"):
        assert tokenizer.encode(text) == reference.encode(text).ids
    assert tokenizer.decode([5, 6], skip_special_tokens=True) == reference.decode(
        [5, 6], skip_special_tokens=True
    )


@pytest.mark.parametrize("separator", ["\u2028", "\x85"])
def test_vocab_only_wordpiece_uses_lf_and_rust_trailing_whitespace(tmp_path, separator):
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_bytes(f"[UNK]\r\na{separator}b\r\nhello \t\r\n".encode())
    reference = Tokenizer(models.WordPiece.from_file(str(vocab_file)))
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer = load(tmp_path)

    assert tokenizer.encode("hello") == reference.encode("hello").ids == [2]
    assert tokenizer._backend.vocab[f"a{separator}b"] == 1


@pytest.mark.parametrize("split_han", [False, True])
def test_vocab_only_wordpiece_honors_han_setting(tmp_path, split_han):
    from tokenizers import BertWordPieceTokenizer

    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenize_chinese_chars": split_han})
    )
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n中\n文\n中文\n")
    reference = BertWordPieceTokenizer(str(vocab_file), handle_chinese_chars=split_han)
    assert load(tmp_path).encode("中文") == reference.encode("中文").ids


@pytest.mark.parametrize(
    ("char", "expected"), [("\U0002b820", [2, 7, 3]), ("\U0002b920", [2, 5, 6, 5, 3])]
)
def test_vocab_only_wordpiece_matches_bert_han_range(tmp_path, char, expected):
    from tokenizers import BertWordPieceTokenizer

    vocab_file = tmp_path / "vocab.txt"
    text = f"a{char}a"
    vocab_file.write_text(
        f"[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\n{char}\n{text}\n", encoding="utf-8"
    )
    reference = BertWordPieceTokenizer(str(vocab_file))

    assert load(tmp_path).encode(text) == reference.encode(text).ids == expected


def test_vocab_only_wordpiece_matches_reference_unicode_tables(tmp_path):
    from tokenizers import BertWordPieceTokenizer

    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\n")
    reference = BertWordPieceTokenizer(str(vocab_file))
    tokenizer = load(tmp_path)
    assert tokenizer.encode("a") == reference.encode("a").ids

    texts = ["a\u07fd", "[MASK]a\u07fd", "a"]
    expected = [row.ids for row in reference.encode_batch(texts)]
    cold_pickle = pickle.dumps(tokenizer)
    restored = pickle.loads(cold_pickle)
    assert restored(texts)["input_ids"] == expected
    assert tokenizer._unicode_content._backend is None
    assert tokenizer(texts)["input_ids"] == expected
    warm_pickle = pickle.dumps(tokenizer)
    assert len(warm_pickle) == len(cold_pickle)
    assert pickle.loads(warm_pickle)(texts)["input_ids"] == expected


def test_lean_load_wordpiece_checkpoint(tmp_path):
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "hello": 4,
        "world": 5,
        "##ing": 6,
        "!": 7,
        "play": 8,
    }
    graph = {
        "model": {
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100,
            "vocab": vocab,
        },
        "normalizer": {
            "type": "BertNormalizer",
            "clean_text": True,
            "handle_chinese_chars": True,
            "strip_accents": None,
            "lowercase": True,
        },
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
            ],
        },
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": True},
        "added_tokens": [
            {"id": 0, "content": "[PAD]", "special": True},
            {"id": 1, "content": "[UNK]", "special": True},
            {"id": 2, "content": "[CLS]", "special": True},
            {"id": 3, "content": "[SEP]", "special": True},
        ],
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(graph))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({}))
    tokenizer = load(tmp_path)
    assert tokenizer.encode("Hello world!") == [2, 4, 5, 7, 3]
    assert tokenizer.encode("Hello world!", special_tokens=False) == [4, 5, 7]
    assert tokenizer.encode("playing") == [2, 8, 6, 3]
    assert tokenizer.decode([2, 4, 5, 7, 3], skip_special_tokens=True) == "hello world!"


@pytest.mark.parametrize(
    ("config", "pad_id", "width"),
    [
        ({"pad_token": "[PAD]", "pad_token_id": 3}, 3, None),
        ({"pad_token": "[PAD]"}, 3, None),
        ({"pad_token": {"content": "[PAD]"}, "pad_token_id": None}, 3, None),
        ({"pad_token_id": 0}, 0, None),
        ({"pad_token": 3}, 3, None),
        ({"pad_token": "[PAD]"}, 3, 5),
        ({"pad_token": "[PAD]"}, 3, 1),
    ],
)
def test_lean_padding_matches_saved_wordpiece_graph(tmp_path, config, pad_id, width):
    vocab = {"[UNK]": 0, "Hello": 1, "hi": 2, "[PAD]": 3}
    reference = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    reference.normalizer = normalizers.BertNormalizer()
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    reference.decoder = decoders.WordPiece()
    reference.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config))
    texts = ["hi", "hi hi"]
    reference.enable_padding(pad_id=pad_id, length=width)
    expected = reference.encode_batch(texts)
    result = load(tmp_path)(
        texts, padding="max_length" if width else True, max_length=width
    )
    assert result["input_ids"] == [item.ids for item in expected]
    assert result["attention_mask"] == [item.attention_mask for item in expected]


@pytest.mark.parametrize(
    ("graph_side", "config", "expected_padding_side", "expected_truncation_side"),
    [
        (None, {"padding_side": "left", "truncation_side": "left"}, "left", "left"),
        ("left", {}, "left", "left"),
        ("right", {"padding_side": "left"}, "left", "right"),
        ("left", {"padding_side": "right"}, "right", "left"),
        ("left", {"truncation_side": "right"}, "left", "right"),
        (None, {}, "right", "right"),
    ],
)
@pytest.mark.parametrize("max_length", [2, 4])
def test_lean_batch_sides_match_saved_graph(
    tmp_path,
    graph_side,
    config,
    expected_padding_side,
    expected_truncation_side,
    max_length,
):
    vocab = {"[UNK]": 0, "[PAD]": 1, "[CLS]": 2, "[SEP]": 3, "a": 4, "b": 5, "c": 6}
    reference = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    reference.post_processor = processors.BertProcessing(("[SEP]", 3), ("[CLS]", 2))
    if graph_side:
        reference.enable_padding(direction=graph_side, pad_id=1, pad_token="[PAD]")
        reference.enable_truncation(max_length, direction=graph_side)
    reference.save(str(tmp_path / "tokenizer.json"))
    pad_id = 1
    if graph_side is None or config:
        if graph_side:
            # The tokenizer config takes precedence over the graph's pad ID too.
            pad_id = 0
        (tmp_path / "tokenizer_config.json").write_text(
            json.dumps(config | {"pad_token_id": pad_id})
        )

    reference.enable_padding(
        direction=expected_padding_side, pad_id=pad_id, length=max_length
    )
    reference.enable_truncation(max_length, direction=expected_truncation_side)
    texts = ["a b c", "a", ""]
    expected = reference.encode_batch(texts)
    tokenizer = load(tmp_path)
    result = tokenizer(
        texts, padding="max_length", truncation=True, max_length=max_length
    )
    assert result["input_ids"] == [item.ids for item in expected]
    assert result["attention_mask"] == [item.attention_mask for item in expected]

    # Loading serialized settings does not turn on padding or truncation.
    unpadded = [[2, 4, 5, 6, 3], [2, 4, 3], [2, 3]]
    assert [tokenizer.encode(text) for text in texts] == unpadded
    assert tokenizer(texts)["input_ids"] == unpadded


@pytest.mark.parametrize("serialized", [False, True])
@pytest.mark.parametrize("padding_multiple", [None, 4])
def test_batch_uses_saved_graph_fixed_padding(tmp_path, serialized, padding_multiple):
    from tokenicer.lean import _bytes_to_unicode

    vocab = {char: byte for byte, char in _bytes_to_unicode().items()}
    vocab["ab"] = len(vocab)
    reference = Tokenizer(models.BPE(vocab, [("a", "b")]))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.decoder = decoders.ByteLevel()
    reference.add_special_tokens(["<pad>"])
    if serialized:
        reference.add_tokens([AddedToken("<label>", single_word=True)])
    pad_options = {
        "direction": "left",
        "pad_id": reference.token_to_id("<pad>"),
        "pad_token": "<pad>",
        "pad_to_multiple_of": padding_multiple,
    }
    reference.enable_padding(length=6, **pad_options)
    reference.enable_truncation(2, direction="left")
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)
    texts = ["ab", "ab ac", "ab <label>" if serialized else "éab", ""]

    def expected_batch():
        rows = reference.encode_batch(texts)
        return {
            "input_ids": [row.ids for row in rows],
            "attention_mask": [row.attention_mask for row in rows],
        }

    assert tokenizer(texts, padding="max_length", truncation=True) == expected_batch()
    reference.no_truncation()
    assert tokenizer(texts, padding="max_length") == expected_batch()

    reference.enable_padding(**pad_options)
    assert tokenizer(texts, padding=True) == expected_batch()

    (tmp_path / "tokenizer_config.json").write_text('{"model_max_length": 4}')
    tokenizer = load(tmp_path)
    reference.enable_padding(length=4, **pad_options)
    reference.enable_truncation(4, direction="left")
    assert tokenizer(texts, padding="max_length", truncation=True) == expected_batch()

    reference.enable_padding(length=10, **pad_options)
    reference.enable_truncation(10, direction="left")
    assert (
        tokenizer(texts, padding="max_length", truncation=True, max_length=10)
        == expected_batch()
    )


@pytest.mark.parametrize("saved_length", [0, 2])
@pytest.mark.parametrize("serialized", [False, True])
def test_batch_uses_saved_graph_truncation_length(tmp_path, saved_length, serialized):
    from tokenicer.lean import _bytes_to_unicode

    vocab = {char: byte for byte, char in _bytes_to_unicode().items()}
    vocab["ab"] = len(vocab)
    reference = Tokenizer(models.BPE(vocab, [("a", "b")]))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.decoder = decoders.ByteLevel()
    if serialized:
        reference.normalizer = normalizers.Lowercase()
    reference.enable_truncation(saved_length, direction="left")
    reference.save(str(tmp_path / "tokenizer.json"))

    texts = ["aacab", "ab", "", " AACAB 🐱"]
    tokenizer = load(tmp_path)
    assert tokenizer(texts, truncation=True)["input_ids"] == [
        row.ids for row in reference.encode_batch(texts)
    ]

    reference.no_truncation()
    assert tokenizer(texts)["input_ids"] == [
        row.ids for row in reference.encode_batch(texts)
    ]

    (tmp_path / "tokenizer_config.json").write_text('{"model_max_length": 3}')
    tokenizer = load(tmp_path)
    reference.enable_truncation(3, direction="left")
    assert tokenizer(texts, truncation=True)["input_ids"] == [
        row.ids for row in reference.encode_batch(texts)
    ]

    reference.enable_truncation(1, direction="left")
    assert tokenizer(texts, truncation=True, max_length=1)["input_ids"] == [
        row.ids for row in reference.encode_batch(texts)
    ]


@pytest.mark.parametrize(
    "role", ["bos_token", "additional_special_tokens", "extra_special_tokens"]
)
@pytest.mark.parametrize("declared_name", [False, True])
def test_lean_bpe_uses_exact_checkpoint_token_spellings(tmp_path, role, declared_name):
    from tokenicer.lean import _bytes_to_unicode

    text = "猫"
    alphabet = _bytes_to_unicode()
    spelling = "".join(alphabet[byte] for byte in text.encode())
    vocab = {char: byte for byte, char in alphabet.items()}
    vocab.update({spelling[:2]: 256, spelling: 257})
    reference = Tokenizer(
        models.BPE(vocab, [(spelling[0], spelling[1]), (spelling[:2], spelling[2])])
    )
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    reference.decoder = decoders.ByteLevel()
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    reference = Tokenizer.from_file(str(path))

    chosen_name = spelling if declared_name else text
    config = {
        "bos_token": {"bos_token": chosen_name, "add_bos_token": True},
        "additional_special_tokens": {"additional_special_tokens": [chosen_name]},
        "extra_special_tokens": {"extra_special_tokens": {"localized": chosen_name}},
    }[role]
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    resolved_id = reference.token_to_id(chosen_name)
    content = reference.encode(text).ids
    expected = (
        [resolved_id, *content]
        if resolved_id is not None and role == "bos_token"
        else content
    )

    tokenizer = load(path)
    for loaded in (tokenizer, pickle.loads(pickle.dumps(tokenizer))):
        assert loaded.encode(text) == expected
        assert loaded([text, ""])["input_ids"][0] == expected
        kept = [token_id for token_id in content if token_id != resolved_id]
        assert loaded.decode(content, skip_special_tokens=True) == reference.decode(kept)


def test_lean_resolves_named_bpe_boundary_tokens(tmp_path, monkeypatch):
    monkeypatch.setattr("tokenicer.engines.tiktoken.native", lambda config: None)
    _write_checkpoint(tmp_path)
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token_id": 4,
                "eos_token": {"content": "<|end|>"},
                "add_bos_token": True,
                "add_eos_token": True,
            }
        )
    )
    tokenizer = load(tmp_path)
    assert tokenizer.encode("ab") == [4, 2, 5]
    assert tokenizer.encode("ab", special_tokens=False) == [2]
    assert tokenizer.decode([4, 2, 5], skip_special_tokens=True) == "ab"


@pytest.mark.parametrize(
    ("normalizer_kind", "text"),
    [
        ("absent", "Hi Hï 中文!"),
        ("bert-with-han", "Hi 中文!"),
        ("bert-without-han", "Hi 中文!"),
        ("nfc", "Hi e\u0301 中文!"),
    ],
)
def test_wordpiece_checkpoint_normalization_matches_serialized_graph(
    tmp_path, normalizer_kind, text
):
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers

    vocab = {
        "[UNK]": 0,
        "Hi": 1,
        "hi": 2,
        "Hï": 3,
        "中文": 4,
        "中": 5,
        "文": 6,
        "!": 7,
        "é": 8,
    }
    reference = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    reference.decoder = decoders.WordPiece()
    if normalizer_kind.startswith("bert"):
        reference.normalizer = normalizers.BertNormalizer(
            handle_chinese_chars=(normalizer_kind == "bert-with-han")
        )
    elif normalizer_kind == "nfc":
        reference.normalizer = normalizers.NFC()

    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    tokenizer = load(path)

    assert tokenizer.encode(text) == reference.encode(text).ids


@pytest.mark.parametrize("asset", ["graph", "vocab"])
def test_wordpiece_requires_unknown_token_only_for_unknown_words(tmp_path, asset):
    reference = Tokenizer(models.WordPiece({"hello": 0}, unk_token="<unknown>"))
    reference.normalizer = normalizers.BertNormalizer()
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    reference.decoder = decoders.WordPiece()
    if asset == "graph":
        reference.save(str(tmp_path / "tokenizer.json"))
    else:
        (tmp_path / "vocab.txt").write_text("hello\n", encoding="utf-8")
        (tmp_path / "tokenizer_config.json").write_text(
            '{"unk_token": "<unknown>"}', encoding="utf-8"
        )

    tokenizer = load(tmp_path)
    assert tokenizer.encode("hello") == reference.encode("hello").ids == [0]
    assert tokenizer(["hello", "hello"])["input_ids"] == [[0], [0]]
    text = "hello world"
    with pytest.raises(Exception, match="token from the vocabulary"):
        reference.encode(text)
    with pytest.raises(ValueError, match="Missing <unknown> token from the vocabulary"):
        tokenizer.encode(text)
    with pytest.raises(ValueError, match="Missing <unknown> token from the vocabulary"):
        tokenizer(["hello", text])


@pytest.mark.parametrize("vocab_only", [False, True])
def test_lean_wordpiece_checkpoint_uses_native_segmentation(
    tmp_path, monkeypatch, vocab_only
):
    from concurrent.futures import ThreadPoolExecutor

    from tokenicer import EngineConfig
    from tokenicer.engines._jit import native
    from tokenicer.engines.wordpiece import WordPieceProcessor

    backend = native(EngineConfig())
    if not hasattr(getattr(backend, "Encoder", None), "encode_wordpieces"):
        pytest.skip("native WordPiece engine unavailable")

    vocab = {"[UNK]": 0, "ab": 1, "a": 2, "##b": 3, "!": 4, "[SEP]": 5}
    reference = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    reference.normalizer = normalizers.BertNormalizer()
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    reference.decoder = decoders.WordPiece()
    reference.add_special_tokens([AddedToken("[SEP]", normalized=False, special=True)])
    if vocab_only:
        (tmp_path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
        (tmp_path / "tokenizer_config.json").write_text(
            '{"tokenizer_class":"BertTokenizer"}', encoding="utf-8"
        )
    else:
        reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)

    def unexpected_python(*_args):
        pytest.fail("Lean checkpoint WordPiece used the Python word segmenter")

    monkeypatch.setattr(WordPieceProcessor, "_wordpiece_ids", unexpected_python)
    texts = ["AB! ab", "a\x0bB a\tB", "AB[SEP]a", "a" * 101, "xa!", ""]
    expected = [reference.encode(text).ids for text in texts]
    assert [tokenizer.encode(text) for text in texts] == expected
    restored = pickle.loads(pickle.dumps(tokenizer))
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(restored.encode, texts * 8)) == expected * 8


def test_direct_wordpiece_processor_keeps_live_vocabulary():
    from tokenicer.engines.wordpiece import WordPieceProcessor

    processor = WordPieceProcessor({"[UNK]": 0, "ab": 1})
    assert processor.encode("ab") == [1]
    processor.vocab["ab"] = 9
    assert processor.encode("ab") == [9]


def test_lean_wordpiece_reconstructs_native_decode_surfaces(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from tokenicer import EngineConfig
    from tokenicer.engines._jit import native
    from tokenicer.engines.wordpiece import WordPieceProcessor

    if native(EngineConfig()) is None:
        pytest.skip("native decoder unavailable")
    vocab = {
        "[UNK]": 0,
        "a": 1,
        "##b": 2,
        "!": 3,
        "[SEP]": 4,
        "'ve": 5,
        "do not": 6,
        "## do not": 7,
        " ' ": 8,
        "a . b": 9,
    }
    reference = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    reference.decoder = decoders.WordPiece()
    reference.add_special_tokens([AddedToken("[SEP]", normalized=False, special=True)])
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)

    class IntegerLike:
        def __index__(self):
            return 2

    def unexpected_python(*_args):
        pytest.fail("Lean checkpoint WordPiece used the Python decoder")

    monkeypatch.setattr(WordPieceProcessor, "decode", unexpected_python)
    for skip in (False, True):
        ordinary = [1, 2, 3, 5, 6, 7, 8, 9]
        expected = reference.decode([4, 2, *ordinary], skip_special_tokens=skip)
        ids = [-1, 4, IntegerLike(), 2**42, *ordinary]
        assert tokenizer.decode(iter(ids), skip_special_tokens=skip) == expected
    assert tokenizer.decode([-1, 2**42]) == ""
    assert tokenizer.decode([]) == ""
    with pytest.raises(TypeError):
        tokenizer.decode([2, "a"])

    restored = pickle.loads(pickle.dumps(tokenizer))
    row = [2, 1, 2, 3]
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(restored.decode, (iter(row) for _ in range(16)))) == [
            reference.decode(row, skip_special_tokens=False)
        ] * 16


def test_lean_wordpiece_short_cold_decode_defers_native_table(tmp_path, monkeypatch):
    from tokenicer import EngineConfig
    from tokenicer.engines import _saved_graph
    from tokenicer.engines._jit import native
    from tokenicer.engines.wordpiece import (
        _SHORT_COLD_DECODE_IDS,
        WordPieceProcessor,
    )

    if native(EngineConfig()) is None:
        pytest.skip("native decoder unavailable")

    reference = Tokenizer(models.WordPiece({"[UNK]": 0, "a": 1, "##b": 2}))
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    reference.decoder = decoders.WordPiece()
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)
    builder = _saved_graph._native_wordpiece_decoder
    builds = []

    def count_build(*args):
        builds.append(None)
        return builder(*args)

    monkeypatch.setattr(_saved_graph, "_native_wordpiece_decoder", count_build)
    short = [2, 1] * (_SHORT_COLD_DECODE_IDS // 2)
    long = [*short, 2]
    expected_short = reference.decode(short, skip_special_tokens=False)
    assert tokenizer.decode(short) == expected_short
    assert tokenizer.decode(tuple(short)) == expected_short
    assert builds == []
    assert tokenizer.decode(long) == reference.decode(long, skip_special_tokens=False)
    assert builds == [None]

    def unexpected_python(*_args):
        pytest.fail("A warm WordPiece table did not serve the short row")

    monkeypatch.setattr(WordPieceProcessor, "decode", unexpected_python)
    assert tokenizer.decode(short) == expected_short
    assert builds == [None]


def test_lean_wordpiece_native_decode_skips_python_selection(tmp_path, monkeypatch):
    from tokenicer.engines import wordpiece

    vocab = {"[UNK]": 0, "a": 1, "##b": 2, "x": 3}
    reference = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    reference.decoder = decoders.WordPiece()
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)

    row = [1, 2, 3, 0] * 40
    expected = reference.decode(row)
    assert tokenizer.decode(row) == expected

    def unexpected_index(*_args):
        pytest.fail("warm WordPiece decode selected IDs in Python")

    monkeypatch.setattr(wordpiece, "integer_index", unexpected_index)
    assert tokenizer.decode(row) == expected
    assert tokenizer.decode(tuple(row)) == expected
    assert tokenizer.decode(iter(row)) == expected
    filtered = [-1, 4, 2**42, *row]
    assert tokenizer.decode(iter(filtered)) == expected


def test_lean_wordpiece_native_decode_snapshots_mutable_list(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Event

    reference = Tokenizer(models.WordPiece({"[UNK]": 0, "a": 1, "b": 2}))
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    reference.decoder = decoders.WordPiece()
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)
    tokenizer.decode([1] * 64)

    rows = ([1] * 16384, [2] * 16384)
    expected = tuple(reference.decode(row) for row in rows)
    ids = rows[0].copy()
    assert tokenizer.decode(ids) == expected[0]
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
            for _ in range(16):
                assert tokenizer.decode(ids) in expected
        finally:
            stop.set()
        writer.result(timeout=5)
    assert tokenizer.decode(ids) == expected[0]

    calls = []

    class IntegerLike:
        def __index__(self):
            calls.append(None)
            ids[1] = 2
            return 1

    ids = [IntegerLike(), *([1] * 64)]
    assert tokenizer.decode(ids) == reference.decode([1] * len(ids))
    assert calls == [None]


def test_saved_wordpiece_unicode_uses_checkpoint_tables(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    vocab = {"[UNK]": 0, "\U000105c9": 1, "\U000105d2": 2, "a": 3, "\u07fda": 4}
    reference = Tokenizer(models.WordPiece(vocab))
    reference.normalizer = normalizers.BertNormalizer()
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    reference.decoder = decoders.WordPiece()
    reference.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load(tmp_path)
    assert tokenizer.encode("A") == reference.encode("A").ids
    texts = ["\U000105c9", "\u07fda"] * 4
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(tokenizer.encode, texts)) == [
            entry.ids for entry in reference.encode_batch(texts)
        ]


def test_saved_bpe_unicode_split_uses_checkpoint_tables(tmp_path):
    import pickle

    from tokenicer.engines.tiktoken import Encoding
    from tokenicer.lean import _BYTE_ENCODER

    reference = Tokenizer(
        models.BPE({char: byte for byte, char in _BYTE_ENCODER.items()}, [])
    )
    reference.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(r"\p{L}+"), behavior="removed"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    reference.decoder = decoders.ByteLevel()
    reference.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load(tmp_path)
    assert isinstance(tokenizer._backend, Encoding)
    texts = ["abc123", "\U000105c9", "a\U000105c9b!"]
    expected = [item.ids for item in reference.encode_batch(texts)]
    assert tokenizer.encode(texts[0]) == expected[0]
    assert tokenizer._unicode_content._backend is None
    assert tokenizer(texts)["input_ids"] == expected
    assert tokenizer.encode("\ud800") == list("\ufffd".encode())
    assert pickle.loads(pickle.dumps(tokenizer))(texts)["input_ids"] == expected


@pytest.mark.parametrize("pre_tokenizer", ["whitespace", "whitespace-split", "none"])
def test_wordpiece_respects_graph_pre_tokenizer(tmp_path, pre_tokenizer):
    vocab = {
        "[UNK]": 0,
        "hello": 1,
        "!!": 2,
        "!": 3,
        "hello!!": 4,
        "[CLS]": 5,
        "[SEP]": 6,
    }
    reference = Tokenizer(models.WordPiece(vocab))
    reference.pre_tokenizer = {
        "whitespace": pre_tokenizers.Whitespace(),
        "whitespace-split": pre_tokenizers.WhitespaceSplit(),
        "none": None,
    }[pre_tokenizer]
    reference.post_processor = processors.BertProcessing(("[SEP]", 6), ("[CLS]", 5))
    reference.decoder = decoders.WordPiece()
    reference.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load(tmp_path)
    texts = ["hello!!", "hello", ""]
    expected = [item.ids for item in reference.encode_batch(texts)]
    assert [tokenizer.encode(text) for text in texts] == expected
    assert tokenizer(texts)["input_ids"] == expected


@pytest.mark.parametrize("decoder", ["custom-prefix", "none", "fuse"])
def test_wordpiece_respects_graph_decoder(tmp_path, decoder):
    vocab = {"[UNK]": 0, "hello": 1, "##ing": 2, "@@ing": 3}
    reference = Tokenizer(models.WordPiece(vocab))
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    reference.decoder = {
        "custom-prefix": decoders.WordPiece(prefix="@@"),
        "none": None,
        "fuse": decoders.Fuse(),
    }[decoder]
    reference.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load(tmp_path)
    for ids in ([1, 2], [1, 3], [2], []):
        assert tokenizer.decode(ids) == reference.decode(ids)


def test_wordlevel_serialized_graph_keeps_checkpoint_facade(tmp_path):
    ref = Tokenizer(models.WordLevel({"[UNK]": 0, "x": 1, "[PAD]": 2}))
    ref.pre_tokenizer = pre_tokenizers.Whitespace()
    ref.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "chat_template.jinja").write_text("{{ messages[0].content }}")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"pad_token": "[PAD]"}))

    tokenizer = load(tmp_path)
    assert tokenizer(["x", "x x"], padding=True)["input_ids"] == [[1, 2], [1, 1]]
    assert tokenizer.apply_chat_template([{"role": "user", "content": "Hi"}]) == "Hi"


def test_model_config_supplies_missing_pad_id(tmp_path):
    (tmp_path / "vocab.txt").write_text("[UNK]\nx\ny\n[PAD]\n")
    (tmp_path / "config.json").write_text(json.dumps({"pad_token_id": 3}))

    assert load(tmp_path)(["x", "x y"], padding=True) == {
        "input_ids": [[1, 3], [1, 2]],
        "attention_mask": [[1, 0], [1, 1]],
    }


def test_sequence_post_processor_preserves_boundaries(tmp_path):
    ref = Tokenizer(models.BPE({"a": 0, "b": 1, "<s>": 2, "</s>": 3}, []))
    ref.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    ref.post_processor = processors.Sequence(
        [
            processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 2)]),
            processors.TemplateProcessing(
                single="$A </s>", special_tokens=[("</s>", 3)]
            ),
        ]
    )
    ref.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)

    for add_special_tokens in (False, True):
        assert tokenizer.encode("ab", special_tokens=add_special_tokens) == (
            ref.encode("ab", add_special_tokens=add_special_tokens).ids
        )
    ref.enable_truncation(3)
    assert tokenizer(["ab"], truncation=True, max_length=3)["input_ids"] == [
        ref.encode("ab").ids
    ]


@pytest.mark.parametrize("max_length", [1, 2, 3, 5])
@pytest.mark.parametrize("processor_kind", ["template", "bert"])
def test_lean_truncation_preserves_wordpiece_boundaries(
    tmp_path, max_length, processor_kind
):
    vocab = {"[UNK]": 0, "[PAD]": 1, "[CLS]": 2, "[SEP]": 3, "hi": 4}
    reference = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    reference.normalizer = normalizers.BertNormalizer()
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    reference.decoder = decoders.WordPiece()
    if processor_kind == "bert":
        reference.post_processor = processors.BertProcessing(("[SEP]", 3), ("[CLS]", 2))
    else:
        reference.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]",
            special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
        )
    reference.save(str(tmp_path / "tokenizer.json"))
    texts = ["hi hi hi", "hi"]
    tokenizer = load(tmp_path)
    for special_tokens in (True, False):
        for text in ("", *texts):
            assert tokenizer.encode(text, special_tokens=special_tokens) == (
                reference.encode(text, add_special_tokens=special_tokens).ids
            )
    if max_length < 2:
        with pytest.raises(ValueError, match="max_length must fit"):
            tokenizer(texts, truncation=True, max_length=max_length)
        return
    reference.enable_truncation(max_length)
    expected = reference.encode_batch(texts)
    result = tokenizer(texts, truncation=True, max_length=max_length)
    assert result["input_ids"] == [item.ids for item in expected]
    assert result["attention_mask"] == [item.attention_mask for item in expected]


def test_lean_load_accepts_a_tokenizer_json_file(tmp_path):
    _write_checkpoint(tmp_path)
    from_directory = load(tmp_path)
    from_file = load(tmp_path / "tokenizer.json")
    text = "ab a b"
    assert from_file.encode(text, special_tokens=False) == from_directory.encode(
        text, special_tokens=False
    )
    assert from_file.decode([2, 3, 0, 1]) == "ab ab"


@pytest.mark.parametrize("add_prefix_space", [True, False])
@pytest.mark.parametrize("use_regex", [True, False])
def test_standalone_bytelevel_respects_prefix_space(tmp_path, add_prefix_space, use_regex):
    reference = Tokenizer(
        models.BPE({"a": 0, "Ġ": 1, "Ġa": 2, "ĉ": 3}, [("Ġ", "a")])
    )
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=add_prefix_space, use_regex=use_regex
    )
    reference.add_special_tokens(["<s>"])
    reference.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load(tmp_path)
    texts = ["a", " a", "\ta", "", "<s>", "<s>a", "a<s>a", "<s> a"]
    expected = [reference.encode(text).ids for text in texts]
    assert [tokenizer.encode(text) for text in texts] == expected
    assert tokenizer(texts)["input_ids"] == expected


@pytest.mark.parametrize("model_type", ["bpe", "wordpiece"])
def test_template_uses_declared_special_ids_outside_model_vocab(tmp_path, model_type):
    if model_type == "bpe":
        reference = Tokenizer(models.BPE({"a": 0, "b": 1}, []))
        reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    else:
        reference = Tokenizer(models.WordPiece({"[UNK]": 0, "a": 1}, unk_token="[UNK]"))
        reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        reference.decoder = decoders.WordPiece()
    reference.add_special_tokens(["<s>", "<x>", "</s>"])
    bos = reference.token_to_id("<s>")
    extra = reference.token_to_id("<x>")
    eos = reference.token_to_id("</s>")
    reference.post_processor = processors.TemplateProcessing(
        single="<start> $A </s>",
        special_tokens=[
            {"id": "<start>", "ids": [bos, extra], "tokens": ["<s>", "<x>"]},
            ("</s>", eos),
        ],
    )
    reference.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load(tmp_path)
    assert tokenizer.encode("a") == reference.encode("a").ids
    assert (
        tokenizer.encode("a", special_tokens=False)
        == reference.encode("a", add_special_tokens=False).ids
    )
    reference.enable_truncation(3)
    assert tokenizer(["a"], truncation=True, max_length=3)["input_ids"] == [
        reference.encode("a").ids
    ]


def test_lean_null_special_token_ids_do_not_crash(tmp_path):
    _write_checkpoint(tmp_path)
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token": "<s>",
                "bos_token_id": None,
                "eos_token": "</s>",
                "eos_token_id": None,
            }
        )
    )
    tokenizer = load(tmp_path)
    assert tokenizer.encode("ab", special_tokens=False) == [2]


def test_lean_inline_chat_template(tmp_path):
    _write_checkpoint(tmp_path)
    template = (
        "{% for message in messages %}"
        "{{ message['role'] }}: {{ message['content'] }}\n"
        "{% endfor %}"
    )
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": template})
    )
    tokenizer = load(tmp_path)
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": "hi"}])
    assert "user: hi" in rendered


def test_lean_chat_template_supplies_checkpoint_special_tokens(tmp_path):
    _write_checkpoint(tmp_path)
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "chat_template": "{{ bos_token }}{{ messages[0].content }}{{ eos_token }}",
                "bos_token": "<s>",
                "eos_token": {"content": "</s>"},
            }
        )
    )
    tokenizer = load(tmp_path)
    messages = [{"role": "user", "content": "hi"}]

    assert tokenizer.apply_chat_template(messages) == "<s>hi</s>"
    assert tokenizer.apply_chat_template(messages, bos_token="", eos_token="!") == "hi!"


@pytest.mark.parametrize("from_graph", [False, True])
def test_lean_chat_template_resolves_relative_file_from_checkpoint(
    tmp_path, monkeypatch, from_graph
):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    _write_checkpoint(checkpoint)
    (checkpoint / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "templates/prompt.jinja"})
    )
    (checkpoint / "templates").mkdir()
    (checkpoint / "templates" / "prompt.jinja").write_text("{{ messages[0].content }}!")

    monkeypatch.chdir(tmp_path)
    tokenizer = load("checkpoint/tokenizer.json" if from_graph else "checkpoint")
    somewhere_else = tmp_path / "other"
    (somewhere_else / "templates").mkdir(parents=True)
    (somewhere_else / "templates" / "prompt.jinja").write_text("wrong template")
    monkeypatch.chdir(somewhere_else)
    assert tokenizer.apply_chat_template([{"role": "user", "content": "hi"}]) == "hi!"


def test_inline_chat_template_reuses_compilation_with_live_context(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from tokenicer import chat_asset
    from tokenicer.lean import LeanTokenizer

    class TokenizerSubclass(LeanTokenizer):
        __hash__ = None

    compiled_sources = []
    compile_template = chat_asset.compile_chat_template

    def compile_counted(source):
        compiled_sources.append(source)
        return compile_template(source)

    monkeypatch.setattr(chat_asset, "compile_chat_template", compile_counted)
    source = "{{ bos_token }}inline-cache:{{ messages[0].content }}"
    tokenizer = TokenizerSubclass(None, {"chat_template": source, "bos_token": "<s>"})
    messages = [{"role": "user", "content": "hi"}]

    assert tokenizer.apply_chat_template(messages) == "<s>inline-cache:hi"
    assert tokenizer.apply_chat_template(messages, bos_token="!") == "!inline-cache:hi"
    tokenizer.config["bos_token"] = "?"
    assert tokenizer.apply_chat_template(messages) == "?inline-cache:hi"

    def render(prefix):
        return tokenizer.apply_chat_template(messages, bos_token=prefix)

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(render, ["A", "B", "C", "D"])) == [
            "Ainline-cache:hi",
            "Binline-cache:hi",
            "Cinline-cache:hi",
            "Dinline-cache:hi",
        ]
    assert compiled_sources == [source]
    tokenizer.config["chat_template"] = "updated:{{ messages[0].content }}"
    assert tokenizer.apply_chat_template(messages) == "updated:hi"
    assert compiled_sources == [source, tokenizer.config["chat_template"]]


def test_relative_chat_template_cache_detects_file_replacement(tmp_path, monkeypatch):
    from tokenicer import chat_asset

    _write_checkpoint(tmp_path)
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "cache-me.jinja", "bos_token": "<s>"})
    )
    template = tmp_path / "cache-me.jinja"
    template.write_text("{{ bos_token }}one:{{ messages[0].content }}")
    loaded_paths = []
    load_template = chat_asset.load_chat_template

    def load_counted(path):
        loaded_paths.append(path)
        return load_template(path)

    monkeypatch.setattr(chat_asset, "load_chat_template", load_counted)
    tokenizer = load(tmp_path)
    messages = [{"role": "user", "content": "hi"}]
    assert tokenizer.apply_chat_template(messages) == "<s>one:hi"
    assert tokenizer.apply_chat_template(messages, bos_token="!") == "!one:hi"
    assert len(loaded_paths) == 1

    replacement = tmp_path / "replacement.jinja"
    replacement.write_text("{{ bos_token }}two:{{ messages[0].content }}")
    replacement.replace(template)
    assert tokenizer.apply_chat_template(messages) == "<s>two:hi"
    assert len(loaded_paths) == 2

    template.unlink()
    with pytest.raises(FileNotFoundError, match="cache-me.jinja"):
        tokenizer.apply_chat_template(messages)


def test_missing_configured_chat_template_reports_file(tmp_path):
    (tmp_path / "vocab.txt").write_text("[UNK]\na\n")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "missing.jinja"})
    )
    tokenizer = load(tmp_path)
    with pytest.raises(FileNotFoundError, match="missing.jinja"):
        tokenizer.apply_chat_template([{"role": "user", "content": "a"}])


def test_render_chat_accepts_unhashable_compiler():
    from dataclasses import dataclass

    from tokenicer import render_chat
    from tokenicer.chat_asset import compile_chat_template

    @dataclass
    class Compiler:
        calls: int = 0

        def __call__(self, source):
            self.calls += 1
            return compile_chat_template(source)

    class Checkpoint:
        chat_template = "{{ messages[0].content }}"

        def apply_chat_template(self, messages, **kwargs):
            raise AssertionError("expected the compiler path")

    compiler = Compiler()
    messages = [{"role": "user", "content": "hello"}]
    assert render_chat(Checkpoint(), messages, compile=compiler) == "hello"
    assert compiler.calls == 1


def test_render_chat_preserves_custom_options_when_compiler_is_supplied():
    from tokenicer import render_chat
    from tokenicer.chat_asset import compile_chat_template

    class TokenizerWithChat:
        chat_template = "{{ label }}"

        def apply_chat_template(self, messages, **kwargs):
            return compile_chat_template(self.chat_template).render(messages, **kwargs)

    tokenizer = TokenizerWithChat()
    messages = [{"role": "user", "content": "hi"}]
    assert render_chat(tokenizer, messages, label="ABC") == "ABC"
    assert render_chat(tokenizer, messages, compile=compile_chat_template, label="ABC") == "ABC"


def test_encode_chat_renders_and_encodes(tmp_path):
    _write_checkpoint(tmp_path)
    template = "{% for message in messages %}{{ message['content'] }}{% endfor %}"
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": template})
    )
    tokenizer = load(tmp_path)
    from tokenicer import encode_chat

    conversation = [{"role": "user", "content": "ab"}]
    assert encode_chat(tokenizer, conversation, special_tokens=False) == (
        tokenizer.encode("ab", special_tokens=False)
    )


def test_load_chat_template_renders_a_local_file(tmp_path):
    from tokenicer import load_chat_template

    path = tmp_path / "chat_template.jinja"
    path.write_text(
        "{% for message in messages %}{{ message['content'] }}{% endfor %}"
        "{% if add_generation_prompt %}<assistant>{% endif %}",
        encoding="utf-8",
    )
    template = load_chat_template(path)
    assert template.render([{"role": "user", "content": "hi"}]) == "hi"
    assert template.render(
        [{"role": "user", "content": "hi"}], add_generation_prompt=True
    ) == "hi<assistant>"


@pytest.mark.parametrize(
    ("vocab_tokens", "merges", "texts"),
    [
        (
            ("a", "b", "c", "d", "bc", "ab", "abc"),
            [("b", "c"), ("a", "b"), ("ab", "c")],
            ["ab", "abc", "abcd"],
        ),
        (
            ("a", "b", "c", "d", "bc", "ab", "cd", "abcd"),
            [("b", "c"), ("a", "b"), ("c", "d"), ("ab", "cd")],
            ["abc", "abcd"],
        ),
        (
            ("a", "b", "c", "d", "bc", "ab", "abc", "bcd"),
            [("b", "c"), ("ab", "c"), ("bc", "d"), ("a", "bc"), ("a", "b")],
            ["abc", "abcd"],
        ),
    ],
)
@pytest.mark.parametrize("fallback", [False, True])
def test_bpe_uses_exact_declared_merge_pairs(
    tmp_path, monkeypatch, vocab_tokens, merges, texts, fallback
):
    from tokenizers import Regex

    if fallback:
        monkeypatch.setattr("tokenicer.engines.tiktoken.native", lambda config: None)
    vocab = {token: i for i, token in enumerate(vocab_tokens)}
    reference = Tokenizer(models.BPE(vocab, merges))
    reference.pre_tokenizer = pre_tokenizers.Split(Regex(r"\S+"), behavior="isolated")
    reference.decoder = decoders.ByteLevel()
    reference.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load(tmp_path)
    expected = [reference.encode(text).ids for text in texts]
    assert [tokenizer.encode(text) for text in texts] == expected
    assert tokenizer(texts)["input_ids"] == expected


@pytest.mark.parametrize("individual_digits", [True, False])
def test_bpe_digits_before_bytelevel_matches_checkpoint(tmp_path, individual_digits):
    tokens = ("Ġ", "ĠĠ", "ĠĊ", "Ċ", "1", "2", "12", "a")
    vocab = {token: index for index, token in enumerate(tokens)}
    reference = Tokenizer(models.BPE(vocab, [("Ġ", "Ġ"), ("Ġ", "Ċ"), ("1", "2")]))
    reference.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Digits(individual_digits=individual_digits),
            pre_tokenizers.ByteLevel(add_prefix_space=False),
        ]
    )
    reference.decoder = decoders.ByteLevel()
    reference.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load(tmp_path)
    texts = ["  12", " \n1", "a  12", "a12", "", "  "]
    expected = [reference.encode(text).ids for text in texts]
    assert [tokenizer.encode(text) for text in texts] == expected
    assert tokenizer(texts)["input_ids"] == expected
    assert [tokenizer.decode(ids) for ids in expected] == [
        reference.decode(ids) for ids in expected
    ]


def test_flattenable_bpe_pairs_keep_lean_engine(tmp_path):
    from tokenizers import Regex

    from tokenicer.engines.tiktoken import Encoding

    vocab = {token: i for i, token in enumerate(("a", "b", "c", "d", "bc", "ab", "abc"))}
    reference = Tokenizer(models.BPE(vocab, [("b", "c"), ("a", "b"), ("a", "bc")]))
    reference.pre_tokenizer = pre_tokenizers.Split(Regex(r"\S+"), behavior="isolated")
    reference.decoder = decoders.ByteLevel()
    reference.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load(tmp_path)
    assert isinstance(tokenizer._backend, Encoding)
    for text in ("abc", "abcd", "ababcd", "abcbca"):
        assert tokenizer.encode(text) == reference.encode(text).ids


def test_byte_pair_replay_preserves_leftmost_ties_and_final_pair():
    from tokenicer.engines._kernels import _byte_pair_merge_small

    ranks = {
        b"a": 0,
        b"b": 1,
        b"c": 2,
        b"d": 3,
        b"ab": 4,
        b"bc": 4,
        b"cd": 5,
        b"abc": 6,
        b"abcd": 7,
    }
    ids = {token: index + 100 for index, token in enumerate(ranks)}
    assert _byte_pair_merge_small(b"abcd", ranks, minimum_parts=3, output_ids=ids) == [
        ids[b"ab"],
        ids[b"c"],
        ids[b"d"],
    ]
    assert _byte_pair_merge_small(b"abcd", ranks, minimum_parts=2, output_ids=ids) == [
        ids[b"ab"],
        ids[b"cd"],
    ]
    assert _byte_pair_merge_small(b"abcd", ranks, output_ids=ids) == [ids[b"abcd"]]


def test_bpe_branching_graphs_match_serialized_reference(tmp_path):
    from itertools import product
    from random import Random

    from tokenizers import Regex

    random = Random(191)
    alphabet = "abcd"
    texts = ["".join(chars) for size in range(1, 6) for chars in product(alphabet, repeat=size)]
    path = tmp_path / "tokenizer.json"
    for _ in range(8):
        tokens = list(alphabet)
        merges = []
        while len(merges) < 12:
            left, right = random.choices(tokens, k=2)
            if len(left + right) > 8 or (left, right) in merges:
                continue
            merges.append((left, right))
            if left + right not in tokens:
                tokens.append(left + right)
        reference = Tokenizer(models.BPE({token: i for i, token in enumerate(tokens)}, merges))
        reference.pre_tokenizer = pre_tokenizers.Split(Regex(r"\S+"), behavior="isolated")
        reference.decoder = decoders.ByteLevel()
        reference.save(str(path))

        tokenizer = load(path)
        expected = [entry.ids for entry in reference.encode_batch(texts)]
        assert tokenizer(texts)["input_ids"] == expected


@pytest.mark.parametrize("fallback", [False, True])
def test_bpe_vocab_entry_without_merge_is_decode_only(tmp_path, monkeypatch, fallback):
    if fallback:
        monkeypatch.setattr("tokenicer.engines.tiktoken.native", lambda config: None)

    vocab = {"a": 0, "b": 1, "Ġ": 2, "Ġa": 3, "ab": 4}
    reference = Tokenizer(models.BPE(vocab, [("Ġ", "a")]))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.decoder = decoders.ByteLevel()
    reference.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load(tmp_path)
    for text in ("ab", "aba", " ab", "a ab"):
        assert tokenizer.encode(text) == reference.encode(text).ids
    assert tokenizer.decode([3, 4]) == reference.decode([3, 4])


def test_lean_ignores_merge_missing_from_vocabulary(tmp_path):
    graph = {
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": ["a b"]},
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"Regex": r"\S+|\s+"},
            "behavior": "Isolated",
        },
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(graph))
    (tmp_path / "tokenizer_config.json").write_text("{}")
    tokenizer = load(tmp_path)
    assert tokenizer.encode("ab", special_tokens=False) == [0, 1]


@pytest.mark.parametrize(
    ("tokens", "skip_special_tokens"),
    [
        (["[CLS]", "play", "##ing", "<extra>"], False),
        (["[CLS]", "play", "##ing", "<extra>"], True),
        (["##ing"], False),
        (["[CLS]", "##ing"], True),
        (["play", "##ing"], False),
    ],
)
def test_wordpiece_decode_matches_serialized_graph(
    tmp_path, tokens, skip_special_tokens
):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    vocab = {"[UNK]": 0, "[CLS]": 1, "play": 2, "##ing": 3}
    reference = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    reference.decoder = decoders.WordPiece()
    reference.add_special_tokens(["[CLS]", "<extra>"])

    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    tokenizer = load(path)
    ids = [reference.token_to_id(token) for token in tokens]

    assert tokenizer.decode(ids, skip_special_tokens=skip_special_tokens) == (
        reference.decode(ids, skip_special_tokens=skip_special_tokens)
    )


def test_wordpiece_long_word_uses_longest_compatible_continuation():
    from tokenicer.engines.wordpiece import WordPieceProcessor

    vocab = {"[UNK]": 0, "a": 1, "##aa": 2, "##a": 3}
    reference = Tokenizer(models.WordPiece(vocab, max_input_chars_per_word=4000))
    processor = WordPieceProcessor(vocab, max_input_chars_per_word=4000)

    word = "a" * 3200
    assert (
        processor.encode(word) == reference.encode(word).ids == [1] + [2] * 1599 + [3]
    )


@pytest.mark.parametrize("cleanup", [False, True])
def test_wordpiece_decode_matches_reference_cleanup(cleanup):
    from tokenicer.engines.wordpiece import WordPieceProcessor

    vocab = {
        token: index
        for index, token in enumerate(
            (
                "[UNK]",
                "i",
                "don",
                "'",
                "t",
                "n't",
                "do",
                "'s",
                "##m",
                "do not",
                "l ' art",
                ".",
            )
        )
    }
    reference = Tokenizer(models.WordPiece(vocab))
    reference.decoder = decoders.WordPiece(cleanup=cleanup)
    processor = WordPieceProcessor(vocab, cleanup=cleanup)

    for tokens, cleaned, uncleaned in (
        (("i", "do", "n't"), "i don't", "i do n't"),
        (("i", "'s"), "i's", "i 's"),
        (("i", "don", "'", "t"), "i don ' t", "i don ' t"),
        (("i", "'", "##m"), "i 'm", "i 'm"),
        (("i", "do not"), "i don't", "i do not"),
        (("i", "l ' art"), "i l'art", "i l ' art"),
        (("i", "."), "i.", "i ."),
        (("##m",), "##m", "##m"),
    ):
        ids = [vocab[token] for token in tokens]
        assert (
            processor.decode(ids)
            == reference.decode(ids)
            == (cleaned if cleanup else uncleaned)
        )


def test_encode_single_token_returns_emitted_id():
    from tokenicer.engines.tiktoken import Encoding

    encoding = Encoding(
        "mapped",
        pat_str=r"\S+",
        mergeable_ranks={b"a": 0, b"b": 1, b"ab": 2},
        token_ids={b"a": 10, b"b": 11, b"ab": 12, b"ba": 13},
        special_tokens={},
    )
    assert encoding.encode_single_token("ab") == 12
    assert encoding.encode_single_piece("ab") == [12]
    assert encoding.encode_single_token("ba") == 13
    assert encoding.encode_single_piece("ba") == [11, 10]
    assert encoding.token_byte_values() == [b"a", b"ab", b"b", b"ba"]


def test_nested_character_class_is_flattened():
    from tokenicer.engines.tiktoken import _flatten_nested_classes

    assert _flatten_nested_classes(r" ?[^(\s|[.,!?])]+") == r" ?[^(\s|.,!?)]+"


@pytest.mark.parametrize("behavior", ["isolated", "removed"])
@pytest.mark.parametrize("fallback", [False, True])
def test_bpe_split_whitespace_preserves_unmatched_text(
    tmp_path, monkeypatch, behavior, fallback
):
    from tokenizers import Regex

    if fallback:
        monkeypatch.setattr("tokenicer.engines.tiktoken.native", lambda config: None)
    vocab = {"a": 0, "b": 1, "ab": 2, " ": 3, "\t": 4, "\n": 5}
    reference = Tokenizer(models.BPE(vocab, [("a", "b")]))
    reference.pre_tokenizer = pre_tokenizers.Split(Regex(r"\s+"), behavior=behavior)
    reference.decoder = decoders.ByteLevel()
    reference.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load(tmp_path)
    texts = ["a b", "ab", "\na \tb ", "", " \t\n"]
    expected = [reference.encode(text).ids for text in texts]
    assert [tokenizer.encode(text) for text in texts] == expected
    assert tokenizer(texts)["input_ids"] == expected
    encoder = pickle.loads(pickle.dumps(tokenizer._backend))
    assert encoder.encode_ordinary_batch(texts, threads=2) == expected


def test_split_isolated_emits_the_gaps():
    from tokenicer.engines.tiktoken import Encoding

    encoding = Encoding(
        "split",
        pat_str=r"[a-z]+",
        mergeable_ranks={b"a": 0, b"b": 1, b",": 2, b" ": 3},
        special_tokens={},
        split_mode="isolated",
    )
    assert encoding.encode_ordinary("a, b") == [0, 2, 3, 1]


@pytest.mark.parametrize(
    "filename",
    [
        "tokenizer.model",
        "spiece.model",
        "sentencepiece.bpe.model",
        "sentencepiece.model",
        "spm.model",
    ],
)
@pytest.mark.parametrize("model_type", [1, 2], ids=["unigram", "bpe"])
def test_load_sentencepiece_only_directory(tmp_path, filename, model_type):
    from tokenicer.engines.sentencepiece_model_pb2 import NORMAL, UNKNOWN, ModelProto

    proto = ModelProto()
    proto.trainer_spec.model_type = model_type
    proto.pieces.add(piece="<unk>", type=UNKNOWN)
    proto.pieces.add(piece="x", type=NORMAL)
    proto.normalizer_spec.add_dummy_prefix = False
    (tmp_path / filename).write_bytes(proto.SerializeToString())

    tokenizer = load(tmp_path)
    assert tokenizer.encode("x") == [1]
    assert tokenizer.decode([1]) == "x"


def _write_sentencepiece_model(path, tokens):
    from tokenicer.engines.sentencepiece_model_pb2 import NORMAL, UNKNOWN, ModelProto

    proto = ModelProto()
    proto.pieces.add(piece="<unk>", type=UNKNOWN)
    for token in tokens:
        proto.pieces.add(piece=token, type=NORMAL)
    proto.normalizer_spec.add_dummy_prefix = False
    path.write_bytes(proto.SerializeToString())


def test_empty_graph_does_not_fall_back_to_sibling_model(tmp_path):
    _write_sentencepiece_model(tmp_path / "spiece.model", ["a"])
    assert load(tmp_path).encode("a") == [1]

    graph_path = tmp_path / "tokenizer.json"
    graph_path.write_text("{}", encoding="utf-8")
    for path in (tmp_path, graph_path):
        with pytest.raises(ValueError) as error:
            load(path)
        assert str(graph_path) in str(error.value)
        assert "model" in str(error.value).lower()


@pytest.mark.parametrize(
    "tokenizer_class", ["BertTokenizer", "BertTokenizerFast", None]
)
def test_mixed_bert_and_sentencepiece_assets_match_declared_class(
    tmp_path, tokenizer_class
):
    from tokenizers import BertWordPieceTokenizer

    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("[UNK]\n[CLS]\n[SEP]\n[PAD]\n[MASK]\na\n", encoding="utf-8")
    _write_sentencepiece_model(tmp_path / "spiece.model", ["a"])
    if tokenizer_class is not None:
        (tmp_path / "tokenizer_config.json").write_text(
            json.dumps({"tokenizer_class": tokenizer_class}), encoding="utf-8"
        )
    reference = BertWordPieceTokenizer(str(vocab_file))
    expected = reference.encode("a").ids if tokenizer_class else [1]
    assert load(tmp_path).encode("a") == expected


@pytest.mark.parametrize("has_model", [False, True])
def test_load_unigram_graph_with_or_without_sibling_model(tmp_path, has_model):
    reference = Tokenizer(models.Unigram([("<unk>", 0.0), ("x", -1.0)], unk_id=0))
    graph = tmp_path / "tokenizer.json"
    reference.save(str(graph))
    if has_model:
        _write_sentencepiece_model(tmp_path / "tokenizer.model", ["x"])

    expected = reference.encode("x").ids
    assert load(graph).encode("x") == load(tmp_path).encode("x") == expected


def test_saved_unigram_takes_precedence_over_matching_model(tmp_path):
    from tokenicer.engines.sentencepiece_model_pb2 import NORMAL, UNKNOWN, ModelProto

    proto = ModelProto()
    proto.pieces.add(piece="<unk>", type=UNKNOWN)
    for token, score in (("a", -1.0), ("b", -1.0), ("ab", -10.0)):
        proto.pieces.add(piece=token, type=NORMAL, score=score)
    proto.normalizer_spec.add_dummy_prefix = False
    (tmp_path / "tokenizer.model").write_bytes(proto.SerializeToString())
    reference = Tokenizer(
        models.Unigram(
            [("<unk>", 0.0), ("a", -10.0), ("b", -10.0), ("ab", -1.0)], unk_id=0
        )
    )
    reference.normalizer = normalizers.Lowercase()
    graph = tmp_path / "tokenizer.json"
    reference.save(str(graph))

    for path in (tmp_path, graph):
        tokenizer = load(path)
        for text in ("ab", "AB", "a?b"):
            ids = reference.encode(text).ids
            assert tokenizer.encode(text) == ids
            assert tokenizer.decode(ids) == reference.decode(ids)


def test_saved_bpe_takes_precedence_over_matching_model(tmp_path):
    _write_sentencepiece_model(tmp_path / "tokenizer.model", ["a"])
    reference = Tokenizer(models.BPE({"<unk>": 0, "a": 1}, [], unk_token="<unk>"))
    reference.normalizer = normalizers.Lowercase()
    graph = tmp_path / "tokenizer.json"
    reference.save(str(graph))

    for path in (tmp_path, graph):
        assert load(path).encode("A") == reference.encode("A").ids == [1]


@pytest.mark.parametrize("declared_merges", [True, False])
def test_versionless_bpe_graph_respects_declared_merges(tmp_path, declared_merges):
    from tokenicer.engines.sentencepiece_model_pb2 import NORMAL, UNKNOWN, ModelProto

    reference = Tokenizer(
        models.BPE({"<unk>": 0, "a": 1, "b": 2, "ab": 3}, [], unk_token="<unk>")
    )
    graph = json.loads(reference.to_str())
    del graph["version"]
    if not declared_merges:
        del graph["model"]["merges"]
    graph_path = tmp_path / "tokenizer.json"
    graph_path.write_text(json.dumps(graph), encoding="utf-8")

    proto = ModelProto()
    proto.trainer_spec.model_type = 2
    proto.pieces.add(piece="<unk>", type=UNKNOWN)
    for token in ("b", "a", "ab"):
        proto.pieces.add(piece=token, type=NORMAL)
    proto.normalizer_spec.add_dummy_prefix = False
    (tmp_path / "spiece.model").write_bytes(proto.SerializeToString())

    ids = reference.encode("ab").ids if declared_merges else [3]
    for path in (tmp_path, graph_path):
        tokenizer = load(path)
        assert tokenizer.encode("ab") == ids
        if declared_merges:
            assert tokenizer.decode(ids) == reference.decode(ids)


def test_saved_unigram_preserves_unknown_token(tmp_path):
    _write_sentencepiece_model(tmp_path / "tokenizer.model", ["x"])
    reference = Tokenizer(models.Unigram([("x", -1.0), ("<unk>", 0.0)], unk_id=1))
    reference.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load(tmp_path)
    assert tokenizer.encode("x?x") == [0, 1, 0]
    assert tokenizer.decode([0, 1, 0]) == reference.decode([0, 1, 0])


def test_mismatched_sentencepiece_vocabulary_uses_saved_graph(tmp_path):
    _write_sentencepiece_model(tmp_path / "tokenizer.model", ["x", "y"])
    reference = Tokenizer(
        models.Unigram([("<unk>", 0.0), ("q", -1.0), ("x", -2.0)], unk_id=0)
    )
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)

    for text in ("y", "x", "q"):
        ids = reference.encode(text).ids
        assert tokenizer.encode(text) == ids
        assert tokenizer.decode(ids) == reference.decode(ids)


def test_wordpiece_graph_takes_precedence_over_sibling_sentencepiece(tmp_path):
    _write_sentencepiece_model(tmp_path / "tokenizer.model", ["x"])
    reference = Tokenizer(models.WordPiece({"[UNK]": 0, "X": 1}))
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    reference.decoder = decoders.WordPiece()
    reference.save(str(tmp_path / "tokenizer.json"))

    assert load(tmp_path).encode("X") == reference.encode("X").ids


def test_sentencepiece_reconstruction_respects_saved_metaspace_normalizer(tmp_path):
    reference = Tokenizer(
        models.BPE(
            {"<unk>": 0, "a": 1, "▁": 2, "▁a": 3}, [("▁", "a")], unk_token="<unk>"
        )
    )
    reference.normalizer = normalizers.Lowercase()
    reference.pre_tokenizer = pre_tokenizers.Metaspace()
    reference.decoder = decoders.Metaspace()
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)

    assert tokenizer.encode("A") == reference.encode("A").ids


def test_saved_decoder_free_metaspace_bpe_preserves_piece_text(tmp_path):
    reference = Tokenizer(
        models.BPE(
            {"<unk>": 0, "a": 1, "▁": 2, "▁a": 3}, [("▁", "a")], unk_token="<unk>"
        )
    )
    reference.normalizer = normalizers.Sequence(
        [normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")]
    )
    graph_path = tmp_path / "tokenizer.json"
    reference.save(str(graph_path))

    for path in (tmp_path, graph_path):
        tokenizer = load(path)
        for text in ("a", "a a", " a", "▁a", "\ta"):
            ids = reference.encode(text).ids
            assert tokenizer.encode(text) == ids
            assert tokenizer.decode(ids) == reference.decode(ids)


def test_sentencepiece_bpe_from_tokenizer_json(tmp_path):
    graph = {
        "model": {
            "type": "BPE",
            "byte_fallback": False,
            "unk_token": "<unk>",
            "vocab": {
                "<unk>": 0,
                "\u2581": 1,
                "a": 2,
                "b": 3,
                "\u2581a": 4,
                "\u2581b": 5,
            },
            "merges": ["\u2581 a", "\u2581 b"],
        },
        "normalizer": {
            "type": "Sequence",
            "normalizers": [
                {"type": "Prepend", "prepend": "\u2581"},
                {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
            ],
        },
        "added_tokens": [{"id": 0, "content": "<unk>", "special": True}],
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(graph))
    (tmp_path / "tokenizer_config.json").write_text("{}")
    tokenizer = load(tmp_path)
    assert tokenizer.encode("a b", special_tokens=False) == [4, 5]
    assert tokenizer.decode([4, 5]) == "a b"


def test_bpe_graph_without_decoder_preserves_space_join(tmp_path):
    reference = Tokenizer(models.BPE({"a": 0, "b": 1}, []))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.save(str(tmp_path / "tokenizer.json"))

    assert load(tmp_path).decode([0, 1]) == reference.decode([0, 1]) == "a b"


@pytest.mark.parametrize(
    ("normalizer", "text"),
    [
        (normalizers.Lowercase(), "ΟΣ"),
        (normalizers.BertNormalizer(), "É漢"),
        (normalizers.NFC(), "\U000105d2\u0307"),
    ],
)
def test_bpe_unicode_normalizer_matches_saved_graph(tmp_path, normalizer, text):
    from tokenicer.lean import _BYTE_ENCODER

    reference = Tokenizer(
        models.BPE({char: byte for byte, char in _BYTE_ENCODER.items()}, [])
    )
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.decoder = decoders.ByteLevel()
    reference.normalizer = normalizer
    reference.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load(tmp_path)
    expected = reference.encode(text).ids
    assert tokenizer.encode(text) == expected
    assert tokenizer([text])["input_ids"] == [expected]


@pytest.mark.parametrize(
    ("left", "right"), [(True, True), (True, False), (False, True), (False, False)]
)
def test_strip_normalizer_respects_checkpoint_flags(tmp_path, left, right):
    reference = Tokenizer(models.BPE({"a": 0, "Ġ": 1}, []))
    reference.normalizer = normalizers.Strip(left=left, right=right)
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load(tmp_path)
    texts = ["  a  ", "a", "   ", ""]
    expected = [reference.encode(text).ids for text in texts]
    assert [tokenizer.encode(text) for text in texts] == expected
    assert tokenizer(texts)["input_ids"] == expected


@pytest.mark.parametrize(
    ("normalizer", "texts"),
    [
        (normalizers.Strip(), ["\x1ca\x1c", " a ", "\x85a\x85"]),
        (normalizers.Prepend("X"), ["", "ab"]),
        (
            normalizers.Sequence([normalizers.Strip(), normalizers.Prepend("X")]),
            ["  ", " a "],
        ),
        (normalizers.Replace(Regex("([ab])"), r"\1X"), ["ab", " c "]),
    ],
)
def test_lean_bpe_preserves_normalizer_semantics(tmp_path, normalizer, texts):
    from tokenicer.lean import _BYTE_ENCODER

    vocab = {char: byte for byte, char in _BYTE_ENCODER.items()}
    reference = Tokenizer(models.BPE(vocab, []))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.decoder = decoders.ByteLevel()
    reference.normalizer = normalizer
    reference.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load(tmp_path)
    for text in texts:
        assert tokenizer.encode(text) == reference.encode(text).ids


@pytest.mark.parametrize(
    ("options", "extra_vocab", "merges", "texts"),
    [
        ({"dropout": 1.0}, {"ab": 256}, [("a", "b")], ["ab", "abab"]),
        ({"continuing_subword_prefix": "##"}, {"##b": 256}, [], ["ab", "b"]),
        ({"end_of_word_suffix": "</w>"}, {"b</w>": 256}, [], ["ab", "b"]),
    ],
)
def test_saved_bpe_model_options_preserve_ids(tmp_path, options, extra_vocab, merges, texts):
    from tokenicer.lean import _BYTE_ENCODER

    vocab = {char: byte for byte, char in _BYTE_ENCODER.items()} | extra_vocab
    reference = Tokenizer(models.BPE(vocab, merges, **options))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.decoder = decoders.ByteLevel()
    reference.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load(tmp_path)
    for text in texts:
        assert tokenizer.encode(text) == reference.encode(text).ids


def test_partial_bytelevel_bpe_skips_missing_symbols(tmp_path):
    reference = Tokenizer(models.BPE({"a": 0, "b": 1}, []))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.decoder = decoders.ByteLevel()
    reference.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load(tmp_path)
    texts = ["a🙂b", "ab x", "🙂", "ab"]
    assert tokenizer(texts)["input_ids"] == [row.ids for row in reference.encode_batch(texts)]


@pytest.mark.parametrize("jit", [False, True])
def test_versionless_standalone_split_bpe_retries_missing_symbols(
    tmp_path, monkeypatch, jit
):
    from tokenicer.engines import tiktoken
    from tokenicer.engines.config import EngineConfig

    if not jit:
        native = tiktoken.native
        kernels = tiktoken.kernels
        monkeypatch.setattr(
            tiktoken, "native", lambda config: native(EngineConfig(jit=False))
        )
        monkeypatch.setattr(
            tiktoken, "kernels", lambda config: kernels(EngineConfig(jit=False))
        )

    reference = Tokenizer(models.BPE({"a": 0, "b": 1, "ab": 2}, [("a", "b")]))
    reference.pre_tokenizer = pre_tokenizers.Split(Regex(r".+"), behavior="isolated")
    reference.decoder = decoders.ByteLevel()
    graph = json.loads(reference.to_str())
    graph.pop("version")
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(graph), encoding="utf-8")
    reference = Tokenizer.from_file(str(path))

    tokenizer = load(path)

    def unexpected_saved_encode(*args):
        pytest.fail("known symbols should use the lean path")

    known = ["ab", "", "ab"]
    with monkeypatch.context() as isolated:
        isolated.setattr(
            "tokenicer.lean._UnicodeContent.encode", unexpected_saved_encode
        )
        assert tokenizer(known)["input_ids"] == [
            row.ids for row in reference.encode_batch(known)
        ]

    texts = ["ab", "axb", "aβb", "a\u0301b", "猫", "😀", ""]
    expected = [row.ids for row in reference.encode_batch(texts)]
    assert tokenizer(texts)["input_ids"] == expected
    assert [tokenizer.encode(text) for text in texts] == expected
    assert pickle.loads(pickle.dumps(tokenizer))(texts)["input_ids"] == expected


def test_standalone_split_bpe_preserves_unicode_model_tokens(tmp_path):
    reference = Tokenizer(models.BPE({"é": 0}, []))
    reference.pre_tokenizer = pre_tokenizers.Split(Regex(r"\S+"), behavior="isolated")
    reference.decoder = decoders.ByteLevel()
    reference.save(str(tmp_path / "tokenizer.json"))

    assert load(tmp_path).encode("é") == reference.encode("é").ids


def test_regex_replace_normalizer(tmp_path):
    graph = {
        "model": {
            "type": "BPE",
            "vocab": {"a": 0, "b": 1, "x": 2},
            "merges": [],
        },
        "normalizer": {
            "type": "Replace",
            "pattern": {"Regex": "a+"},
            "content": "x",
        },
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"Regex": r"\S+|\s+"},
            "behavior": "Isolated",
        },
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(graph))
    (tmp_path / "tokenizer_config.json").write_text("{}")
    tokenizer = load(tmp_path)
    assert tokenizer.encode("aaab", special_tokens=False) == [2, 1]


def test_legacy_qwen_assets_keep_checkpoint_facade(tmp_path):
    (tmp_path / "vocab.json").write_text(
        json.dumps({"a": 0, "Ġ": 1, "<|endoftext|>": 2})
    )
    (tmp_path / "merges.txt").write_text("#version: 0.2\n")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({
            "tokenizer_class": "DreamTokenizer",
            "added_tokens_decoder": {"2": {"content": "<|endoftext|>", "special": True}},
            "eos_token": "<|endoftext|>",
            "pad_token": "<|endoftext|>",
            "chat_template": "{{ messages[0].content }}",
        })
    )
    tokenizer = load(tmp_path)
    assert tokenizer.encode("a") == [0]
    assert tokenizer(["a", "aa"], padding=True)["input_ids"] == [[0, 2], [0, 0]]
    assert tokenizer.decode([2, 0], skip_special_tokens=True) == "a"
    assert tokenizer.apply_chat_template([{"role": "user", "content": "a"}]) == "a"


@pytest.mark.parametrize("tokenizer_class", ["Qwen2Tokenizer", "Qwen2TokenizerFast"])
def test_legacy_qwen_named_tokens_need_no_empty_declaration_map(
    tmp_path, tokenizer_class
):
    vocab = {"a": 0, "b": 1, "ab": 2, "<|endoftext|>": 3}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (tmp_path / "merges.txt").write_text("#version: 0.2\na b\n", encoding="utf-8")
    config = {
        "tokenizer_class": tokenizer_class,
        "eos_token": "<|endoftext|>",
        "unk_token": "<|endoftext|>",
        "pad_token": "<|endoftext|>",
    }
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )
    reference = Tokenizer(models.BPE(vocab, [("a", "b")]))
    reference.add_special_tokens(["<|endoftext|>"])
    tokenizer = load(tmp_path)
    ids = reference.encode("ab<|endoftext|>").ids
    assert tokenizer.encode("ab<|endoftext|>") == ids == [2, 3]
    assert tokenizer.decode(ids, skip_special_tokens=True) == "ab"
    assert tokenizer(["a", "ab b"], padding=True)["input_ids"] == [[0, 3], [2, 1]]

    (tmp_path / "added_tokens.json").write_text('{"<tag>": 4}', encoding="utf-8")
    with pytest.raises(ValueError, match="added_tokens_decoder"):
        load(tmp_path)


@pytest.mark.parametrize(
    ("tokenizer_class", "save_graph", "expected"),
    [
        ("LlamaTokenizer", False, [2]),
        ("Qwen2TokenizerFast", False, [0]),
        ("Qwen2TokenizerFast", True, [1]),
    ],
)
def test_legacy_bpe_and_sentencepiece_asset_selection(
    tmp_path, tokenizer_class, save_graph, expected
):
    from tokenicer import SentencePieceProcessor

    model = tmp_path / "spiece.model"
    _write_sentencepiece_model(model, ["b", "a"])
    assert SentencePieceProcessor(model_file=model).encode("a") == [2]
    (tmp_path / "vocab.json").write_text('{"a": 0}')
    (tmp_path / "merges.txt").write_text("#version: 0.2\n")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": tokenizer_class, "added_tokens_decoder": {}})
    )

    if save_graph:
        path = tmp_path / "tokenizer.json"
        reference = Tokenizer(models.WordLevel({"<unk>": 0, "a": 1}, unk_token="<unk>"))
        reference.save(str(path))
        assert reference.encode("a").ids == load(path).encode("a") == expected
    assert load(tmp_path).encode("a") == expected


@pytest.mark.parametrize("literal_id", [501, 507])
def test_saved_bytelevel_bpe_keeps_vocabulary_ids_with_the_same_bytes(
    tmp_path, literal_id
):
    from tokenicer.lean import _bytes_to_unicode

    alphabet = _bytes_to_unicode()
    text = "猫"
    piece = "".join(alphabet[byte] for byte in text.encode())
    vocab = {char: byte * 2 for byte, char in alphabet.items()}
    vocab.update({text: literal_id, piece[:2]: 503, piece: 505})
    reference = Tokenizer(
        models.BPE(vocab, [(piece[0], piece[1]), (piece[:2], piece[2])])
    )
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    reference.decoder = decoders.ByteLevel()
    reference.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load(tmp_path)
    assert tokenizer.encode(text) == reference.encode(text).ids
    for ids in ([literal_id], [505], [literal_id, 505]):
        assert tokenizer.decode(ids) == reference.decode(ids)


@pytest.mark.parametrize("fallback", [False, True])
def test_saved_bytelevel_bpe_decode_skips_gaps(tmp_path, monkeypatch, fallback):
    from tokenicer.engines.tiktoken import Encoding
    from tokenicer.lean import _bytes_to_unicode

    if fallback:
        monkeypatch.setattr("tokenicer.engines.tiktoken.native", lambda config: None)
    vocab = {char: byte * 2 + 1 for byte, char in _bytes_to_unicode().items()}
    reference = Tokenizer(models.BPE(vocab, []))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    reference.decoder = decoders.ByteLevel()
    reference.add_special_tokens(["<pad>"])
    reference.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load(tmp_path)
    assert isinstance(tokenizer._backend, Encoding)
    pad_id = reference.token_to_id("<pad>")
    for row in ([391, 6, 339], [2, 4], [pad_id, 391, 6, 339, 2]):
        for skip in (False, True):
            expected = reference.decode(row, skip_special_tokens=skip)
            assert tokenizer.decode(row, skip_special_tokens=skip) == expected
            assert tokenizer.decode(iter(row), skip_special_tokens=skip) == expected
    with pytest.raises(KeyError):
        tokenizer._backend.decode([6])


def test_saved_bytelevel_bpe_decodes_added_token_that_shares_model_id(tmp_path):
    from tokenicer.lean import _bytes_to_unicode

    vocab = {char: byte * 2 for byte, char in _bytes_to_unicode().items()}
    reference = Tokenizer(models.BPE(vocab, []))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    reference.decoder = decoders.ByteLevel()
    reference.add_special_tokens(["<pad>"])
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    reference = Tokenizer.from_file(str(path))
    tokenizer = load(path)

    added_id = reference.token_to_id("<pad>")
    assert added_id in vocab.values()
    assert tokenizer.encode("<pad>") == reference.encode("<pad>").ids
    for skip in (False, True):
        ids = [vocab["a"], added_id, vocab["b"]]
        assert tokenizer.decode(ids, skip_special_tokens=skip) == reference.decode(
            ids, skip_special_tokens=skip
        )


@pytest.mark.parametrize("versioned", [False, True])
@pytest.mark.parametrize("special", ["<Ġx>", "<é>", "<你好>", "<s>"])
def test_saved_bytelevel_bpe_decodes_added_special_pieces(
    tmp_path, special, versioned
):
    from tokenicer.lean import _BYTE_ENCODER

    vocab = {char: byte for byte, char in _BYTE_ENCODER.items()}
    reference = Tokenizer(models.BPE(vocab, []))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.decoder = decoders.ByteLevel()
    reference.add_special_tokens([special])
    path = tmp_path / "tokenizer.json"
    graph = json.loads(reference.to_str())
    if not versioned:
        graph.pop("version")
    path.write_text(json.dumps(graph), encoding="utf-8")
    reference = Tokenizer.from_file(str(path))

    tokenizer = load(path)
    text = f"a {special} b"
    ids = reference.encode(text).ids
    assert tokenizer.encode(text) == ids
    for loaded in (tokenizer, pickle.loads(pickle.dumps(tokenizer))):
        for skip_specials in (True, False):
            assert loaded.decode(ids, skip_special_tokens=skip_specials) == (
                reference.decode(ids, skip_special_tokens=skip_specials)
            )


@pytest.mark.parametrize(
    ("raw", "normalized"),
    [("<a>", "<a>b"), ("<raw>", "x<raw>"), ("<b>", "x<b>猫")],
)
def test_saved_bytelevel_bpe_matches_raw_specials_first(tmp_path, raw, normalized):
    from tokenicer.lean import _bytes_to_unicode

    vocab = {char: byte for byte, char in _bytes_to_unicode().items()}
    reference = Tokenizer(models.BPE(vocab, []))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    reference.decoder = decoders.ByteLevel()
    reference.add_special_tokens(
        [
            AddedToken(raw, special=True, normalized=False),
            AddedToken(normalized, special=True, normalized=True),
        ]
    )
    reference.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load(tmp_path)
    texts = [normalized, f" {normalized} é ", f"{raw}{normalized}", "", "中文"]
    expected = [row.ids for row in reference.encode_batch(texts)]
    assert [tokenizer.encode(text, special_tokens=False) for text in texts] == expected
    assert tokenizer(texts)["input_ids"] == expected
    for ids in expected:
        assert tokenizer.decode(ids) == reference.decode(ids, skip_special_tokens=False)
        assert tokenizer.decode(ids, skip_special_tokens=True) == reference.decode(ids)

    for side in ("left", "right"):
        reference.enable_truncation(2, direction=side)
        (tmp_path / "tokenizer_config.json").write_text(
            json.dumps({"truncation_side": side})
        )
        assert load(tmp_path)(texts, truncation=True, max_length=2)["input_ids"] == [
            row.ids for row in reference.encode_batch(texts)
        ]


@pytest.mark.parametrize("versioned", [False, True])
@pytest.mark.parametrize("configured_role", [False, True])
def test_serialized_bpe_decode_uses_saved_normalized_special_filter(
    tmp_path, versioned, configured_role
):
    from tokenicer.lean import _bytes_to_unicode

    vocab = {char: byte for byte, char in _bytes_to_unicode().items()}
    reference = Tokenizer(models.BPE(vocab, []))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.normalizer = normalizers.Lowercase()
    reference.decoder = decoders.Sequence(
        [decoders.ByteLevel(), decoders.Replace("é", "ê")]
    )
    reference.add_special_tokens(
        [AddedToken("<A>", normalized=True, special=True), "<raw>"]
    )
    graph = json.loads(reference.to_str())
    if not versioned:
        graph.pop("version")
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(graph), encoding="utf-8")
    reference = Tokenizer.from_file(str(path))
    normalized_id = reference.token_to_id("<A>")
    if configured_role:
        (tmp_path / "tokenizer_config.json").write_text(
            json.dumps({"bos_token_id": normalized_id}), encoding="utf-8"
        )

    tokenizer = load(path)
    texts = ["CAFÉ <A><raw>", "ÈVE <A>", "猫", ""]
    expected = [row.ids for row in reference.encode_batch(texts)]
    for loaded in (tokenizer, pickle.loads(pickle.dumps(tokenizer))):
        assert loaded(texts)["input_ids"] == expected
        for ids in expected:
            skip_ids = [token for token in ids if token != normalized_id]
            assert loaded.decode(ids) == reference.decode(
                ids, skip_special_tokens=False
            )
            assert loaded.decode(ids, skip_special_tokens=True) == reference.decode(
                skip_ids if configured_role else ids, skip_special_tokens=True
            )


def test_serialized_bpe_decode_accepts_one_shot_ids_after_pickle(tmp_path):
    from tokenicer.lean import _bytes_to_unicode

    vocab = {char: byte for byte, char in _bytes_to_unicode().items()}
    reference = Tokenizer(models.BPE(vocab, []))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.normalizer = normalizers.Lowercase()
    reference.decoder = decoders.ByteLevel()
    reference.add_special_tokens(["<tag>"])
    reference.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load(tmp_path)
    ids = reference.encode("ÇA<tag>FA").ids
    for loaded in (tokenizer, pickle.loads(pickle.dumps(tokenizer))):
        for skip in (False, True):
            expected = reference.decode(ids, skip_special_tokens=skip)
            assert loaded.decode(iter(ids), skip_special_tokens=skip) == expected
            assert (
                loaded.decode((item for item in ids), skip_special_tokens=skip)
                == expected
            )


@pytest.mark.parametrize("versioned", [False, True])
@pytest.mark.parametrize("custom_decoder", [False, True])
def test_saved_wordpiece_decode_matches_normalized_special_filter(
    tmp_path, versioned, custom_decoder
):
    vocab = {"[UNK]": 0, "hello": 1, "<A>": 2, "##é": 3, "[TAG]": 4}
    reference = Tokenizer(models.WordPiece(vocab))
    reference.normalizer = normalizers.BertNormalizer(strip_accents=False)
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    decoder = decoders.WordPiece()
    reference.decoder = (
        decoders.Sequence([decoder, decoders.Replace("é", "ê")])
        if custom_decoder
        else decoder
    )
    reference.add_special_tokens(
        [
            AddedToken("<A>", normalized=True, special=True),
            AddedToken("[TAG]", normalized=False, special=True),
        ]
    )
    path = tmp_path / "tokenizer.json"
    graph = json.loads(reference.to_str())
    if not versioned:
        graph.pop("version")
    path.write_text(json.dumps(graph), encoding="utf-8")
    reference = Tokenizer.from_file(str(path))
    actual = load(path)

    texts = ["", " ", "helloé <A> [TAG]", "helloé <a>", "hello <É>", "你好 <A>"]
    ids_batch = [row.ids for row in reference.encode_batch(texts)]
    assert actual(texts)["input_ids"] == ids_batch
    for ids in ids_batch:
        for skip in (True, False):
            assert actual.decode(ids, skip_special_tokens=skip) == reference.decode(
                ids, skip_special_tokens=skip
            )

    (tmp_path / "tokenizer_config.json").write_text(
        '{"mask_token": "<A>"}', encoding="utf-8"
    )
    assert load(path).decode([2], skip_special_tokens=True) == ""


def test_saved_bytelevel_bpe_matches_normalized_added_specials(tmp_path):
    from tokenicer.lean import _BYTE_ENCODER

    vocab = {char: byte for byte, char in _BYTE_ENCODER.items()}
    reference = Tokenizer(models.BPE(vocab, []))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.decoder = decoders.ByteLevel()
    reference.normalizer = normalizers.Sequence(
        [normalizers.Replace("É", "A"), normalizers.Replace("A", "a")]
    )
    reference.add_special_tokens([AddedToken("<A>", normalized=True, special=True)])
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))

    tokenizer = load(path)
    texts = ["<A>", "<a>", "x<É>y", "<Ä>", "ÉA"]
    expected = [row.ids for row in reference.encode_batch(texts)]
    assert [tokenizer.encode(text) for text in texts] == expected
    assert tokenizer(texts)["input_ids"] == expected
    for ids in expected:
        for skip_specials in (True, False):
            assert (
                tokenizer.decode(ids, skip_special_tokens=skip_specials)
                == reference.decode(ids, skip_special_tokens=skip_specials)
            )


@pytest.mark.parametrize("add_boundaries", [False, True])
def test_saved_bytelevel_bpe_applies_checkpoint_bos_and_eos(tmp_path, add_boundaries):
    from tokenicer.lean import _BYTE_ENCODER

    vocab = {char: byte for byte, char in _BYTE_ENCODER.items()}
    reference = Tokenizer(models.BPE(vocab, []))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.decoder = decoders.ByteLevel()
    reference.add_special_tokens(
        [AddedToken("<s>", special=True), AddedToken("</s>", special=True)]
    )
    reference.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token": "<s>",
                "eos_token": "</s>",
                "add_bos_token": add_boundaries,
                "add_eos_token": add_boundaries,
            }
        ),
        encoding="utf-8",
    )

    tokenizer = load(tmp_path)
    content = reference.encode("a").ids
    expected = [256, *content, 257] if add_boundaries else content
    assert tokenizer.encode("a") == expected
    assert tokenizer.encode("a", special_tokens=False) == content
    assert tokenizer(["a", ""])["input_ids"] == (
        [expected, [256, 257]] if add_boundaries else [content, []]
    )
    assert tokenizer.decode(expected, skip_special_tokens=True) == "a"
    assert tokenizer.decode(expected, skip_special_tokens=False) == (
        "<s>a</s>" if add_boundaries else "a"
    )


def test_bpe_ordinary_added_tokens_match_serialized_graph(tmp_path):
    from tokenicer.lean import _BYTE_ENCODER

    vocab = {char: byte for byte, char in _BYTE_ENCODER.items()}
    vocab["Ġa"] = 256
    reference = Tokenizer(models.BPE(vocab, [("Ġ", "a")]))
    reference.normalizer = normalizers.Lowercase()
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.decoder = decoders.ByteLevel()
    reference.add_tokens(
        [
            AddedToken("xyz"),
            AddedToken("word", single_word=True, lstrip=True, rstrip=True),
            AddedToken("RAW", normalized=False),
        ]
    )
    reference.add_special_tokens(["<s>", "<pad>"])
    reference.post_processor = processors.TemplateProcessing(
        single="<s> $A", special_tokens=[("<s>", reference.token_to_id("<s>"))]
    )
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"pad_token": "<pad>"}))

    tokenizer = load(path)
    texts = ["xyz", "a  WORD  b", "xword", "wordé", "RAW raw", "é👋 xyz汉", "\nXYZ"]
    for text in texts:
        for special_tokens in (True, False):
            ids = reference.encode(text, add_special_tokens=special_tokens).ids
            assert tokenizer.encode(text, special_tokens=special_tokens) == ids
            for skip_special in (True, False):
                assert tokenizer.decode(
                    ids, skip_special_tokens=skip_special
                ) == reference.decode(ids, skip_special_tokens=skip_special)

    reference.enable_padding(pad_id=reference.token_to_id("<pad>"), pad_token="<pad>")
    expected = reference.encode_batch(texts)
    batch = tokenizer(texts, padding=True)
    assert batch["input_ids"] == [row.ids for row in expected]
    assert batch["attention_mask"] == [row.attention_mask for row in expected]


@pytest.mark.parametrize(
    ("alias_id", "serialized"), [(None, False), (5, False), (5, True)]
)
def test_vocab_only_bert_chat_uses_effective_boundary_names(
    tmp_path, alias_id, serialized
):
    from tokenicer import render_chat

    (tmp_path / "vocab.txt").write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\na\n[OPEN]\n", encoding="utf-8"
    )
    if alias_id is not None:
        config = {"cls_token": "[CLS]", "cls_token_id": alias_id}
        if serialized:
            config["added_tokens_decoder"] = {
                "5": {"content": "[OPEN]", "special": True, "single_word": True}
            }
        (tmp_path / "tokenizer_config.json").write_text(
            json.dumps(config), encoding="utf-8"
        )
    (tmp_path / "chat_template.jinja").write_text(
        "{{ cls_token }}{{ messages[0].content }}{{ sep_token }}",
        encoding="utf-8",
    )

    tokenizer = load(tmp_path)
    expected = "[OPEN]" if alias_id is not None else "[CLS]"
    messages = [{"role": "user", "content": "hello 世界"}]
    assert tokenizer.encode("a") == [alias_id if alias_id is not None else 2, 4, 3]
    assert tokenizer.apply_chat_template(messages) == f"{expected}hello 世界[SEP]"
    assert render_chat(tokenizer, messages) == f"{expected}hello 世界[SEP]"
    assert render_chat(tokenizer, messages, cls_token="{") == "{hello 世界[SEP]"


def test_raw_sentencepiece_chat_uses_model_boundary_names(tmp_path):
    from tokenicer import render_chat
    from tokenicer.engines.sentencepiece_model_pb2 import (
        CONTROL,
        NORMAL,
        UNKNOWN,
        ModelProto,
    )

    proto = ModelProto()
    proto.trainer_spec.bos_piece = "<begin>"
    proto.trainer_spec.eos_piece = "<end>"
    proto.pieces.add(piece="<unk>", type=UNKNOWN)
    proto.pieces.add(piece="<begin>", type=CONTROL)
    proto.pieces.add(piece="<end>", type=CONTROL)
    proto.pieces.add(piece="▁", type=NORMAL)
    proto.pieces.add(piece="a", type=NORMAL)
    (tmp_path / "tokenizer.model").write_bytes(proto.SerializeToString())
    (tmp_path / "tokenizer_config.json").write_text(
        '{"add_bos_token": true, "add_eos_token": true}', encoding="utf-8"
    )
    (tmp_path / "chat_template.jinja").write_text(
        "{{ bos_token }}{{ messages[0].content }}{{ eos_token }}", encoding="utf-8"
    )

    tokenizer = load(tmp_path)
    messages = [{"role": "user", "content": "  héllo 世界"}]
    assert tokenizer.encode("a") == [1, 3, 4, 2]
    assert tokenizer.apply_chat_template(messages) == "<begin>  héllo 世界<end>"
    assert render_chat(tokenizer, messages) == "<begin>  héllo 世界<end>"
    assert render_chat(tokenizer, messages, eos_token="!") == "<begin>  héllo 世界!"


@pytest.mark.parametrize("source_in_file", [False, True])
def test_render_chat_uses_supplied_compiler_for_local_checkpoint(tmp_path, source_in_file):
    from tokenicer import render_chat

    _write_checkpoint(tmp_path)
    source = "{{ messages[0].content }}"
    if source_in_file:
        (tmp_path / "chat_template.jinja").write_text(source)
    else:
        (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": source}))
    messages = [{"role": "user", "content": "hi"}]
    calls = []

    class Compiled:
        def render(self, **context):
            assert context["messages"] == messages
            return "custom"

    def compiler(text):
        calls.append(text)
        return Compiled()

    assert render_chat(load(tmp_path), messages, compile=compiler) == "custom"
    assert calls == [source]


def test_chat_helpers_request_text_and_forward_external_encode_options():
    from tokenicer import encode_chat, render_chat

    class ExternalTokenizer:
        def apply_chat_template(self, messages, *, tokenize=True, add_generation_prompt=False):
            if tokenize:
                return {"input_ids": [1]}
            return messages[0]["content"] + ("!" if add_generation_prompt else "")

        def encode(self, text, *, add_special_tokens=True):
            assert isinstance(text, str)
            return [0, 1] if add_special_tokens else [1]

    tokenizer = ExternalTokenizer()
    messages = [{"role": "user", "content": "hi"}]
    assert render_chat(tokenizer, messages, add_generation_prompt=True) == "hi!"
    assert encode_chat(tokenizer, messages, special_tokens=False) == [1]
    assert encode_chat(tokenizer, messages, special_tokens=True) == [0, 1]


@pytest.mark.parametrize("prefix", [True, False])
@pytest.mark.parametrize("selection", ["non-legacy", "legacy-flag", "legacy-class"])
def test_model_only_fast_llama_honors_added_tokens(tmp_path, prefix, selection):
    from tokenicer.engines.sentencepiece_model_pb2 import (
        CONTROL,
        NORMAL,
        UNKNOWN,
        ModelProto,
        TrainerSpec,
    )

    proto = ModelProto()
    proto.trainer_spec.model_type = TrainerSpec.BPE
    proto.normalizer_spec.name = "identity"
    proto.normalizer_spec.remove_extra_whitespaces = False
    entries = [
        ("<unk>", UNKNOWN, 0),
        ("<s>", CONTROL, 0),
        ("</s>", CONTROL, 0),
        ("▁", NORMAL, 0),
        ("a", NORMAL, 0),
        ("b", NORMAL, 0),
        ("▁a", NORMAL, -1),
        ("aa", NORMAL, -2),
        ("▁aa", NORMAL, -3),
    ]
    for token, kind, score in entries:
        proto.pieces.add(piece=token, type=kind, score=score)
    (tmp_path / "tokenizer.model").write_bytes(proto.SerializeToString())
    descriptors = {
        "0": {"content": "<unk>", "special": True, "normalized": False},
        "1": {"content": "<s>", "special": True, "normalized": False},
        "2": {"content": "</s>", "special": True, "normalized": False, "rstrip": True},
        "9": {"content": "<img>", "special": True, "normalized": False},
        "10": {"content": "<tag>", "special": False, "normalized": False},
    }
    legacy = selection != "non-legacy"
    checkpoint = {
        "tokenizer_class": (
            "LlamaTokenizerFast" if selection == "legacy-class" else "LlamaTokenizer"
        ),
        "legacy": legacy,
        "add_prefix_space": prefix,
        "bos_token": "<s>",
        "eos_token": "</s>",
        "add_bos_token": True,
        "added_tokens_decoder": descriptors,
    }
    if selection == "legacy-flag":
        checkpoint["use_fast"] = True
    if legacy:
        checkpoint["additional_special_tokens"] = ["<img>"]
        checkpoint["added_tokens_decoder"] = {
            key: (entry | {"special": False} if key == "2" else entry)
            for key, entry in descriptors.items()
            if key != "9"
        }
        (tmp_path / "added_tokens.json").write_text('{"<img>": 9}', encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(checkpoint), encoding="utf-8"
    )

    vocab = {entry[0]: i for i, entry in enumerate(entries)}
    reference = Tokenizer(
        models.BPE(
            vocab,
            [("▁", "a"), ("a", "a"), ("▁a", "a"), ("▁", "aa")],
            unk_token="<unk>",
            fuse_unk=True,
            byte_fallback=True,
        )
    )
    if legacy:
        prefix_stages = [normalizers.Prepend("▁")] if prefix else []
        reference.normalizer = normalizers.Sequence(
            [*prefix_stages, normalizers.Replace(" ", "▁")]
        )
    else:
        scheme = "first" if prefix else "never"
        reference.pre_tokenizer = pre_tokenizers.Metaspace(
            replacement="▁", prepend_scheme=scheme, split=False
        )
    decoder = [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()]
    if prefix:
        decoder.append(decoders.Strip(" ", 1, 0))
    reference.decoder = decoders.Sequence(decoder)
    reference.add_special_tokens(
        [AddedToken(**entry) for entry in descriptors.values() if entry["special"]]
    )
    reference.add_tokens([AddedToken(**descriptors["10"])])
    reference.post_processor = processors.TemplateProcessing(
        single="<s> $A", special_tokens=[("<s>", 1)]
    )

    tokenizer = load(tmp_path)
    lines = ["", "aa aa", "  aa", "<img> aa", "a</s> aa", "<s>a</s><img>", "a<tag>a"]
    expected = [item.ids for item in reference.encode_batch(lines)]
    assert tokenizer(lines)["input_ids"] == expected
    for text, ids in zip(lines, expected, strict=True):
        assert tokenizer.encode(text) == ids
        assert tokenizer.decode(ids) == reference.decode(ids, skip_special_tokens=False)
        assert tokenizer.decode(ids, skip_special_tokens=True) == reference.decode(
            ids, skip_special_tokens=True
        )


@pytest.mark.parametrize("add_boundaries", [False, True])
def test_model_only_sentencepiece_uses_boundary_ids_from_model(
    tmp_path, add_boundaries
):
    sentencepiece = pytest.importorskip("sentencepiece")
    from tokenicer.engines.sentencepiece_model_pb2 import (
        CONTROL,
        NORMAL,
        UNKNOWN,
        ModelProto,
    )

    proto = ModelProto()
    proto.trainer_spec.bos_piece = "[start]"
    proto.trainer_spec.eos_piece = "[stop]"
    for piece, kind in (
        ("<unk>", UNKNOWN),
        ("[start]", CONTROL),
        ("[stop]", CONTROL),
        ("▁", NORMAL),
        ("a", NORMAL),
    ):
        proto.pieces.add(piece=piece, type=kind)
    model = tmp_path / "tokenizer.model"
    raw = proto.SerializeToString()
    model.write_bytes(raw)
    config = {"add_bos_token": add_boundaries, "add_eos_token": add_boundaries}
    config_path = tmp_path / "tokenizer_config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    reference = sentencepiece.SentencePieceProcessor(model_proto=raw)
    tokenizer = load(tmp_path)
    texts = ["a", "", "a a"]
    options = {"add_bos": add_boundaries, "add_eos": add_boundaries}
    assert tokenizer(texts)["input_ids"] == reference.encode(texts, **options)
    assert tokenizer.encode("a") == reference.encode("a", **options)
    assert tokenizer.encode("a", special_tokens=False) == reference.encode("a")

    if add_boundaries:
        config.update(bos_token="[stop]", eos_token_id=1)
        config_path.write_text(json.dumps(config), encoding="utf-8")
        assert load(tmp_path).encode("a") == [2, *reference.encode("a"), 1]


@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
def test_model_only_fast_llama_preserves_model_specials(tmp_path, prefix, legacy):
    from tokenicer import SentencePieceProcessor, encode_chat
    from tokenicer.engines.sentencepiece_model_pb2 import (
        CONTROL,
        NORMAL,
        UNKNOWN,
        ModelProto,
        TrainerSpec,
    )

    proto = ModelProto()
    proto.trainer_spec.model_type = TrainerSpec.BPE
    proto.normalizer_spec.name = "identity"
    proto.normalizer_spec.remove_extra_whitespaces = False
    pieces = [
        ("<unk>", UNKNOWN),
        ("<s>", CONTROL),
        ("</s>", CONTROL),
        ("▁", NORMAL),
        ("a", NORMAL),
        ("▁a", NORMAL),
        ("界", NORMAL),
    ]
    for piece, kind in pieces:
        proto.pieces.add(piece=piece, type=kind)
    data = proto.SerializeToString()
    (tmp_path / "tokenizer.model").write_bytes(data)
    config = {
        "tokenizer_class": "LlamaTokenizer" if legacy else "LlamaTokenizerFast",
        "legacy": legacy,
        "use_fast": True,
        "add_prefix_space": prefix,
        "add_bos_token": True,
        "add_eos_token": True,
        "chat_template": "{{ bos_token }}{{ messages[0].content }}{{ eos_token }}",
    }
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )

    vocab = {piece: i for i, (piece, _) in enumerate(pieces)}
    reference = Tokenizer(models.BPE(vocab, [("▁", "a")], unk_token="<unk>"))
    if legacy:
        prefix_steps = [normalizers.Prepend("▁")] if prefix else []
        reference.normalizer = normalizers.Sequence(
            [*prefix_steps, normalizers.Replace(" ", "▁")]
        )
    else:
        reference.pre_tokenizer = pre_tokenizers.Metaspace(
            replacement="▁", prepend_scheme="first" if prefix else "never", split=False
        )
    decoder_steps = [decoders.Replace("▁", " "), decoders.Fuse()]
    if prefix:
        decoder_steps.append(decoders.Strip(" ", 1, 0))
    reference.decoder = decoders.Sequence(decoder_steps)
    reference.add_special_tokens(["<unk>", "<s>", "</s>"])

    tokenizer = load(tmp_path)
    texts = ["", "a 界", "<s>a 界</s>", "  </s> a  ", "<unk>", "<s></s>", " a", "  a"]
    expected = [row.ids for row in reference.encode_batch(texts)]
    for text, ids in zip(texts, expected, strict=True):
        assert tokenizer.encode(text, special_tokens=False) == ids
        for skip in (True, False):
            assert tokenizer.decode(ids, skip_special_tokens=skip) == reference.decode(
                ids, skip_special_tokens=skip
            )
    prompt = [{"role": "user", "content": "a 界"}]
    assert encode_chat(tokenizer, prompt, special_tokens=False) == expected[2]
    assert tokenizer.encode("a 界") == [1, *expected[1], 2]

    raw = SentencePieceProcessor(model_proto=data)
    assert 1 not in raw.encode("<s>")
    assert raw.decode([1, 2]) == ""


def test_model_only_legacy_fast_llama_can_disable_the_model_prefix(tmp_path):
    from tokenicer.engines.sentencepiece_model_pb2 import (
        NORMAL,
        UNKNOWN,
        ModelProto,
        TrainerSpec,
    )

    proto = ModelProto()
    proto.trainer_spec.model_type = TrainerSpec.BPE
    proto.normalizer_spec.name = "identity"
    proto.normalizer_spec.add_dummy_prefix = True
    proto.normalizer_spec.remove_extra_whitespaces = False
    proto.pieces.add(piece="<unk>", type=UNKNOWN)
    for token in ("▁", "a", "▁a"):
        proto.pieces.add(piece=token, type=NORMAL)
    (tmp_path / "tokenizer.model").write_bytes(proto.SerializeToString())
    config = {
        "tokenizer_class": "LlamaTokenizer",
        "legacy": True,
        "use_fast": True,
        "add_prefix_space": False,
    }
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )

    vocab = {piece.piece: index for index, piece in enumerate(proto.pieces)}
    reference = Tokenizer(models.BPE(vocab, [("▁", "a")], unk_token="<unk>"))
    reference.normalizer = normalizers.Replace(" ", "▁")
    reference.decoder = decoders.Replace("▁", " ")

    actual = load(tmp_path)
    lines = ["a", " a", "  a", ""]
    expected = [item.ids for item in reference.encode_batch(lines)]
    assert actual(lines)["input_ids"] == expected
    for text, ids in zip(lines, expected, strict=True):
        assert actual.encode(text) == ids
        assert actual.decode(ids) == reference.decode(ids, skip_special_tokens=False)


@pytest.mark.parametrize(
    ("settings", "collapse_spaces", "fast_mode"),
    [
        ({}, False, "legacy"),
        ({"use_fast": False}, False, None),
        ({"legacy": False}, False, "nonlegacy"),
        ({"add_prefix_space": False}, False, None),
        ({"tokenizer_class": "T5Tokenizer"}, False, None),
        ({}, True, None),
    ],
)
def test_model_only_fast_llama_normalization(
    tmp_path, settings, collapse_spaces, fast_mode
):
    from tokenicer import SentencePieceProcessor
    from tokenicer.engines.sentencepiece_model_pb2 import (
        CONTROL,
        NORMAL,
        UNKNOWN,
        ModelProto,
        TrainerSpec,
    )

    proto = ModelProto()
    proto.trainer_spec.model_type = TrainerSpec.BPE
    proto.normalizer_spec.name = "identity"
    proto.normalizer_spec.add_dummy_prefix = False
    proto.normalizer_spec.remove_extra_whitespaces = collapse_spaces
    pieces = [
        ("<unk>", UNKNOWN),
        ("<s>", CONTROL),
        ("</s>", CONTROL),
        ("▁", NORMAL),
        ("a", NORMAL),
        ("▁a", NORMAL),
        ("\n", NORMAL),
    ]
    vocab = {}
    for index, (piece, kind) in enumerate(pieces):
        vocab[piece] = index
        proto.pieces.add(piece=piece, type=kind)
    model = tmp_path / "tokenizer.model"
    raw = proto.SerializeToString()
    model.write_bytes(raw)
    config = {"tokenizer_class": "LlamaTokenizer", "use_fast": True, "legacy": True}
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config | settings))

    reference = Tokenizer(models.BPE(vocab, [("▁", "a")], unk_token="<unk>"))
    if fast_mode == "legacy":
        reference.normalizer = normalizers.Sequence(
            [normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")]
        )
    elif fast_mode == "nonlegacy":
        reference.pre_tokenizer = pre_tokenizers.Metaspace(
            replacement="▁", prepend_scheme="first", split=False
        )
    texts = ["", "a", " a", "  a", "\n", "a  a"]
    raw_processor = SentencePieceProcessor(model_file=model)
    assert raw_processor.encode("a") == [4]
    expected = (
        [row.ids for row in reference.encode_batch(texts)]
        if fast_mode is not None
        else raw_processor.encode(texts)
    )
    tokenizer = load(tmp_path)
    assert [tokenizer.encode(text) for text in texts] == expected
    assert tokenizer(texts)["input_ids"] == expected
    assert model.read_bytes() == raw


@pytest.mark.parametrize("conversation_type", [list, tuple])
def test_chat_explicit_compiler_preserves_local_context_defaults(
    tmp_path, conversation_type
):
    from tokenicer import render_chat
    from tokenicer.chat_template import Template

    _write_checkpoint(tmp_path)
    path = tmp_path / "chat_template.jinja"
    path.write_text(
        "{{ tools|default('missing') }}:{{ documents|default('missing') }}:{{ messages }}"
    )
    tokenizer = load(tmp_path)
    messages = conversation_type([{"role": "user", "content": "hi"}])
    expected = "None:None:[{'role': 'user', 'content': 'hi'}]"
    assert render_chat(tokenizer, messages) == expected
    assert render_chat(tokenizer, messages, compile=Template) == expected


@pytest.mark.parametrize("phase", ["compile", "render"])
def test_chat_explicit_compiler_can_decline_with_unsupported(phase):
    from tokenicer import render_chat
    from tokenicer.chat_template import Unsupported

    class ExternalTokenizer:
        chat_template = "{{ messages[0].content }}"

        def apply_chat_template(self, messages, *, tokenize=True):
            assert not tokenize
            return messages[0]["content"]

    class Compiled:
        def render(self, **context):
            raise Unsupported("fixture does not support the render")

    def compile_template(source):
        if phase == "compile":
            raise Unsupported("fixture does not support the template")
        return Compiled()

    messages = [{"role": "user", "content": "hi"}]
    assert render_chat(ExternalTokenizer(), messages, compile=compile_template) == "hi"


def test_chat_text_helpers_force_text_mode_on_external_tokenizers():
    from tokenicer import encode_chat, render_chat

    class ExternalTokenizer:
        def apply_chat_template(self, messages, *, tokenize=True):
            return [1] if tokenize else messages[0]["content"]

        def encode(self, text, *, add_special_tokens=True):
            assert isinstance(text, str)
            return [1]

    messages = [{"role": "user", "content": "hi"}]
    tokenizer = ExternalTokenizer()
    assert render_chat(tokenizer, messages, tokenize=True) == "hi"
    assert encode_chat(tokenizer, messages, tokenize=True) == [1]


def test_chat_compiler_cache_separates_equal_callable_instances():
    from dataclasses import dataclass, field

    from tokenicer import render_chat
    from tokenicer.chat_template import Template

    @dataclass(frozen=True)
    class Compiler:
        version: int
        label: str = field(compare=False)

        def __call__(self, source):
            return Template(self.label)

    class ExternalTokenizer:
        chat_template = "{{ messages[0].content }}"

        def apply_chat_template(self, messages, *, tokenize=True):
            raise AssertionError("expected the explicit compiler")

    first = Compiler(1, "first")
    second = Compiler(1, "second")
    messages = [{"role": "user", "content": "hi"}]
    tokenizer = ExternalTokenizer()
    assert first == second
    assert render_chat(tokenizer, messages, compile=first) == "first"
    assert render_chat(tokenizer, messages, compile=second) == "second"
    assert render_chat(tokenizer, messages, compile=first) == "first"


@pytest.mark.parametrize("decline", ["unsupported", "value-error", "none"])
def test_chat_compiler_cache_retries_after_a_decline(decline):
    from tokenicer import render_chat
    from tokenicer.chat_template import Template, Unsupported

    class ExternalTokenizer:
        chat_template = "{{ messages[0].content }}"

        def apply_chat_template(self, messages, *, tokenize=True):
            assert not tokenize
            return "fallback"

    class Compiler:
        ready = False
        calls = 0

        def __call__(self, source):
            self.calls += 1
            if self.ready:
                return Template("compiled")
            if decline == "unsupported":
                raise Unsupported("compiler is warming")
            if decline == "value-error":
                raise ValueError("compiler is warming")
            return None

    tokenizer = ExternalTokenizer()
    messages = [{"role": "user", "content": "hi"}]
    compiler = Compiler()
    assert render_chat(tokenizer, messages, compile=compiler) == "fallback"
    compiler.ready = True
    assert render_chat(tokenizer, messages, compile=compiler) == "compiled"
    assert render_chat(tokenizer, messages, compile=compiler) == "compiled"
    assert compiler.calls == 2


def test_chat_compiler_reuses_small_standalone_source_until_replacement(
    tmp_path, monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor

    from tokenicer import chat_asset, render_chat
    from tokenicer.chat_template import Template

    _write_checkpoint(tmp_path)
    path = tmp_path / "chat_template.jinja"
    path.write_text("old:{{ messages[0].content }}")
    tokenizer = load(tmp_path)
    reads = []
    read_source = chat_asset._read_template_source

    def read(source):
        reads.append(source)
        return read_source(source)

    monkeypatch.setattr(chat_asset, "_read_template_source", read)

    class Compiler:
        calls = 0

        def compile(self, source):
            self.calls += 1
            return Template(source)

    compiler = Compiler()

    def render(content):
        messages = [{"role": "user", "content": content}]
        return render_chat(tokenizer, messages, compile=compiler.compile)

    assert render("one") == "old:one"
    contents = [str(index) for index in range(12)]
    with ThreadPoolExecutor(max_workers=4) as executor:
        assert list(executor.map(render, contents)) == [
            f"old:{text}" for text in contents
        ]
    assert reads == [path]
    assert compiler.calls == 1

    replacement = tmp_path / "replacement.jinja"
    replacement.write_text("new:{{ messages[0].content }}")
    replacement.replace(path)
    assert render("two") == "new:two"
    assert render("three") == "new:three"
    assert reads == [path, path]
    assert compiler.calls == 2



def test_chat_compiler_skips_oversized_file_reads_and_accepts_unicode_boundary(
    tmp_path, monkeypatch
):
    from tokenicer import chat_asset, encode_chat, render_chat
    from tokenicer.chat_template import Template

    _write_checkpoint(tmp_path)
    path = tmp_path / "chat_template.jinja"
    message = "{{ messages[0].content }}"
    path.write_text("{#" + "a" * (128 << 10) + "#}" + message, encoding="utf-8")
    tokenizer = load(tmp_path)
    messages = [{"role": "user", "content": "ab"}]
    reads = []
    compiled_sources = []
    original = chat_asset._read_template_source

    def read(path):
        reads.append(path)
        return original(path)

    def compile_template(source):
        compiled_sources.append(source)
        return Template(source)

    monkeypatch.setattr(chat_asset, "_read_template_source", read)
    assert render_chat(tokenizer, messages) == "ab"
    assert render_chat(tokenizer, messages, compile=compile_template) == "ab"
    assert encode_chat(
        tokenizer, messages, compile=compile_template, special_tokens=False
    ) == [2]
    assert len(reads) == 1
    assert compiled_sources == []

    suffix = "#}" + message + "a"
    eligible = "{#" + "🧑" * (16384 - len(suffix) - 2) + suffix
    replacement = tmp_path / "replacement.jinja"
    replacement.write_text(eligible, encoding="utf-8")
    replacement.replace(path)

    assert render_chat(tokenizer, messages, compile=compile_template) == "aba"
    assert encode_chat(
        tokenizer, messages, compile=compile_template, special_tokens=False
    ) == [2, 0]
    assert len(reads) == 2
    assert compiled_sources == [eligible]


def test_chat_helpers_pass_standard_options_through_forwarding_wrappers():
    from tokenicer import encode_chat, render_chat

    class ExternalTokenizer:
        def apply_chat_template(self, messages, **options):
            return self.render(messages, **options)

        @staticmethod
        def render(messages, *, tokenize=True, add_generation_prompt=False):
            if tokenize:
                return {"input_ids": [1]}
            return messages[0]["content"] + ("!" if add_generation_prompt else "")

        def encode(self, text, **options):
            return self.encode_text(text, **options)

        @staticmethod
        def encode_text(text, *, add_special_tokens=True):
            assert isinstance(text, str)
            return [0, 1] if add_special_tokens else [1]

    tokenizer = ExternalTokenizer()
    messages = [{"role": "user", "content": "hi"}]
    assert render_chat(tokenizer, messages, add_generation_prompt=True) == "hi!"
    assert encode_chat(tokenizer, messages, special_tokens=False) == [1]


def test_chat_encode_preserves_the_explicit_tokenicer_option_on_wrappers():
    from tokenicer import encode_chat

    class ExternalTokenizer:
        def apply_chat_template(self, messages, **options):
            return messages[0]["content"]

        def encode(self, text, *, special_tokens=True, **options):
            assert "add_special_tokens" not in options
            return [0, 1] if special_tokens else [1]

    assert encode_chat(
        ExternalTokenizer(), [{"role": "user", "content": "hi"}], special_tokens=False
    ) == [1]


def test_chat_text_helpers_fall_back_on_non_text_compiler_results():
    from tokenicer import encode_chat, render_chat

    class Compiled:
        def render(self, **context):
            return [1]

    def compiler(source):
        return Compiled()

    class ExternalTokenizer:
        chat_template = "{{ messages[0].content }}"

        def apply_chat_template(self, messages, *, tokenize=True):
            assert not tokenize
            return messages[0]["content"]

        def encode(self, text, *, add_special_tokens=True):
            assert text == "hi"
            return [1]

    tokenizer = ExternalTokenizer()
    messages = [{"role": "user", "content": "hi"}]
    assert render_chat(tokenizer, messages, compile=compiler) == "hi"
    assert encode_chat(tokenizer, messages, compile=compiler) == [1]


@pytest.mark.parametrize("output", [None, [1], {"input_ids": [1]}])
def test_chat_text_helpers_reject_non_text_formatter_outputs(output):
    from tokenicer import encode_chat, render_chat

    class ExternalTokenizer:
        def apply_chat_template(self, messages, *, tokenize=True):
            return output

        def encode(self, text, **options):
            raise AssertionError("invalid prompt must not reach encode")

    tokenizer = ExternalTokenizer()
    messages = [{"role": "user", "content": "hi"}]
    for helper in (render_chat, encode_chat):
        with pytest.raises(TypeError, match="must return prompt text"):
            helper(tokenizer, messages)


def test_local_chat_requires_a_message_dictionary_iterable(tmp_path):
    from types import MappingProxyType

    _write_checkpoint(tmp_path)
    (tmp_path / "chat_template.jinja").write_text("{{ messages|length }}")
    tokenizer = load(tmp_path)

    for conversation in (
        "",
        b"",
        bytearray(),
        memoryview(b""),
        {},
        MappingProxyType({}),
    ):
        with pytest.raises(TypeError, match="conversation of message dictionaries"):
            tokenizer.apply_chat_template(conversation)
    assert tokenizer.apply_chat_template([]) == "0"
    assert (
        tokenizer.apply_chat_template(iter([{"role": "user", "content": "hi"}])) == "1"
    )


def test_local_chat_extra_options_keep_precedence_over_cached_compiler(tmp_path):
    from tokenicer import render_chat
    from tokenicer.chat_template import Template

    _write_checkpoint(tmp_path)
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>"}))
    (tmp_path / "chat_template.jinja").write_text(
        "{{ bos_token }}:{{ (tools or [])|length }}:{{ (documents or [])|length }}:"
        "{{ messages[0].content }}"
    )
    tokenizer = load(tmp_path)
    messages = [{"role": "user", "content": "hi"}]
    compilations = []

    def compiler(source):
        compilations.append(source)
        return Template(source)

    assert render_chat(tokenizer, messages, compile=compiler) == "<s>:0:0:hi"
    assert (
        render_chat(
            tokenizer,
            messages,
            compile=compiler,
            bos_token="override",
            tools=[{"name": "search"}],
            documents=[{"text": "one"}, {"text": "two"}],
        )
        == "override:1:2:hi"
    )
    assert render_chat(tokenizer, messages, compile=compiler) == "<s>:0:0:hi"
    assert len(compilations) == 1


def test_dotted_chat_prompt_matches_cached_compiler_and_direct_encode(tmp_path):
    from tokenicer import encode_chat, render_chat
    from tokenicer.chat_template import Template

    _write_checkpoint(tmp_path)
    (tmp_path / "chat_template.jinja").write_text(
        "{{ messages.0.content|trim('…') }}", encoding="utf-8"
    )
    tokenizer = load(tmp_path)
    messages = [{"role": "user", "content": "…ab…"}]
    assert render_chat(tokenizer, messages) == "ab"
    assert render_chat(tokenizer, messages, compile=Template) == "ab"
    assert encode_chat(tokenizer, messages, compile=Template, special_tokens=False) == (
        tokenizer.encode("ab", special_tokens=False)
    )


def test_chat_safe_string_method_preserves_prompt_token_ids(tmp_path):
    from tokenicer import encode_chat, render_chat
    from tokenicer.chat_asset import compile_chat_template

    _write_checkpoint(tmp_path)
    template = tmp_path / "chat_template.jinja"
    template.write_text(
        "{{ (messages[0].content|safe).strip()|e }}", encoding="utf-8"
    )
    tokenizer = load(tmp_path)
    messages = [{"role": "user", "content": " a<|end|>b "}]
    assert render_chat(tokenizer, messages) == "a<|end|>b"
    assert encode_chat(
        tokenizer, messages, compile=compile_chat_template, special_tokens=False
    ) == [0, 5, 1]
