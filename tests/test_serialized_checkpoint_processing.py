# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import json
import pickle
import pickletools
from itertools import product

import pytest
from tokenizers import (
    Regex,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
)

from tokenicer import load
from tokenicer.lean import _bytes_to_unicode
from tokenicer.local_asset import _SerializedTokenizer


def _write_checkpoint(root, post_processor):
    reference = Tokenizer(
        models.WordPiece({"[UNK]": 0, "a": 1, "b": 2, "[CLS]": 3, "[SEP]": 4})
    )
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    reference.decoder = decoders.WordPiece()
    reference.post_processor = post_processor
    reference.save(str(root / "tokenizer.json"))
    return reference


def _repeated_template():
    return processors.TemplateProcessing(
        single="[CLS] $A $A [SEP]", special_tokens=[("[CLS]", 3), ("[SEP]", 4)]
    )


def test_serialized_bpe_applies_repeated_template_once(tmp_path, monkeypatch):
    reference = Tokenizer(models.BPE({"a": 0, "b": 1, "<s>": 2}, []))
    reference.normalizer = normalizers.Lowercase()
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.decoder = decoders.ByteLevel()
    reference.post_processor = processors.TemplateProcessing(
        single="<s> $A $A", special_tokens=[("<s>", 2)]
    )
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)

    ids = [0, 1]
    assert tokenizer.decode(ids) == "ab"
    graph = tokenizer._backend._backend
    if graph._compact_decode is not None:
        def reject_dispatch(*args, **kwargs):
            pytest.fail("dispatched a compact row through the general decoder")

        with monkeypatch.context() as patch:
            patch.setattr(graph, "decode", reject_dispatch)
            assert tokenizer.decode(ids) == "ab"
            assert tokenizer.decode(tuple(ids)) == "ab"
            missing = [0, 0xFFFFFFFF, 1]
            assert tokenizer.decode(missing) == reference.decode(missing, skip_special_tokens=False)
        assert tokenizer.decode(iter(ids)) == "ab"
    assert tokenizer.decode(ids, skip_special_tokens=True) == "ab"
    if tokenizer._serialized_decode_skip_bits is not None:
        def reject_forwarding(*args):
            pytest.fail("forwarded a filtered decode through the adapter")

        monkeypatch.setattr(tokenizer._backend, "_try_decode_filtered", reject_forwarding)
        assert tokenizer.decode(ids, skip_special_tokens=True) == "ab"

    for specials in (True, False):
        assert (
            tokenizer.encode("AB", special_tokens=specials)
            == reference.encode("AB", add_special_tokens=specials).ids
        )
    assert tokenizer(["AB", "B"])["input_ids"] == [
        row.ids for row in reference.encode_batch(["AB", "B"])
    ]
    assert tokenizer("AB", truncation=True, max_length=3)["input_ids"] == [
        reference.encode("A").ids
    ]


def test_direct_saved_content_skips_identity_adapter(tmp_path, monkeypatch):
    reference = Tokenizer(models.WordLevel({"[UNK]": 0, "x": 1}, unk_token="[UNK]"))
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)
    assert tokenizer._backend._direct_ids

    def reject_adapter(*args, **kwargs):
        pytest.fail("routed unchanged content through the serialized adapter")

    monkeypatch.setattr(tokenizer._backend, "encode", reject_adapter)
    for text in ("x", "é"):
        for specials in (False, True):
            assert tokenizer.encode(text, special_tokens=specials) == reference.encode(
                text, add_special_tokens=specials
            ).ids


def test_serialized_graph_takes_precedence_over_vocab_txt(tmp_path):
    reference = Tokenizer(models.WordLevel({"[UNK]": 0, "x": 1}, unk_token="[UNK]"))
    graph_path = tmp_path / "tokenizer.json"
    reference.save(str(graph_path))
    (tmp_path / "vocab.txt").write_text("[UNK]\ny\nx\n", encoding="utf-8")

    for path in (tmp_path, graph_path):
        assert load(path).encode("x") == reference.encode("x").ids


@pytest.mark.parametrize("pattern", [r"a$", r"\h+", r"[\h]+", r"\v", r"\V", r"(?m:a.b)"])
def test_saved_split_preserves_regex_dialect(tmp_path, pattern):
    vocab = {char: byte for byte, char in _bytes_to_unicode().items()}
    reference = Tokenizer(models.BPE(vocab, []))
    reference.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="removed"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    reference.decoder = decoders.ByteLevel()
    reference.save(str(tmp_path / "tokenizer.json"))
    assert load(tmp_path).encode("a\nb") == reference.encode("a\nb").ids


def test_versionless_split_keeps_legacy_anchors(tmp_path):
    graph = {
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "\n": 2}, "merges": []},
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"Regex": "a$"},
            "behavior": "Removed",
        },
    }
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(graph), encoding="utf-8")

    assert load(path).encode("a\nb") == [0, 2, 1]


def test_saved_standalone_split_bpe_skips_missing_symbols(tmp_path):
    reference = Tokenizer(models.BPE({"a": 0, "b": 1, "ab": 2, "<s>": 3}, [("a", "b")]))
    reference.pre_tokenizer = pre_tokenizers.Split(Regex(r".+"), behavior="isolated")
    reference.decoder = decoders.ByteLevel()
    reference.post_processor = processors.TemplateProcessing(
        single="<s> $A $A", special_tokens=[("<s>", 3)]
    )
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)

    known = ["ab", "a"]
    assert tokenizer(known)["input_ids"] == [
        row.ids for row in reference.encode_batch(known)
    ]
    assert tokenizer._unicode_content._backend is None

    for texts in (["ab", "axb", "x"], ["ab", "aéb", "é"]):
        assert tokenizer(texts)["input_ids"] == [
            row.ids for row in reference.encode_batch(texts)
        ]
        for text in texts:
            for specials in (True, False):
                assert (
                    tokenizer.encode(text, special_tokens=specials)
                    == reference.encode(text, add_special_tokens=specials).ids
                )
    assert tokenizer._unicode_content._backend is not None


@pytest.mark.parametrize(
    "pattern",
    [
        pytest.param(Regex("a*"), id="nullable-regex"),
        pytest.param(Regex("a$"), id="line-anchor"),
        pytest.param("", id="empty-literal"),
    ],
)
def test_saved_bpe_replace_preserves_normalizer_semantics(tmp_path, pattern):
    vocab = {char: byte for byte, char in _bytes_to_unicode().items()}
    reference = Tokenizer(models.BPE(vocab, []))
    reference.normalizer = normalizers.Replace(pattern, "!")
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.decoder = decoders.ByteLevel()
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)

    texts = ["", "ab", "a\nb"]
    expected = [row.ids for row in reference.encode_batch(texts)]
    assert [tokenizer.encode(text) for text in texts] == expected
    assert tokenizer(texts)["input_ids"] == expected


@pytest.mark.parametrize("slots", [0, 2])
def test_lean_wordpiece_applies_template_input_slots_without_specials(tmp_path, slots):
    reference = _write_checkpoint(
        tmp_path,
        processors.TemplateProcessing(
            single="[CLS]" + " $A" * slots, special_tokens=[("[CLS]", 3)]
        ),
    )
    tokenizer = load(tmp_path)
    for specials in (True, False):
        assert (
            tokenizer.encode("a b", special_tokens=specials)
            == reference.encode("a b", add_special_tokens=specials).ids
        )


def test_unfiltered_decode_reuses_checked_serialized_graph(tmp_path, monkeypatch):
    reference = Tokenizer(models.WordLevel({"[UNK]": 0, "a": 1, "b": 2}, unk_token="[UNK]"))
    reference.add_special_tokens(["[SEP]"])
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)
    ids = [1, 2, 3]
    expected = reference.decode(ids, skip_special_tokens=False)
    assert tokenizer.decode(ids) == expected

    def unexpected_adapter(*args, **kwargs):
        pytest.fail("repeated the serialized decode forwarding call")

    with monkeypatch.context() as patch:
        patch.setattr(tokenizer._backend, "decode", unexpected_adapter)
        assert tokenizer.decode(iter(ids)) == expected
    assert tokenizer.decode(ids, skip_special_tokens=True) == reference.decode([1, 2])


def test_overridden_graph_padding_id_is_not_dropped_from_decode(tmp_path):
    reference = Tokenizer(models.WordPiece({"[UNK]": 0, "a": 1, "[PAD]": 2}))
    reference.enable_padding(pad_id=0, pad_token="[UNK]")
    reference.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text('{"pad_token": "[PAD]"}')
    tokenizer = load(tmp_path)

    assert tokenizer("a", padding="max_length", max_length=2)["input_ids"] == [[1, 2]]
    assert tokenizer.decode([0, 2], skip_special_tokens=True) == reference.decode([0])


def test_serialized_truncation_uses_effective_processor_slots(tmp_path):
    processor = processors.Sequence(
        [
            processors.TemplateProcessing(
                single="[CLS] $A", special_tokens=[("[CLS]", 3)]
            ),
            processors.TemplateProcessing(
                single="[SEP] $A $A", special_tokens=[("[SEP]", 4)]
            ),
        ]
    )
    reference = _write_checkpoint(tmp_path, processor)
    tokenizer = load(tmp_path)

    for length in (2, 3, 4):
        reference.enable_truncation(length)
        assert tokenizer("a b", truncation=True, max_length=length)["input_ids"] == [
            reference.encode("a b").ids
        ]


@pytest.mark.parametrize("side", ["left", "right"])
def test_composed_truncation_retains_input_hidden_without_specials(tmp_path, side):
    reference = _write_checkpoint(
        tmp_path,
        processors.Sequence(
            [
                processors.TemplateProcessing(
                    single="[CLS] $A", special_tokens=[("[CLS]", 3)]
                ),
                processors.TemplateProcessing(
                    single="[CLS]", special_tokens=[("[CLS]", 3)]
                ),
            ]
        ),
    )
    maximum = reference.num_special_tokens_to_add(False) + 1
    # The checkpoint's padding role and direction override the saved graph.
    reference.enable_padding(length=maximum, pad_id=0, pad_token="[UNK]")
    reference.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"pad_token_id": 2, "padding_side": side, "truncation_side": side})
    )
    tokenizer = load(tmp_path)
    texts = ["a b", "", "b", "b a a"]

    legacy = pickle.loads(pickle.dumps(tokenizer))
    backend = legacy._backend
    backend._backend.post_processor = backend._detached_post_processor
    del backend._detached_post_processor
    restored = (
        tokenizer,
        pickle.loads(pickle.dumps(tokenizer)),
        pickle.loads(pickle.dumps(legacy)),
    )
    reference.no_padding()
    for loaded in restored:
        for text in texts:
            for special_tokens in (False, True):
                assert loaded.encode(text, special_tokens=special_tokens) == (
                    reference.encode(text, add_special_tokens=special_tokens).ids
                )

    reference.enable_padding(length=maximum, direction=side, pad_id=2, pad_token="b")
    reference.enable_truncation(maximum, direction=side)
    rows = reference.encode_batch(texts)
    for loaded in restored:
        assert loaded(
            texts, padding="max_length", truncation=True, max_length=maximum
        ) == {
            "input_ids": [row.ids for row in rows],
            "attention_mask": [row.attention_mask for row in rows],
        }


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("last_stage", ["bert", "template"])
def test_composed_truncation_preserves_earlier_boundary_tokens(
    tmp_path, side, last_stage
):
    bert = processors.BertProcessing(("[SEP]", 4), ("[CLS]", 3))
    last = (
        bert
        if last_stage == "bert"
        else processors.TemplateProcessing(
            single="[SEP] $A", special_tokens=[("[SEP]", 4)]
        )
    )
    reference = _write_checkpoint(tmp_path, processors.Sequence([bert, last]))
    maximum = reference.num_special_tokens_to_add(False) + 2
    reference.enable_truncation(maximum, direction=side)
    # The same ID can appear as content and as inserted padding.
    reference.enable_padding(direction=side, length=maximum, pad_id=1, pad_token="a")
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)

    texts = ["a b b a", "", "b", "a b"]
    rows = reference.encode_batch(texts)
    assert tokenizer(
        texts, truncation=True, padding="max_length", max_length=maximum
    ) == {
        "input_ids": [row.ids for row in rows],
        "attention_mask": [row.attention_mask for row in rows],
    }


def test_composed_repeated_template_budgets_all_boundary_tokens(tmp_path):
    bert = processors.BertProcessing(("[SEP]", 4), ("[CLS]", 3))
    reference = _write_checkpoint(
        tmp_path, processors.Sequence([bert, _repeated_template()])
    )
    tokenizer = load(tmp_path)

    special_count = len(reference.encode("").ids)
    with pytest.raises(ValueError, match="max_length must fit"):
        tokenizer("a b", truncation=True, max_length=special_count - 1)
    assert tokenizer("a b", truncation=True, max_length=special_count + 2)[
        "input_ids"
    ] == [reference.encode("a").ids]


@pytest.mark.parametrize("composed", [False, True])
def test_empty_batch_validates_truncation_budget(tmp_path, composed):
    bert = processors.BertProcessing(("[SEP]", 4), ("[CLS]", 3))
    processor = (
        processors.Sequence([bert, processors.ByteLevel()]) if composed else bert
    )
    reference = _write_checkpoint(tmp_path, processor)
    tokenizer = load(tmp_path)
    special_count = reference.num_special_tokens_to_add(False)

    with pytest.raises(ValueError, match="max_length must fit"):
        tokenizer([], truncation=True, max_length=special_count - 1)
    assert tokenizer([], truncation=True, max_length=special_count) == {
        "input_ids": [],
        "attention_mask": [],
    }


def test_only_second_truncation_checks_content_omitted_by_template(tmp_path):
    reference = _write_checkpoint(
        tmp_path,
        processors.TemplateProcessing(single="[CLS]", special_tokens=[("[CLS]", 3)]),
    )
    reference.normalizer = normalizers.Lowercase()
    reference.enable_truncation(max_length=3, strategy="only_second")
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)

    with pytest.raises(Exception, match="Second sequence not provided"):
        reference.encode("a b a")
    for loaded in (tokenizer, pickle.loads(pickle.dumps(tokenizer))):
        with pytest.raises(ValueError, match="Second sequence not provided"):
            loaded(["a", "a b a"], truncation=True, max_length=3)
        assert loaded("A b", truncation=True, max_length=3)["input_ids"] == [
            reference.encode("A b").ids
        ]
        for specials in (True, False):
            assert (
                loaded.encode("A b", special_tokens=specials)
                == reference.encode("A b", add_special_tokens=specials).ids
            )
        assert loaded.encode("a b a") == [3]


@pytest.mark.parametrize("bert", [False, True])
def test_wordpiece_boundary_processor_survives_pickle(tmp_path, bert):
    processor = (
        processors.BertProcessing(("[SEP]", 4), ("[CLS]", 3))
        if bert
        else _repeated_template()
    )
    reference = _write_checkpoint(tmp_path, processor)
    (tmp_path / "chat_template.jinja").write_text(
        "{{ messages[0].content }}", encoding="utf-8"
    )
    original = load(tmp_path)
    serialized = pickle.dumps(original, protocol=4)
    assert not any(
        value in ("pathlib", "pathlib._local")
        for operation, value, _ in pickletools.genops(serialized)
        if operation.name == "SHORT_BINUNICODE"
    )
    restored = pickle.loads(serialized)
    assert restored.apply_chat_template([{"role": "user", "content": "a b"}]) == "a b"
    assert restored.encode("a b") == reference.encode("a b").ids
    assert restored("a b", truncation=True, max_length=4) == original(
        "a b", truncation=True, max_length=4
    )


@pytest.mark.parametrize(
    ("side", "length", "expected"),
    [
        ("right", 4, [3, 1, 1, 4]),
        ("left", 4, [3, 2, 2, 4]),
        ("left", 2, [3, 4]),
        ("right", 6, [3, 1, 2, 1, 2, 4]),
        ("right", 12, [3, 1, 2, 1, 2, 4]),
    ],
)
def test_serialized_truncation_budgets_repeated_input(tmp_path, side, length, expected):
    _write_checkpoint(tmp_path, processors.Sequence([_repeated_template()]))
    (tmp_path / "tokenizer_config.json").write_text(
        '{"truncation_side": "' + side + '"}'
    )
    tokenizer = load(tmp_path)
    assert tokenizer("a b", truncation=True, max_length=length)["input_ids"] == [
        expected
    ]


def test_serialized_truncation_does_not_materialize_untruncated_ids():
    class Row:
        def __len__(self):
            return 200_000

        @property
        def ids(self):
            raise AssertionError("untruncated IDs were materialized")

        def truncate(self, limit, *, direction):
            assert (limit, direction) == (2, "right")

    class Backend:
        @staticmethod
        def num_special_tokens_to_add(is_pair):
            assert not is_pair
            return 2

        @staticmethod
        def encode(text, *, add_special_tokens):
            assert not add_special_tokens
            return Row()

        @staticmethod
        def post_process(row):
            return type("Processed", (), {"ids": [3, 1, 2, 4]})()

    tokenizer = _SerializedTokenizer(Backend())
    limit = tokenizer._truncation_limit(4)
    assert tokenizer._encode_truncated("a b", limit, "right") == [
        3,
        1,
        2,
        4,
    ]


def test_serialized_checkpoint_reuses_bytes_and_applies_batch_options(
    tmp_path, monkeypatch
):
    from tokenicer import local_asset

    reference = _write_checkpoint(tmp_path, processors.Sequence([_repeated_template()]))
    reference.enable_padding(length=8, pad_id=5)
    reference.enable_truncation(4)
    reference.save(str(tmp_path / "tokenizer.json"))

    def fail_if_serialized(*args, **kwargs):
        raise AssertionError("original checkpoint graph was re-serialized")

    monkeypatch.setattr(local_asset.json, "dumps", fail_if_serialized)
    tokenizer = load(tmp_path)
    assert tokenizer.encode("a b") == [3, 1, 2, 1, 2, 4]
    assert tokenizer("a b", truncation=True, max_length=4, padding="max_length")[
        "input_ids"
    ] == [[3, 1, 1, 4]]


def test_saved_empty_literal_replace_inserts_once_per_boundary(tmp_path):
    pieces = ["[UNK]", "▁a▁", "▁▁a▁", "▁東▁京▁", "▁▁東▁京▁", "▁a▁\n▁b▁"]
    vocab = {piece: index for index, piece in enumerate(pieces)}
    reference = Tokenizer(models.WordLevel(vocab, "[UNK]"))
    reference.normalizer = normalizers.Replace("", "▁")
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)

    rows = ("", "a", "東京", "a\nb")
    expected = [reference.encode(row).ids for row in rows]
    assert expected == [[], [1], [3], [5]]
    assert [tokenizer.encode(row) for row in rows] == expected

def test_saved_empty_literal_replace_preserves_normalizer_sequence(tmp_path):
    vocab = {"[UNK]": 0, "  a": 1, " a": 2}
    reference = Tokenizer(models.WordLevel(vocab, "[UNK]"))
    reference.normalizer = normalizers.Sequence(
        [normalizers.Replace("", " "), normalizers.Strip(left=False, right=True)]
    )
    reference.save(str(tmp_path / "tokenizer.json"))
    assert reference.encode("a").ids == [1]
    assert load(tmp_path).encode("a") == [1]


def _wordlevel_probe_vocab(alphabet, *, max_length=6):
    vocab = {"[UNK]": 0}
    for length in range(1, max_length + 1):
        for characters in product(alphabet, repeat=length):
            vocab.setdefault("".join(characters), len(vocab))
    return vocab


@pytest.mark.parametrize("replacement", ["!", "▁"])
@pytest.mark.parametrize(
    "pre_tokenizer",
    [
        pytest.param(None, id="none"),
        pytest.param(pre_tokenizers.WhitespaceSplit(), id="whitespace-split"),
        pytest.param(pre_tokenizers.Digits(), id="digits"),
        pytest.param(pre_tokenizers.Sequence([]), id="empty-sequence"),
        pytest.param(
            pre_tokenizers.Sequence(
                [pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Digits()]
            ),
            id="sequence",
        ),
        pytest.param(pre_tokenizers.Metaspace(), id="metaspace"),
        pytest.param(pre_tokenizers.Punctuation(), id="punctuation"),
        pytest.param(pre_tokenizers.BertPreTokenizer(), id="bert"),
    ],
)
def test_saved_empty_literal_replace_matches_non_bytelevel_pre_tokenizers(
    tmp_path, replacement, pre_tokenizer
):
    reference = Tokenizer(
        models.WordLevel(_wordlevel_probe_vocab("!▁ab1 "), unk_token="[UNK]")
    )
    reference.normalizer = normalizers.Replace("", replacement)
    if pre_tokenizer is not None:
        reference.pre_tokenizer = pre_tokenizer
    reference.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load(tmp_path)
    for text in ("", "a", "ab", "a b", "a\nb"):
        assert tokenizer.encode(text) == reference.encode(text).ids


@pytest.mark.parametrize("replacement", ["!", "▁"])
@pytest.mark.parametrize(
    "pre_tokenizer",
    [
        pytest.param(
            pre_tokenizers.ByteLevel(add_prefix_space=False), id="byte-level"
        ),
        pytest.param(
            pre_tokenizers.Sequence(
                [
                    pre_tokenizers.WhitespaceSplit(),
                    pre_tokenizers.ByteLevel(add_prefix_space=False),
                ]
            ),
            id="whitespace-byte-level",
        ),
        pytest.param(
            pre_tokenizers.Sequence(
                [
                    pre_tokenizers.Sequence(
                        [
                            pre_tokenizers.Digits(),
                            pre_tokenizers.ByteLevel(add_prefix_space=False),
                        ]
                    )
                ]
            ),
            id="nested-byte-level",
        ),
    ],
)
def test_saved_empty_literal_replace_matches_bytelevel_pre_tokenizers(
    tmp_path, replacement, pre_tokenizer
):
    reference = Tokenizer(
        models.WordLevel(_wordlevel_probe_vocab("!▁ab1 "), unk_token="[UNK]")
    )
    reference.normalizer = normalizers.Replace("", replacement)
    reference.pre_tokenizer = pre_tokenizer
    reference.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load(tmp_path)
    for text in ("", "a", "ab", "a b", "a\nb"):
        assert tokenizer.encode(text) == reference.encode(text).ids


@pytest.mark.parametrize("defaults", [False, True])
def test_identity_graph_ids_after_restore(defaults, monkeypatch):
    from tokenicer.engines import _saved_graph
    from tokenicer.local_asset import _load_serialized_graph

    reference = Tokenizer(models.BPE({"a": 0, "b": 1}, []))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    reference.post_processor = processors.ByteLevel()
    reference.decoder = decoders.ByteLevel()
    reference.add_special_tokens(["<end>"])
    reference.enable_truncation(3)
    reference.enable_padding(length=5, pad_id=3)
    graph = json.loads(reference.to_str())
    tokenizer = _load_serialized_graph(graph, apply_batch_defaults=defaults)
    if not defaults:
        reference.no_truncation()
        reference.no_padding()

        def reject_row(*args, **kwargs):
            pytest.fail("identity graph wrapped a content-only ID list")

        monkeypatch.setattr(_saved_graph, "EncodingRow", reject_row)

    for adapter in (tokenizer, pickle.loads(pickle.dumps(tokenizer))):
        for text in ("", "ab", "ab<end>ba"):
            for special in (False, True):
                ids = adapter.encode(text, special_tokens=special)
                assert ids == reference.encode(text, add_special_tokens=special).ids
                for skip in (False, True):
                    assert adapter.decode(
                        ids, skip_special_tokens=skip
                    ) == reference.decode(ids, skip_special_tokens=skip)
                ids.clear()
                assert (
                    adapter.encode(text, special_tokens=special)
                    == reference.encode(text, add_special_tokens=special).ids
                )


def test_batch_without_boundaries_skips_row_dispatch(tmp_path, monkeypatch):
    reference = Tokenizer(models.WordLevel({"[UNK]": 0, "x": 1}, unk_token="[UNK]"))
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)

    def reject_dispatch(ids):
        pytest.fail("dispatched boundary processing with no boundaries")

    monkeypatch.setattr(tokenizer, "_add_boundary_tokens", reject_dispatch)
    assert tokenizer.encode("x") == reference.encode("x").ids
    texts = ["x", "x", "é"]
    expected = [row.ids for row in reference.encode_batch(texts)]
    for padding, truncate in product((False, True), repeat=2):
        batch = tokenizer(texts, padding=padding, truncation=truncate, max_length=1)
        assert batch["input_ids"] == expected
        assert batch["attention_mask"] == [[1], [1], [1]]
        batch["input_ids"][0].clear()
        assert batch["input_ids"][1] == [1]
