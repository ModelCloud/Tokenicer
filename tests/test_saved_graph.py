# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import json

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
from tokenicer.engines import EngineConfig
from tokenicer.engines._jit import native
from tokenicer.lean import _bytes_to_unicode
from tokenicer.local_asset import _QWEN_PRETOKENIZE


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


def test_saved_ctc_decodes_repeated_and_padding_tokens(tmp_path):
    reference = Tokenizer(
        models.WordLevel({"[UNK]": 0, "<pad>": 1, "|": 2, "a": 3, "b": 4}, "[UNK]")
    )
    reference.decoder = decoders.CTC()
    reference.save(str(tmp_path / "tokenizer.json"))
    actual = load(tmp_path)
    ids = [1, 3, 3, 1, 3, 2, 2, 4, 4]
    assert actual.decode(ids) == reference.decode(ids) == "aa b"


def test_saved_unigram_keeps_double_precision_scores(tmp_path):
    reference = Tokenizer(
        models.Unigram(
            [("<unk>", -12), ("a", -1.0), ("b", -1.0), ("ab", -2.00000001)], unk_id=0
        )
    )
    reference.save(str(tmp_path / "tokenizer.json"))
    assert load(tmp_path).encode("ab") == reference.encode("ab").ids == [1, 2]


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
    if native(EngineConfig()) is not None:
        assert actual._backend._backend._native_bpe is not None
        assert actual._backend._backend._native_decode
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


def test_qwen4_checkpoint_uses_compatibility_graph(tmp_path):
    vocab = {char: byte for byte, char in _bytes_to_unicode().items()}
    vocab["ab"] = 256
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
    if native(EngineConfig()) is not None:
        assert actual._backend._backend._native_bpe is not None
    assert actual.encode("ab") == [256]
    for text in ("ab ab", "e\u0301 你好 😀"):
        ids = reference.encode(text, add_special_tokens=False).ids
        assert actual.encode(text, special_tokens=False) == ids
        assert actual.decode(ids) == reference.decode(ids, skip_special_tokens=False)
    assert actual.decode([256]) == "ab"
