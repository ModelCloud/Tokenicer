# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

import pytest

from tokenicer.engines import EngineConfig
from tokenicer.engines._jit import native
from tokenicer.legacy_bpe import (
    EndOfWordBPE,
    NativeWordBPE,
    blenderbot_small_words,
    ctrl_words,
    native_bpe_decoder,
)


_MERGES = "#version: 0.2\na b\nab c</w>\nb c</w>\n"
_VOCAB = {"a": 0, "b": 1, "ab": 2, "c</w>": 3, "abc</w>": 4, "b</w>": 5}


def _merges_file(tmp_path):
    path = tmp_path / "merges.txt"
    path.write_text(_MERGES, encoding="utf-8")
    return path


def test_end_of_word_bpe_merges_by_rank_and_keeps_the_last_marker(tmp_path):
    bpe = EndOfWordBPE(_merges_file(tmp_path))
    assert bpe.split("abc") == ("abc",)
    assert bpe.split("ab") == ("a", "b")
    assert bpe.split("a") == ("a",)
    assert bpe.split("") == ()


def test_native_word_bpe_matches_the_python_reference(tmp_path):
    if native(EngineConfig()) is None:
        pytest.skip("requires the native Tokenicer engine")
    merges = _merges_file(tmp_path)
    reference = EndOfWordBPE(merges)
    native_bpe = NativeWordBPE(merges, _VOCAB)
    for word in ("abc", "ab", "a", "🦊", "abc🦊"):
        assert native_bpe.split(word) == reference.split(word)


def test_native_word_bpe_deepcopy_preserves_independent_ranks(tmp_path):
    if native(EngineConfig()) is None:
        pytest.skip("requires the native Tokenicer engine")
    bpe = NativeWordBPE(_merges_file(tmp_path), _VOCAB)
    cloned = deepcopy(bpe)
    cloned.ranks.clear()
    assert cloned.ranks == {}
    assert bpe.ranks
    cloned._native = None
    assert cloned.split("abc") == ("a", "b", "c")
    assert bpe.split("abc") == ("abc",)


def test_native_bpe_decoder_uses_optional_token_prefix():
    if native(EngineConfig()) is None:
        pytest.skip("requires the native Tokenicer engine")
    decoder = {0: "a", 1: "b", 2: "ab"}
    plain = native_bpe_decoder(decoder)
    spaced = native_bpe_decoder(decoder, token_prefix=b" ")
    assert plain.decode_str([2, 0, 1]) == "abab"
    assert spaced.decode_str([2, 0, 1]) == " ab a b"
    assert native_bpe_decoder({-1: "a"}) is None
    assert native_bpe_decoder({0: "a", 10000: "b"}) is None


def test_ctrl_and_blenderbot_small_word_rules():
    assert ctrl_words("one two\nthree") == ["one", "two\n", "three"]
    assert list(blenderbot_small_words("Hello, world!\nFoo'\n")) == [
        "hello",
        ",",
        "world",
        "!",
        "__newln__",
        "foo",
        "'",
    ]
