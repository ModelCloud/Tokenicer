# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from tokenicer.bytelevel import (
    bytes_to_unicode,
    decode_mixed_bytelevel_tokens,
    get_pairs,
)


def test_bytes_to_unicode_is_reversible():
    table = bytes_to_unicode()
    assert len(table) == 256
    assert len(set(table.values())) == 256
    assert table[ord("a")] == "a"
    assert table[0] == "\u0100"
    assert bytes_to_unicode() is table


def test_get_pairs_returns_adjacent_symbols():
    assert get_pairs(("a", "b", "c")) == {("a", "b"), ("b", "c")}
    assert get_pairs(("a",)) == set()


def test_decode_mixed_bytelevel_tokens_flushes_byte_runs():
    byte_decoder = {"Ã": 0xC3, "©": 0xA9, "a": 0x61}
    assert (
        decode_mixed_bytelevel_tokens(
            ["Ã", "©", "literal", "a"],
            byte_decoder=byte_decoder,
            added_tokens={"literal"},
        )
        == "éliterala"
    )
    assert (
        decode_mixed_bytelevel_tokens(
            ["Ã"],
            byte_decoder=byte_decoder,
            added_tokens=(),
        )
        == "\ufffd"
    )
    with pytest.raises(UnicodeDecodeError):
        decode_mixed_bytelevel_tokens(
            ["Ã"],
            byte_decoder=byte_decoder,
            errors="strict",
        )
