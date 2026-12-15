# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

from tokenicer.legacy_text import (
    clean_control_characters,
    collapse_extra_spaces,
    extra_space_keep_mask,
    is_clean_character,
    roformer_spans,
)


def test_clean_control_characters_keeps_layout_whitespace():
    assert is_clean_character("\t") is True
    assert is_clean_character("\x00") is False
    assert clean_control_characters("a\x00b\u200bc\t\r\nd") == "abc\t\r\nd"


def test_extra_space_mask_and_collapse():
    assert extra_space_keep_mask("a  b") == b"\x01\x00\x01\x01"
    assert extra_space_keep_mask("a  ") == b"\x01\x00\x00"
    assert extra_space_keep_mask("a b") == b"\x01\x01\x01"
    assert collapse_extra_spaces("  a  b   c ") == " a b c"
    assert collapse_extra_spaces("a\t  b") == "a\t b"
    assert collapse_extra_spaces("  ") == ""


def test_roformer_spans_skip_whitespace_segments():
    calls = []

    def segment(text, hmm):
        calls.append((text, hmm))
        return ["ab", " ", "cd"]

    assert list(roformer_spans("ab cd", segment)) == [(0, 2), (3, 5)]
    assert calls == [("ab cd", False)]
