# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

"""Unicode 17 extended grapheme clusters for the saved Precompiled normalizer."""

from bisect import bisect_right

from ._saved_grapheme_data import FLAGS, STARTS

_CR, _LF, _CONTROL = 1, 2, 3
_EXTEND, _REGIONAL, _PREPEND, _SPACING_MARK = 4, 5, 6, 7
_L, _V, _T, _ZWJ, _LV, _LVT = 8, 9, 10, 11, 12, 13
_CATEGORY_MASK = 15
_PICTOGRAPHIC, _CONSONANT, _LINKER, _INDIC_EXTEND = 16, 32, 64, 128
_ASCII_FLAGS = bytes(FLAGS[bisect_right(STARTS, value) - 1] for value in range(128))


def _properties(char):
    value = ord(char)
    if value < 128:
        return _ASCII_FLAGS[value]
    if 0xAC00 <= value <= 0xD7A3:
        return _LVT if (value - 0xAC00) % 28 else _LV
    return FLAGS[bisect_right(STARTS, value) - 1]


def _break(left, right, flags, indic_link, emoji_zwj, odd_regional):
    if left == _CR and right == _LF:
        return False
    if left in (_CR, _LF, _CONTROL) or right in (_CR, _LF, _CONTROL):
        return True
    if left == _L and right in (_L, _V, _LV, _LVT):
        return False
    if left in (_LV, _V) and right in (_V, _T):
        return False
    if left in (_LVT, _T) and right == _T:
        return False
    return not (
        right in (_EXTEND, _ZWJ, _SPACING_MARK)
        or left == _PREPEND
        or (indic_link and flags & _CONSONANT)
        or (emoji_zwj and flags & _PICTOGRAPHIC)
        or (odd_regional and right == _REGIONAL)
    )


def graphemes(text):
    if not text:
        return
    start = 0
    flags = _properties(text[0])
    left = flags & _CATEGORY_MASK
    indic_consonant = bool(flags & _CONSONANT)
    indic_link = False
    pictographic = bool(flags & _PICTOGRAPHIC)
    emoji_zwj = False
    odd_regional = left == _REGIONAL

    for index in range(1, len(text)):
        flags = _properties(text[index])
        if not flags:
            # A scalar with no boundary properties only joins after Prepend.
            if left != _PREPEND:
                yield text[start:index]
                start = index
            left = 0
            indic_consonant = indic_link = False
            pictographic = emoji_zwj = odd_regional = False
            continue
        right = flags & _CATEGORY_MASK
        if _break(left, right, flags, indic_link, emoji_zwj, odd_regional):
            yield text[start:index]
            start = index
            indic_consonant = indic_link = pictographic = odd_regional = False

        if flags & _CONSONANT:
            indic_consonant, indic_link = True, False
        elif flags & _LINKER:
            indic_link = indic_consonant
        elif not flags & _INDIC_EXTEND:
            indic_consonant = indic_link = False

        emoji_zwj = right == _ZWJ and pictographic
        pictographic = bool(flags & _PICTOGRAPHIC) or (
            right == _EXTEND and pictographic
        )
        odd_regional = right == _REGIONAL and not odd_regional
        left = right
    yield text[start:]
