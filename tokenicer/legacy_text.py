# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Framework-neutral text normalization helpers for legacy tokenizers."""

from __future__ import annotations

import unicodedata

import pcre


_EXTRA_SPACES = pcre.compile(r" +\z| {2,}")


def is_clean_character(char):
    """Return whether ``char`` survives legacy control-character cleanup."""
    return char in "\t\r\n" or not unicodedata.category(char).startswith("C")


def clean_control_characters(text):
    """Remove Unicode control characters except tab, carriage return and newline."""
    return "".join(char for char in text if is_clean_character(char))


def extra_space_keep_mask(text):
    """Return a byte mask for the legacy extra-space cleanup.

    Runs of two or more ASCII spaces collapse to the last space, and trailing
    spaces are removed.
    """
    keep = bytearray(b"\x01") * len(text)
    if "  " not in text and not text.endswith(" "):
        return bytes(keep)
    for match in _EXTRA_SPACES.finditer(text):
        start, end = match.span()
        cut = end if end == len(text) else end - 1
        keep[start:cut] = bytes(cut - start)
    return bytes(keep)


def collapse_extra_spaces(text):
    """Collapse repeated spaces and remove trailing spaces."""
    return "".join(
        char for char, keep in zip(text, extra_space_keep_mask(text)) if keep
    )


def roformer_spans(text, segment=None):
    """Yield ``(start, end)`` word spans for the legacy RoFormer segmenter."""
    if segment is None:
        try:
            import rjieba
        except ImportError as error:
            raise ImportError(
                "RoFormer tokenization requires the rjieba package."
            ) from error
        segment = rjieba.cut
    text = str(text)
    position = 0
    for word in segment(text, False):
        end = position + len(word)
        if word and not word.isspace():
            yield position, end
        position = end


__all__ = [
    "clean_control_characters",
    "collapse_extra_spaces",
    "extra_space_keep_mask",
    "is_clean_character",
    "roformer_spans",
]
