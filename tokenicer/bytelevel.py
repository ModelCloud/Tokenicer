# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Byte-level BPE helpers shared by downstream tokenizer providers."""

from __future__ import annotations

from collections.abc import Container, Iterable, Mapping
from functools import lru_cache

from .lean import _bytes_to_unicode


@lru_cache(maxsize=1)
def bytes_to_unicode() -> dict[int, str]:
    """Return the reversible GPT-2 byte-to-printable-character table."""

    return _bytes_to_unicode()


def get_pairs(word):
    """Return the set of adjacent symbol pairs in ``word``."""

    pairs = set()
    previous = word[0]
    for symbol in word[1:]:
        pairs.add((previous, symbol))
        previous = symbol
    return pairs


def decode_mixed_bytelevel_tokens(
    tokens: Iterable[str],
    *,
    byte_decoder: Mapping[str, int],
    added_tokens: Container[str] = (),
    errors: str = "replace",
) -> str:
    """Decode ByteLevel pieces mixed with runtime-added literal tokens.

    ByteLevel pieces share one UTF-8 byte stream.  Added tokens are emitted
    verbatim, flushing any pending byte run before and after the literal.
    """

    parts: list[str] = []
    pending = bytearray()
    for token in tokens:
        if token in added_tokens:
            if pending:
                parts.append(pending.decode("utf-8", errors))
                pending.clear()
            parts.append(token)
        else:
            pending.extend(byte_decoder[char] for char in token)
    if pending:
        parts.append(pending.decode("utf-8", errors))
    return "".join(parts)


__all__ = [
    "bytes_to_unicode",
    "decode_mixed_bytelevel_tokens",
    "get_pairs",
]
