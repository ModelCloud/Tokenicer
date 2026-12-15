# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Framework-neutral helpers for legacy Marian and PLBART tokenizers."""

from __future__ import annotations

import pcre


_LANGUAGE_PREFIX = pcre.compile(r"^>>[^<>]+<<")


def split_language_prefix(text):
    """Return ``(prefix, remainder)`` for a leading ``>>lang<<`` marker."""
    match = _LANGUAGE_PREFIX.match(text)
    if match is None:
        return "", text
    return match.group(), text[match.end() :]


def normalize_language_code(language):
    """Wrap a PLBART language name in double underscores."""
    return language if not language or language.startswith("__") else f"__{language}__"


__all__ = ["normalize_language_code", "split_language_prefix"]
