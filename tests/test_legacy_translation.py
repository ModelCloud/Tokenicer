# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

from tokenicer.legacy_translation import normalize_language_code, split_language_prefix


def test_split_language_prefix():
    assert split_language_prefix(">>fr<<Bonjour") == (">>fr<<", "Bonjour")
    assert split_language_prefix("Bonjour") == ("", "Bonjour")
    assert split_language_prefix(">>en<<") == (">>en<<", "")


def test_normalize_language_code():
    assert normalize_language_code("en_XX") == "__en_XX__"
    assert normalize_language_code("__en_XX__") == "__en_XX__"
    assert normalize_language_code(None) is None
    assert normalize_language_code("") == ""
