# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint metadata normalization shared by tokenizer providers."""

from __future__ import annotations


_ADDED_TOKEN_FIELDS = frozenset({"content", "single_word", "lstrip", "rstrip", "normalized", "special"})


def normalize_special_token(value):
    """Return a plain string or validated ``AddedToken`` descriptor.

    Descriptors use the JSON form emitted by Hugging Face tokenizers.  They
    are returned as dictionaries so this module never imports Transformers or
    Hugging Face Tokenizers.
    """
    if not isinstance(value, dict):
        if not isinstance(value, str):
            raise ValueError("Tokenicer: special token must be a string or AddedToken dictionary")
        return value
    fields = dict(value)
    marker = fields.pop("__type", "AddedToken")
    if marker != "AddedToken" or not isinstance(fields.get("content"), str):
        raise ValueError("Tokenicer: AddedToken metadata requires string content")
    if set(fields) - _ADDED_TOKEN_FIELDS:
        raise ValueError("Tokenicer: unknown AddedToken metadata fields")
    if any(not isinstance(value, bool) for key, value in fields.items() if key != "content"):
        raise ValueError("Tokenicer: AddedToken flags must be booleans")
    fields["special"] = True
    return fields


def _special_tokens(value):
    if not isinstance(value, list):
        raise ValueError("Tokenicer: special token list must be a list")
    return [normalize_special_token(token) for token in value]


def special_token_overrides(
    tokenizer_config,
    special_tokens_map=None,
    *,
    provided=(),
):
    """Compute tokenizer special-token overrides from checkpoint metadata.

    ``provided`` is the set of caller-supplied keyword names.  Caller values
    always win.  The returned values are strings, ``AddedToken`` dictionaries,
    lists of those values, or ``None`` for explicitly cleared legacy fields.
    """
    provided = set(provided)
    has_decoder = "added_tokens_decoder" in provided or "added_tokens_decoder" in tokenizer_config
    if special_tokens_map is None:
        special_tokens_map = {}
    if has_decoder:
        special_tokens_map = {}
    overrides = {}
    # HF's legacy branch lets the special-token map override config declarations.
    for metadata, legacy in ((tokenizer_config, False), (special_tokens_map, True)):
        for key, value in metadata.items():
            if key in provided:
                continue
            if key in {"additional_special_tokens", "extra_special_tokens"}:
                alias = "extra_special_tokens" if key == "additional_special_tokens" else "additional_special_tokens"
                if alias in provided or (alias in overrides and not legacy):
                    continue
                if isinstance(value, list):
                    tokens = _special_tokens(value)
                    if legacy:
                        existing = overrides.pop(alias, overrides.get(key, []))
                        tokens = existing + [token for token in tokens if token not in existing]
                    overrides[key] = tokens
            elif key.endswith("_token") and isinstance(value, dict):
                overrides[key] = normalize_special_token(value)
            elif legacy and key.endswith("_token"):
                overrides[key] = None if value is None else normalize_special_token(value)

    tokenizer_class = tokenizer_config.get("tokenizer_class")
    if not isinstance(tokenizer_class, str) or tokenizer_class not in {
        "LlamaTokenizer",
        "LlamaTokenizerFast",
    }:
        return overrides

    defaults = {
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
    }
    for key, default_value in defaults.items():
        if tokenizer_config.get(key, None) == "":
            overrides.setdefault(key, default_value)
    return overrides


__all__ = [
    "normalize_special_token",
    "special_token_overrides",
]
