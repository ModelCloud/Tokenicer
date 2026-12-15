# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from tokenicer.metadata import normalize_special_token, special_token_overrides


def test_normalize_special_token_marks_added_token_special():
    descriptor = {
        "__type": "AddedToken",
        "content": "<s>",
        "lstrip": False,
        "normalized": False,
        "rstrip": False,
        "single_word": False,
        "special": False,
    }
    assert normalize_special_token(descriptor) == {
        "content": "<s>",
        "lstrip": False,
        "normalized": False,
        "rstrip": False,
        "single_word": False,
        "special": True,
    }
    assert normalize_special_token("<s>") == "<s>"


def test_normalize_special_token_rejects_invalid_descriptors():
    with pytest.raises(ValueError):
        normalize_special_token({"content": "<s>", "unknown": True})
    with pytest.raises(ValueError):
        normalize_special_token({"content": "<s>", "lstrip": "yes"})
    with pytest.raises(ValueError):
        normalize_special_token({"content": "<s>", "__type": "Other"})


def test_special_token_overrides_preserve_legacy_precedence_and_caller_values():
    tokenizer_config = {
        "bos_token": {"content": "<s>"},
        "eos_token": "</s>",
        "additional_special_tokens": ["<a>"],
        "tokenizer_class": "LlamaTokenizer",
    }
    special_tokens_map = {
        "eos_token": "<eos>",
        "additional_special_tokens": ["<a>", "<b>"],
    }

    overrides = special_token_overrides(
        tokenizer_config,
        special_tokens_map,
        provided={"bos_token"},
    )

    assert "bos_token" not in overrides
    assert overrides["eos_token"] == "<eos>"
    assert overrides["additional_special_tokens"] == ["<a>", "<b>"]


def test_special_token_overrides_restore_legacy_llama_defaults():
    overrides = special_token_overrides(
        {
            "tokenizer_class": "LlamaTokenizerFast",
            "bos_token": "",
        },
        {},
    )
    assert overrides == {"bos_token": "<s>"}
