# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tokenizer adapter for dots.ocr."""

from tokenicer.compat.models.qwen_tokenization_qwen2 import (
    Qwen2Tokenizer as _OwnedQwen2Tokenizer,
)
from tokenicer.compat.models.qwen_tokenization_qwen2 import (
    load_owned_qwen2_provider,
)
from tokenicer.compat.native.tokenization_qwen2 import Qwen2Tokenizer as _VendoredQwen2Tokenizer


class DotsOCRTokenizer(_OwnedQwen2Tokenizer):
    """Load the package-owned Qwen2 tokenizer provider without checkpoint code."""

    @classmethod
    def load(cls, src, **kwargs):
        kwargs.pop("trust_remote_code", None)
        kwargs.pop("code_revision", None)
        return load_owned_qwen2_provider(
            _VendoredQwen2Tokenizer, src, **kwargs
        )


__all__ = ["DotsOCRTokenizer"]
