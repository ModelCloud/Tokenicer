# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tokenizer initialization and validation for LLaVA prompts."""

from tokenizers import Tokenizer
from tokenizers.models import BPE


def load_prompt_tokenizer(src, metadata):
    tokenizer = Tokenizer.from_file(str(src))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    kind = metadata.get("tokenizer_class")
    if kind == "LlamaTokenizer":
        # Released LLaVA 1.5 stores the complete byte-fallback backend, including its BOS template.
        compatible = (
            isinstance(tokenizer.model, BPE)
            and tokenizer.model.byte_fallback
            and metadata.get("legacy") is False
            and metadata.get("add_bos_token") is True
            and metadata.get("add_eos_token") is False
            and metadata.get("add_prefix_space") is None
            and not metadata.get("sp_model_kwargs")
        )
    else:
        compatible = kind in {"PreTrainedTokenizerFast", "TokenizersBackend"}
    if not compatible or metadata.get("split_special_tokens"):
        raise ValueError("Expected a generic serialized fast tokenizer or a supported LLaVA 1.5 LlamaTokenizer")
    if "add_bos_token" in metadata or "add_eos_token" in metadata:
        plain = tokenizer.encode("a", add_special_tokens=False).ids
        bos = [tokenizer.token_to_id(metadata.get("bos_token", ""))] if metadata.get("add_bos_token") else []
        eos = [tokenizer.token_to_id(metadata.get("eos_token", ""))] if metadata.get("add_eos_token") else []
        if tokenizer.encode("a").ids != bos + plain + eos:
            raise ValueError("Serialized tokenizer postprocessor disagrees with checkpoint BOS/EOS settings")
    return tokenizer
