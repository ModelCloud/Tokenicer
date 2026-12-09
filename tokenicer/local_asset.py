# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Load explicitly selected local tokenizer assets."""

import json
from pathlib import Path

from .chat_asset import load_chat_template


__all__ = ["load_chat_template", "load_sentencepiece", "load_serialized", "load_tiktoken"]


def normalize_legacy_metaspace(metadata):
    """Translate only legacy boolean-only Metaspace nodes in tokenizer pipelines."""
    def visit(node):
        if not isinstance(node, dict):
            return False
        changed = False
        if node.get("type") == "Metaspace" and "prepend_scheme" not in node and "add_prefix_space" in node:
            prefix = node["add_prefix_space"]
            if not isinstance(prefix, bool):
                raise ValueError("Tokenicer: legacy Metaspace add_prefix_space must be a boolean")
            node["prepend_scheme"] = "always" if prefix else "never"
            del node["add_prefix_space"]
            changed = True
        elif node.get("type") == "Sequence":
            for field in ("pretokenizers", "decoders"):
                for child in node.get(field, []):
                    changed = visit(child) or changed
        return changed

    pre = visit(metadata.get("pre_tokenizer"))
    decoder = visit(metadata.get("decoder"))
    return pre or decoder


class _SerializedTokenizer:
    def __init__(self, backend):
        self._backend = backend

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        return self._backend.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        return self._backend.decode(ids, skip_special_tokens=skip_special_tokens)


def load_serialized(tokenizer_file):
    """Load the exact tokenizer.json graph. Only its serialized pipeline is applied."""
    from tokenizers import Tokenizer

    path = Path(tokenizer_file)
    if path.name != "tokenizer.json" or not path.is_file():
        raise ValueError("Tokenicer: expected an explicit local tokenizer.json file")
    content = path.read_bytes()
    graph = json.loads(content)
    if not isinstance(graph, dict):
        raise ValueError("Tokenicer: serialized tokenizer must be an object")
    if normalize_legacy_metaspace(graph):
        content = json.dumps(graph, ensure_ascii=False).encode("utf-8")
    return _SerializedTokenizer(Tokenizer.from_buffer(content))


def _local_file(filename):
    path = Path(filename)
    if not path.is_file():
        raise ValueError(f"Tokenicer: expected an explicit local tokenizer file, got {filename!r}")
    return path


def load_sentencepiece(model_file, *, add_bos=False, add_eos=False, engine_config=None):
    """Load a local SentencePiece BPE or unigram model using the native engine."""
    path = _local_file(model_file)
    from .engines.config import EngineConfig
    from .engines.sentencepiece import SentencePieceProcessor

    return SentencePieceProcessor(
        model_file=path,
        add_bos=add_bos,
        add_eos=add_eos,
        engine_config=EngineConfig() if engine_config is None else engine_config,
    )


def load_tiktoken(rank_file, *, pattern, special_tokens, expected_hash=None, engine_config=None):
    """Load a local BPE rank file using an explicit pattern and special-token map."""
    path = _local_file(rank_file)
    from .engines.config import EngineConfig
    from .engines.tiktoken import Encoding, load_tiktoken_bpe

    return Encoding(
        path.stem,
        pat_str=pattern,
        mergeable_ranks=load_tiktoken_bpe(path, expected_hash),
        special_tokens=special_tokens,
        engine_config=EngineConfig() if engine_config is None else engine_config,
    )
