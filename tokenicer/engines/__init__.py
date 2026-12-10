# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dependency-free SentencePiece and tiktoken engines.

The implementations read checkpoint vocabulary files directly and match the
reference encoders' token ids without the native ``sentencepiece`` or
``tiktoken`` wheels.
"""

from .config import EngineConfig, RuntimeConfig
from .sentencepiece import SentencePieceProcessor
from .tiktoken import Encoding, load_tiktoken_bpe


def __getattr__(name):
    if name != "SentencePieceBackend":
        raise AttributeError(name)
    # Only the Transformers adapter needs its tokenizer base classes.
    from .sentencepiece_backend import SentencePieceBackend

    globals()[name] = SentencePieceBackend
    return SentencePieceBackend


def __dir__():
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "Encoding",
    "EngineConfig",
    "RuntimeConfig",
    "SentencePieceBackend",
    "SentencePieceProcessor",
    "load_tiktoken_bpe",
]
