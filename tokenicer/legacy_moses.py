# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Framework-neutral Moses tokenization and legacy word-BPE helpers."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .legacy_bpe import NativeWordBPE


ROMANIAN_TRANSLATION = str.maketrans(
    "ȘșŞşȚțŢţĂăÎîÂâ",
    "SsSsTtTtAaIiAa",
)


@lru_cache(maxsize=64)
def moses_tools(language="en"):
    """Return cached ``(normalizer, tokenizer, detokenizer)`` for ``language``."""
    try:
        from sacremoses import MosesDetokenizer, MosesPunctNormalizer, MosesTokenizer
    except ImportError as error:
        raise ImportError("Moses tokenization requires 'sacremoses'.") from error
    return (
        MosesPunctNormalizer(
            lang=language,
            pre_replace_unicode_punct=True,
            post_remove_control_chars=True,
        ),
        MosesTokenizer(lang=language),
        MosesDetokenizer(lang=language),
    )


def moses_normalize(text, language="en"):
    """Normalize ``text`` with Moses punctuation normalization."""
    return moses_tools(language)[0].normalize(text)


def moses_tokenize(
    text,
    language="en",
    *,
    aggressive_dash_splits=False,
    escape=True,
):
    """Tokenize ``text`` with Moses punctuation and tokenizer rules."""
    return moses_tools(language)[1].tokenize(
        text,
        aggressive_dash_splits=aggressive_dash_splits,
        escape=escape,
    )


def moses_detokenize(tokens, language="en"):
    """Join ``tokens`` back into text with Moses detokenization rules."""
    return moses_tools(language)[2].detokenize(tokens)


class MosesBPE:
    """Word-level BPE over a legacy ``vocab.json``/``merges.txt`` pair."""

    def __init__(self, vocab_file, merges_file):
        self.encoder = json.loads(Path(vocab_file).read_text(encoding="utf-8"))
        self.decoder = {value: word for word, value in self.encoder.items()}
        self.bpe = NativeWordBPE(merges_file, self.encoder)

    @property
    def vocab_size(self):
        return len(self.encoder)

    def get_vocab(self):
        return dict(self.encoder)

    def pieces(self, words):
        """Convert pre-tokenized words into ``</w>``-marked BPE pieces."""
        result = []
        for word in words:
            split = self.bpe.split(word)
            if split:
                result.extend(split[:-1])
                result.append(split[-1] + "</w>")
        return result

    def convert_tokens_to_string(self, tokens):
        return "".join(tokens).replace("</w>", " ").strip()


__all__ = [
    "MosesBPE",
    "ROMANIAN_TRANSLATION",
    "moses_detokenize",
    "moses_normalize",
    "moses_tokenize",
    "moses_tools",
]
