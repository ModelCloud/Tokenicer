# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Framework-neutral Moses tokenization and legacy word-BPE helpers."""

from __future__ import annotations

import json
import unicodedata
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


def biogpt_words(text, *, bypass_tokenizer=False):
    """Return BioGPT's pre-tokenized words for ``text``."""
    if bypass_tokenizer:
        return text.split()
    return moses_tokenize(text, "en", aggressive_dash_splits=True)


def xlm_japanese_tokenizer():
    """Construct the KyTea wrapper used by the released XLM Japanese tokenizer."""
    try:
        import Mykytea
    except ImportError as error:
        raise ImportError(
            "XLM Japanese tokenization requires the Mykytea package."
        ) from error
    return Mykytea.Mykytea(f"-model {Path.home()}/local/share/kytea/model.bin")


def xlm_words(
    text,
    language="en",
    *,
    bypass_tokenizer=False,
    ja_word_tokenizer=None,
    do_lowercase_and_remove_accent=True,
):
    """Return XLM's language-specific pre-tokenized words for ``text``."""
    if bypass_tokenizer:
        return text.split()
    normalizer, tokenizer, _ = moses_tools(language)
    if language == "zh":
        try:
            import rjieba
        except ImportError as error:
            raise ImportError(
                "XLM Chinese tokenization requires the rjieba package."
            ) from error
        words = normalizer.normalize(" ".join(rjieba.cut(text))).split()
    else:
        text = normalizer.normalize(text)
        if language == "th":
            try:
                from pythainlp.tokenize import word_tokenize
            except ImportError as error:
                raise ImportError(
                    "XLM Thai tokenization requires the pythainlp package."
                ) from error
            words = word_tokenize(text)
        elif language == "ja":
            if ja_word_tokenizer is None:
                ja_word_tokenizer = xlm_japanese_tokenizer()
            words = ja_word_tokenizer.getWS(text)
        else:
            if language == "ro":
                text = text.translate(ROMANIAN_TRANSLATION)
            words = tokenizer.tokenize(text, escape=False)
    if do_lowercase_and_remove_accent:
        normalized = unicodedata.normalize("NFD", " ".join(words).lower())
        words = "".join(
            char for char in normalized if unicodedata.category(char) != "Mn"
        ).split()
    return words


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
    "biogpt_words",
    "moses_detokenize",
    "moses_normalize",
    "moses_tokenize",
    "moses_tools",
    "xlm_japanese_tokenizer",
    "xlm_words",
]
