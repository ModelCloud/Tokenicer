# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""End-of-word pair-ranked BPE for legacy vocabulary assets.

Original CTRL, Blenderbot Small, XLM, BioGPT, and GPT-NeoX-Japanese releases
predate serialized ``tokenizer.json`` graphs and ship only ``vocab.json`` /
``merges.txt`` or equivalent assets.  These helpers implement their shared
ranked-merge and decode primitives without depending on a tokenizer framework.
"""

from __future__ import annotations

from array import array
from copy import deepcopy
from functools import lru_cache
from itertools import chain

import pcre


_WORD_CACHE_SIZE = 16384
_CTRL_WORDS = pcre.compile(r"\S+\n?")
_BLENDERBOT_BEFORE_PUNCT = str.maketrans(
    {char: " " + char for char in ".,!?()"}
    | {"'": " ' ", "\n": " __newln__ "}
)


def ctrl_words(text):
    """Return the original CTRL word split for ``text``."""
    return _CTRL_WORDS.findall(text)


def blenderbot_small_words(text):
    """Yield Blenderbot Small words using its published punctuation rules."""
    for word in _CTRL_WORDS.findall(text):
        if word.endswith("'\n"):
            word = word[:-1]
        yield from word.lower().translate(_BLENDERBOT_BEFORE_PUNCT).split()


class EndOfWordBPE:
    """Ranked character merges with a distinct right edge for the last character."""

    def __init__(self, merges_file, *, ranks=None):
        if ranks is None:
            with open(merges_file, encoding="utf-8") as stream:
                rows = (line.split() for line in stream if not line.startswith("#version:"))
                ranks = {tuple(pair[:2]): rank for rank, pair in enumerate(rows) if len(pair) >= 2}
        self.ranks = ranks
        self.split = lru_cache(maxsize=_WORD_CACHE_SIZE)(self._split)

    def _split(self, word):
        if not word:
            return ()
        pieces = [*word[:-1], word[-1] + "</w>"]
        while len(pieces) > 1:
            candidates = (pair for pair in zip(pieces, pieces[1:]) if pair in self.ranks)
            best = min(candidates, key=self.ranks.__getitem__, default=None)
            if best is None:
                break
            merged = []
            index = 0
            while index < len(pieces):
                if index + 1 < len(pieces) and (pieces[index], pieces[index + 1]) == best:
                    merged.append(best[0] + best[1])
                    index += 2
                else:
                    merged.append(pieces[index])
                    index += 1
            pieces = merged
        pieces[-1] = pieces[-1].removesuffix("</w>")
        return tuple(pieces)


def _native_word_pieces(ranks, vocab):
    try:
        from .engines import _jit
    except ImportError:
        return None
    # Reuse an already-loaded engine only. Calling ``native()`` here would
    # compile the extension on first tokenization, which costs more than these
    # vocabularies save. ``_backend`` is the pre-0.1.6 name.
    backend = getattr(_jit, "_native_backend", None)
    if backend is None:
        backend = getattr(_jit, "_backend", None)
    pair_bpe = getattr(backend, "PairBPE", None)
    if pair_bpe is None:
        return None

    # IDs identify BPE spellings independently of the checkpoint vocabulary.
    # This keeps the raw token API and mutable token-to-ID map authoritative.
    symbols = {}
    merges = array("I")
    for left, right in sorted(ranks, key=ranks.__getitem__):
        merges.extend(symbols.setdefault(symbol, len(symbols) + 1) for symbol in (left, right, left + right))
    suffix = "</w>"
    scalars = {
        char
        for spelling in chain(symbols, vocab)
        if len(char := spelling.removesuffix(suffix)) == 1 and not 0xD800 <= ord(char) <= 0xDFFF
    }
    characters = array("I")
    for char in sorted(scalars):
        interior = symbols.setdefault(char, len(symbols) + 1)
        final = symbols.setdefault(char + suffix, len(symbols) + 1)
        characters.extend((ord(char), interior, final))

    outputs = array("I", [0, 0])
    spellings = [None]
    for symbol in symbols:
        outputs.extend((len(spellings), len(spellings) + 1))
        spellings.extend((symbol, symbol.removesuffix(suffix)))
    try:
        engine = pair_bpe(merges, r"(?s).+", characters, outputs)
    except ValueError:
        return None
    return engine, tuple(spellings)


class NativeWordBPE(EndOfWordBPE):
    """End-of-word BPE that uses Tokenicer's native pair engine when available."""

    def __init__(self, merges_file, vocab):
        super().__init__(merges_file)
        self._native = _native_word_pieces(self.ranks, vocab)

    def __deepcopy__(self, memo):
        restored = type(self).__new__(type(self))
        memo[id(self)] = restored
        state = {key: value for key, value in self.__dict__.items() if key not in ("split", "_native")}
        restored.__dict__.update(deepcopy(state, memo))
        # The native engine and its spelling table are immutable. The cache
        # must bind to the copied segmenter and its independent merge ranks.
        restored._native = self._native
        restored.split = lru_cache(maxsize=_WORD_CACHE_SIZE)(restored._split)
        return restored

    def _split(self, word):
        native = self._native
        if native is not None and word:
            engine, spellings = native
            try:
                pieces = engine.encode(word)
            except UnicodeEncodeError:
                pass
            else:
                # Preserve the raw spelling for words with unseen scalars.
                if 0 not in pieces:
                    return tuple(spellings[piece] for piece in pieces)
        return super()._split(word)


def native_bpe_decoder(decoder, *, token_prefix=b""):
    """Build a native decode table from an ID-to-spelling mapping."""
    try:
        from .engines import EngineConfig
        from .engines._jit import native
    except ImportError:
        return None
    backend = native(EngineConfig())
    encoder = getattr(backend, "Encoder", None)
    if encoder is None or not decoder:
        return None
    if any(type(token_id) is not int or not 0 <= token_id < 0xFFFFFFFF for token_id in decoder):
        return None
    if max(decoder) >= len(decoder) * 16 + 4096:
        return None

    blob = bytearray()
    offsets = array("I", [0])
    token_ids = array("I")
    try:
        for token_id, token in decoder.items():
            blob.extend(token_prefix)
            blob.extend(token.encode())
            offsets.append(len(blob))
            token_ids.append(token_id)
    except (UnicodeEncodeError, OverflowError):
        return None
    return encoder(r"(?!)", bytes(blob), offsets, token_ids, token_ids)


__all__ = [
    "EndOfWordBPE",
    "NativeWordBPE",
    "blenderbot_small_words",
    "ctrl_words",
    "native_bpe_decoder",
]
