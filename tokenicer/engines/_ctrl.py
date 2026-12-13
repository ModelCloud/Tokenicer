# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

"""Pair-ranked BPE for legacy Salesforce CTRL checkpoints."""

import operator
from array import array
from itertools import pairwise

import pcre

from ._jit import native
from .config import EngineConfig

_WORD_PATTERN = r"\S+\n?"
_WORDS = pcre.compile(_WORD_PATTERN)
_END = "</w>"
_CONTINUATION = "@@"


class _CtrlBPE:
    def __init__(self, vocab, merges_file, unk_token, *, split_special_tokens=False):
        if not isinstance(unk_token, str) or not unk_token or unk_token not in vocab:
            raise ValueError("Tokenicer: CTRL vocabulary is missing its unknown token")
        if not all(
            type(token_id) is int and 0 <= token_id <= 0xFFFFFFFF
            for token_id in vocab.values()
        ):
            raise ValueError("Tokenicer: CTRL vocabulary contains an invalid token ID")
        self._vocab = vocab
        self._decoder = {token_id: token for token, token_id in vocab.items()}
        self._unk_token = unk_token
        self._unk_id = vocab[unk_token]
        self._split_special_tokens = split_special_tokens
        self._ranks = {}
        with merges_file.open(encoding="utf-8") as stream:
            rows = (line.split() for line in stream if not line.startswith("#version:"))
            for rank, pair in enumerate(rows):
                # The release contains Unicode whitespace entries. Its reader
                # splits on Unicode whitespace and uses the first two fields.
                if len(pair) >= 2:
                    self._ranks[pair[0], pair[1]] = rank

        self._bind_native()

    def _bind_native(self):
        backend = native(EngineConfig())
        self._native = None
        self._native_decoder = None
        if backend is None or not hasattr(backend, "PairBPE"):
            return
        symbols = {}
        merges = array("I")
        ranks = self._ranks
        for left, right in sorted(ranks, key=ranks.__getitem__):
            merged = left + right
            merges.extend(
                symbols.setdefault(symbol, len(symbols) + 1)
                for symbol in (left, right, merged)
            )
        # Characters with no incoming or outgoing merge still emit their
        # vocabulary ID. Include both their unmarked and final forms here.
        for token in self._vocab:
            if len(token) == 1:
                symbol = token + _END
                symbols.setdefault(symbol, len(symbols) + 1)
            if len(token) == len(_CONTINUATION) + 1 and token.endswith(_CONTINUATION):
                symbol = token[0]
                symbols.setdefault(symbol, len(symbols) + 1)
        outputs = array("I", [self._unk_id, self._unk_id])
        scalars = set()
        for symbol in symbols:
            unmarked = symbol.removesuffix(_END)
            if len(unmarked) == 1:
                scalars.add(unmarked)
            outputs.extend(
                (
                    self._vocab.get(symbol + _CONTINUATION, self._unk_id),
                    self._vocab.get(unmarked, self._unk_id),
                )
            )
        characters = array("I")
        for scalar in sorted(scalars):
            characters.extend(
                (
                    ord(scalar),
                    symbols.get(scalar, 0),
                    symbols.get(scalar + _END, 0),
                )
            )
        self._native = backend.PairBPE(merges, _WORD_PATTERN, characters, outputs)
        self._native_decoder = self._build_native_decoder(backend)

    def _build_native_decoder(self, backend):
        decoder = self._decoder
        if max(decoder) >= min(0xFFFFFFFF, len(decoder) * 16 + 4096):
            return None
        blob = bytearray()
        offsets = array("I", [0])
        ids = array("I")
        for token_id, token in decoder.items():
            blob.extend((token + " ").replace("@@ ", "").encode())
            offsets.append(len(blob))
            ids.append(token_id)
        # The table is used only for decode. Distinct IDs may share a spelling
        # after removing continuation markers.
        return backend.Encoder(r"(?!)", bytes(blob), offsets, ids, ids)

    def __getstate__(self):
        state = self.__dict__.copy()
        for field in ("_native", "_native_decoder"):
            state.pop(field, None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._bind_native()

    def _token_to_id(self, token):
        return self._vocab.get(token)

    def _word_ids(self, word):
        pieces = [*word[:-1], word[-1] + _END]
        ranks = self._ranks
        while len(pieces) > 1:
            candidates = (pair for pair in pairwise(pieces) if pair in ranks)
            best = min(candidates, key=ranks.__getitem__, default=None)
            if best is None:
                break
            left, right = best
            merged = left + right
            replacement = []
            index = 0
            while index < len(pieces):
                if (
                    index + 1 < len(pieces)
                    and pieces[index] == left
                    and pieces[index + 1] == right
                ):
                    replacement.append(merged)
                    index += 2
                else:
                    replacement.append(pieces[index])
                    index += 1
            pieces = replacement

        vocab = self._vocab
        ids = [vocab.get(piece + _CONTINUATION, self._unk_id) for piece in pieces[:-1]]
        ids.append(vocab.get(pieces[-1].removesuffix(_END), self._unk_id))
        return ids

    def encode(self, text):
        blocks = [text] if self._split_special_tokens else text.split(self._unk_token)
        if self._native is not None and len(blocks) == 1:
            return self._native.encode(text)
        ids = []
        for index, block in enumerate(blocks):
            if index:
                ids.append(self._unk_id)
            if self._native is not None:
                ids.extend(self._native.encode(block))
            else:
                for word in _WORDS.findall(block):
                    ids.extend(self._word_ids(word))
        return ids

    def decode(self, ids):
        if self._native_decoder is not None and type(ids) in (list, tuple) and ids:
            last = operator.index(ids[-1])
            if last in self._decoder:
                try:
                    decoded = self._native_decoder.decode_str(ids)
                except (KeyError, OverflowError):
                    pass
                else:
                    # The native table removed the space after each piece.
                    # A trailing continuation marker without a space survives.
                    if self._decoder[last].endswith(_CONTINUATION):
                        decoded += _CONTINUATION
                    return decoded.strip()
        pieces = (
            self._decoder.get(operator.index(token_id), self._unk_token)
            for token_id in ids
        )
        return " ".join(pieces).replace("@@ ", "").strip()
