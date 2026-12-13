# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

"""Pair-ranked BPE for legacy Salesforce CTRL checkpoints."""

import operator
from itertools import pairwise

import pcre

_WORDS = pcre.compile(r"\S+\n?")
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
            for rank, line in enumerate(stream):
                if not line.strip() or line.startswith("#version:"):
                    continue
                pair = line.split()
                # The release contains Unicode whitespace entries. Its reader
                # splits on Unicode whitespace and uses the first two fields.
                if len(pair) >= 2:
                    self._ranks[pair[0], pair[1]] = rank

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
        ids = []
        for index, block in enumerate(blocks):
            if index:
                ids.append(self._unk_id)
            for word in _WORDS.findall(block):
                ids.extend(self._word_ids(word))
        return ids

    def decode(self, ids):
        pieces = (
            self._decoder.get(operator.index(token_id), self._unk_token)
            for token_id in ids
        )
        return " ".join(pieces).replace("@@ ", "").strip()
