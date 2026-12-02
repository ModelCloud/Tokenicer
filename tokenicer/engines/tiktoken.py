# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dependency-free tiktoken BPE engine for tokenizer ports.

This is a small port of the encoding/decoding paths of openai/tiktoken (MIT).
It keeps the same merge order, special-token rules, and regex pre-tokenization
as the Rust implementation, using pypcre (PCRE2) for pre-tokenization.  The
result is a drop-in ``Encoding`` class and ``load_tiktoken_bpe`` reader for
Qwen, Kimi, and ChatGLM vocabularies.
"""

from __future__ import annotations

import base64
import hashlib
import heapq
import os
from functools import lru_cache
from typing import AbstractSet, Collection, Sequence
from urllib.request import urlopen

import pcre


_MAX_RANK = 1 << 32
_CACHE_LIMIT = 1 << 18
_CLASS_INTERSECTION = pcre.compile(r"\[(.*?)&&\[\^(.*?)\]\]", pcre.DOTALL)


def read_file(path: str) -> bytes:
    path = os.fspath(path)
    if "://" not in path:
        with open(path, "rb") as file:
            return file.read()
    if path.startswith(("http://", "https://")):
        with urlopen(path, timeout=30) as response:
            return response.read()
    raise ValueError(f"unsupported tiktoken BPE path: {path!r}")


def load_tiktoken_bpe(tiktoken_bpe_file: str, expected_hash: str | None = None) -> dict[bytes, int]:
    """Read a ``base64 token`` + ``rank`` vocabulary, verifying the optional SHA-256."""

    contents = read_file(tiktoken_bpe_file)
    if expected_hash is not None and hashlib.sha256(contents).hexdigest() != expected_hash:
        raise ValueError(
            f"Hash mismatch for data downloaded from {tiktoken_bpe_file} (expected {expected_hash})."
        )
    ranks: dict[bytes, int] = {}
    for line in contents.splitlines():
        if not line:
            continue
        try:
            token, rank = line.split()
            ranks[base64.b64decode(token, validate=True)] = int(rank)
        except Exception as error:
            raise ValueError(f"Error parsing line {line!r} in {tiktoken_bpe_file}") from error
    return ranks


def _byte_pair_merge_small(piece: bytes, ranks: dict[bytes, int]) -> list[int]:
    """tiktoken's O(n^2) merge for the short pieces that dominate real text."""

    size = len(piece)
    if size == 1:
        return [ranks[piece]]
    parts = []
    min_rank = (_MAX_RANK, _MAX_RANK)
    for index in range(size - 1):
        rank = ranks.get(piece[index:index + 2], _MAX_RANK)
        if rank < min_rank[0]:
            min_rank = (rank, index)
        parts.append((index, rank))
    parts.append((size - 1, _MAX_RANK))
    parts.append((size, _MAX_RANK))

    def get_rank(parts, index):
        if index + 3 < len(parts):
            return ranks.get(piece[parts[index][0]:parts[index + 3][0]], _MAX_RANK)
        return _MAX_RANK

    while min_rank[0] != _MAX_RANK:
        index = min_rank[1]
        if index > 0:
            parts[index - 1] = (parts[index - 1][0], get_rank(parts, index - 1))
        parts[index] = (parts[index][0], get_rank(parts, index))
        del parts[index + 1]
        min_rank = (_MAX_RANK, _MAX_RANK)
        for candidate, (_, rank) in enumerate(parts[:-1]):
            if rank < min_rank[0]:
                min_rank = (rank, candidate)
    return [ranks[piece[parts[index][0]:parts[index + 1][0]]] for index in range(len(parts) - 1)]


def _byte_pair_merge_large(piece: bytes, ranks: dict[bytes, int]) -> list[int]:
    """Heap-based merge for long runs (e.g. whitespace or truncated UTF-8)."""

    size = len(piece)
    starts = list(range(size))
    ends = list(range(1, size + 1))
    prev = list(range(-1, size - 1))
    nxt = list(range(1, size + 1))
    nxt[-1] = -1
    alive = [True] * size
    heap: list[tuple[int, int, int, int]] = []

    def add(left: int, right: int) -> None:
        if left < 0 or right < 0 or not alive[left] or not alive[right] or nxt[left] != right:
            return
        rank = ranks.get(piece[starts[left]:ends[right]])
        if rank is not None:
            heapq.heappush(heap, (rank, left, right, ends[right]))

    for index in range(size - 1):
        add(index, index + 1)

    while heap:
        rank, left, right, end = heapq.heappop(heap)
        if not alive[left] or not alive[right] or nxt[left] != right or ends[right] != end:
            continue
        merged = piece[starts[left]:end]
        if ranks.get(merged) != rank:
            continue
        ends[left] = end
        alive[right] = False
        nxt[left] = nxt[right]
        if nxt[left] >= 0:
            prev[nxt[left]] = left
        add(prev[left], left)
        add(left, nxt[left])

    output = []
    index = 0
    while index >= 0:
        if alive[index]:
            output.append(ranks[piece[starts[index]:ends[index]]])
        index = nxt[index]
    return output


def byte_pair_encode(piece: bytes, ranks: dict[bytes, int]) -> list[int]:
    if not piece:
        return []
    if len(piece) == 1:
        return [ranks[piece]]
    if piece in ranks:
        return [ranks[piece]]
    if len(piece) < 100:
        return _byte_pair_merge_small(piece, ranks)
    return _byte_pair_merge_large(piece, ranks)


def _translate_rust_class_intersection(pattern: str) -> str:
    """Rewrite Rust-regex ``[A&&[^B]]`` classes for PCRE2.

    PCRE2 (as bundled by PyPcre) does not implement Rust's character-class
    intersection.  ``[A&&[^B]]`` is exactly "one character from A that is not
    in B", which PCRE2 expresses as ``(?:(?!B)[A])``.
    """

    output = []
    index = 0
    while index < len(pattern):
        if pattern[index] == "\\":
            output.append(pattern[index:index + 2])
            index += 2
            continue
        if pattern[index] != "[":
            output.append(pattern[index])
            index += 1
            continue
        depth = 1
        end = index + 1
        while end < len(pattern) and depth:
            if pattern[end] == "\\":
                end += 2
                continue
            if pattern[end] == "[":
                depth += 1
            elif pattern[end] == "]":
                depth -= 1
            end += 1
        character_class = pattern[index:end]
        match = _CLASS_INTERSECTION.fullmatch(character_class)
        if match:
            output.append(f"(?:(?!(?:[{match.group(2)}]))[{match.group(1)}])")
            index = end
            continue
        output.append(character_class)
        index = end
    return "".join(output)


@lru_cache(maxsize=128)
def _special_regex(special_tokens: frozenset[str]):
    if not special_tokens:
        return None
    # Longest first so overlapping specials resolve deterministically.
    parts = [pcre.escape(token) for token in sorted(special_tokens, key=len, reverse=True)]
    return pcre.compile("|".join(parts))


class Encoding:
    """A dependency-free drop-in for ``tiktoken.Encoding``."""

    def __init__(
        self,
        name: str,
        *,
        pat_str: str,
        mergeable_ranks: dict[bytes, int],
        special_tokens: dict[str, int],
        explicit_n_vocab: int | None = None,
    ):
        self.name = name
        self._pat_str = pat_str
        self._mergeable_ranks = mergeable_ranks
        self._special_tokens = special_tokens
        self.max_token_value = max(
            max(mergeable_ranks.values()), max(special_tokens.values(), default=0)
        )
        if explicit_n_vocab:
            assert len(mergeable_ranks) + len(special_tokens) == explicit_n_vocab
            assert self.max_token_value == explicit_n_vocab - 1
        # Kimi's vocabulary uses Rust-style class intersection
        # (``[\p{Lu}&&[^\p{Han}]]``), which is rewritten for PCRE2.
        self._pat = pcre.compile(_translate_rust_class_intersection(pat_str))
        # PyPcre 0.6.6 has a quadratic finditer() path on non-ASCII subjects
        # (fixed in ModelCloud/PyPcre#139).  The tiktoken patterns have no
        # capture groups, so findall() returns the same full-match strings on
        # the fast C path.
        self._findall_full_matches = self._pat.groups == 0
        self._special_token_values = set(special_tokens.values())
        if "" in special_tokens:
            raise ValueError("special token strings must be non-empty")
        self._special_regex = _special_regex(frozenset(special_tokens))
        self._decoder = {value: key for key, value in mergeable_ranks.items()}
        if len(self._decoder) != len(mergeable_ranks):
            raise ValueError(
                "Encoder and decoder must be of equal length; duplicate token indices in encoder?"
            )
        self._special_decoder = {value: key.encode() for key, value in special_tokens.items()}
        self._bpe_cache: dict[bytes, tuple[int, ...]] = {}

    def __repr__(self) -> str:
        return f"<Encoding {self.name!r}>"

    @property
    def n_vocab(self) -> int:
        return self.max_token_value + 1

    @property
    def special_tokens_set(self) -> set[str]:
        return set(self._special_tokens)

    @property
    def eot_token(self) -> int:
        return self._special_tokens["<|endoftext|>"]

    def _encode_piece(self, piece: bytes) -> tuple[int, ...]:
        cached = self._bpe_cache.get(piece)
        if cached is None:
            cached = tuple(byte_pair_encode(piece, self._mergeable_ranks))
            if len(self._bpe_cache) >= _CACHE_LIMIT:
                self._bpe_cache.clear()
            self._bpe_cache[piece] = cached
        return cached

    def _encode_ordinary_range(self, text: str, start: int, end: int, output: list[int]) -> None:
        if start >= end:
            return
        ranks = self._mergeable_ranks
        if self._findall_full_matches:
            matches = self._pat.findall(text[start:end])
        else:
            matches = (match.group() for match in self._pat.finditer(text[start:end]))
        for match in matches:
            if not match:
                continue
            piece = match.encode("utf-8")
            token = ranks.get(piece)
            if token is not None:
                output.append(token)
            else:
                output.extend(self._encode_piece(piece))

    def encode_ordinary(self, text: str) -> list[int]:
        try:
            output: list[int] = []
            self._encode_ordinary_range(text, 0, len(text), output)
            return output
        except UnicodeEncodeError:
            text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
            output = []
            self._encode_ordinary_range(text, 0, len(text), output)
            return output

    def _raise_disallowed(self, token: str):
        raise ValueError(
            f"Encountered text corresponding to disallowed special token {token!r}.\n"
            "If you want this text to be encoded as a special token, pass it to `allowed_special`, e.g. "
            f"`allowed_special={{{token!r}, ...}}`.\n"
            "If you want this text to be encoded as normal text, disable the check for this token by passing "
            f"`disallowed_special=(enc.special_tokens_set - {{{token!r}}})`.\n"
            "To disable this check for all special tokens, pass `disallowed_special=()`.\n"
        )

    def encode(
        self,
        text: str,
        *,
        allowed_special: str | AbstractSet[str] = frozenset(),
        disallowed_special: str | Collection[str] = "all",
    ) -> list[int]:
        if allowed_special == "all":
            allowed_special = self.special_tokens_set
        if disallowed_special == "all":
            disallowed_special = self.special_tokens_set - allowed_special
        if disallowed_special:
            if not isinstance(disallowed_special, frozenset):
                disallowed_special = frozenset(disallowed_special)
            if disallowed_special:
                pattern = _special_regex(disallowed_special)
                if pattern is not None:
                    try:
                        match = pattern.search(text)
                    except UnicodeEncodeError:
                        text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
                        match = pattern.search(text)
                    if match is not None:
                        self._raise_disallowed(match.group())

        try:
            return self._encode(text, allowed_special)
        except UnicodeEncodeError:
            text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
            return self._encode(text, allowed_special)

    def _encode(self, text: str, allowed_special) -> list[int]:
        output: list[int] = []
        if self._special_regex is None or not allowed_special:
            self._encode_ordinary_range(text, 0, len(text), output)
            return output
        start = 0
        start_find = 0
        size = len(text)
        while True:
            match = self._special_regex.search(text, start_find)
            while match is not None and match.group() not in allowed_special:
                start_find = match.start() + 1
                match = self._special_regex.search(text, start_find)
            end = size if match is None else match.start()
            self._encode_ordinary_range(text, start, end, output)
            if match is None:
                break
            output.append(self._special_tokens[match.group()])
            start = match.end()
            start_find = start
        return output

    def encode_single_token(self, text_or_bytes: str | bytes) -> int:
        if isinstance(text_or_bytes, str):
            text_or_bytes = text_or_bytes.encode("utf-8")
        token = self._mergeable_ranks.get(text_or_bytes)
        if token is not None:
            return token
        try:
            special = text_or_bytes.decode("utf-8")
        except UnicodeDecodeError:
            special = None
        if special is not None and special in self._special_tokens:
            return self._special_tokens[special]
        raise KeyError(text_or_bytes)

    def encode_single_piece(self, text_or_bytes: str | bytes) -> list[int]:
        if isinstance(text_or_bytes, str):
            text_or_bytes = text_or_bytes.encode("utf-8")
        token = self._mergeable_ranks.get(text_or_bytes)
        if token is not None:
            return [token]
        return byte_pair_encode(text_or_bytes, self._mergeable_ranks)

    def decode_bytes(self, tokens: Sequence[int]) -> bytes:
        output = bytearray()
        for token in tokens:
            data = self._decoder.get(token)
            if data is None:
                data = self._special_decoder.get(token)
            if data is None:
                raise KeyError(token)
            output += data
        return bytes(output)

    def decode(self, tokens: Sequence[int], errors: str = "replace") -> str:
        return self.decode_bytes(tokens).decode("utf-8", errors=errors)

    def decode_single_token_bytes(self, token: int) -> bytes:
        data = self._decoder.get(token)
        if data is None:
            data = self._special_decoder.get(token)
        if data is None:
            raise KeyError(token)
        return data

    def decode_tokens_bytes(self, tokens: Sequence[int]) -> list[bytes]:
        return [self.decode_single_token_bytes(token) for token in tokens]

    def token_byte_values(self) -> list[bytes]:
        return sorted(self._mergeable_ranks)

    def is_special_token(self, token: int) -> bool:
        return token in self._special_token_values

    def __getstate__(self):
        return {
            "name": self.name,
            "pat_str": self._pat_str,
            "mergeable_ranks": self._mergeable_ranks,
            "special_tokens": self._special_tokens,
        }

    def __setstate__(self, state):
        self.__init__(**state)


__all__ = ["Encoding", "byte_pair_encode", "load_tiktoken_bpe", "read_file"]
