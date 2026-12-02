# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared Python source for the JIT-compiled normalization and segmentation kernels."""

from __future__ import annotations

import heapq
import struct

import cython

from .sentencepiece_model_pb2 import BYTE, CONTROL, NORMAL, UNKNOWN, UNUSED, USER_DEFINED, ModelProto, NormalizerSpec, TrainerSpec

_MAX_RANK = 1 << 32
_SPACE = b"\xe2\x96\x81"
_SPACE_STR = "\u2581"
_UNK_PENALTY = 10.0


@cython.cfunc
@cython.inline
@cython.returns(cython.float)
@cython.locals(value=cython.double)
def _float32(value):
    # SentencePiece rounds each Viterbi update before resolving a tie.
    if cython.compiled:
        return cython.cast(cython.float, value)
    return struct.unpack("=f", struct.pack("=f", value))[0]


def _utf8_len(byte: int) -> int | None:
    if byte < 0x80:
        return 1
    if 0xC2 <= byte <= 0xDF:
        return 2
    if 0xE0 <= byte <= 0xEF:
        return 3
    if 0xF0 <= byte <= 0xF4:
        return 4
    return None


def _valid_utf8(data: bytes, start: int, end: int) -> bool:
    try:
        data[start:end].decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def _utf8_decode_replace(data: bytes) -> str:
    out = []
    index = 0
    size = len(data)
    while index < size:
        byte = data[index]
        length = _utf8_len(byte)
        if length is not None and index + length <= size and _valid_utf8(data, index, index + length):
            out.append(data[index:index + length].decode("utf-8"))
            index += length
        else:
            out.append("\ufffd")
            index += 1
    return "".join(out)


def _unit_offset(unit: int) -> int:
    return (unit >> 10) << ((unit & (1 << 9)) >> 6)


def _unit_label(unit: int) -> int:
    return unit & ((1 << 31) | 0xFF)


def _unit_has_leaf(unit: int) -> bool:
    return ((unit >> 8) & 1) == 1


def _unit_value(unit: int) -> int:
    return unit & ((1 << 31) - 1)


class _Darts:
    """Read-only Darts-clone double-array trie (the charsmap index)."""

    def __init__(self, blob: bytes):
        self.units = struct.unpack(f"<{len(blob) // 4}I", blob)

    @cython.locals(start=cython.Py_ssize_t, end=cython.Py_ssize_t, index=cython.Py_ssize_t,
                   data=bytes, byte=cython.uchar, node_pos=cython.ulonglong, unit=cython.uint)
    def common_prefix_search(self, data: bytes, start: int, end: int):
        units = self.units
        unit = units[0]
        node_pos = _unit_offset(unit)
        index = start
        while index < end:
            byte = data[index]
            node_pos ^= byte
            unit = units[node_pos]
            if _unit_label(unit) != byte:
                return
            node_pos ^= _unit_offset(unit)
            if _unit_has_leaf(unit):
                yield _unit_value(units[node_pos]), index + 1 - start
            index += 1


class _Normalizer:
    def __init__(self, spec: NormalizerSpec, trainer: TrainerSpec, user_defined: list[bytes] | None = None):
        self.spec = spec
        self.treat_whitespace_as_suffix = trainer.treat_whitespace_as_suffix
        self.user_defined_by_first: dict[int, list[bytes]] = {}
        for piece in sorted(user_defined or (), key=len, reverse=True):
            self.user_defined_by_first.setdefault(piece[0], []).append(piece)
        self.trie = None
        self.normalized = b""
        if spec.precompiled_charsmap:
            blob = spec.precompiled_charsmap
            size = struct.unpack("<I", blob[:4])[0]
            self.trie = _Darts(blob[4:4 + size])
            self.normalized = blob[4 + size:]

    def _prefix(self, data: bytes, pos: int) -> tuple[bytes, int]:
        end = len(data)
        # User-defined symbols bypass the charsmap, exactly as the C++
        # PrefixMatcher does before NormalizePrefix falls back to the trie.
        for candidate in self.user_defined_by_first.get(data[pos], ()):
            if data.startswith(candidate, pos):
                return candidate, len(candidate)
        best_length = 0
        best_value = 0
        if self.trie is not None:
            for value, length in self.trie.common_prefix_search(data, pos, end):
                if best_length == 0 or length > best_length:
                    best_length = length
                    best_value = value
        if best_length == 0 or best_length > end - pos or best_value >= len(self.normalized):
            byte = data[pos]
            length = _utf8_len(byte)
            if length is None or pos + length > end or not _valid_utf8(data, pos, pos + length):
                return b"\xef\xbf\xbd", 1
            return data[pos:pos + length], length
        nul = self.normalized.find(b"\x00", best_value)
        return self.normalized[best_value:nul], best_length

    def normalize(self, text: str) -> bytes:
        data = text.encode("utf-8")
        if not data:
            return b""
        spec = self.spec
        pos = 0
        end = len(data)
        if spec.remove_extra_whitespaces:
            while pos < end:
                replacement, consumed = self._prefix(data, pos)
                if replacement != b" ":
                    break
                pos += consumed
        if pos == end:
            return b""
        out = bytearray()
        space = _SPACE if spec.escape_whitespaces else b" "
        if not self.treat_whitespace_as_suffix and spec.add_dummy_prefix:
            out += space
        is_prev_space = spec.remove_extra_whitespaces
        while pos < end:
            replacement, consumed = self._prefix(data, pos)
            if is_prev_space:
                while replacement.startswith(b" "):
                    replacement = replacement[1:]
            for byte in replacement:
                if byte == 0x20:
                    out += space
                else:
                    out.append(byte)
            if replacement:
                is_prev_space = replacement.endswith(b" ")
            pos += consumed
            if not spec.remove_extra_whitespaces:
                is_prev_space = False
        if spec.remove_extra_whitespaces:
            while out.endswith(space):
                del out[-len(space):]
        if self.treat_whitespace_as_suffix and spec.add_dummy_prefix:
            out += space
        return bytes(out)


class _Vocab:
    def __init__(self, proto: ModelProto):
        self.proto = proto
        self.pieces = proto.pieces
        self.piece_to_id: dict[str, int] = {}
        self.piece_bytes_to_id: dict[bytes, int] = {}
        self.scores: list[float] = []
        self.types: list[int] = []
        self.unk_id = -1
        byte_fallback = proto.trainer_spec.byte_fallback
        for index, piece in enumerate(self.pieces):
            self.scores.append(piece.score)
            self.types.append(piece.type)
            self.piece_to_id[piece.piece] = index
            # The C++ loader treats a NUL piece as UNUSED when byte fallback is
            # on; it must not shadow the <0x00> byte piece during segmentation.
            if not (piece.piece == "\x00" and byte_fallback):
                self.piece_bytes_to_id[piece.piece.encode()] = index
            if piece.type == UNKNOWN:
                self.unk_id = index
        if self.unk_id < 0:
            self.unk_id = proto.trainer_spec.unk_id
        self.byte_pieces = [f"<0x{value:02X}>" for value in range(256)]
        self.byte_ids = [self.piece_to_id.get(piece, -1) for piece in self.byte_pieces]
        if byte_fallback and any(i < 0 or self.types[i] != BYTE for i in self.byte_ids):
            raise RuntimeError("incomplete SentencePiece byte fallback vocabulary")
        self.min_score = min((piece.score for piece in self.pieces if piece.type == NORMAL), default=0.0)
        self.has_internal_space = self._detect_internal_space()

    def _detect_internal_space(self) -> bool:
        for piece in self.pieces:
            if piece.type in (CONTROL, UNKNOWN, BYTE):
                continue
            remainder = piece.piece
            if remainder.startswith(_SPACE_STR):
                remainder = remainder[1:]
            if _SPACE_STR in remainder:
                return True
        return False


class _BPEEncoder:
    def __init__(self, vocab: _Vocab):
        self.vocab = vocab
        self.piece_to_id = vocab.piece_bytes_to_id
        self.unk_id = vocab.unk_id
        self.scores = vocab.scores
        self.types = vocab.types
        self.user_defined = sorted(
            (piece.piece.encode() for piece in vocab.pieces if piece.type == USER_DEFINED),
            key=len,
            reverse=True,
        )
        self._user_defined_by_first: dict[int, list[bytes]] = {}
        for piece in self.user_defined:
            self._user_defined_by_first.setdefault(piece[0], []).append(piece)

    def _split(self, data: bytes) -> tuple[list[bytes], list[bool]]:
        symbols = []
        frozen = []
        pos = 0
        end = len(data)
        while pos < end:
            match = None
            is_frozen = False
            for candidate in self._user_defined_by_first.get(data[pos], ()):
                if data.startswith(candidate, pos):
                    match = candidate
                    is_frozen = True
                    break
            if match is None:
                byte = data[pos]
                length = _utf8_len(byte)
                if length is None or pos + length > end or not _valid_utf8(data, pos, pos + length):
                    length = 1
                match = data[pos:pos + length]
            symbols.append(match)
            frozen.append(is_frozen)
            pos += len(match)
        return symbols, frozen

    def encode(self, data: bytes) -> list[tuple[bytes, int]]:
        if not data:
            return []
        symbols, frozen = self._split(data)
        count = len(symbols)
        prev = list(range(-1, count - 1))
        nxt = list(range(1, count + 1))
        nxt[-1] = -1
        alive = [True] * count
        frozen = list(frozen)
        piece_to_id = self.piece_to_id
        scores = self.scores
        types = self.types
        unk_id = self.unk_id
        heap: list[tuple[float, int, int, int]] = []
        rev_merge: dict[bytes, tuple[bytes, bytes]] = {}

        def add(left: int, right: int) -> None:
            if left < 0 or right < 0 or not alive[left] or not alive[right] or frozen[left] or frozen[right]:
                return
            merged = symbols[left] + symbols[right]
            piece_id = piece_to_id.get(merged)
            if piece_id is None or piece_id == unk_id or types[piece_id] not in (NORMAL, USER_DEFINED, UNUSED):
                return
            heapq.heappush(heap, (-scores[piece_id], left, right, len(merged)))

        for index in range(count - 1):
            add(index, index + 1)

        while heap:
            _, left, right, size = heapq.heappop(heap)
            if not alive[left] or not alive[right] or frozen[left] or frozen[right]:
                continue
            if len(symbols[left]) + len(symbols[right]) != size or nxt[left] != right:
                continue
            merged = symbols[left] + symbols[right]
            piece_id = piece_to_id.get(merged)
            if piece_id is None or piece_id == unk_id or types[piece_id] not in (NORMAL, USER_DEFINED, UNUSED):
                continue
            if types[piece_id] == UNUSED:
                rev_merge[merged] = (symbols[left], symbols[right])
            symbols[left] = merged
            alive[right] = False
            nxt[left] = nxt[right]
            if nxt[left] >= 0:
                prev[nxt[left]] = left
            add(prev[left], left)
            add(left, nxt[left])

        output: list[tuple[bytes, int]] = []

        def resegment(piece: bytes, depth: int = 0) -> None:
            piece_id = piece_to_id.get(piece)
            if depth > 100 or piece_id is None or piece_id == unk_id:
                output.append((piece, unk_id))
                return
            if types[piece_id] != UNUSED:
                output.append((piece, piece_id))
                return
            parts = rev_merge.get(piece)
            if parts is None:
                output.append((piece, unk_id))
                return
            resegment(parts[0], depth + 1)
            resegment(parts[1], depth + 1)

        index = 0
        while index >= 0:
            if alive[index]:
                resegment(symbols[index])
            index = nxt[index]
        return output


class _UnigramEncoder:
    def __init__(self, vocab: _Vocab):
        self.vocab = vocab
        self.unk_id = vocab.unk_id
        self.unk_score = _float32(vocab.min_score - _UNK_PENALTY)
        self.trie: dict[int, dict] = {}
        for index, piece in enumerate(vocab.pieces):
            if piece.type not in (NORMAL, USER_DEFINED, UNUSED):
                continue
            node = self.trie
            for byte in piece.piece.encode():
                node = node.setdefault(byte, {})
            node[None] = index
        self.scores = [
            _float32(0.1 * (len(piece.piece.encode()) - 1)) if piece.type == USER_DEFINED else piece.score
            for piece in vocab.pieces
        ]
        self.types = vocab.types

    @cython.locals(data=bytes, starts_at=cython.Py_ssize_t, key_pos=cython.Py_ssize_t,
                   char_length=cython.Py_ssize_t, size=cython.Py_ssize_t, candidate=cython.float,
                   score_here=cython.float, frontier=cython.Py_ssize_t)
    def encode(self, data: bytes) -> list[tuple[bytes, int]]:
        if not data:
            return []
        size = len(data)
        best_score = [0.0] * (size + 1)
        best_start = [-1] * (size + 1)
        best_id = [-1] * (size + 1)
        trie = self.trie
        scores = self.scores
        types = self.types
        starts_at = 0
        frontier = 0
        while starts_at < size:
            score_here = best_score[starts_at]
            if abs(score_here) > 100000.0:
                for pos in range(starts_at, frontier + 1):
                    if best_start[pos] >= 0:
                        best_score[pos] = _float32(best_score[pos] - score_here)
                score_here = 0.0
            byte = data[starts_at]
            char_length = _utf8_len(byte) or 1
            if char_length > 1 and (starts_at + char_length > size or not _valid_utf8(data, starts_at, starts_at + char_length)):
                char_length = 1
            node = trie
            key_pos = starts_at
            has_single_node = False
            while key_pos < size:
                node = node.get(data[key_pos])
                if node is None:
                    break
                key_pos += 1
                piece_id = node.get(None)
                if piece_id is not None and piece_id < len(scores):
                    if types[piece_id] == UNUSED:
                        continue
                    length = key_pos - starts_at
                    frontier = max(frontier, key_pos)
                    candidate = _float32(scores[piece_id] + score_here)
                    if best_start[key_pos] == -1 or candidate > best_score[key_pos]:
                        best_score[key_pos] = candidate
                        best_start[key_pos] = starts_at
                        best_id[key_pos] = piece_id
                    if length == char_length:
                        has_single_node = True
            if not has_single_node:
                end = starts_at + char_length
                frontier = max(frontier, end)
                candidate = _float32(self.unk_score + score_here)
                if best_start[end] == -1 or candidate > best_score[end]:
                    best_score[end] = candidate
                    best_start[end] = starts_at
                    best_id[end] = self.unk_id
            starts_at += char_length
        output = []
        ends_at = size
        while ends_at > 0:
            start = best_start[ends_at]
            output.append((data[start:ends_at], best_id[ends_at]))
            ends_at = start
        output.reverse()
        return output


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
