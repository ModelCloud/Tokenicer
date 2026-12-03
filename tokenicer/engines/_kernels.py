# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared Python source for the JIT-compiled normalization and segmentation kernels."""

from __future__ import annotations

import heapq
import struct
from array import array
from functools import lru_cache
from math import isfinite

import cython

if cython.compiled:
    from cython.cimports.libc.math import INFINITY
    from cython.cimports.libc.string import memcmp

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


@cython.cfunc
@cython.inline
@cython.returns(cython.int)
@cython.locals(data=bytes, pos=cython.Py_ssize_t, end=cython.Py_ssize_t,
               first=cython.uchar, second=cython.uchar)
def _utf8_width(data, pos, end):
    """Width of a scalar, or zero for malformed or truncated UTF-8."""
    first = data[pos]
    if first < 0x80:
        return 1
    if first < 0xC2 or first > 0xF4 or end - pos < 2:
        return 0
    second = data[pos + 1]
    if not 0x80 <= second <= 0xBF:
        return 0
    if first < 0xE0:
        return 2
    if end - pos < 3 or not 0x80 <= data[pos + 2] <= 0xBF:
        return 0
    if first < 0xF0:
        if (first == 0xE0 and second < 0xA0) or (first == 0xED and second >= 0xA0):
            return 0
        return 3
    if end - pos < 4 or not 0x80 <= data[pos + 3] <= 0xBF:
        return 0
    if (first == 0xF0 and second < 0x90) or (first == 0xF4 and second >= 0x90):
        return 0
    return 4


def _utf8_decode_replace(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    out = []
    index = 0
    size = len(data)
    while index < size:
        length = _utf8_width(data, index, size)
        if length:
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
        self.simple_whitespace = not spec.precompiled_charsmap and not user_defined and not spec.remove_extra_whitespaces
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
            length = _utf8_width(data, pos, end)
            if not length:
                return b"\xef\xbf\xbd", 1
            return data[pos:pos + length], length
        nul = self.normalized.find(b"\x00", best_value)
        return self.normalized[best_value:nul], best_length

    @cython.locals(data=bytes, units=tuple, root=cython.uint, node=cython.uint,
                   unit=cython.uint, byte=cython.uchar, pos=cython.Py_ssize_t,
                   run=cython.Py_ssize_t, end=cython.Py_ssize_t, probe=cython.Py_ssize_t,
                   may_replace=cython.bint, has_symbols=cython.bint)
    def normalize(self, text: str) -> bytes:
        data = text.encode("utf-8")
        if not data:
            return b""
        spec = self.spec
        if self.simple_whitespace:
            space = _SPACE if spec.escape_whitespaces else b" "
            if spec.escape_whitespaces:
                data = data.replace(b" ", space)
            if spec.add_dummy_prefix:
                return data + space if self.treat_whitespace_as_suffix else space + data
            return data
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
        # Copy unchanged UTF-8 spans together. A trie path alone does not
        # require normalization: only a leaf matching this input does.
        units = self.trie.units if self.trie is not None else ()
        root = _unit_offset(units[0]) if units else 0
        symbols = self.user_defined_by_first
        has_symbols = bool(symbols)
        run = pos
        while pos < end:
            byte = data[pos]
            may_replace = has_symbols and byte in symbols
            if units and not may_replace:
                node = root
                probe = pos
                while probe < end:
                    node ^= data[probe]
                    unit = units[node]
                    if (unit & 0x800000ff) != data[probe]:
                        break
                    if unit & 0x100:
                        may_replace = True
                        break
                    node ^= (unit >> 10) << ((unit & 0x200) >> 6)
                    probe += 1
            if not may_replace and byte != 0x20:
                # data comes from str.encode(), so this is a complete scalar.
                pos += 1 if byte < 0x80 else (2 if byte < 0xe0 else (3 if byte < 0xf0 else 4))
                continue
            if pos > run:
                out += data[run:pos]
                is_prev_space = False
            if not may_replace:
                if not is_prev_space:
                    out += space
                is_prev_space = spec.remove_extra_whitespaces
                pos += 1
                run = pos
                continue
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
            run = pos
            if not spec.remove_extra_whitespaces:
                is_prev_space = False
        if run < end:
            out += data[run:end]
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
        self.decoded = [piece.piece.replace(_SPACE_STR, " ") for piece in self.pieces]

        self.strip_bos = proto.normalizer_spec.add_dummy_prefix or proto.normalizer_spec.remove_extra_whitespaces
        self.unk_surface = proto.trainer_spec.unk_surface
        self.byte_fallback = byte_fallback
        self.byte_values = {i: value for value, i in enumerate(self.byte_ids) if i >= 0}

    @cython.locals(result=list, output=list, byte_ids=list, previous_unknown=cython.bint)
    def encode_ids(self, result):
        unk_id = self.unk_id
        output = []
        byte_ids = self.byte_ids
        byte_fallback = self.byte_fallback
        previous_unknown = False
        for piece, piece_id in result:
            if piece_id != unk_id:
                output.append(piece_id)
            elif byte_fallback:
                for byte in piece:
                    output.append(byte_ids[byte])
            elif not previous_unknown:
                output.append(unk_id)
            previous_unknown = piece_id == unk_id
        return output

    @cython.locals(index=cython.Py_ssize_t, end=cython.Py_ssize_t, size=cython.Py_ssize_t,
                   ids=list, types=list, decoded=list, is_bos_ws=cython.bint)
    def decode_ids(self, ids, surfaces, denormalizer):
        out = []
        index = 0
        size = len(ids)
        is_bos_ws = True
        types = self.types
        decoded = self.decoded
        pieces = self.pieces
        strip_bos = self.strip_bos
        while index < size:
            piece_id = ids[index]
            if piece_id < 0 or piece_id >= len(types):
                raise RuntimeError(f"Invalid id: {piece_id}")
            piece_type = types[piece_id]
            if piece_type == NORMAL and not is_bos_ws:
                out.append(decoded[piece_id])
                index += 1
                continue
            if piece_type == BYTE:
                end = index
                byte_buffer = bytearray()
                while end < size and 0 <= ids[end] < len(types) and types[ids[end]] == BYTE:
                    value = self.byte_values.get(ids[end])
                    if value is None:
                        value = int(pieces[ids[end]].piece[3:5], 16)
                    byte_buffer.append(value)
                    end += 1
                out.append(_utf8_decode_replace(bytes(byte_buffer)))
                is_bos_ws = False
                index = end
                continue
            if piece_type == CONTROL:
                index += 1
                continue
            if piece_type == UNKNOWN:
                if surfaces is not None and surfaces[index] != pieces[piece_id].piece:
                    out.append(surfaces[index])
                elif piece_id == self.unk_id:
                    out.append(self.unk_surface)
                else:
                    out.append(pieces[piece_id].piece)
                is_bos_ws = False
                index += 1
                continue
            surface = decoded[piece_id]
            if is_bos_ws and strip_bos and pieces[piece_id].piece.startswith(_SPACE_STR):
                surface = surface[1:]
            out.append(surface)
            is_bos_ws = False
            index += 1
        text = "".join(out)
        if denormalizer is not None:
            text = denormalizer.normalize(text).decode("utf-8", "replace")
        return text


@cython.cfunc
@cython.inline
@cython.exceptval(check=False)
@cython.returns(cython.uint)
@cython.locals(key=cython.p_const_uchar, length=cython.Py_ssize_t, i=cython.Py_ssize_t,
               value=cython.uint)
def _span_hash(key, length):
    value = 2166136261
    for i in range(length):
        value = (value ^ key[i]) * 16777619
    return value


@cython.cclass
class _BPEIndex:
    """Open-addressed vocabulary index. Probe directly with a span of input bytes."""

    slots = cython.declare(cython.int[::1])
    offsets = cython.declare(cython.longlong[::1])
    scores = cython.declare(cython.double[::1])
    keys = cython.declare(bytes)
    storage = cython.declare(cython.p_const_uchar)
    mask = cython.declare(cython.Py_ssize_t)

    @cython.locals(raw=cython.p_const_uchar, slot=cython.Py_ssize_t)
    def __cinit__(self, vocab):
        capacity = 1
        while capacity < 2 * len(vocab.piece_bytes_to_id):
            capacity *= 2
        self.mask = capacity - 1
        self.slots = array("i", [-1]) * capacity
        # IDs can have gaps, and duplicate surfaces resolve through the
        # loader's canonical byte-to-ID mapping.
        by_id = [b""] * len(vocab.types)
        for key, piece_id in vocab.piece_bytes_to_id.items():
            by_id[piece_id] = key
            raw = key
            slot = _span_hash(raw, len(key)) & self.mask
            while self.slots[slot] >= 0:
                slot = (slot + 1) & self.mask
            self.slots[slot] = piece_id
        ends = array("q", [0])
        for key in by_id:
            ends.append(ends[-1] + len(key))
        self.offsets = ends
        self.keys = b"".join(by_id)
        self.storage = self.keys
        self.scores = array("d", (-score if i != vocab.unk_id and vocab.types[i] in (NORMAL, USER_DEFINED, UNUSED)
                                  else float("inf") for i, score in enumerate(vocab.scores)))

    @cython.cfunc
    @cython.inline
    @cython.exceptval(check=False)
    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.returns(cython.int)
    @cython.locals(key=cython.p_const_uchar, length=cython.Py_ssize_t,
                   slot=cython.Py_ssize_t, piece_id=cython.int, start=cython.Py_ssize_t,
                   storage=cython.p_const_uchar)
    def lookup(self, key, length):
        slot = _span_hash(key, length) & self.mask
        storage = self.storage
        while True:
            piece_id = self.slots[slot]
            if piece_id < 0:
                return -1
            start = self.offsets[piece_id]
            if self.offsets[piece_id + 1] - start == length and memcmp(storage + start, key, length) == 0:
                return piece_id
            slot = (slot + 1) & self.mask

    @cython.cfunc
    @cython.inline
    @cython.exceptval(check=False)
    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.returns(cython.double)
    @cython.locals(raw=cython.p_const_uchar, start=cython.int, end=cython.int, piece_id=cython.int)
    def priority(self, raw, start, end):
        piece_id = self.lookup(raw + start, end - start)
        return self.scores[piece_id] if piece_id >= 0 else INFINITY


class _BPEEncoder:
    def __init__(self, vocab: _Vocab):
        self.vocab = vocab
        self.piece_to_id = vocab.piece_bytes_to_id
        self.unk_id = vocab.unk_id
        if cython.compiled:
            self._index = _BPEIndex(vocab)
        else:
            self.merge_priorities = {
                piece: -vocab.scores[i] for piece, i in self.piece_to_id.items()
                if i != vocab.unk_id and vocab.types[i] in (NORMAL, USER_DEFINED, UNUSED)
            }
        self.types = vocab.types
        self.user_defined = sorted(
            (piece.piece.encode() for piece in vocab.pieces if piece.type == USER_DEFINED),
            key=len,
            reverse=True,
        )
        self._user_defined_by_first: dict[int, list[bytes]] = {}
        for piece in self.user_defined:
            self._user_defined_by_first.setdefault(piece[0], []).append(piece)
        # A merge cannot cross a metaspace when no vocabulary entry spans
        # that boundary. UNUSED resegmentation can depend on merge history.
        self._segment_chunk = None
        crosses_space = any(
            _SPACE_STR in piece.piece.lstrip(_SPACE_STR)
            for piece in vocab.pieces if piece.type in (NORMAL, USER_DEFINED)
        )
        self._has_unused = UNUSED in vocab.types
        self._short_merge = not self.user_defined and not self._has_unused and all(
            isfinite(score) for score in vocab.scores
        )
        if not crosses_space and not self._has_unused:
            self._segment_chunk = lru_cache(maxsize=8192)(self._segment)

    @cython.locals(data=bytes, pos=cython.Py_ssize_t, end=cython.Py_ssize_t,
                   length=cython.Py_ssize_t, symbols=list, frozen=list)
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
                length = _utf8_width(data, pos, end) or 1
                match = data[pos:pos + length]
            symbols.append(match)
            frozen.append(is_frozen)
            pos += len(match)
        return symbols, frozen

    def encode_ids(self, data):
        return self.vocab.encode_ids(self.encode(data))

    def encode(self, data: bytes) -> list[tuple[bytes, int]]:
        cached = self._segment_chunk
        if cached is None:
            return self._segment(data)
        output = []
        start = 0
        pos = data.find(_SPACE)
        while pos >= 0:
            if pos > start:
                chunk = data[start:pos]
                output.extend(cached(chunk) if len(chunk) <= 128 else self._segment(chunk))
            start = pos
            # Llama can merge consecutive metaspace characters into one piece.
            pos += len(_SPACE)
            while data.startswith(_SPACE, pos):
                pos += len(_SPACE)
            pos = data.find(_SPACE, pos)
        chunk = data[start:]
        if chunk:
            output.extend(cached(chunk) if len(chunk) <= 128 else self._segment(chunk))
        return output

    @cython.locals(data=bytes, offsets=cython.int[129], priority=cython.double[128],
                   i=cython.int, pos=cython.int, count=cython.int, best=cython.int,
                   neighbor=cython.int, size=cython.int, lowest=cython.double,
                   missing=cython.double, index=_BPEIndex, raw=cython.p_const_uchar,
                   piece_id=cython.int, unk_id=cython.int)
    def _segment_short(self, data):
        # The caller bounds the byte length. Store scalar boundaries on the
        # stack and update only the two priorities adjacent to a merge.
        if not cython.compiled or len(data) > 128:
            return self._segment(data)
        size = len(data)
        pos = count = 0
        while pos < size:
            offsets[count] = pos
            pos += _utf8_width(data, pos, size) or 1
            count += 1
        offsets[count] = size
        index = self._index
        raw = data
        unk_id = self.unk_id
        missing = INFINITY
        for i in range(count - 1):
            priority[i] = index.priority(raw, offsets[i], offsets[i + 2])
        while count > 1:
            lowest = missing
            best = -1
            for i in range(count - 1):
                if priority[i] < lowest:
                    best = i
                    lowest = priority[i]
            if best < 0:
                break
            for i in range(best + 1, count):
                offsets[i] = offsets[i + 1]
            for i in range(best + 1, count - 2):
                priority[i] = priority[i + 1]
            count -= 1
            for neighbor in range(max(0, best - 1), min(count - 1, best + 1)):
                priority[neighbor] = index.priority(raw, offsets[neighbor], offsets[neighbor + 2])
        output = []
        for i in range(count):
            piece = data[offsets[i]:offsets[i + 1]]
            piece_id = index.lookup(raw + offsets[i], offsets[i + 1] - offsets[i])
            output.append((piece, piece_id if piece_id >= 0 else unk_id))
        return output

    def _segment(self, data: bytes) -> list[tuple[bytes, int]]:
        if not data:
            return []
        if cython.compiled and len(data) <= 128 and self._short_merge:
            return self._segment_short(data)
        symbols, frozen = self._split(data)
        count = len(symbols)
        prev = list(range(-1, count - 1))
        nxt = list(range(1, count + 1))
        nxt[-1] = -1
        alive = [True] * count
        piece_to_id = self.piece_to_id
        if not cython.compiled:
            priorities = self.merge_priorities
        types = self.types
        unk_id = self.unk_id
        heap: list[tuple[float, int, int, int]] = []
        rev_merge: dict[bytes, tuple[bytes, bytes]] = {}

        @cython.locals(index=_BPEIndex, merged=bytes, token_id=cython.int)
        def add(left: int, right: int) -> None:
            if left < 0 or right < 0 or not alive[left] or not alive[right] or frozen[left] or frozen[right]:
                return
            merged = symbols[left] + symbols[right]
            if cython.compiled:
                index = self._index
                token_id = index.lookup(merged, len(merged))
                if token_id < 0 or token_id == unk_id or types[token_id] not in (NORMAL, USER_DEFINED, UNUSED):
                    return
                priority = index.scores[token_id]
            else:
                priority = priorities.get(merged)
            if priority is not None:
                heapq.heappush(heap, (priority, left, right, len(merged)))

        for index in range(count - 1):
            add(index, index + 1)

        while heap:
            _, left, right, size = heapq.heappop(heap)
            if not alive[left] or not alive[right] or frozen[left] or frozen[right]:
                continue
            if len(symbols[left]) + len(symbols[right]) != size or nxt[left] != right:
                continue
            merged = symbols[left] + symbols[right]
            if self._has_unused and types[piece_to_id[merged]] == UNUSED:
                rev_merge[merged] = (symbols[left], symbols[right])
            symbols[left] = merged
            alive[right] = False
            nxt[left] = nxt[right]
            if nxt[left] >= 0:
                prev[nxt[left]] = left
            add(prev[left], left)
            add(left, nxt[left])

        output: list[tuple[bytes, int]] = []

        if not rev_merge:
            index = 0
            while index >= 0:
                piece = symbols[index]
                piece_id = piece_to_id.get(piece, unk_id)
                output.append((piece, unk_id if self._has_unused and types[piece_id] == UNUSED else piece_id))
                index = nxt[index]
            return output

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

        if cython.compiled:
            # Breadth-first layout makes every node's children contiguous.
            # Viterbi can then traverse integer arrays without Python dicts.
            nodes = [self.trie]
            labels = bytearray([0])
            first = array("i")
            terminals = array("i")
            for node in nodes:
                first.append(len(nodes))
                piece_id = node.get(None, -1)
                terminals.append(piece_id if piece_id >= 0 and self.types[piece_id] != UNUSED else -1)
                for label in sorted(key for key in node if key is not None):
                    labels.append(label)
                    nodes.append(node[label])
            first.append(len(nodes))
            self._scores = array("f", self.scores)
            self._first = first
            self._labels = bytes(labels)
            self._terminals = terminals
            root_ids = {label: index for index, label in enumerate(labels[1:first[1]], 1)}
            self._root_table = array("i", (root_ids.get(k, -1) for k in range(256)))
            self.trie = None

    def encode_ids(self, data):
        if self.vocab.byte_fallback:
            return self.vocab.encode_ids(self.encode(data))
        return self.encode(data, ids_only=True)

    @cython.locals(data=bytes, starts_at=cython.Py_ssize_t, key_pos=cython.Py_ssize_t,
                   char_length=cython.Py_ssize_t, size=cython.Py_ssize_t, candidate=cython.float,
                   score_here=cython.float, frontier=cython.Py_ssize_t,
                   first=cython.int[:], terminals=cython.int[:], roots=cython.int[:],
                   labels=bytes, target=cython.uchar, lo=cython.int, hi=cython.int,
                   middle=cython.int, stop=cython.int, node_id=cython.int, piece_id=cython.int,
                   scores=cython.float[:], best_start=cython.longlong[:], best_id=cython.int[:],
                   best_score=cython.float[:], pos=cython.Py_ssize_t, length=cython.Py_ssize_t,
                   end=cython.Py_ssize_t, start=cython.Py_ssize_t, ends_at=cython.Py_ssize_t,
                   has_single_node=cython.bint, ids_only=cython.bint, unk_id=cython.int, previous_unk=cython.bint)
    def encode(self, data: bytes, ids_only=False) -> list:
        if not data:
            return []
        size = len(data)
        if cython.compiled:
            best_score = array("f", [0]) * (size + 1)
            best_start = array("q", [-1]) * (size + 1)
            best_id = array("i", [-1]) * (size + 1)
            scores = self._scores
            first = self._first
            labels = self._labels
            terminals = self._terminals
            roots = self._root_table
        else:
            best_score = [0.0] * (size + 1)
            best_start = [-1] * (size + 1)
            best_id = [-1] * (size + 1)
            scores = self.scores
        trie = self.trie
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
            char_length = _utf8_width(data, starts_at, size) or 1
            node = trie
            key_pos = starts_at
            has_single_node = False
            while key_pos < size:
                if cython.compiled:
                    target = data[key_pos]
                    if key_pos == starts_at:
                        node_id = roots[target]
                        if node_id < 0:
                            break
                    else:
                        lo = first[node_id]
                        hi = first[node_id + 1]
                        # Linear scan short branches, binary search wide ones.
                        stop = hi
                        while hi - lo > 6:
                            middle = lo + (hi - lo) // 2
                            if labels[middle] < target:
                                lo = middle + 1
                            else:
                                hi = middle
                        while lo < stop and labels[lo] < target:
                            lo += 1
                        if lo == stop or labels[lo] != target:
                            break
                        node_id = lo
                    piece_id = terminals[node_id]
                else:
                    node = node.get(data[key_pos])
                    if node is None:
                        break
                    piece_id = node.get(None, -1)
                key_pos += 1
                if piece_id >= 0:
                    if not cython.compiled and types[piece_id] == UNUSED:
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
        if ids_only:
            unk_id = self.unk_id
            previous_unk = False
            while ends_at > 0:
                piece_id = best_id[ends_at]
                if piece_id != unk_id or not previous_unk:
                    output.append(piece_id)
                previous_unk = piece_id == unk_id
                ends_at = best_start[ends_at]
            output.reverse()
            return output
        while ends_at > 0:
            start = best_start[ends_at]
            output.append((data[start:ends_at], best_id[ends_at]))
            ends_at = start
        output.reverse()
        return output


@cython.locals(piece=bytes, ranks=dict, size=cython.int, count=cython.int,
               offsets=cython.int[101], priorities=cython.longlong[101],
               i=cython.int, best=cython.int, neighbor=cython.int,
               priority=cython.longlong, lowest=cython.longlong, missing=cython.longlong)
def _byte_pair_merge_small(piece: bytes, ranks: dict[bytes, int]) -> list[int]:
    """Merge pieces shorter than 100 bytes using compact boundary and rank arrays."""
    if not piece:
        return []
    if len(piece) >= 100:
        return _byte_pair_merge_large(piece, ranks)
    size = len(piece)
    missing = _MAX_RANK
    if not cython.compiled:
        offsets = [0] * (size + 1)
        priorities = [missing] * size
    for i in range(size + 1):
        offsets[i] = i
    for i in range(size - 1):
        priorities[i] = ranks.get(piece[i:i + 2], missing)
    priorities[size - 1] = missing

    count = size
    while count > 1:
        lowest = missing
        best = -1
        for i in range(count - 1):
            priority = priorities[i]
            if priority < lowest:
                lowest = priority
                best = i
        if best < 0:
            break
        # Only the pairs immediately beside the removed boundary change.
        for neighbor in range(max(0, best - 1), best + 1):
            if neighbor + 3 <= count:
                priorities[neighbor] = ranks.get(piece[offsets[neighbor]:offsets[neighbor + 3]], missing)
            else:
                priorities[neighbor] = missing
        for i in range(best + 1, count - 1):
            priorities[i] = priorities[i + 1]
        for i in range(best + 1, count):
            offsets[i] = offsets[i + 1]
        count -= 1
    return [ranks[piece[offsets[i]:offsets[i + 1]]] for i in range(count)]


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
        try:
            return _byte_pair_merge_small(piece, ranks)
        except OverflowError:
            # Python callers can supply ranks wider than native tiktoken's u32.
            from . import _kernels
            return _kernels._byte_pair_merge_small(piece, ranks)
    return _byte_pair_merge_large(piece, ranks)


@cython.locals(cache=dict, output=list)
def append_matches(matches, cache, encode_match, output):
    for match in matches:
        if match:
            ids = cache.get(match)
            output.extend(encode_match(match) if ids is None else ids)


@cython.locals(decoder=dict)
def decode_token_bytes(tokens, decoder):
    if cython.compiled:
        return b"".join([decoder[token] for token in tokens])
    return b"".join(map(decoder.__getitem__, tokens))
