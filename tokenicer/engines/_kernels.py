# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-Python SentencePiece and byte-pair kernels.

This module is the reference implementation of the native SentencePiece engine
(``tokenicer/_native/tc_sentencepiece.c``) and the fallback when no C compiler
is available. The native engine must reproduce it exactly.
"""

from __future__ import annotations

import heapq
import struct
from array import array
from functools import lru_cache, partial

from .sentencepiece_model_pb2 import BYTE, CONTROL, NORMAL, UNKNOWN, UNUSED, USER_DEFINED, ModelProto, NormalizerSpec, TrainerSpec

_MAX_RANK = 1 << 32
_SPACE = b"\xe2\x96\x81"
_SPACE_STR = "\u2581"
_UNK_PENALTY = 10.0


def _float32(value):
    # SentencePiece rounds each Viterbi update before resolving a tie.
    return struct.unpack("=f", struct.pack("=f", value))[0]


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
        self.units = array("I", struct.unpack(f"<{len(blob) // 4}I", blob))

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
        self.units = array("I")
        if spec.precompiled_charsmap:
            blob = spec.precompiled_charsmap
            size = struct.unpack("<I", blob[:4])[0]
            self.trie = _Darts(blob[4:4 + size])
            self.normalized = blob[4 + size:]
            self.units = self.trie.units
        self.root = _unit_offset(self.units[0]) if self.units else 0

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
        units = self.units
        root = self.root
        remove_extra = spec.remove_extra_whitespaces
        pos = 0
        end = len(data)
        if remove_extra:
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
        is_prev_space = remove_extra
        # Copy unchanged UTF-8 spans together. A trie path alone does not
        # require normalization: only a leaf matching this input does.
        has_trie = len(units) > 0
        normalized = self.normalized
        symbols = self.user_defined_by_first
        has_symbols = bool(symbols)
        run = pos
        while pos < end:
            byte = data[pos]
            protected_symbol = has_symbols and byte in symbols
            match_end = pos
            if has_trie and not protected_symbol:
                node = root
                probe = pos
                while probe < end:
                    node ^= data[probe]
                    unit = units[node]
                    if (unit & 0x800000ff) != data[probe]:
                        break
                    node ^= (unit >> 10) << ((unit & 0x200) >> 6)
                    probe += 1
                    if unit & 0x100:
                        value = units[node] & 0x7fffffff
                        match_end = probe
            if not protected_symbol and match_end == pos and byte != 0x20:
                # data comes from str.encode(), so this is a complete scalar.
                pos += 1 if byte < 0x80 else (2 if byte < 0xe0 else (3 if byte < 0xf0 else 4))
                continue
            if pos > run:
                out += data[run:pos]
                is_prev_space = False
            if not protected_symbol and match_end == pos:
                if not is_prev_space:
                    out += space
                is_prev_space = remove_extra
                pos += 1
                run = pos
                continue
            if protected_symbol or value >= len(normalized):
                replacement, consumed = self._prefix(data, pos)
            else:
                consumed = match_end - pos
                replacement = normalized[value:normalized.find(b"\x00", value)]
            if is_prev_space:
                while replacement.startswith(b" "):
                    replacement = replacement[1:]
            out += replacement.replace(b" ", space)
            if replacement:
                is_prev_space = replacement.endswith(b" ")
            pos += consumed
            run = pos
            if not remove_extra:
                is_prev_space = False
        if run < end:
            out += data[run:end]
        if remove_extra:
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
            if piece.type in (NORMAL, USER_DEFINED, UNUSED) and not (
                piece.piece == "\x00" and byte_fallback
            ):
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

    def decode_ids(self, ids, surfaces, denormalizer):
        out = []
        index = 0
        size = len(ids)
        is_bos_ws = True
        types = self.types
        vocab_size = len(types)
        decoded = self.decoded
        pieces = self.pieces
        strip_bos = self.strip_bos
        remove_extra = self.proto.normalizer_spec.remove_extra_whitespaces
        while index < size:
            piece_id = ids[index]
            if piece_id < 0 or piece_id >= vocab_size:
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
                name = pieces[piece_id].piece
                piece = name if surfaces is None else surfaces[index]
                surface = self.unk_surface if piece_id == self.unk_id and piece == name else piece
                out.append(surface)
                # A marker in the input piece consumes the dummy prefix even
                # if the configured unknown surface contributes no text.
                if is_bos_ws and (surface or (strip_bos and not remove_extra and piece.startswith(_SPACE_STR))):
                    is_bos_ws = False
                index += 1
                continue
            surface = decoded[piece_id]
            if is_bos_ws and strip_bos and pieces[piece_id].piece.startswith(_SPACE_STR):
                surface = surface[1:]
            out.append(surface)
            is_bos_ws = is_bos_ws and remove_extra and not surface
            index += 1
        text = "".join(out)
        if denormalizer is not None:
            text = denormalizer.normalize(text).decode("utf-8", "replace")
        return text


def _user_defined_index(pieces):
    index: dict[int, list[bytes]] = {}
    symbols = sorted(
        (piece.piece.encode() for piece in pieces if piece.type == USER_DEFINED),
        key=len,
        reverse=True,
    )
    for symbol in symbols:
        if symbol:
            index.setdefault(symbol[0], []).append(symbol)
    return index


class _CharEncoder:
    def __init__(self, vocab: _Vocab):
        self.vocab = vocab
        self.unk_id = vocab.unk_id
        self.types = vocab.types
        self.symbols = _user_defined_index(vocab.pieces)
        self.ids = {
            piece.piece.encode(): i
            for i, piece in enumerate(vocab.pieces)
            if piece.piece != "\x00" or piece.type != UNUSED
        }

    def encode(self, data: bytes, ids_only=False) -> list:
        output = []
        pos, end = 0, len(data)
        while pos < end:
            for piece in self.symbols.get(data[pos], ()):
                if data.startswith(piece, pos):
                    break
            else:
                width = _utf8_width(data, pos, end) or 1
                piece = data[pos : pos + width]
            output.append((piece, self.ids.get(piece, self.unk_id)))
            pos += len(piece)
        return self.vocab.encode_ids(output) if ids_only else output

    def encode_ids(self, data: bytes) -> list[int]:
        return self.encode(data, ids_only=True)


class _BPEEncoder:
    def __init__(self, vocab: _Vocab):
        self.vocab = vocab
        self.piece_to_id = vocab.piece_bytes_to_id
        self.unk_id = vocab.unk_id
        self.merge_priorities = {
            piece: -vocab.scores[i] for piece, i in self.piece_to_id.items()
            if i != vocab.unk_id and vocab.types[i] in (NORMAL, USER_DEFINED, UNUSED)
        }
        self.types = vocab.types
        self._user_defined_by_first = _user_defined_index(vocab.pieces)
        # A merge cannot cross a metaspace when no vocabulary entry spans
        # that boundary. UNUSED resegmentation can depend on merge history.
        self._segment_chunk = None
        crosses_space = any(
            _SPACE_STR in piece.piece.lstrip(_SPACE_STR)
            for piece in vocab.pieces if piece.type in (NORMAL, USER_DEFINED)
        )
        self._has_unused = UNUSED in vocab.types
        if not crosses_space and not self._has_unused:
            self._segment_chunk = lru_cache(maxsize=8192)(self._segment_output)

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

    def _segment_output(self, data, ids_only):
        result = self._segment(data)
        return self.vocab.encode_ids(result) if ids_only else result

    def encode_ids(self, data):
        if self.vocab.byte_fallback and self._segment_chunk is not None:
            # Fallback byte IDs compose across the same safe word boundaries.
            return self.encode(data, ids_only=True)
        return self.vocab.encode_ids(self.encode(data))

    def encode(self, data: bytes, ids_only=False) -> list:
        cached = self._segment_chunk
        if cached is None:
            return self._segment(data)
        output = []
        size = len(data)
        start = 0
        pos = data.find(_SPACE, 0)
        while pos >= 0:
            if pos > start:
                chunk = data[start:pos]
                output.extend(cached(chunk, ids_only) if len(chunk) <= 128 else self._segment_output(chunk, ids_only))
            start = pos
            # Llama can merge consecutive metaspace characters into one piece.
            pos += 3
            while pos + 2 < size and data[pos] == 0xe2 and data[pos + 1] == 0x96 and data[pos + 2] == 0x81:
                pos += 3
            pos = data.find(_SPACE, pos)
        chunk = data[start:]
        if chunk:
            output.extend(cached(chunk, ids_only) if len(chunk) <= 128 else self._segment_output(chunk, ids_only))
        return output

    def _segment(self, data: bytes) -> list[tuple[bytes, int]]:
        if not data:
            return []
        symbols, frozen = self._split(data)
        count = len(symbols)
        prev = list(range(-1, count - 1))
        nxt = list(range(1, count + 1))
        nxt[-1] = -1
        alive = [True] * count
        piece_to_id = self.piece_to_id
        priorities = self.merge_priorities
        types = self.types
        unk_id = self.unk_id
        heap: list[tuple[float, int, int, int]] = []
        rev_merge: dict[bytes, tuple[bytes, bytes]] = {}

        def add(left: int, right: int) -> None:
            if left < 0 or right < 0 or not alive[left] or not alive[right] or frozen[left] or frozen[right]:
                return
            merged = symbols[left] + symbols[right]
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

    def encode_ids(self, data):
        if self.vocab.byte_fallback:
            return self.vocab.encode_ids(self.encode(data))
        return self.encode(data, ids_only=True)

    def encode(self, data: bytes, ids_only=False) -> list:
        if not data:
            return []
        size = len(data)
        best_score = [0.0] * (size + 1)
        best_start = [-1] * (size + 1)
        best_id = [-1] * (size + 1)
        scores = self.scores
        trie = self.trie
        types = self.types
        starts_at = 0
        frontier = 0
        unk_score = self.unk_score
        unk_id = self.unk_id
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
                node = node.get(data[key_pos])
                if node is None:
                    break
                piece_id = node.get(None, -1)
                key_pos += 1
                if piece_id >= 0:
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
                candidate = _float32(unk_score + score_here)
                if best_start[end] == -1 or candidate > best_score[end]:
                    best_score[end] = candidate
                    best_start[end] = starts_at
                    best_id[end] = unk_id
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


def bind_byte_pair_encoder(ranks, output_ids=None):
    if output_ids is not None:
        return partial(byte_pair_encode, output_ids=output_ids)
    return byte_pair_encode


def _byte_pair_merge_small(piece: bytes, ranks: dict[bytes, int], minimum_parts=1, output_ids=None) -> list[int]:
    """Merge pieces up to 256 bytes using compact boundary and rank arrays."""
    if not piece:
        return []
    if len(piece) > 256:
        return _byte_pair_merge_large(piece, ranks, output_ids)
    size = len(piece)
    missing = _MAX_RANK
    offsets = list(range(size + 1))
    priorities = [ranks.get(piece[i:i + 2], missing) for i in range(size - 1)]
    priorities.append(missing)

    while len(priorities) > minimum_parts:
        lowest = min(priorities)
        if lowest == missing:
            break
        best = priorities.index(lowest)  # Ties go to the leftmost pair.
        count = len(priorities)
        # Only the pairs immediately beside the removed boundary change.
        for neighbor in range(max(0, best - 1), best + 1):
            if neighbor + 3 <= count:
                priorities[neighbor] = ranks.get(piece[offsets[neighbor]:offsets[neighbor + 3]], missing)
            else:
                priorities[neighbor] = missing
        priorities.pop(best + 1)
        offsets.pop(best + 1)
    emitted = ranks if output_ids is None else output_ids
    return [emitted[piece[offsets[i]:offsets[i + 1]]] for i in range(len(priorities))]


def _byte_pair_merge_large(piece: bytes, ranks: dict[bytes, int], output_ids=None) -> list[int]:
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

    emitted = ranks if output_ids is None else output_ids
    output = []
    index = 0
    while index >= 0:
        if alive[index]:
            output.append(emitted[piece[starts[index]:ends[index]]])
        index = nxt[index]
    return output


def byte_pair_encode(piece: bytes, ranks: dict[bytes, int], *, output_ids=None) -> list[int]:
    if not piece:
        return []
    emitted = ranks if output_ids is None else output_ids
    if len(piece) == 1:
        return [emitted[piece]]
    if piece in ranks:
        return [emitted[piece]]
    if len(piece) < 100:
        return _byte_pair_merge_small(piece, ranks, output_ids=output_ids)
    return _byte_pair_merge_large(piece, ranks, output_ids)


def append_matches(matches, output, cache, ranks, merge, lock, limit, output_ids=None):
    for match in matches:
        if match:
            ids = cache.get(match)
            if ids is None:
                piece = match.encode("utf-8")
                emitted = ranks if output_ids is None else output_ids
                token = emitted.get(piece)
                ids = (token,) if token is not None else tuple(merge(piece, ranks))
                if len(match) > 64 or len(ids) > 64:
                    output.extend(ids)
                    continue
                with lock:
                    if len(cache) >= limit:
                        cache.clear()
                    cache[match] = ids
            output.extend(ids)


def decode_token_bytes(tokens, decoder):
    return b"".join(map(decoder.__getitem__, tokens))
