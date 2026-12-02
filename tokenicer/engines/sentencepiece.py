# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dependency-free SentencePiece engine for tokenizer ports.

This is a small port of the encoding/decoding paths of google/sentencepiece
(Apache-2.0).  It reads the checkpoint's ``tokenizer.model`` protobuf directly,
applies the precompiled normalization charsmap, and runs the same BPE or
unigram Viterbi segmentation as the C++ implementation.  It intentionally
implements only the API surface the ports use, so callers get exact token ids
without installing the ``sentencepiece`` wheel.
"""

from __future__ import annotations

import heapq
import struct

from .sentencepiece_model_pb2 import (
    BYTE,
    CONTROL,
    NORMAL,
    UNKNOWN,
    UNUSED,
    USER_DEFINED,
    ModelProto,
    NormalizerSpec,
    SentencePiece,
    TrainerSpec,
)


_SPACE = b"\xe2\x96\x81"
_SPACE_STR = "\u2581"
_UNK_PENALTY = 10.0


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
        self.unk_score = vocab.min_score - _UNK_PENALTY
        self.trie: dict[int, dict] = {}
        for index, piece in enumerate(vocab.pieces):
            if piece.type not in (NORMAL, USER_DEFINED, UNUSED):
                continue
            node = self.trie
            for byte in piece.piece.encode():
                node = node.setdefault(byte, {})
            node[None] = index
        self.scores = vocab.scores
        self.types = vocab.types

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
        while starts_at < size:
            byte = data[starts_at]
            char_length = _utf8_len(byte)
            if (
                char_length is None
                or starts_at + char_length > size
                or not _valid_utf8(data, starts_at, starts_at + char_length)
            ):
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
                    candidate = scores[piece_id] + best_score[starts_at]
                    if best_start[key_pos] == -1 or candidate > best_score[key_pos]:
                        best_score[key_pos] = candidate
                        best_start[key_pos] = starts_at
                        best_id[key_pos] = piece_id
                    if length == char_length:
                        has_single_node = True
            if not has_single_node:
                end = starts_at + char_length
                candidate = self.unk_score + best_score[starts_at]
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


class SentencePieceProcessor:
    """A small, dependency-free subset of ``sentencepiece.SentencePieceProcessor``."""

    def __init__(
        self,
        model_file=None,
        model_proto=None,
        out_type=None,
        add_bos: bool = False,
        add_eos: bool = False,
        reverse: bool = False,
        emit_unk_piece: bool = False,
        enable_sampling: bool = False,
        nbest_size: int = -1,
        alpha: float = 0.1,
        num_threads: int = -1,
        return_type=None,
        **kwargs,
    ):
        self._proto: ModelProto | None = None
        self._raw = b""
        self._normalizer: _Normalizer | None = None
        self._denormalizer: _Normalizer | None = None
        self._vocab: _Vocab | None = None
        self._encoder = None
        self._add_bos = add_bos
        self._add_eos = add_eos
        self._reverse = reverse
        self._emit_unk_piece = emit_unk_piece
        self._enable_sampling = enable_sampling
        self._nbest_size = nbest_size
        self._alpha = alpha
        self._num_threads = num_threads
        self._return_type = return_type if return_type is not None else (out_type if out_type is not None else int)
        if model_file is not None or model_proto is not None:
            self.Load(model_file=model_file, model_proto=model_proto)

    def Load(self, model_file=None, model_proto=None) -> None:
        if model_file is not None and model_proto is not None:
            raise ValueError("model_file and model_proto must be exclusive.")
        if model_proto is not None:
            self.LoadFromSerializedProto(model_proto)
            return
        if model_file is not None:
            self.LoadFromFile(model_file)
            return
        raise ValueError("Either model_file or model_proto must be specified.")

    def LoadFromFile(self, filename) -> None:
        with open(filename, "rb") as file:
            self.LoadFromSerializedProto(file.read())

    def LoadFromSerializedProto(self, serialized) -> None:
        if hasattr(serialized, "SerializeToString"):
            serialized = serialized.SerializeToString()
        raw = bytes(serialized)
        try:
            proto = ModelProto.FromString(raw)
        except Exception as exc:
            raise RuntimeError(f"Failed to parse SentencePiece model: {exc}") from exc
        if not proto.pieces:
            raise RuntimeError("SentencePiece model has no pieces.")
        self._load_proto(proto, raw)

    def _load_proto(self, proto: ModelProto, raw: bytes) -> None:
        vocab = _Vocab(proto)
        user_defined = [piece.piece.encode() for piece in proto.pieces if piece.type == USER_DEFINED]
        normalizer = _Normalizer(proto.normalizer_spec, proto.trainer_spec, user_defined)
        denormalizer = (
            _Normalizer(proto.denormalizer_spec, proto.trainer_spec)
            if proto.denormalizer_spec.precompiled_charsmap
            else None
        )
        model_type = proto.trainer_spec.model_type
        if model_type == 2:
            encoder = _BPEEncoder(vocab)
        elif model_type == 1:
            encoder = _UnigramEncoder(vocab)
        else:
            raise RuntimeError(f"unsupported SentencePiece model type {model_type}")
        self._raw = raw
        self._proto = proto
        self._vocab = vocab
        self._normalizer = normalizer
        self._denormalizer = denormalizer
        self._encoder = encoder

    def serialized_model_proto(self) -> bytes:
        return self._raw

    def GetPieceSize(self) -> int:
        return len(self._vocab.pieces) if self._vocab is not None else 0

    piece_size = GetPieceSize
    vocab_size = GetPieceSize
    get_piece_size = GetPieceSize

    def GetScore(self, index: int) -> float:
        return self._vocab.scores[index]

    get_score = GetScore

    def PieceToId(self, piece) -> int:
        if isinstance(piece, bytes):
            piece = piece.decode("utf-8", "replace")
        return self._vocab.piece_to_id.get(piece, self._vocab.unk_id)

    piece_to_id = PieceToId

    def IdToPiece(self, index: int) -> str:
        if index < 0 or index >= len(self._vocab.pieces):
            return ""
        return self._vocab.pieces[index].piece

    id_to_piece = IdToPiece

    def unk_id(self) -> int:
        return self._proto.trainer_spec.unk_id

    def bos_id(self) -> int:
        return self._proto.trainer_spec.bos_id

    def eos_id(self) -> int:
        return self._proto.trainer_spec.eos_id

    def pad_id(self) -> int:
        return self._proto.trainer_spec.pad_id

    def IsUnknown(self, index: int) -> bool:
        return self._vocab.types[index] == UNKNOWN

    def IsControl(self, index: int) -> bool:
        return self._vocab.types[index] == CONTROL

    def IsUnused(self, index: int) -> bool:
        return self._vocab.types[index] == UNUSED

    def IsByte(self, index: int) -> bool:
        return self._vocab.types[index] == BYTE

    def Normalize(self, text: str, with_offsets=None) -> str:
        if with_offsets:
            raise NotImplementedError("Normalize(with_offsets=True) is not implemented")
        if isinstance(text, list):
            return [self.Normalize(item) for item in text]
        return self._normalizer.normalize(text).decode("utf-8", "replace")

    def _encode_result(self, text: str) -> tuple[list[str], list[int]]:
        normalized = self._normalizer.normalize(text)
        result = self._encoder.encode(normalized)
        byte_fallback = self._proto.trainer_spec.byte_fallback
        pieces: list[str] = []
        ids: list[int] = []
        if not byte_fallback:
            merged: list[tuple[bytes, int]] = []
            unknown = bytearray()
            for piece, piece_id in result:
                if piece_id == self._vocab.unk_id:
                    unknown.extend(piece)
                    continue
                if unknown:
                    merged.append((bytes(unknown), self._vocab.unk_id))
                    unknown.clear()
                merged.append((piece, piece_id))
            if unknown:
                merged.append((bytes(unknown), self._vocab.unk_id))
            result = merged
        for piece, piece_id in result:
            if byte_fallback and piece_id == self._vocab.unk_id:
                for byte in piece:
                    pieces.append(self._vocab.byte_pieces[byte])
                    ids.append(self._vocab.byte_ids[byte])
            else:
                pieces.append(piece.decode("utf-8", "replace"))
                ids.append(piece_id)
        return pieces, ids

    def encode(self, text: str, out_type=None, **kwargs) -> list:
        out_type = self._return_type if out_type is None else out_type
        if kwargs.get("enable_sampling", self._enable_sampling):
            raise NotImplementedError("SentencePiece sampling is not implemented")
        if isinstance(text, list):
            return [self.encode(item, out_type=out_type, **kwargs) for item in text]
        pieces, ids = self._encode_result(text)
        add_bos = kwargs.get("add_bos", self._add_bos)
        add_eos = kwargs.get("add_eos", self._add_eos)
        reverse = kwargs.get("reverse", self._reverse)
        as_pieces = out_type in (str, bytes)
        if as_pieces and kwargs.get("emit_unk_piece", self._emit_unk_piece):
            pieces = [self.IdToPiece(i) if i == self._vocab.unk_id else piece for piece, i in zip(pieces, ids)]
        result = pieces if as_pieces else ids
        if reverse:
            result.reverse()
        if add_bos:
            bos = self.bos_id()
            if not 0 <= bos < len(self) or not self.IsControl(bos):
                raise ValueError("BOS token is not defined as a control symbol in this model")
            result = [self.IdToPiece(bos) if as_pieces else bos] + result
        if add_eos:
            eos = self.eos_id()
            if not 0 <= eos < len(self) or not self.IsControl(eos):
                raise ValueError("EOS token is not defined as a control symbol in this model")
            result.append(self.IdToPiece(eos) if as_pieces else eos)
        if out_type is bytes:
            return [item.encode("utf-8") for item in result]
        return result

    def EncodeAsIds(self, text: str, **kwargs) -> list[int]:
        return self.encode(text, out_type=int, **kwargs)

    def EncodeAsPieces(self, text: str, **kwargs) -> list[str]:
        return self.encode(text, out_type=str, **kwargs)

    def DecodePieces(self, pieces) -> str:
        pieces = [piece.decode("utf-8", "replace") if isinstance(piece, bytes) else piece for piece in pieces]
        return self._decode_ids([self.PieceToId(piece) for piece in pieces], pieces)

    def DecodeIds(self, ids) -> str:
        return self._decode_ids(list(ids))

    def decode(self, tokens, **kwargs) -> str:
        if isinstance(tokens, int):
            tokens = [tokens]
        if not tokens:
            return ""
        if isinstance(tokens[0], list):
            return [self.decode(item) for item in tokens]
        if isinstance(tokens[0], (str, bytes)):
            return self.DecodePieces(tokens)
        return self._decode_ids(list(tokens))

    def _decode_ids(self, ids: list[int], surfaces: list[str] | None = None) -> str:
        out: list[str] = []
        index = 0
        size = len(ids)
        spec = self._proto.normalizer_spec
        is_bos_ws = True
        while index < size:
            piece_id = ids[index]
            if piece_id < 0 or piece_id >= len(self._vocab.pieces):
                raise RuntimeError(f"Invalid id: {piece_id}")
            piece_type = self._vocab.types[piece_id]
            if piece_type == BYTE:
                end = index
                byte_buffer = bytearray()
                while end < size and 0 <= ids[end] < len(self) and self._vocab.types[ids[end]] == BYTE:
                    byte_piece = self._vocab.pieces[ids[end]].piece
                    byte_buffer.append(int(byte_piece[3:5], 16))
                    end += 1
                out.append(_utf8_decode_replace(bytes(byte_buffer)))
                is_bos_ws = False
                index = end
                continue
            piece = self._vocab.pieces[piece_id].piece
            if piece_type == CONTROL:
                index += 1
                continue
            if piece_type == UNKNOWN:
                if surfaces is not None and surfaces[index] != piece:
                    out.append(surfaces[index])
                elif piece_id == self._vocab.unk_id:
                    out.append(self._proto.trainer_spec.unk_surface)
                else:
                    out.append(piece)
                is_bos_ws = False
                index += 1
                continue
            has_bos_ws = False
            if is_bos_ws and (spec.add_dummy_prefix or spec.remove_extra_whitespaces):
                if piece.startswith(_SPACE_STR):
                    piece = piece[len(_SPACE_STR):]
                    has_bos_ws = True
                if spec.remove_extra_whitespaces:
                    has_bos_ws = False
            if piece.startswith(_SPACE_STR):
                out.append(" ")
                piece = piece[len(_SPACE_STR):]
            if not self._vocab.has_internal_space:
                out.append(piece)
            else:
                out.append(piece.replace(_SPACE_STR, " "))
            if has_bos_ws or out:
                is_bos_ws = False
            index += 1
        text = "".join(out)
        if self._denormalizer is not None:
            text = self._denormalizer.normalize(text).decode("utf-8", "replace")
        return text

    def __len__(self) -> int:
        return self.GetPieceSize()

    def __getitem__(self, piece) -> int:
        return self.PieceToId(piece)

    def __getstate__(self):
        return dict(model_proto=self._raw or None, out_type=self._return_type, add_bos=self._add_bos,
                    add_eos=self._add_eos, reverse=self._reverse, emit_unk_piece=self._emit_unk_piece,
                    enable_sampling=self._enable_sampling, nbest_size=self._nbest_size,
                    alpha=self._alpha, num_threads=self._num_threads)

    def __setstate__(self, state):
        self.__init__(**state)


__all__ = [
    "ModelProto",
    "NormalizerSpec",
    "SentencePiece",
    "SentencePieceProcessor",
    "TrainerSpec",
]
