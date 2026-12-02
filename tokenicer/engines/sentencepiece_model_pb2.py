# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Minimal SentencePiece ModelProto reader used by the in-package engine.

The real ``sentencepiece`` wheel exposes this module from its compiled package.
Tokenicer only needs the fields that affect encoding/decoding and the legacy
identity-SentencePiece conversion, so this module provides a small, dependency
free protobuf reader with the same attribute names used by that package.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field


NORMAL = 1
UNKNOWN = 2
CONTROL = 3
USER_DEFINED = 4
UNUSED = 5
BYTE = 6


def _varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7


def _int32(value: int) -> int:
    """Decode a protobuf int32 varint (negative values use 64-bit two's complement)."""

    if value >= 1 << 63:
        value -= 1 << 64
    if value < -(1 << 31) or value >= 1 << 31:
        value = ((value + (1 << 31)) % (1 << 32)) - (1 << 31)
    return value


def _fields(buf: bytes):
    pos = 0
    size = len(buf)
    while pos < size:
        key, pos = _varint(buf, pos)
        field_number = key >> 3
        wire_type = key & 7
        if wire_type == 0:
            value, pos = _varint(buf, pos)
        elif wire_type == 1:
            value = buf[pos:pos + 8]
            pos += 8
        elif wire_type == 2:
            length, pos = _varint(buf, pos)
            value = buf[pos:pos + length]
            pos += length
        elif wire_type == 5:
            value = buf[pos:pos + 4]
            pos += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire_type}")
        yield field_number, wire_type, value


def _text(value: bytes) -> str:
    return value.decode("utf-8", "replace")


def _float(value: bytes) -> float:
    return struct.unpack("<f", value)[0]


@dataclass
class SentencePiece:
    piece: str = ""
    score: float = 0.0
    type: int = NORMAL


@dataclass
class TrainerSpec:
    model_type: int = 1
    vocab_size: int = 8000
    byte_fallback: bool = False
    treat_whitespace_as_suffix: bool = False
    allow_whitespace_only_pieces: bool = False
    unk_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    pad_id: int = -1
    unk_piece: str = "<unk>"
    bos_piece: str = "<s>"
    eos_piece: str = "</s>"
    pad_piece: str = "<pad>"
    unk_surface: str = " \u2047 "


@dataclass
class NormalizerSpec:
    name: str = "nmt_nfkc"
    precompiled_charsmap: bytes = b""
    add_dummy_prefix: bool = True
    remove_extra_whitespaces: bool = True
    escape_whitespaces: bool = True
    normalization_rule_tsv: str = ""


@dataclass
class ModelProto:
    pieces: list[SentencePiece] = field(default_factory=list)
    trainer_spec: TrainerSpec = field(default_factory=TrainerSpec)
    normalizer_spec: NormalizerSpec = field(default_factory=NormalizerSpec)
    denormalizer_spec: NormalizerSpec = field(default_factory=NormalizerSpec)
    _raw: bytes = b""

    # The real generated module exposes SentencePiece as a nested message.
    SentencePiece = SentencePiece

    @classmethod
    def FromString(cls, data: bytes) -> "ModelProto":
        message = cls()
        message.ParseFromString(data)
        return message

    def ParseFromString(self, data: bytes) -> None:
        raw = bytes(data)
        pieces: list[SentencePiece] = []
        trainer_spec = TrainerSpec()
        normalizer_spec = NormalizerSpec()
        denormalizer_spec = NormalizerSpec()
        for field_number, wire_type, value in _fields(raw):
            if field_number == 1 and wire_type == 2:
                pieces.append(_parse_piece(value))
            elif field_number == 2 and wire_type == 2:
                trainer_spec = _parse_trainer(value)
            elif field_number == 3 and wire_type == 2:
                normalizer_spec = _parse_normalizer(value)
            elif field_number == 5 and wire_type == 2:
                denormalizer_spec = _parse_normalizer(value)
        self.pieces = pieces
        self.trainer_spec = trainer_spec
        self.normalizer_spec = normalizer_spec
        self.denormalizer_spec = denormalizer_spec
        self._raw = raw

    def SerializeToString(self) -> bytes:
        # Tokenicer and the processor only read an unmodified model.
        return self._raw


def _parse_piece(data: bytes) -> SentencePiece:
    piece = SentencePiece()
    for field_number, wire_type, value in _fields(data):
        if field_number == 1 and wire_type == 2:
            piece.piece = _text(value)
        elif field_number == 2 and wire_type == 5:
            piece.score = _float(value)
        elif field_number == 3 and wire_type == 0:
            piece.type = value
    return piece


def _parse_trainer(data: bytes) -> TrainerSpec:
    spec = TrainerSpec()
    for field_number, wire_type, value in _fields(data):
        if wire_type == 0:
            if field_number == 3:
                spec.model_type = value
            elif field_number == 4:
                spec.vocab_size = value
            elif field_number == 24:
                spec.treat_whitespace_as_suffix = bool(value)
            elif field_number == 26:
                spec.allow_whitespace_only_pieces = bool(value)
            elif field_number == 35:
                spec.byte_fallback = bool(value)
            elif field_number == 40:
                spec.unk_id = _int32(value)
            elif field_number == 41:
                spec.bos_id = _int32(value)
            elif field_number == 42:
                spec.eos_id = _int32(value)
            elif field_number == 43:
                spec.pad_id = _int32(value)
        elif wire_type == 2:
            if field_number == 44:
                spec.unk_surface = _text(value)
            elif field_number == 45:
                spec.unk_piece = _text(value)
            elif field_number == 46:
                spec.bos_piece = _text(value)
            elif field_number == 47:
                spec.eos_piece = _text(value)
            elif field_number == 48:
                spec.pad_piece = _text(value)
    return spec


def _parse_normalizer(data: bytes) -> NormalizerSpec:
    spec = NormalizerSpec()
    for field_number, wire_type, value in _fields(data):
        if field_number == 1 and wire_type == 2:
            spec.name = _text(value)
        elif field_number == 2 and wire_type == 2:
            spec.precompiled_charsmap = bytes(value)
        elif field_number == 3 and wire_type == 0:
            spec.add_dummy_prefix = bool(value)
        elif field_number == 4 and wire_type == 0:
            spec.remove_extra_whitespaces = bool(value)
        elif field_number == 5 and wire_type == 0:
            spec.escape_whitespaces = bool(value)
        elif field_number == 6 and wire_type == 2:
            spec.normalization_rule_tsv = _text(value)
    return spec
