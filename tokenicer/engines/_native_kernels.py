# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""SentencePiece kernels backed by the native engine.

``bind(backend)`` returns a namespace with the same names as ``_kernels``.
The vocabulary metadata (piece maps, scores, types) stays in the Python
classes; normalization, segmentation and decoding run in
``tokenicer/_native/tc_sentencepiece.c``. Whenever the native engine cannot
reproduce the reference exactly (an id that is not a plain int, a malformed
byte piece, a model the engine rejects), the call runs ``_kernels`` instead.

The byte-pair helpers for ``tiktoken.Encoding`` stay in Python: the native
BPE encoder (``tokenicer._toknicer.Encoder``) already owns that hot path, and
these helpers only serve vocabularies that encoder rejects.
"""

from __future__ import annotations

from array import array
from itertools import accumulate
from threading import Lock
from types import SimpleNamespace

from . import _kernels
from .sentencepiece_model_pb2 import NormalizerSpec, TrainerSpec


# Keep in sync with tc_sentencepiece.h.
_ADD_DUMMY_PREFIX = 1 << 0
_REMOVE_EXTRA_WHITESPACES = 1 << 1
_ESCAPE_WHITESPACES = 1 << 2
_TREAT_WHITESPACE_AS_SUFFIX = 1 << 3
_BYTE_FALLBACK = 1 << 0
_DECODE_ADD_DUMMY_PREFIX = 1 << 1
_DECODE_REMOVE_EXTRA_WHITESPACES = 1 << 2


def _pack(pieces) -> tuple[bytes, array]:
    offsets = array("I", [0])
    offsets.extend(accumulate(len(piece) for piece in pieces))
    return b"".join(pieces), offsets


def normalizer_flags(spec: NormalizerSpec, trainer: TrainerSpec) -> int:
    return (
        (_ADD_DUMMY_PREFIX if spec.add_dummy_prefix else 0)
        | (_REMOVE_EXTRA_WHITESPACES if spec.remove_extra_whitespaces else 0)
        | (_ESCAPE_WHITESPACES if spec.escape_whitespaces else 0)
        | (_TREAT_WHITESPACE_AS_SUFFIX if trainer.treat_whitespace_as_suffix else 0)
    )


class _Normalizer(_kernels._Normalizer):
    """The reference normalizer with ``normalize`` running natively."""

    def __init__(self, backend, spec: NormalizerSpec, trainer: TrainerSpec, user_defined=None):
        # The reference constructor validates the spec and raises its errors.
        super().__init__(spec, trainer, user_defined)
        blob, offsets = _pack(list(user_defined or ()))
        self._native = backend.SentencePieceNormalizer(
            spec.precompiled_charsmap, blob, offsets, normalizer_flags(spec, trainer)
        )

    def normalize(self, text: str) -> bytes:
        if type(text) is str:
            return self._native.normalize(text)
        return super().normalize(text)


class _Vocab(_kernels._Vocab):
    """The reference vocabulary with ``decode_ids`` running natively."""

    def __init__(self, backend, proto):
        super().__init__(proto)
        trainer = proto.trainer_spec
        spec = proto.normalizer_spec
        blob, offsets = _pack([piece.piece.encode() for piece in self.pieces])
        encoders = (TrainerSpec.UNIGRAM, TrainerSpec.BPE, TrainerSpec.CHAR)
        model_type = trainer.model_type if trainer.model_type in encoders else 0
        flags = (
            (_BYTE_FALLBACK if self.byte_fallback else 0)
            | (_DECODE_ADD_DUMMY_PREFIX if spec.add_dummy_prefix else 0)
            | (_DECODE_REMOVE_EXTRA_WHITESPACES if spec.remove_extra_whitespaces else 0)
        )
        try:
            native = backend.SentencePieceModel(
                blob,
                offsets,
                bytes(self.types),
                array("f", self.scores),
                model_type,
                trainer.unk_id,
                flags,
                self.unk_surface.encode(),
            )
        except (OverflowError, ValueError):
            # Outside what the engine represents; the reference handles it.
            native = None
        if native is not None and native.unk_id != self.unk_id:
            native = None
        self._native = native

    def decode_ids(self, ids, surfaces, denormalizer):
        native = self._native
        if native is not None and surfaces is None:
            denormalizer_native = None
            if denormalizer is not None:
                denormalizer_native = getattr(denormalizer, "_native", None)
            if denormalizer is None or denormalizer_native is not None:
                text = native.decode(ids, denormalizer_native)
                if text is not None:
                    return text
        return super().decode_ids(ids, surfaces, denormalizer)


class _NativeEncoder:
    """Shared front for native SentencePiece encoders."""

    _reference_type = None

    def __init__(self, vocab):
        self.vocab = vocab
        self.unk_id = vocab.unk_id
        self.types = vocab.types
        self._native = vocab._native
        self._reference = None
        self._reference_lock = Lock()

    def _python(self):
        # Built only for calls the native engine does not cover.
        reference = self._reference
        if reference is None:
            with self._reference_lock:
                reference = self._reference
                if reference is None:
                    reference = self._reference_type(self.vocab)
                    self._reference = reference
        return reference

    def encode(self, data: bytes, ids_only=False) -> list:
        if ids_only or type(data) is not bytes:
            return self._python().encode(data, ids_only)
        return self._native.encode(data)

    def encode_ids(self, data):
        if type(data) is not bytes:
            return self._python().encode_ids(data)
        return self._native.encode_ids(data)

    def encode_text_ids(self, normalizer, text):
        """Normalize and encode in one native call."""
        normalizer_native = getattr(normalizer, "_native", None)
        if normalizer_native is None or type(text) is not str:
            return self.encode_ids(normalizer.normalize(text))
        return self._native.encode_text_ids(normalizer_native, text)


class _NativeBPEEncoder(_NativeEncoder):
    _reference_type = _kernels._BPEEncoder


class _NativeUnigramEncoder(_NativeEncoder):
    _reference_type = _kernels._UnigramEncoder


class _NativeCharEncoder(_NativeEncoder):
    _reference_type = _kernels._CharEncoder


def _encoder(vocab, model_type: int, reference_type, native_type):
    native = getattr(vocab, "_native", None)
    if native is None or vocab.proto.trainer_spec.model_type != model_type:
        return reference_type(vocab)
    return native_type(vocab)


def bind(backend) -> SimpleNamespace:
    """The ``_kernels`` names, with SentencePiece hot paths in ``backend``."""
    return SimpleNamespace(
        __name__=__name__,
        backend=backend,
        _Vocab=lambda proto: _Vocab(backend, proto),
        _Normalizer=lambda spec, trainer, user_defined=None: _Normalizer(
            backend, spec, trainer, user_defined
        ),
        _BPEEncoder=lambda vocab: _encoder(
            vocab, 2, _kernels._BPEEncoder, _NativeBPEEncoder
        ),
        _UnigramEncoder=lambda vocab: _encoder(
            vocab, 1, _kernels._UnigramEncoder, _NativeUnigramEncoder
        ),
        _CharEncoder=lambda vocab: _encoder(
            vocab, TrainerSpec.CHAR, _kernels._CharEncoder, _NativeCharEncoder
        ),
        append_matches=_kernels.append_matches,
        bind_byte_pair_encoder=_kernels.bind_byte_pair_encoder,
        byte_pair_encode=_kernels.byte_pair_encode,
        decode_token_bytes=_kernels.decode_token_bytes,
    )
