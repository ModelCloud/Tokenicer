# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Dependency-free SentencePiece engine for tokenizer ports.

This is a small port of the encoding/decoding paths of google/sentencepiece
(Apache-2.0).  It reads the checkpoint's ``tokenizer.model`` protobuf directly,
applies the precompiled normalization charsmap, and segments BPE, unigram or
character models like the C++ implementation. It intentionally
implements only the API surface the ports use, so callers get exact token ids
without installing the ``sentencepiece`` wheel.
"""

from __future__ import annotations

from dataclasses import dataclass
from operator import index as integer_index

from . import _kernels
from ._batch import map_batch
from ._jit import kernels
from .config import EngineConfig, RuntimeConfig
from .sentencepiece_model_pb2 import (
    BYTE,
    CONTROL,
    UNKNOWN,
    UNUSED,
    USER_DEFINED,
    ModelProto,
    NormalizerSpec,
    SentencePiece,
    TrainerSpec,
)


@dataclass(frozen=True)
class _Model:
    raw: bytes = b""
    proto: ModelProto | None = None
    vocab: _kernels._Vocab | None = None
    normalizer: _kernels._Normalizer | None = None
    denormalizer: _kernels._Normalizer | None = None
    encoder: _kernels._BPEEncoder | _kernels._UnigramEncoder | None = None
    unk_id: int = -1
    bos_id: int = -1
    eos_id: int = -1
    pad_id: int = -1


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
        threads: int = 0,
        return_type=None,
        *,
        engine_config: EngineConfig = EngineConfig(),
        runtime: RuntimeConfig = RuntimeConfig(),
        **kwargs,
    ):
        self._model = _Model()
        self._engine_config = engine_config
        self._add_bos = add_bos
        self._add_eos = add_eos
        self._reverse = reverse
        self._emit_unk_piece = emit_unk_piece
        self._enable_sampling = enable_sampling
        self._nbest_size = nbest_size
        self._alpha = alpha
        self._runtime = runtime
        self._threads = threads if threads else runtime.threads
        self._return_type = (
            return_type
            if return_type is not None
            else (out_type if out_type is not None else int)
        )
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
        impl = kernels(self._engine_config)
        vocab = impl._Vocab(proto)
        trainer = proto.trainer_spec
        user_defined = [
            piece.piece.encode() for piece in proto.pieces if piece.type == USER_DEFINED
        ]
        normalizer = impl._Normalizer(proto.normalizer_spec, trainer, user_defined)
        denormalizer = (
            # The trainer's suffix flag applies only to the encoder's normalizer.
            impl._Normalizer(proto.denormalizer_spec, TrainerSpec())
            if proto.denormalizer_spec.precompiled_charsmap
            else None
        )
        model_type = trainer.model_type
        if model_type == TrainerSpec.BPE:
            encoder = impl._BPEEncoder(vocab)
        elif model_type == TrainerSpec.UNIGRAM:
            encoder = impl._UnigramEncoder(vocab)
        elif model_type == TrainerSpec.CHAR:
            encoder = impl._CharEncoder(vocab)
        else:
            raise RuntimeError(f"unsupported SentencePiece model type {model_type}")

        # SentencePiece resolves the configured piece names against the loaded
        # vocabulary. The numeric trainer IDs can be stale in converted models.
        def special_id(piece, expected_type):
            piece_id = vocab.piece_to_id.get(piece, vocab.unk_id)
            if (
                0 <= piece_id < len(vocab.types)
                and vocab.types[piece_id] == expected_type
            ):
                return piece_id
            return -1

        self._model = _Model(
            raw,
            proto,
            vocab,
            normalizer,
            denormalizer,
            encoder,
            unk_id=special_id(trainer.unk_piece or TrainerSpec.unk_piece, UNKNOWN),
            bos_id=special_id(trainer.bos_piece or TrainerSpec.bos_piece, CONTROL),
            eos_id=special_id(trainer.eos_piece or TrainerSpec.eos_piece, CONTROL),
            pad_id=special_id(trainer.pad_piece or TrainerSpec.pad_piece, CONTROL),
        )

    def serialized_model_proto(self) -> bytes:
        return self._model.raw

    def GetPieceSize(self) -> int:
        vocab = self._model.vocab
        return len(vocab.pieces) if vocab is not None else 0

    piece_size = GetPieceSize
    vocab_size = GetPieceSize
    get_piece_size = GetPieceSize

    def _checked_piece_index(self, index: int) -> int:
        index = integer_index(index)
        if not 0 <= index < self.GetPieceSize():
            raise IndexError("piece id is out of range")
        return index

    def GetScore(self, index: int) -> float:
        return self._model.vocab.scores[self._checked_piece_index(index)]

    get_score = GetScore

    def PieceToId(self, piece) -> int:
        if isinstance(piece, bytes):
            piece = piece.decode("utf-8", "replace")
        vocab = self._model.vocab
        return vocab.piece_to_id.get(piece, vocab.unk_id)

    piece_to_id = PieceToId

    def IdToPiece(self, index: int) -> str:
        return self._model.vocab.pieces[self._checked_piece_index(index)].piece

    id_to_piece = IdToPiece

    def unk_id(self) -> int:
        return self._model.unk_id

    def bos_id(self) -> int:
        return self._model.bos_id

    def eos_id(self) -> int:
        return self._model.eos_id

    def pad_id(self) -> int:
        return self._model.pad_id

    def IsUnknown(self, index: int) -> bool:
        return self._model.vocab.types[self._checked_piece_index(index)] == UNKNOWN

    def IsControl(self, index: int) -> bool:
        return self._model.vocab.types[self._checked_piece_index(index)] == CONTROL

    def IsUnused(self, index: int) -> bool:
        return self._model.vocab.types[self._checked_piece_index(index)] == UNUSED

    def IsByte(self, index: int) -> bool:
        return self._model.vocab.types[self._checked_piece_index(index)] == BYTE

    def Normalize(self, text: str, with_offsets=None) -> str:
        if with_offsets:
            raise NotImplementedError("Normalize(with_offsets=True) is not implemented")
        normalize = self._model.normalizer.normalize
        if isinstance(text, list):
            return [normalize(item).decode("utf-8", "replace") for item in text]
        return normalize(text).decode("utf-8", "replace")

    def _encode_result(self, model, text: str, as_pieces: bool, emit_unk: bool) -> list:
        if not as_pieces:
            encode_text_ids = getattr(model.encoder, "encode_text_ids", None)
            if encode_text_ids is not None:
                # The native engine normalizes and segments in one call.
                return encode_text_ids(model.normalizer, text)
            return model.encoder.encode_ids(model.normalizer.normalize(text))
        normalized = model.normalizer.normalize(text)
        result = model.encoder.encode(normalized)
        byte_fallback = model.proto.trainer_spec.byte_fallback
        output = []
        unk_id = model.vocab.unk_id
        unknown = bytearray()
        for piece, piece_id in result:
            if piece_id == unk_id:
                if byte_fallback:
                    output.extend(model.vocab.byte_pieces[byte] for byte in piece)
                else:
                    unknown.extend(piece)
                continue
            if unknown:
                output.append(
                    model.vocab.pieces[unk_id].piece
                    if emit_unk
                    else unknown.decode("utf-8", "replace")
                )
                unknown.clear()
            output.append(piece.decode("utf-8", "replace"))
        if unknown:
            output.append(
                model.vocab.pieces[unk_id].piece
                if emit_unk
                else unknown.decode("utf-8", "replace")
            )
        return output

    def _batch_threads(self, threads: int | None) -> int:
        if threads is None:
            return self._threads
        return RuntimeConfig(threads=threads).threads

    def encode(self, text: str, out_type=None, **kwargs) -> list:
        return_type = kwargs.pop("return_type", None)
        if out_type is not None and return_type is not None:
            raise ValueError("Cannot specify both out_type and return_type")
        if out_type is None:
            out_type = self._return_type if return_type is None else return_type
        for name, default in (
            ("add_bos", self._add_bos),
            ("add_eos", self._add_eos),
            ("reverse", self._reverse),
            ("emit_unk_piece", self._emit_unk_piece),
            ("enable_sampling", self._enable_sampling),
        ):
            if kwargs.get(name) is None:
                kwargs[name] = default
        model = self._model
        if isinstance(text, list):
            return map_batch(
                lambda item: self._encode(model, item, out_type, kwargs),
                text,
                self._batch_threads(kwargs.get("threads")),
                auto_parallel=True,
            )
        return self._encode(model, text, out_type, kwargs)

    def _encode(self, model, text, out_type, kwargs):
        if kwargs["enable_sampling"]:
            raise NotImplementedError("SentencePiece sampling is not implemented")
        if isinstance(text, list):
            return [self._encode(model, item, out_type, kwargs) for item in text]
        as_pieces = out_type in (str, bytes)
        result = self._encode_result(model, text, as_pieces, kwargs["emit_unk_piece"])
        if kwargs["reverse"]:
            result.reverse()
        if kwargs["add_bos"]:
            bos = model.bos_id
            if bos < 0:
                raise ValueError(
                    "BOS token is not defined as a control symbol in this model"
                )
            result = [model.vocab.pieces[bos].piece if as_pieces else bos] + result
        if kwargs["add_eos"]:
            eos = model.eos_id
            if eos < 0:
                raise ValueError(
                    "EOS token is not defined as a control symbol in this model"
                )
            result.append(model.vocab.pieces[eos].piece if as_pieces else eos)
        if out_type is bytes:
            return [item.encode("utf-8") for item in result]
        return result

    def EncodeAsIds(self, text: str, **kwargs) -> list[int]:
        return self.encode(text, out_type=int, **kwargs)

    def EncodeAsPieces(self, text: str, **kwargs) -> list[str]:
        return self.encode(text, out_type=str, **kwargs)

    def DecodePieces(self, pieces) -> str:
        return self._decode_pieces(self._model, pieces)

    def _decode_pieces(self, model, pieces):
        pieces = [
            piece.decode("utf-8", "replace") if isinstance(piece, bytes) else piece
            for piece in pieces
        ]
        vocab = model.vocab
        ids = [vocab.piece_to_id.get(piece) for piece in pieces]
        if None not in ids and all(type(piece) is str for piece in pieces):
            # A vocabulary piece already carries its canonical spelling.
            # The native ID decoder can reconstruct those pieces directly.
            return self._decode_ids(model, ids)
        return self._decode_ids(
            model,
            [vocab.unk_id if piece_id is None else piece_id for piece_id in ids],
            pieces,
        )

    def DecodeIds(self, ids) -> str:
        return self._decode_ids(self._model, list(ids))

    def decode(self, tokens, **kwargs) -> str:
        model = self._model
        if isinstance(tokens, list) and tokens and isinstance(tokens[0], list):
            return map_batch(
                lambda item: self._decode(model, item),
                tokens,
                self._batch_threads(kwargs.get("threads")),
                auto_parallel=False,
            )
        return self._decode(model, tokens)

    def _decode(self, model, tokens):
        if hasattr(type(tokens), "__index__"):
            try:
                token_id = integer_index(tokens)
            except TypeError:
                # Arrays can expose the method even when they contain multiple IDs.
                pass
            else:
                return self._decode_ids(model, [token_id])
        if tokens is None or len(tokens) == 0:
            return ""
        if isinstance(tokens[0], list):
            return [self._decode(model, item) for item in tokens]
        if isinstance(tokens[0], (str, bytes)):
            return self._decode_pieces(model, tokens)
        return self._decode_ids(model, list(tokens))

    def _decode_ids(
        self, model, ids: list[int], surfaces: list[str] | None = None
    ) -> str:
        return model.vocab.decode_ids(ids, surfaces, model.denormalizer)

    def __len__(self) -> int:
        return self.GetPieceSize()

    def __getitem__(self, piece) -> int:
        return self.PieceToId(piece)

    def __getstate__(self):
        return dict(
            model_proto=self._model.raw or None,
            out_type=self._return_type,
            add_bos=self._add_bos,
            add_eos=self._add_eos,
            reverse=self._reverse,
            emit_unk_piece=self._emit_unk_piece,
            enable_sampling=self._enable_sampling,
            nbest_size=self._nbest_size,
            alpha=self._alpha,
            threads=self._threads,
            engine_config=self._engine_config,
            runtime=self._runtime,
        )

    def __setstate__(self, state):
        self.__init__(**state)


__all__ = [
    "ModelProto",
    "NormalizerSpec",
    "SentencePiece",
    "SentencePieceProcessor",
    "TrainerSpec",
]
