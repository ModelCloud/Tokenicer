# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Framework-neutral helpers for legacy SentencePiece tokenizer providers."""

from __future__ import annotations

from .engines.sentencepiece import ModelProto
from .engines.sentencepiece_model_pb2 import NORMAL


def literal_decode_model(processor):
    """Return the loaded model bytes and pieces when decode has no denormalizer."""
    raw = processor.serialized_model_proto()
    proto = ModelProto.FromString(raw)
    return raw, () if proto.denormalizer_spec.precompiled_charsmap else tuple(
        proto.pieces
    )


def literal_piece_types(processor):
    """Return the model bytes and a mask of pieces eligible for literal decode."""
    raw, pieces = literal_decode_model(processor)
    return raw, bytes(piece.type == NORMAL for piece in pieces)


def literal_piece_ids(processor, spellings):
    """Map allowed ordinary piece spellings to their SentencePiece IDs."""
    raw, pieces = literal_decode_model(processor)
    allowed = set(spellings)
    table = {
        piece.piece: index
        for index, piece in enumerate(pieces)
        if piece.type == NORMAL and piece.piece in allowed
    }
    return raw, table


def literal_token_ids(token_ids, *, skip_ids=(), blocked_ids=()):
    """Return ordinary token IDs in order, or ``None`` when literal decode must fall back.

    ``skip_ids`` are removed (for example special tokens when requested).
    ``blocked_ids`` such as added tokens stop the literal path.
    """
    selected = []
    for token_id in reversed(token_ids):
        if type(token_id) is not int:
            return None
        if token_id in skip_ids:
            continue
        if token_id in blocked_ids:
            return None
        selected.append(token_id)
    selected.reverse()
    return selected


def literal_decode_ids(processor, raw, piece_ids, *, strip=True):
    """Decode literal piece IDs when ``processor`` still holds ``raw``.

    Return ``None`` when the processor was reloaded from different model bytes.
    """
    if processor.serialized_model_proto() != raw:
        return None
    text = processor.DecodeIds(piece_ids)
    return text.strip() if strip else text


def literal_decode_tokens(
    processor,
    raw,
    ordinary,
    token_ids,
    *,
    skip_ids=(),
    blocked_ids=(),
    offset=0,
):
    """Decode ordinary token IDs through a literal SentencePiece model.

    ``ordinary`` is the mask returned by :func:`literal_piece_types`.  A
    non-zero ``offset`` maps tokenizer IDs to SentencePiece piece IDs.  Return
    ``None`` when any token needs the provider's general decode path.
    """
    if not ordinary or processor.serialized_model_proto() != raw:
        return None
    selected = literal_token_ids(token_ids, skip_ids=skip_ids, blocked_ids=blocked_ids)
    if selected is None:
        return None
    piece_ids = []
    for token_id in selected:
        piece_id = token_id - offset
        if not 0 <= piece_id < len(ordinary) or not ordinary[piece_id]:
            return None
        piece_ids.append(piece_id)
    return processor.DecodeIds(piece_ids).strip()


def literal_decode_spellings(processor, raw, table, spellings):
    """Decode piece spellings mapped by :func:`literal_piece_ids`.

    Return ``None`` when the processor changed or a spelling is missing.
    """
    if not table or processor.serialized_model_proto() != raw:
        return None
    piece_ids = [table.get(spelling) for spelling in spellings]
    if None in piece_ids:
        return None
    return processor.DecodeIds(piece_ids).strip()


def sentencepiece_bpe_merges(vocab, vocab_scores=None, skip_tokens=None):
    """Build ordered BPE merge pairs from a SentencePiece vocabulary."""
    skip_tokens = set(skip_tokens) if skip_tokens is not None else set()
    reverse = vocab_scores is not None
    vocab_scores = dict(vocab_scores) if reverse else vocab

    merges = []
    for merge, piece_score in vocab_scores.items():
        if merge in skip_tokens:
            continue
        candidates = []
        for index in range(1, len(merge)):
            left = merge[:index]
            right = merge[index:]
            if left in skip_tokens or right in skip_tokens:
                continue
            if left in vocab and right in vocab:
                candidates.append((left, right, piece_score))
        candidates.sort(
            key=lambda candidate: (vocab[candidate[0]], vocab[candidate[1]])
        )
        merges.extend(candidates)

    merges.sort(
        key=lambda candidate: (candidate[2], len(candidate[0]), len(candidate[1])),
        reverse=reverse,
    )
    return [(left, right) for left, right, _score in merges]


__all__ = [
    "literal_decode_ids",
    "literal_decode_model",
    "literal_decode_spellings",
    "literal_decode_tokens",
    "literal_piece_ids",
    "literal_piece_types",
    "literal_token_ids",
    "sentencepiece_bpe_merges",
]
