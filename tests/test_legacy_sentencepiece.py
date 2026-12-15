# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from tokenicer.engines import SentencePieceProcessor
from tokenicer.engines.sentencepiece_model_pb2 import (
    CONTROL,
    NORMAL,
    UNKNOWN,
    USER_DEFINED,
    ModelProto,
)
from tokenicer.legacy_sentencepiece import (
    literal_decode_ids,
    literal_decode_model,
    literal_decode_spellings,
    literal_decode_tokens,
    literal_piece_ids,
    literal_piece_types,
    literal_token_ids,
    sentencepiece_bpe_merges,
)


def _model(*, denormalizer=False):
    proto = ModelProto()
    proto.trainer_spec.model_type = 2
    for piece, kind, score in (
        ("<unk>", UNKNOWN, 0.0),
        ("<s>", CONTROL, 0.0),
        ("</s>", CONTROL, 0.0),
        ("▁hello", NORMAL, -1.0),
        ("▁world", NORMAL, -1.0),
        ("▁literal", USER_DEFINED, -1.0),
        ("▁tail", NORMAL, -1.0),
    ):
        proto.pieces.add(piece=piece, type=kind, score=score)
    if denormalizer:
        proto.denormalizer_spec.precompiled_charsmap = b"denormalizer"
    return SentencePieceProcessor(model_proto=proto.SerializeToString())


def test_literal_decode_model_and_tables():
    processor = _model()
    raw, pieces = literal_decode_model(processor)
    assert raw == processor.serialized_model_proto()
    assert [piece.piece for piece in pieces] == [
        "<unk>",
        "<s>",
        "</s>",
        "▁hello",
        "▁world",
        "▁literal",
        "▁tail",
    ]

    table_raw, ordinary = literal_piece_types(processor)
    assert table_raw == raw
    assert ordinary == bytes([0, 0, 0, 1, 1, 0, 1])

    ids_raw, table = literal_piece_ids(
        processor, {"▁hello", "▁world", "▁literal", "missing"}
    )
    assert ids_raw == raw
    assert table == {"▁hello": 3, "▁world": 4}


def test_literal_decode_ids_rejects_a_reloaded_model():
    processor = _model()
    raw = processor.serialized_model_proto()
    assert literal_decode_ids(processor, raw, [3, 4]) == "hello world"

    processor.LoadFromSerializedProto(
        _model(denormalizer=True).serialized_model_proto()
    )
    assert literal_decode_ids(processor, raw, [3, 4]) is None


def test_literal_token_ids_and_decode_tokens():
    processor = _model()
    raw, ordinary = literal_piece_types(processor)
    token_ids = [3, 1, 4]

    assert literal_token_ids(token_ids, skip_ids={1}, blocked_ids={6}) == [3, 4]
    assert literal_token_ids(token_ids, blocked_ids={4}) is None
    assert literal_token_ids([3, "4"], skip_ids=()) is None

    assert (
        literal_decode_tokens(
            processor, raw, ordinary, token_ids, skip_ids={1}, blocked_ids={6}
        )
        == "hello world"
    )
    assert (
        literal_decode_tokens(processor, raw, ordinary, [3, 5], blocked_ids={5}) is None
    )
    assert literal_decode_tokens(processor, raw, ordinary, [3, 99]) is None
    assert (
        literal_decode_tokens(processor, raw, ordinary, [4], offset=1, blocked_ids=())
        == "hello"
    )


def test_literal_decode_spellings():
    processor = _model()
    raw, table = literal_piece_ids(processor, {"▁hello", "▁world"})
    assert (
        literal_decode_spellings(processor, raw, table, ["▁hello", "▁world"])
        == "hello world"
    )
    assert literal_decode_spellings(processor, raw, table, ["▁tail"]) is None
    assert literal_decode_spellings(processor, b"other", table, ["▁hello"]) is None


def test_literal_decode_rejects_a_denormalizer():
    processor = _model(denormalizer=True)
    raw, pieces = literal_decode_model(processor)
    assert raw == processor.serialized_model_proto()
    assert pieces == ()
    raw, ordinary = literal_piece_types(processor)
    assert ordinary == b""
    assert literal_decode_tokens(processor, raw, ordinary, [3, 4]) is None


@pytest.mark.parametrize(
    ("scores", "skip_tokens", "expected"),
    [
        (
            {"ab": 0.1, "bc": 0.2, "abc": 0.3},
            None,
            [("ab", "c"), ("a", "bc"), ("b", "c"), ("a", "b")],
        ),
        (None, None, [("a", "b"), ("b", "c"), ("a", "bc"), ("ab", "c")]),
        (None, {"b"}, [("a", "bc"), ("ab", "c")]),
    ],
)
def test_sentencepiece_bpe_merges_preserves_rank_order(scores, skip_tokens, expected):
    vocab = {"a": 0, "b": 1, "c": 2, "ab": 3, "bc": 4, "abc": 5}
    scores = None if scores is None else scores.items()
    assert sentencepiece_bpe_merges(vocab, scores, skip_tokens) == expected
