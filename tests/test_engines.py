# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import base64
import struct

from tokenicer.engines import Encoding, SentencePieceProcessor, load_tiktoken_bpe
from tokenicer.engines import sentencepiece_model_pb2 as pb


def _varint(value: int) -> bytes:
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _field(number: int, wire_type: int, payload) -> bytes:
    key = _varint((number << 3) | wire_type)
    if wire_type == 0:
        return key + _varint(payload)
    if wire_type == 2:
        return key + _varint(len(payload)) + payload
    return key + payload


def _piece(text: str, score: float, piece_type: int) -> bytes:
    body = _field(1, 2, text.encode())
    body += _field(2, 5, struct.pack("<f", score))
    body += _field(3, 0, piece_type)
    return _field(1, 2, body)


def _identity_unigram_model() -> bytes:
    pieces = _piece("<unk>", 0.0, pb.UNKNOWN) + _piece("hello", 0.0, pb.NORMAL)
    trainer = _field(3, 0, 1)  # model_type = UNIGRAM
    normalizer = _field(1, 2, b"identity")
    normalizer += _field(3, 0, 0)  # add_dummy_prefix
    normalizer += _field(4, 0, 0)  # remove_extra_whitespaces
    normalizer += _field(5, 0, 0)  # escape_whitespaces
    return pieces + _field(2, 2, trainer) + _field(3, 2, normalizer)


def test_sentencepiece_engine_loads_and_round_trips():
    processor = SentencePieceProcessor(model_proto=_identity_unigram_model())

    assert processor.GetPieceSize() == 2
    assert processor.PieceToId("hello") == 1
    assert processor.encode("hello") == [1]
    assert processor.decode([1]) == "hello"


def test_tiktoken_engine_merges_and_round_trips():
    encoding = Encoding(
        name="test",
        pat_str=r"\p{L}+",
        mergeable_ranks={b"a": 0, b"b": 1, b"ab": 2},
        special_tokens={},
    )

    assert encoding.encode("ab") == [2]
    assert encoding.decode([2]) == "ab"


def test_load_tiktoken_bpe_reads_base64_vocabulary(tmp_path):
    vocab = tmp_path / "vocab.tiktoken"
    vocab.write_text(
        "\n".join(
            f"{base64.b64encode(token).decode()} {rank}"
            for token, rank in ((b"a", 0), (b"b", 1), (b"ab", 2))
        )
        + "\n"
    )

    assert load_tiktoken_bpe(str(vocab)) == {b"a": 0, b"b": 1, b"ab": 2}
