# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from tokenicer import EngineConfig, SentencePieceProcessor
from tokenicer.engines.sentencepiece_model_pb2 import NORMAL, UNKNOWN, ModelProto


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("GetScore", -1.0),
        ("IdToPiece", "<unk>"),
        ("IsUnknown", True),
        ("IsControl", False),
        ("IsUnused", False),
        ("IsByte", False),
    ],
)
@pytest.mark.parametrize("jit", [False, True], ids=["python", "jit"])
def test_metadata_methods_check_piece_id_bounds(jit, name, expected):
    proto = ModelProto()
    proto.pieces.add(piece="<unk>", type=UNKNOWN, score=-1.0)
    proto.pieces.add(piece="x", type=NORMAL, score=-2.0)
    processor = SentencePieceProcessor(
        model_proto=proto.SerializeToString(), engine_config=EngineConfig(jit=jit)
    )
    method = getattr(processor, name)

    assert method(0) == expected
    for index in (-1, processor.GetPieceSize()):
        with pytest.raises(IndexError):
            method(index)
