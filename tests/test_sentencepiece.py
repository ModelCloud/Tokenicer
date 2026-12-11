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


def test_linux_default_threads_stops_at_physical_core_cap(monkeypatch):
    from io import StringIO

    from tokenicer.engines import config

    opened = []

    def read_siblings(path, *, encoding):
        cpu = int(path.split("/")[5][3:])
        opened.append(cpu)
        # Every adjacent pair represents one physical core.
        first = cpu - cpu % 2
        return StringIO(f"{first}-{first + 1}")

    monkeypatch.setattr(config.sys, "platform", "linux")
    monkeypatch.setattr(
        config.os, "sched_getaffinity", lambda _: set(range(128)), raising=False
    )
    monkeypatch.setattr(config.os, "cpu_count", lambda: 128)
    monkeypatch.setattr(config, "open", read_siblings, raising=False)

    assert config.default_threads() == 8
    assert opened == list(range(15))

    opened.clear()
    monkeypatch.setattr(config.os, "sched_getaffinity", lambda _: {10, 11, 12})
    assert config.default_threads() == 2
    assert opened == [10, 11, 12]


@pytest.mark.parametrize("jit", [False, True], ids=["python", "jit"])
@pytest.mark.parametrize(
    ("dummy_prefix", "remove_extra", "expected"),
    [
        (False, False, "   a"),
        (True, False, "  a"),
        (False, True, "a"),
        (True, True, "a"),
    ],
)
def test_decode_preserves_leading_whitespace_rules(
    jit, dummy_prefix, remove_extra, expected
):
    proto = ModelProto()
    proto.pieces.add(piece="<unk>", type=UNKNOWN)
    for piece in ("▁", "▁a"):
        proto.pieces.add(piece=piece, type=NORMAL)
    proto.normalizer_spec.add_dummy_prefix = dummy_prefix
    proto.normalizer_spec.remove_extra_whitespaces = remove_extra
    processor = SentencePieceProcessor(
        model_proto=proto.SerializeToString(), engine_config=EngineConfig(jit=jit)
    )

    assert processor.decode([1, 1, 2]) == expected
    assert processor.decode(["▁", "▁", "▁a"]) == expected
    assert processor.decode([2, 1, 2]) == (
        "a  a" if dummy_prefix or remove_extra else " a  a"
    )
