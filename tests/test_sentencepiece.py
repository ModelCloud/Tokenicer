# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from tokenicer import EngineConfig, SentencePieceProcessor
from tokenicer.engines.sentencepiece_model_pb2 import (
    CONTROL,
    NORMAL,
    UNKNOWN,
    ModelProto,
    NormalizerSpec,
)


@pytest.mark.parametrize("jit", [False, True], ids=["python", "jit"])
def test_bpe_does_not_segment_control_symbols(jit):
    sentencepiece = pytest.importorskip("sentencepiece")
    proto = ModelProto()
    proto.trainer_spec.model_type = 2
    for piece, kind in (
        ("<unk>", UNKNOWN),
        ("<s>", CONTROL),
        ("</s>", CONTROL),
        ("X", CONTROL),
        ("▁", NORMAL),
        ("a", NORMAL),
    ):
        proto.pieces.add(piece=piece, type=kind, score=-1)
    content = proto.SerializeToString()
    reference = sentencepiece.SentencePieceProcessor(model_proto=content)
    ours = SentencePieceProcessor(
        model_proto=content, engine_config=EngineConfig(jit=jit)
    )

    assert ours.piece_to_id("X") == reference.piece_to_id("X") == 3
    for bos in (False, True):
        assert ours.encode("X", add_bos=bos) == reference.encode("X", add_bos=bos)


@pytest.fixture(params=[False, True], ids=["python", "jit"])
def sentencepiece_encode_pair(request):
    sentencepiece = pytest.importorskip("sentencepiece")
    proto = ModelProto()
    for piece, kind in (
        ("<unk>", UNKNOWN),
        ("<s>", CONTROL),
        ("</s>", CONTROL),
        ("▁", NORMAL),
        ("a", NORMAL),
        ("b", NORMAL),
    ):
        proto.pieces.add(piece=piece, type=kind, score=-1)
    content = proto.SerializeToString()
    defaults = {
        "add_bos": True,
        "add_eos": True,
        "reverse": True,
        "emit_unk_piece": True,
    }
    return (
        SentencePieceProcessor(
            model_proto=content,
            engine_config=EngineConfig(jit=request.param),
            **defaults,
        ),
        sentencepiece.SentencePieceProcessor(model_proto=content, **defaults),
    )


@pytest.mark.parametrize("override", [None, False])
def test_encode_preserves_constructor_defaults_and_explicit_overrides(
    sentencepiece_encode_pair, override
):
    ours, reference = sentencepiece_encode_pair
    options = {
        "add_bos": override,
        "add_eos": override,
        "reverse": override,
        "emit_unk_piece": override,
    }
    for text, out_type in (("ab", int), (["ab", "ba"], int), ("🧠", str)):
        assert ours.encode(text, out_type=out_type, **options) == reference.encode(
            text, out_type=out_type, **options
        )


def test_encode_accepts_return_type_alias(sentencepiece_encode_pair):
    ours, reference = sentencepiece_encode_pair

    assert ours.encode("ab", return_type=str) == reference.encode("ab", return_type=str)
    assert ours.encode(["ab", "ba"], return_type=bytes) == reference.encode(
        ["ab", "ba"], return_type=bytes
    )
    with pytest.raises(ValueError, match="both out_type and return_type"):
        ours.encode("ab", out_type=str, return_type=str)
    with pytest.raises(ValueError, match="both out_type and return_type"):
        reference.encode("ab", out_type=str, return_type=str)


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

    class ArrayLikeIds(tuple):
        def __bool__(self):
            raise ValueError("array truth values are ambiguous")

    class IndexOnly:
        def __index__(self):
            return 2

    assert processor.decode([1, 1, 2]) == expected
    assert processor.decode(ArrayLikeIds((1, 1, 2))) == expected
    assert processor.decode(ArrayLikeIds()) == ""
    assert processor.decode(IndexOnly()) == processor.decode(2)
    assert processor.decode(["▁", "▁", "▁a"]) == expected
    assert processor.decode([2, 1, 2]) == (
        "a  a" if dummy_prefix or remove_extra else " a  a"
    )


@pytest.mark.parametrize("jit", [False, True], ids=["python", "jit"])
@pytest.mark.parametrize(
    ("unk_piece", "remove_extra", "expected"),
    [("<unk>", False, "a"), ("▁[unk]", False, " a"), ("▁[unk]", True, "a")],
)
def test_decode_empty_unknown_surface_preserves_bos_whitespace_handling(
    jit, unk_piece, remove_extra, expected
):
    sentencepiece = pytest.importorskip("sentencepiece")
    proto = ModelProto()
    proto.trainer_spec.unk_piece = unk_piece
    proto.trainer_spec.unk_surface = ""
    proto.normalizer_spec.add_dummy_prefix = True
    proto.normalizer_spec.remove_extra_whitespaces = remove_extra
    proto.pieces.add(piece=unk_piece, type=UNKNOWN)
    proto.pieces.add(piece="▁a", type=NORMAL)
    content = proto.SerializeToString()
    reference = sentencepiece.SentencePieceProcessor(model_proto=content)
    ours = SentencePieceProcessor(
        model_proto=content, engine_config=EngineConfig(jit=jit)
    )

    for pieces in ([0, 1], [unk_piece, "▁a"]):
        assert ours.decode(pieces) == reference.decode(pieces) == expected
    assert ours.decode(["", "▁a"]) == reference.decode(["", "▁a"]) == "a"
    assert ours.decode(["☃", "▁a"]) == reference.decode(["☃", "▁a"]) == "☃ a"
    assert ours.decode(["▁a", "", "▁a"]) == reference.decode(["▁a", "", "▁a"]) == "a a"


@pytest.mark.parametrize("jit", [False, True], ids=["python", "jit"])
def test_processor_resolves_special_ids_by_piece_name_and_type(jit):
    sentencepiece = pytest.importorskip("sentencepiece")
    proto = ModelProto()
    trainer = proto.trainer_spec
    trainer.unk_piece, trainer.bos_piece, trainer.eos_piece = "[unk]", "[bos]", "[eos]"
    trainer.pad_piece = "a"
    trainer.unk_id, trainer.bos_id, trainer.eos_id, trainer.pad_id = 2, 0, 1, 0
    for piece, kind in (
        ("a", NORMAL),
        ("[bos]", CONTROL),
        ("[eos]", CONTROL),
        ("[unk]", UNKNOWN),
        ("▁", NORMAL),
    ):
        proto.pieces.add(piece=piece, type=kind, score=-1)
    content = proto.SerializeToString()
    reference = sentencepiece.SentencePieceProcessor(model_proto=content)
    ours = SentencePieceProcessor(
        model_proto=content, engine_config=EngineConfig(jit=jit)
    )

    for method in ("unk_id", "bos_id", "eos_id", "pad_id"):
        assert getattr(ours, method)() == getattr(reference, method)()
    for out_type in (int, str):
        options = {"add_bos": True, "add_eos": True, "out_type": out_type}
        assert ours.encode("a", **options) == reference.encode("a", **options)


@pytest.mark.parametrize("jit", [False, True], ids=["python", "jit"])
def test_denormalizer_uses_its_own_whitespace_flags(jit):
    sentencepiece = pytest.importorskip("sentencepiece")
    proto = ModelProto()
    proto.trainer_spec.treat_whitespace_as_suffix = True
    proto.pieces.add(piece="<unk>", type=UNKNOWN)
    proto.pieces.add(piece="a", type=NORMAL)
    proto.pieces.add(piece="▁", type=NORMAL)
    denormalizer = sentencepiece.SentencePieceNormalizer(
        norm_map=[("a", "A")], add_dummy_prefix=True, escape_whitespaces=False
    )
    proto.denormalizer_spec = NormalizerSpec.FromString(
        denormalizer.serialized_normalizer_spec()
    )
    content = proto.SerializeToString()
    reference = sentencepiece.SentencePieceProcessor(model_proto=content)
    ours = SentencePieceProcessor(
        model_proto=content, engine_config=EngineConfig(jit=jit)
    )

    assert ours.encode("a") == reference.encode("a") == [1, 2]
    for pieces in ([1], ["a"]):
        assert ours.decode(pieces) == reference.decode(pieces) == " A"
