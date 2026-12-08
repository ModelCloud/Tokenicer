# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import base64
import json
import pickle
import struct

import pytest
from transformers import LlamaConfig

from tokenicer import Tokenicer
from tokenicer.engines import Encoding, EngineConfig, SentencePieceProcessor, load_tiktoken_bpe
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


@pytest.mark.parametrize("jit", [False, True])
def test_sentencepiece_decode_common_and_special_ids(jit):
    proto = pb.ModelProto.FromString(_identity_unigram_model())
    proto.pieces.add(piece="</s>", type=pb.CONTROL)
    processor = SentencePieceProcessor(model_proto=proto.SerializeToString(), engine_config=EngineConfig(jit=jit))

    class TokenId(int):
        pass

    assert processor.decode([2, 1, TokenId(1), 2, 0, 1]) == f"hellohello{proto.trainer_spec.unk_surface}hello"
    for invalid in (-1, 50, 1 << 100):
        with pytest.raises(RuntimeError, match=f"Invalid id: {invalid}"):
            processor.decode([1, invalid])
    with pytest.raises(TypeError):
        processor.decode([1, 1.0])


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


def test_sentencepiece_options_and_unknown_piece_roundtrip():
    proto = pb.ModelProto.FromString(_identity_unigram_model())
    proto.pieces.add(piece="</s>", type=pb.CONTROL)
    processor = SentencePieceProcessor(model_proto=proto.SerializeToString(), out_type=bytes, reverse=True, add_eos=True)
    assert pickle.loads(pickle.dumps(processor)).encode("hello?") == [b"?", b"hello", b"</s>"]
    assert processor.encode(["hello?"], emit_unk_piece=True) == [[b"<unk>", b"hello", b"</s>"]]
    assert processor.decode(["hello", "?"]) == "hello?"
    assert processor.decode(["<unk>"]) == proto.trainer_spec.unk_surface


def test_failed_load_preserves_model():
    raw = _identity_unigram_model()
    processor = SentencePieceProcessor(model_proto=raw)
    invalid = pb.ModelProto.FromString(raw)
    invalid.trainer_spec.model_type = pb.TrainerSpec.WORD
    for malformed in (raw + b"\x0a\x05", invalid.SerializeToString()):
        with pytest.raises(RuntimeError):
            processor.LoadFromSerializedProto(malformed)
        assert processor.serialized_model_proto() == raw
        assert processor.encode("hello") == [1]


def test_load_local_sentencepiece_checkpoint(tmp_path):
    proto = pb.ModelProto.FromString(_identity_unigram_model())
    proto.trainer_spec.model_type = pb.TrainerSpec.BPE
    for piece in ("h", "e", "l", "o", "he", "hel", "hell", "▁"):
        proto.pieces.add(piece=piece, type=pb.NORMAL)
    (tmp_path / "tokenizer.model").write_bytes(proto.SerializeToString())
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "LlamaTokenizer"}))
    config = LlamaConfig()
    tokenizer = Tokenicer.load(str(tmp_path), model_config=config, config=config, local_files_only=True)
    assert tokenizer.encode("hello", add_special_tokens=False)[-1] == 1


def test_special_token_starts_new_regex_subject():
    encoding = Encoding("test", pat_str=r"^ab|.", mergeable_ranks={b"a": 0, b"b": 1, b"ab": 2},
                        special_tokens={"<s>": 3})
    assert encoding.encode("ab<s>ab", allowed_special="all") == [2, 3, 2]
    with pytest.raises(ValueError, match="non-empty"):
        Encoding("bad", pat_str=".", mergeable_ranks={b"a": 0}, special_tokens={"": 1})


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("crosses_boundary", [False, True])
def test_bpe_keeps_valid_merges_at_metaspace_boundaries(jit, crosses_boundary):
    proto = pb.ModelProto.FromString(_identity_unigram_model())
    proto.trainer_spec.model_type = pb.TrainerSpec.BPE
    pieces = ["a", "▁", "▁▁"]
    if crosses_boundary:
        pieces.append("a▁")
    for score, piece in enumerate(pieces, 1):
        proto.pieces.add(piece=piece, score=score, type=pb.NORMAL)
    processor = SentencePieceProcessor(model_proto=proto.SerializeToString(), engine_config=EngineConfig(jit=jit))
    assert processor.encode("a▁▁a", str) == (["a▁", "▁", "a"] if crosses_boundary else ["a", "▁▁", "a"])


def test_compiled_bpe_short_merges_match_heap_at_length_boundary():
    proto = pb.ModelProto.FromString(_identity_unigram_model())
    proto.trainer_spec.model_type = pb.TrainerSpec.BPE
    # Equal-score overlapping pairs must select the leftmost merge.
    for piece in ("a", "b", "ab", "ba", "aba", "bab", "🙂", "🙂a"):
        proto.pieces.add(piece=piece, score=1, type=pb.NORMAL)
    raw = proto.SerializeToString()
    py = SentencePieceProcessor(model_proto=raw, engine_config=EngineConfig(jit=False))
    jit = SentencePieceProcessor(model_proto=raw, engine_config=EngineConfig(jit=True))
    for size in (1, 2, 12, 127, 128, 129, 511, 512, 513):
        for text in (("ab" * size)[:size], "🙂" + ("ab" * size)[:max(0, size - 4)]):
            assert jit.encode(text) == py.encode(text)


def test_unigram_scratch_boundary_uses_utf8_byte_length():
    proto = pb.ModelProto.FromString(_identity_unigram_model())
    for piece in ("é", "éé", "a"):
        proto.pieces.add(piece=piece, score=1, type=pb.NORMAL)
    raw = proto.SerializeToString()
    python = SentencePieceProcessor(model_proto=raw, engine_config=EngineConfig(jit=False))
    native = SentencePieceProcessor(model_proto=raw, engine_config=EngineConfig(jit=True))
    for text in ("é" * 127 + "a", "é" * 128, "é" * 128 + "a"):
        for out_type in (int, str):
            assert native.encode(text, out_type) == python.encode(text, out_type)


def test_special_prefix_filter_preserves_disallowed_and_surrogate_handling():
    enc = Encoding("special", pat_str=".+", mergeable_ranks={bytes([i]): i for i in range(256)},
                   special_tokens={"<|one|>": 256, "<|two|>": 257})
    assert enc.encode("plain\ud800", allowed_special="all") == list("plain�".encode())
    assert enc.encode("<|one|>", allowed_special={"<|one|>"}) == [256]
    with pytest.raises(ValueError, match="disallowed"):
        enc.encode("plain", disallowed_special={"plain"})
    with pytest.raises(ValueError, match="disallowed"):
        enc.encode("<|two|>", allowed_special={"<|one|>"})


def test_dense_byte_ranks_preserve_missing_bytes_and_merge_boundaries():
    # Fill the dense index with unreachable tokens, leaving 'z' unranked.
    tokens = [b"a", b"b", b"ab", b"aba", b"zz", b"zzz"]
    tokens.extend(b"\xff" + i.to_bytes(2, "big") for i in range(65536))
    ranks = {token: i for i, token in enumerate(tokens)}
    options = dict(pat_str=".+", mergeable_ranks=ranks, special_tokens={})
    jit = Encoding("dense", engine_config=EngineConfig(jit=True), **options)
    py = Encoding("dense", engine_config=EngineConfig(jit=False), **options)
    for text in ("zzz", "zzzzzz", *(("ab" * 129)[:n] for n in (255, 256, 257))):
        assert jit.encode_ordinary(text) == py.encode_ordinary(text)
    with pytest.raises(KeyError) as err:
        jit.encode_ordinary("abz")
    assert err.value.args == (b"z",)


def test_sentencepiece_schema_preserves_unknown_fields_and_merges_nested_specs():
    # A trainer field, a self-test group, and an unknown enum must survive the
    # normalizer edit made by the non-legacy SentencePiece backend.
    trainer = _field(4, 0, 32000) + _field(43, 0, (1 << 64) - 1)
    group = _field(200, 3, b"") + _field(1, 1, b"12345678") + _field(200, 4, b"")
    piece = _field(1, 2, b"x") + _field(3, 0, 31)
    raw = (_field(1, 2, piece) + _field(2, 2, trainer) + group
           + _field(3, 2, _field(1, 2, b"identity")) + _field(3, 2, _field(4, 0, 0)))
    model = pb.ModelProto.FromString(raw)
    assert model.pieces[0].type == pb.NORMAL
    assert model.trainer_spec.pad_id == -1
    assert model.normalizer_spec.name == "identity"
    assert not model.normalizer_spec.remove_extra_whitespaces
    model.normalizer_spec.add_dummy_prefix = False
    saved = model.SerializeToString()
    assert group in saved and _field(4, 0, 32000) in saved and _field(1, 2, piece) in saved
    assert not pb.ModelProto.FromString(saved).normalizer_spec.add_dummy_prefix


def test_sentencepiece_schema_reads_custom_special_piece_names():
    names = ("[UNK]", "[BOS]", "[EOS]", "[PAD]")
    trainer = b"".join(_field(number, 2, name.encode()) for number, name in enumerate(names, 45))
    model = pb.ModelProto.FromString(_field(2, 2, trainer))
    specs = (model.trainer_spec.unk_piece, model.trainer_spec.bos_piece,
             model.trainer_spec.eos_piece, model.trainer_spec.pad_piece)
    assert specs == names
    assert model.SerializeToString() == _field(2, 2, trainer)


@pytest.mark.parametrize("raw", [
    b"\x00", b"\x0a\x80", b"\x0a\x03x", b"\x0a\x02\x15x",
    b"\x0b\x14", b"\x0c", b"\xff" * 10 + b"\x02",
])
def test_sentencepiece_schema_rejects_malformed_fields(raw):
    model = pb.ModelProto.FromString(_identity_unigram_model())
    with pytest.raises(ValueError):
        model.ParseFromString(raw)
    assert model.pieces[1].piece == "hello"
