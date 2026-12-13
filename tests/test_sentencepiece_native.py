# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Differential tests: the native SentencePiece engine against the Python reference.

``tokenicer/engines/_kernels.py`` is the reference. Every case builds the same
model twice, once on the native engine (``EngineConfig()``) and once on the
pure-Python kernels (``EngineConfig(jit=False)``), and requires identical ids,
pieces, decoded text, and identical exception types and messages. Models are
random, including ties, NaN and infinite scores, duplicate spellings, unused
and user-defined pieces, byte fallback, and random or corrupted charsmaps.
"""

from __future__ import annotations

import math
import random
import struct
import subprocess
import sys
import textwrap
from array import array
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from tokenicer.engines import EngineConfig, _kernels, _native_kernels
from tokenicer.engines._jit import kernels, native
from tokenicer.engines.sentencepiece import SentencePieceProcessor
from tokenicer.engines.sentencepiece_model_pb2 import (
    BYTE,
    CONTROL,
    NORMAL,
    UNKNOWN,
    UNUSED,
    USER_DEFINED,
    ModelProto,
    NormalizerSpec,
    TrainerSpec,
)


_BACKEND = native(EngineConfig())
pytestmark = pytest.mark.skipif(
    _BACKEND is None or not hasattr(_BACKEND, "SentencePieceModel"),
    reason="native tokenizer engine is unavailable",
)

_SPACE = "▁"
_ALPHABET = ["a", "b", "c", "ab", " ", "  ", _SPACE, "é", "你", "\U0001f600", "\n", "x", ".", "\t"]
_SCORES = [0.0, -1.0, -1.0, -2.0, -2.5, -3.0, -0.25, 1e6, -1e6, -2e5]
_ODD_SCORES = [math.nan, math.inf, -math.inf, -0.0]


def darts(mapping: dict[bytes, bytes]) -> bytes:
    """Build a Darts-clone precompiled charsmap for ``mapping``."""
    root: dict = {}
    for key in mapping:
        node = root
        for byte in key:
            node = node.setdefault(byte, {})
        node[None] = key
    normalized = bytearray()
    value_of = {}
    for key, replacement in mapping.items():
        value_of[key] = len(normalized)
        normalized += replacement + b"\0"
    units: dict[int, int | None] = {0: None}
    bases: list[int] = []
    queue = [(root, 0, 0)]
    while queue:
        node, pos, label = queue.pop(0)
        labels = sorted(key for key in node if key is not None)
        leaf = None in node
        base = 1
        # A base owns its whole row: a unit at base ^ label then belongs to
        # this node only, so a label check cannot match another node's child.
        while (
            base in bases
            or (leaf and base in units)
            or any((base ^ child) in units for child in labels)
            or (base ^ pos) >= 1 << 21
        ):
            base += 1
        bases.append(base)
        units[pos] = label | (0x100 if leaf else 0) | ((base ^ pos) << 10)
        if leaf:
            units[base] = 0x80000000 | value_of[node[None]]
        for child in labels:
            units[base ^ child] = None
            queue.append((node[child], base ^ child, child))
    # Like Darts-clone, cover every label of every base so lookups stay in range.
    size = (max(*units, *bases) | 0xFF) + 1
    blob = struct.pack(f"<{size}I", *(units.get(i) or 0 for i in range(size)))
    return struct.pack("<I", len(blob)) + blob + bytes(normalized)


def _random_text(rng: random.Random, extra=(), limit=24) -> str:
    choices = _ALPHABET + list(extra)
    return "".join(rng.choice(choices) for _ in range(rng.randrange(0, limit)))


def _random_mapping(rng: random.Random) -> dict[bytes, bytes]:
    keys = ["a", "b", "ab", "é", " ", "x", "你", "\U0001f600", "ba", "\t", "abc"]
    values = ["", " ", "  ", "A", "a b", " z", "z ", "é", "你好", "  q  "]
    mapping = {}
    for key in rng.sample(keys, rng.randrange(1, len(keys))):
        mapping[key.encode()] = rng.choice(values).encode()
    return mapping


def _outcome(function, *args):
    try:
        return ("ok", function(*args))
    except Exception as error:  # noqa: BLE001 - compared between engines
        return ("error", type(error).__name__, str(error))


def _random_model(rng: random.Random, model_type: int) -> bytes:
    proto = ModelProto()
    trainer = proto.trainer_spec
    trainer.model_type = model_type
    byte_fallback = rng.random() < 0.4
    trainer.byte_fallback = byte_fallback
    trainer.treat_whitespace_as_suffix = rng.random() < 0.2
    trainer.unk_surface = rng.choice([" ⁇ ", "", "X", _SPACE + "u"])
    if rng.random() < 0.15:
        trainer.unk_id = rng.choice([-1, 0, 3, 10**6])
    odd = rng.random() < 0.3

    def score():
        if odd and rng.random() < 0.2:
            return rng.choice(_ODD_SCORES)
        return rng.choice(_SCORES)

    if rng.random() < 0.9:
        proto.pieces.add(piece="<unk>", score=0.0, type=UNKNOWN)
    proto.pieces.add(piece="<s>", score=0.0, type=CONTROL)
    proto.pieces.add(piece="</s>", score=0.0, type=CONTROL)
    if rng.random() < 0.2:
        proto.pieces.add(piece="<unk2>", score=0.0, type=UNKNOWN)
    if byte_fallback:
        for value in range(256):
            proto.pieces.add(piece=f"<0x{value:02X}>", score=0.0, type=BYTE)
    if rng.random() < 0.3:
        # Byte pieces outside the canonical spelling.
        for name in rng.sample(["<0x4a>", "<0xG1>", "<0x4", "abc41", "<0x+f>", "<0x 1>", "<0x١١>"], 3):
            proto.pieces.add(piece=name, score=0.0, type=BYTE)
    if byte_fallback and rng.random() < 0.3:
        proto.pieces.add(piece="\x00", score=-1.0, type=NORMAL)
    alphabet = ["a", "b", "c", " ", _SPACE, "é", "你", "x", ".", "\n"]
    seen = set()
    for _ in range(rng.randrange(5, 60)):
        piece = "".join(rng.choice(alphabet) for _ in range(rng.randrange(1, 5)))
        if rng.random() < 0.3:
            piece = _SPACE + piece
        piece_type = rng.choices([NORMAL, USER_DEFINED, UNUSED, CONTROL], [12, 1, 2, 1])[0]
        if piece_type == USER_DEFINED and rng.random() < 0.5:
            piece = rng.choice(["<sep>", "ab", _SPACE + "x", "你好"])
        if piece in seen and rng.random() < 0.7:
            continue
        seen.add(piece)
        proto.pieces.add(piece=piece, score=score(), type=piece_type)
    for char in ["a", "b", "c", _SPACE, "é", "x"]:
        if rng.random() < 0.85:
            proto.pieces.add(piece=char, score=score(), type=NORMAL)
    spec = proto.normalizer_spec
    spec.add_dummy_prefix = rng.random() < 0.8
    spec.remove_extra_whitespaces = rng.random() < 0.7
    spec.escape_whitespaces = rng.random() < 0.85
    if rng.random() < 0.6:
        spec.precompiled_charsmap = darts(_random_mapping(rng))
    if rng.random() < 0.3:
        proto.denormalizer_spec.precompiled_charsmap = darts(_random_mapping(rng))
        proto.denormalizer_spec.add_dummy_prefix = False
        proto.denormalizer_spec.remove_extra_whitespaces = rng.random() < 0.5
        proto.denormalizer_spec.escape_whitespaces = False
    return proto.SerializeToString()


def _processors(raw: bytes):
    native_sp = SentencePieceProcessor(model_proto=raw)
    python_sp = SentencePieceProcessor(model_proto=raw, engine_config=EngineConfig(jit=False))
    return native_sp, python_sp


def _compare(native_sp, python_sp, rng: random.Random, texts, extra_ids=()):
    size = python_sp.GetPieceSize()
    for text in texts:
        ids = _outcome(python_sp.encode, text)
        assert _outcome(native_sp.encode, text) == ids, text
        for out_type in (str, bytes):
            assert _outcome(native_sp.encode, text, out_type) == _outcome(python_sp.encode, text, out_type), text
        assert _outcome(native_sp.Normalize, text) == _outcome(python_sp.Normalize, text), text
        if ids[0] == "ok":
            assert _outcome(native_sp.decode, ids[1]) == _outcome(python_sp.decode, ids[1]), ids
        pieces = _outcome(python_sp.encode, text, str)
        if pieces[0] == "ok":
            assert _outcome(native_sp.DecodePieces, pieces[1]) == _outcome(python_sp.DecodePieces, pieces[1])
    for _ in range(20):
        ids = [rng.randrange(size) for _ in range(rng.randrange(0, 12))]
        if rng.random() < 0.2 and extra_ids:
            ids.insert(rng.randrange(len(ids) + 1), rng.choice(extra_ids))
        assert _outcome(native_sp.decode, ids) == _outcome(python_sp.decode, ids), ids


def _load_outcomes(raw: bytes):
    native_load = _outcome(SentencePieceProcessor, None, raw)
    python_load = _outcome(lambda: SentencePieceProcessor(model_proto=raw, engine_config=EngineConfig(jit=False)))
    if native_load[0] == "error" or python_load[0] == "error":
        assert native_load[:2] == python_load[:2] and native_load[-1] == python_load[-1]
        return None
    return native_load[1], python_load[1]


def test_native_kernels_are_selected_and_python_stays_available():
    bound = kernels(EngineConfig())
    assert bound.__name__ == "tokenicer.engines._native_kernels"
    assert bound.backend is _BACKEND
    assert kernels(EngineConfig(jit=False)) is _kernels
    raw = _random_model(random.Random(1), 2)
    native_sp, python_sp = _processors(raw)
    assert isinstance(native_sp._model.encoder, _native_kernels._NativeBPEEncoder)
    assert isinstance(python_sp._model.encoder, _kernels._BPEEncoder)


@pytest.mark.parametrize("model_type", [1, 2], ids=["unigram", "bpe"])
@pytest.mark.parametrize("seed", range(60))
def test_random_models_match_python_reference(model_type, seed):
    rng = random.Random(seed * 2 + model_type)
    raw = _random_model(rng, model_type)
    loaded = _load_outcomes(raw)
    if loaded is None:
        return
    native_sp, python_sp = loaded
    proto = python_sp._model.proto
    extra = [piece.piece for piece in proto.pieces if piece.type == USER_DEFINED]
    texts = [_random_text(rng, extra) for _ in range(40)]
    texts += ["", " ", "   ", "a  b  ", " ▁ a", "x" * 700, ("ab " * 200), "\x00a\x00"]
    _compare(native_sp, python_sp, rng, texts, extra_ids=[-1, python_sp.GetPieceSize(), 2**70, True])


@pytest.mark.parametrize("seed", range(40))
def test_random_charsmaps_normalize_like_python(seed):
    rng = random.Random(1000 + seed)
    mapping = _random_mapping(rng)
    spec = NormalizerSpec()
    spec.precompiled_charsmap = darts(mapping)
    if rng.random() < 0.3:
        spec.precompiled_charsmap = spec.precompiled_charsmap[:-1]
    spec.add_dummy_prefix = rng.random() < 0.5
    spec.remove_extra_whitespaces = rng.random() < 0.5
    spec.escape_whitespaces = rng.random() < 0.5
    trainer = TrainerSpec()
    trainer.treat_whitespace_as_suffix = rng.random() < 0.3
    user_defined = [piece.encode() for piece in rng.sample(["ab", "x", " a", "你好", "<s>"], rng.randrange(0, 3))]
    reference = _kernels._Normalizer(spec, trainer, user_defined)
    candidate = _native_kernels._Normalizer(_BACKEND, spec, trainer, user_defined)
    keys = [key.decode() for key in mapping]
    for _ in range(150):
        text = _random_text(rng, keys + ["<s>", "你好"], 30)
        assert _outcome(candidate.normalize, text) == _outcome(reference.normalize, text), text


@pytest.mark.parametrize("seed", range(40))
def test_malformed_charsmaps_fail_like_python(seed):
    rng = random.Random(5000 + seed)
    if seed % 3 == 0:
        blob = bytes(rng.randrange(256) for _ in range(rng.randrange(4, 200)))
    else:
        blob = bytearray(darts(_random_mapping(rng)))
        for _ in range(rng.randrange(1, 8)):
            blob[rng.randrange(len(blob))] = rng.randrange(256)
        if seed % 3 == 2:
            # Declare a trie larger or smaller than the blob holds.
            blob[:4] = struct.pack("<I", rng.choice([0, 4, 8, len(blob) * 4, 2**32 - 1]))
        blob = bytes(blob)
    spec = NormalizerSpec()
    spec.precompiled_charsmap = blob
    spec.remove_extra_whitespaces = seed % 2 == 0
    trainer = TrainerSpec()
    reference = _outcome(_kernels._Normalizer, spec, trainer, [b"ab"] if seed % 4 == 0 else None)
    candidate = _outcome(_native_kernels._Normalizer, _BACKEND, spec, trainer, [b"ab"] if seed % 4 == 0 else None)
    assert candidate[0] == reference[0]
    if reference[0] == "error":
        assert candidate[1:] == reference[1:]
        return
    for _ in range(60):
        text = _random_text(rng, ["\x00", "\x7f", "Ā", "￿"], 20)
        assert _outcome(candidate[1].normalize, text) == _outcome(reference[1].normalize, text), text


def test_short_charsmap_raises_like_python():
    spec = NormalizerSpec()
    spec.precompiled_charsmap = b"\x01\x02"
    with pytest.raises(struct.error):
        _kernels._Normalizer(spec, TrainerSpec())
    with pytest.raises(struct.error):
        _native_kernels._Normalizer(_BACKEND, spec, TrainerSpec())


def test_empty_trie_with_remove_extra_raises_index_error_like_python():
    spec = NormalizerSpec()
    spec.precompiled_charsmap = struct.pack("<I", 0) + b"a\0"
    reference = _kernels._Normalizer(spec, TrainerSpec())
    candidate = _native_kernels._Normalizer(_BACKEND, spec, TrainerSpec())
    expected = _outcome(reference.normalize, "a b")
    assert expected == ("error", "IndexError", "array index out of range")
    assert _outcome(candidate.normalize, "a b") == expected


def _bpe_proto(pieces, *, unk_id=None, unk=True):
    proto = ModelProto()
    proto.trainer_spec.model_type = 2
    if unk_id is not None:
        proto.trainer_spec.unk_id = unk_id
    if unk:
        proto.pieces.add(piece="<unk>", score=0.0, type=UNKNOWN)
    for piece, score, piece_type in pieces:
        proto.pieces.add(piece=piece, score=score, type=piece_type)
    return proto.SerializeToString()


def test_unused_piece_with_out_of_range_unknown_id_raises_like_python():
    raw = _bpe_proto(
        [("a", -1.0, NORMAL), ("b", -1.0, NORMAL), ("ab", -0.5, UNUSED)],
        unk_id=10**6,
        unk=False,
    )
    native_sp, python_sp = _processors(raw)
    expected = _outcome(python_sp.encode, "zz")
    assert expected == ("error", "IndexError", "list index out of range")
    assert _outcome(native_sp.encode, "zz") == expected
    # A merge through the unused piece resegments instead of indexing.
    assert _outcome(native_sp.encode, "abz") == _outcome(python_sp.encode, "abz")
    assert _outcome(native_sp.encode, "abz", str) == _outcome(python_sp.encode, "abz", str)


def test_nan_merge_priorities_follow_python_heap_order():
    # NaN compares false both ways; Python's heap order is the reference.
    pieces = [(c, -1.0, NORMAL) for c in "abcd"]
    pieces += [("ab", math.nan, NORMAL), ("bc", math.nan, NORMAL), ("cd", -0.5, NORMAL), ("abc", math.nan, NORMAL)]
    raw = _bpe_proto(pieces)
    native_sp, python_sp = _processors(raw)
    for text in ["abcd", "abcdabcd", "dcbabcd", "bcbcab"]:
        assert native_sp.encode(text, out_type=str) == python_sp.encode(text, out_type=str)


def test_nan_priorities_compare_equal_for_the_same_piece():
    # Python's tuple comparison treats one NaN priority object as equal to
    # itself (identity), so equal pieces fall back to position order.
    proto = ModelProto()
    proto.trainer_spec.model_type = 2
    proto.normalizer_spec.add_dummy_prefix = False
    proto.pieces.add(piece="<unk>", score=0.0, type=UNKNOWN)
    for piece, score in (("a", -5.0), ("b", -5.0), ("aa", math.nan), ("ab", -2.0), ("ba", math.nan), ("bb", math.nan)):
        proto.pieces.add(piece=piece, score=score, type=NORMAL)
    native_sp, python_sp = _processors(proto.SerializeToString())
    expected = ["aa", "aa", "a", "bb", "ab"]
    assert python_sp.encode("aaaaabbab", out_type=str) == expected
    assert native_sp.encode("aaaaabbab", out_type=str) == expected


def _units(blob: bytes) -> list[int]:
    size = struct.unpack("<I", blob[:4])[0]
    return list(struct.unpack(f"<{size // 4}I", blob[4 : 4 + size]))


def _with_units(blob: bytes, units: list[int]) -> bytes:
    size = struct.unpack("<I", blob[:4])[0]
    return blob[:4] + struct.pack(f"<{len(units)}I", *units) + blob[4 + size :]


@pytest.mark.parametrize("text", ["a", " a", "a b"])
def test_prefix_leaf_outside_the_trie_raises_like_python(text):
    blob = darts({b"a": b"x", b" ": b" "})
    units = _units(blob)
    child = (units[0] >> 10) ^ ord("a")
    # A leaf whose value unit lies past the end of the trie.
    units[child] = ord("a") | 0x100 | (0x1FFFFF << 10)
    spec = NormalizerSpec()
    spec.precompiled_charsmap = _with_units(blob, units)
    # "ab" protects "a", so only _prefix walks the trie for it.
    reference = _kernels._Normalizer(spec, TrainerSpec(), [b"ab"])
    candidate = _native_kernels._Normalizer(_BACKEND, spec, TrainerSpec(), [b"ab"])
    expected = _outcome(reference.normalize, text)
    assert expected == ("error", "IndexError", "array index out of range")
    assert _outcome(candidate.normalize, text) == expected


@pytest.mark.parametrize("protected", [None, [b"ab"]], ids=["trie", "prefix"])
def test_replacement_without_trailing_nul_drops_its_last_byte_like_python(protected):
    # normalized.find(b"\0") returns -1, and the reference slices [value:-1].
    blob = darts({b" ": b" ", b"a": b"xyz"})[:-1]
    spec = NormalizerSpec()
    spec.precompiled_charsmap = blob
    reference = _kernels._Normalizer(spec, TrainerSpec(), protected)
    candidate = _native_kernels._Normalizer(_BACKEND, spec, TrainerSpec(), protected)
    assert reference.normalize("b a") == b"\xe2\x96\x81b\xe2\x96\x81xy"
    for text in ("a", "b a", " a a ", "ab"):
        assert candidate.normalize(text) == reference.normalize(text)


def test_unused_resegmentation_matches_python():
    pieces = [(c, -1.0, NORMAL) for c in "abc"]
    pieces += [("ab", -0.1, UNUSED), ("abc", -0.2, NORMAL), ("bc", -0.3, NORMAL), ("abab", -0.05, UNUSED)]
    raw = _bpe_proto(pieces)
    native_sp, python_sp = _processors(raw)
    for text in ["ab", "abab", "ababc", "abcab", "ab ab", "abababab"]:
        assert native_sp.encode(text, out_type=str) == python_sp.encode(text, out_type=str)
        assert native_sp.encode(text) == python_sp.encode(text)


def test_decode_rejects_and_accepts_ids_like_python():
    raw = _random_model(random.Random(7), 1)
    native_sp, python_sp = _processors(raw)
    size = python_sp.GetPieceSize()

    class Index:
        def __init__(self, value):
            self.value = value

        def __index__(self):
            return self.value

        def __lt__(self, other):
            return self.value < other

        def __ge__(self, other):
            return self.value >= other

        def __le__(self, other):
            return self.value <= other

        def __hash__(self):
            return hash(self.value)

    for ids in ([0, 1, -1], [size], [2**64], [True, 1], [1.0], [Index(1)], [], [3, 3, 3]):
        assert _outcome(native_sp.decode, ids) == _outcome(python_sp.decode, ids), ids


def test_utf8_replace_matches_cpython():
    rng = random.Random(3)
    samples = [b"\xe2\x96", b"\xf0\x80", b"\xed\xa0\x80", b"\xc0\xaf", b"\xf4\x90\x80\x80", b"a\xffb", b"\xe0\xa0"]
    samples += [bytes(rng.randrange(256) for _ in range(rng.randrange(0, 12))) for _ in range(3000)]
    samples += [
        bytes(rng.choice([0x41, 0x80, 0xBF, 0xC2, 0xE0, 0xED, 0xF0, 0xF4, 0xF5]) for _ in range(8))
        for _ in range(3000)
    ]
    for sample in samples:
        expected = sample.decode("utf-8", "replace").encode()
        assert _BACKEND.sentencepiece_utf8_replace(sample) == expected, sample


def test_native_engine_rejects_bad_vocabulary_buffers():
    model = _BACKEND.SentencePieceModel
    pieces = b"ab"
    good = {
        "blob": pieces,
        "offsets": array("I", [0, 1, 2]),
        "types": bytes([NORMAL, NORMAL]),
        "scores": array("f", [0.0, 0.0]),
        "model_type": 2,
        "trainer_unk_id": 0,
        "flags": 0,
        "unk_surface": b"",
    }
    assert model(**good).unk_id == 0
    for change in (
        {"offsets": array("I", [0, 3, 2])},
        {"offsets": array("I", [1, 1, 2])},
        {"offsets": array("I", [0])},
        {"types": bytes([NORMAL])},
        {"types": bytes([NORMAL, 9])},
        {"scores": array("f", [0.0])},
        {"model_type": 7},
        {"flags": 1},
    ):
        with pytest.raises(ValueError):
            model(**{**good, **change})
    normalizer = _BACKEND.SentencePieceNormalizer
    with pytest.raises(ValueError):
        normalizer(b"", b"ab", array("I", [0, 0, 2]), 0)
    with pytest.raises(ValueError):
        normalizer(b"", b"ab", array("I", [0, 3]), 0)
    with pytest.raises(ValueError):
        normalizer(b"\x01", b"", array("I", [0]), 0)


def _threaded(function, arguments, threads=8):
    serial = [function(argument) for argument in arguments]
    ready = Barrier(threads)

    def run(_):
        ready.wait(timeout=10)
        return [function(argument) for argument in arguments]

    with ThreadPoolExecutor(threads) as pool:
        results = list(pool.map(run, range(threads)))
    assert results == [serial] * threads


@pytest.mark.parametrize("model_type", [1, 2], ids=["unigram", "bpe"])
def test_every_native_entry_point_is_thread_safe(model_type):
    rng = random.Random(77 + model_type)
    raw = _random_model(rng, model_type)
    while _load_outcomes(raw) is None:
        raw = _random_model(rng, model_type)
    native_sp, _ = _processors(raw)
    model = native_sp._model
    native_model = model.vocab._native
    native_normalizer = model.normalizer._native
    assert native_model is not None
    texts = [_random_text(rng, limit=200) for _ in range(30)] + ["x" * 3000]
    normalized = [model.normalizer.normalize(text) for text in texts]
    ids = [native_sp.encode(text) for text in texts]
    _threaded(native_normalizer.normalize, texts)
    _threaded(native_normalizer.normalize_bytes, normalized)
    _threaded(native_model.encode_ids, normalized)
    _threaded(native_model.encode, normalized)
    _threaded(lambda text: native_model.encode_text_ids(native_normalizer, text), texts)
    denormalizer = model.denormalizer._native if model.denormalizer is not None else None
    _threaded(lambda row: native_model.decode(row, denormalizer), ids)
    _threaded(native_sp.encode, texts)
    _threaded(native_sp.decode, ids)
    _threaded(_BACKEND.sentencepiece_utf8_replace, normalized)
    # Construction shares no state between models either.
    _threaded(lambda _: SentencePieceProcessor(model_proto=raw).encode(texts[0]), range(4))


def _real_model(name):
    pytest.importorskip("datashoal")
    from benchmarks.engine_corpus import model_path

    try:
        return model_path(name, None)
    except Exception as error:  # noqa: BLE001 - offline runs skip
        pytest.skip(f"{name} vocabulary unavailable: {error}")


@pytest.mark.parametrize("name", ["t5", "llama"])
def test_release_models_random_text_matches_python(name):
    path = _real_model(name)
    native_sp = SentencePieceProcessor(model_file=path)
    python_sp = SentencePieceProcessor(model_file=path, engine_config=EngineConfig(jit=False))
    rng = random.Random(name)
    extra = ["ﬁ", "Ⅻ", "①", "ｶ", "　", " ", "ǅ", "\u200b", "é", "＜", "\r\n", "  \t "]
    texts = [_random_text(rng, extra, 80) for _ in range(300)]
    _compare(native_sp, python_sp, rng, texts)


def test_runtime_imports_neither_cython_nor_setuptools():
    root = Path(__file__).resolve().parent.parent
    script = textwrap.dedent(
        """
        import sys
        from tokenicer.engines import EngineConfig, SentencePieceProcessor
        from tokenicer.engines._jit import kernels
        from tokenicer.engines.sentencepiece_model_pb2 import ModelProto, NORMAL, UNKNOWN
        proto = ModelProto()
        proto.trainer_spec.model_type = 2
        proto.normalizer_spec.add_dummy_prefix = False
        proto.pieces.add(piece="<unk>", score=0.0, type=UNKNOWN)
        for piece in ("a", "b", "ab"):
            proto.pieces.add(piece=piece, score=-1.0, type=NORMAL)
        sp = SentencePieceProcessor(model_proto=proto.SerializeToString())
        assert sp.encode("ab") == [3], sp.encode("ab")
        assert kernels(EngineConfig()).__name__ == "tokenicer.engines._native_kernels"
        loaded = sorted(name for name in sys.modules if name.split(".")[0] in {"Cython", "cython", "setuptools", "distutils"})
        assert not loaded, loaded
        """
    )
    subprocess.run([sys.executable, "-c", script], cwd=root, check=True, timeout=600)


def test_native_decode_known_pieces_without_python_fallback(monkeypatch):
    proto = ModelProto()
    proto.trainer_spec.unk_id = 0
    proto.pieces.add(piece="<unk>", score=0.0, type=UNKNOWN)
    proto.pieces.add(piece="<control>", score=0.0, type=CONTROL)
    proto.pieces.add(piece="▁hello", score=-1.0, type=NORMAL)
    proto.pieces.add(piece="▁world", score=-1.0, type=NORMAL)
    native_sp, python_sp = _processors(proto.SerializeToString())
    pieces = ["▁hello", "▁world".encode(), "<control>", "<unk>"]
    expected = python_sp.DecodePieces(pieces)
    assert native_sp.DecodePieces(["▁hello", "🦄"]) == python_sp.DecodePieces(
        ["▁hello", "🦄"]
    )

    def reject_fallback(*args):
        pytest.fail("known pieces should use native decode")

    monkeypatch.setattr(_kernels._Vocab, "decode_ids", reject_fallback)
    assert native_sp.DecodePieces(pieces) == expected
