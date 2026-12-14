# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Correctness, concurrency and lifecycle tests for the native BPE engine."""

from __future__ import annotations

import os
import random
import shlex
import shutil
import subprocess
import sys
import sysconfig
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event

import pcre
import pytest

from tokenicer.engines import Encoding, EngineConfig, RuntimeConfig
from tokenicer.engines._jit import native

pytestmark = pytest.mark.skipif(
    native(EngineConfig()) is None, reason="native tokenizer engine is unavailable"
)


def _reference_bpe(piece: bytes, ranks: dict[bytes, int]) -> list[int]:
    if piece in ranks:
        return [ranks[piece]]
    if len(piece) == 1:
        return [ranks[piece]]
    parts = [(index, index + 1) for index in range(len(piece))]
    while True:
        best = None
        best_index = -1
        for index in range(len(parts) - 1):
            pair = piece[parts[index][0] : parts[index + 1][1]]
            rank = ranks.get(pair)
            if rank is not None and (best is None or rank < best):
                best = rank
                best_index = index
        if best_index < 0:
            break
        parts[best_index] = (parts[best_index][0], parts[best_index + 1][1])
        del parts[best_index + 1]
    return [ranks[piece[start:end]] for start, end in parts]


def _reference_encode(text: str, pattern: str, ranks: dict[bytes, int]) -> list[int]:
    output: list[int] = []
    for piece in pcre.compile(pattern).findall(text):
        output.extend(_reference_bpe(piece.encode(), ranks))
    return output


@pytest.mark.parametrize("long_width", [8, 32, 256])
def test_native_aligned_encode_shares_token_ids_across_threads(long_width):
    from tokenicer.engines.tiktoken import _pack_vocabulary

    long = "x" * long_width
    ranks = {b"a": 10, b"b": 11, b"\xc3": 12, b"\xa9": 13, long.encode(): 14}
    encoder = native(EngineConfig()).Encoder(r"\p{L}+", *_pack_vocabulary(ranks))
    text = f"a!éb {long}"
    expected = [
        (10, 0, 1, 0),
        (12, 2, 3, 1),
        (13, 3, 4, 1),
        (11, 4, 5, 1),
        (14, 6, 6 + long_width, 2),
    ]
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(encoder.encode_aligned, [text] * 64))
    assert rows == [expected] * 64
    assert [row[0] for row in expected] == encoder.encode_ordinary(text)
    assert encoder.encode_aligned("!?") == []
    with pytest.raises(KeyError):
        encoder.encode_aligned("a!q")
    assert encoder.encode_aligned(text) == expected


def test_encoding_exposes_ordinary_byte_alignments():
    ranks = {b"a": 0, b"b": 1}
    encoding = Encoding(
        "alignment", pat_str=r"\p{L}+", mergeable_ranks=ranks, special_tokens={}
    )
    assert encoding.encode_ordinary_aligned("a!b") == [(0, 0, 1, 0), (1, 2, 3, 1)]
    with pytest.raises(UnicodeEncodeError):
        encoding.encode_ordinary_aligned("\ud800")
    removed = Encoding(
        "removed",
        pat_str=r"!",
        mergeable_ranks=ranks,
        special_tokens={},
        split_mode="removed",
    )
    assert removed.encode_ordinary("a!b") == [0, 1]
    with pytest.raises(NotImplementedError, match="aligned encoding"):
        removed.encode_ordinary_aligned("a!b")


def test_native_aligned_encode_projects_utf8_fragments_and_gaps():
    from tokenicer.engines.tiktoken import _pack_vocabulary

    pattern = r"[^!🫧]+"
    ranks = {
        b"a": 0,
        b"\xc3": 1,
        b"\xa9": 2,
        b"\xe6\xbc": 3,
        b"\xa2": 4,
        b"\xf0\x9f": 5,
        b"\x99\x82a": 6,
        b"\xe6": 7,
        b"\xbc": 8,
        b"\xf0": 9,
        b"\x9f": 10,
        b"\x99": 11,
        b"\x82": 12,
        b"\x99\x82": 13,
    }
    encoder = native(EngineConfig()).Encoder(pattern, *_pack_vocabulary(ranks))
    text = "🫧a!é漢🙂a"
    expected = [
        (0, 1, 2, 0),
        (1, 3, 4, 1),
        (2, 3, 4, 1),
        (3, 4, 5, 1),
        (4, 4, 5, 1),
        (5, 5, 6, 1),
        (6, 5, 7, 1),
    ]
    with ThreadPoolExecutor(8) as pool:
        assert (
            list(pool.map(encoder.encode_aligned_chars, [text] * 64)) == [expected] * 64
        )
    assert encoder.encode_aligned_chars("a!a") == encoder.encode_aligned("a!a")
    assert encoder.encode_aligned_chars("🫧!") == []
    assert encoder.encode_aligned_chars("") == []
    with pytest.raises(UnicodeEncodeError):
        encoder.encode_aligned_chars("\ud800")


def test_native_character_alignment_handles_overlapping_regex_matches():
    from tokenicer.engines.tiktoken import _pack_vocabulary

    # Resetting the match start inside a lookbehind subroutine can repeat an
    # earlier part of the subject. It is permitted by the native matcher.
    pattern = r"éa|(?<=(?&word))x(?(DEFINE)(?<word>\Kéa))"
    ranks = {b"\xc3": 0, b"\xa9": 1, b"a": 2, b"x": 3}
    encoder = native(EngineConfig()).Encoder(pattern, *_pack_vocabulary(ranks))
    assert encoder.encode_aligned_chars("éax") == [
        (0, 0, 1, 0),
        (1, 0, 1, 0),
        (2, 1, 2, 0),
        (0, 0, 1, 1),
        (1, 0, 1, 1),
        (2, 1, 2, 1),
        (3, 2, 3, 1),
    ]


def test_aligned_encoding_does_not_bypass_the_bytelevel_prefix():
    from tokenicer.lean import _ByteLevelPrefixEncoding

    encoding = _ByteLevelPrefixEncoding(
        "prefixed-alignment",
        pat_str=r" ?a",
        mergeable_ranks={b"a": 0, b" ": 1, b" a": 2},
        special_tokens={},
    )
    assert encoding.encode_ordinary("a") == [2]
    with pytest.raises(NotImplementedError, match="synthetic prefix"):
        encoding.encode_ordinary_aligned("a")
    assert encoding.encode_ordinary_aligned(" a") == [(2, 0, 2, 0)]


def test_native_rejects_uint32_max_token_id():
    """A vocabulary id of UINT32_MAX must not wrap the decode-table size."""
    from array import array

    backend = native(EngineConfig())
    with pytest.raises(ValueError):
        backend.Encoder(
            r"\S+", b"a", array("I", [0, 1]), array("I", [0]), array("I", [0xFFFFFFFF])
        )


def test_native_rejects_sparse_huge_token_id():
    """A dense decode table must not be sized from an arbitrary sparse id."""
    from array import array

    backend = native(EngineConfig())
    with pytest.raises(ValueError):
        backend.Encoder(
            r"\S+", b"a", array("I", [0, 1]), array("I", [0]), array("I", [1 << 31])
        )


@pytest.mark.parametrize("split", [1, 256])
def test_native_rejects_duplicate_emitted_ids(split):
    from array import array

    backend = native(EngineConfig())
    with pytest.raises(ValueError) as error:
        backend.Encoder(
            r"\S+",
            b"a" * split + b"b",
            array("I", [0, split, split + 1]),
            array("I", [0, 1]),
            array("I", [0, 0]),
        )
    assert "duplicate token id" in str(error.value)


def test_native_batch_error_keeps_worker_missing_span():
    encoding = Encoding(
        "missing-worker-byte",
        pat_str=r"\S+",
        mergeable_ranks={b"a": 0},
        special_tokens={},
    )
    assert encoding._native_encoder is not None
    with pytest.raises(KeyError):
        encoding.encode_ordinary("z")
    for texts, threads in ((["a" * 32768, "b"], 2), (["a " * 32768 + "b"], 4)):
        # The segmented case uses a token for the separator, missing only b.
        if len(texts) == 1:
            encoding = Encoding(
                "missing-worker-byte",
                pat_str=r"\s+|\S+",
                mergeable_ranks={b"a": 0, b" ": 1},
                special_tokens={},
            )
        with pytest.raises(KeyError) as error:
            encoding._native_encoder.encode_batch(texts, threads)
        assert error.value.args == (b"b",)


def test_allowed_special_prefix_survives_a_longer_excluded_match():
    encoding = Encoding(
        "overlapping-specials",
        pat_str=r"(?s).",
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={"<x>": 256, "<x>y": 257},
    )
    assert encoding.encode("<x>y", allowed_special={"<x>"}, disallowed_special=()) == [
        256,
        121,
    ]
    assert encoding.encode("<x>y", allowed_special="all") == [257]


@pytest.mark.parametrize("jit", [False, True], ids=["python", "native"])
def test_unicode_special_tokens_scan_once_in_byte_coordinates(jit):
    class ScanOnly:
        def __init__(self, pattern):
            self.pattern = pattern
            self.subjects = []

        def finditer(self, text):
            assert type(text) is bytes
            self.subjects.append(text)
            return self.pattern.finditer(text)

    encoding = Encoding(
        "unicode-special-scan",
        pat_str=r"(?s).",
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={"<标>": 256, "<标>🙂": 257},
        engine_config=EngineConfig(jit=jit),
    )
    matcher = ScanOnly(encoding._special_regex)
    encoding._special_regex = matcher
    unit = "é<标>🙂中<标>"
    text = unit * 1024 + "😸"
    ordinary = [*"é".encode(), 257, *"中".encode(), 256]
    assert encoding.encode(text, allowed_special="all") == ordinary * 1024 + list(
        "😸".encode()
    )
    assert matcher.subjects == [text.encode()]


def test_large_special_matcher_preserves_overlapping_prefix_candidates():
    from tokenicer.engines.tiktoken import _LargeSpecialVocabulary

    specials = {f"aba<{index:04d}-{'x' * 20}>": index + 256 for index in range(4000)}
    token = next(iter(specials))
    longer_token = token + "🙂"
    specials[longer_token] = 4256
    encoding = Encoding(
        "large-overlapping-specials",
        pat_str=r"(?s).",
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens=specials,
    )
    assert isinstance(encoding._special_regex, _LargeSpecialVocabulary)
    text = f"éab{longer_token}中"
    assert encoding.encode(text, allowed_special="all") == [
        *"éab".encode(),
        4256,
        *"中".encode(),
    ]
    with pytest.raises(ValueError, match="Encountered text corresponding"):
        encoding.encode(text)


def test_allow_all_reuses_the_registered_special_matcher():
    class SpecialVocabulary(frozenset):
        def intersection(self, other):
            pytest.fail("allowing all special tokens must not copy the vocabulary")

    encoding = Encoding(
        "all-specials",
        pat_str=r"(?s).",
        mergeable_ranks={b"x": 120},
        special_tokens={"<x>": 256},
    )
    encoding._all_special_tokens = SpecialVocabulary(encoding._all_special_tokens)

    assert encoding.encode("<x>", allowed_special="all") == [256]


@pytest.mark.parametrize("jit", [False, True], ids=["python", "native"])
def test_encode_single_token_matches_tiktoken_value_types(jit):
    tiktoken = pytest.importorskip("tiktoken", reason="independent single-token oracle")

    class Text(str):
        pass

    class Bytes(bytes):
        pass

    options = {
        "pat_str": r"(?s).",
        "mergeable_ranks": {b"ab": 0},
        "special_tokens": {"ab": 1, "<eos>": 2},
    }
    reference = tiktoken.Encoding("single-token", **options)
    encoding = Encoding("single-token", **options, engine_config=EngineConfig(jit=jit))
    assert (encoding._native_encoder is not None) == jit
    for token in ("ab", b"ab", Text("ab"), Bytes(b"ab"), "<eos>", b"<eos>"):
        assert encoding.encode_single_token(token) == reference.encode_single_token(
            token
        )
    for token in (memoryview(b"ab"), memoryview(b"missing"), bytearray(b"ab"), 0, None):
        with pytest.raises(TypeError):
            reference.encode_single_token(token)
        with pytest.raises(TypeError):
            encoding.encode_single_token(token)
    with pytest.raises(KeyError) as expected:
        reference.encode_single_token(b"missing")
    with pytest.raises(KeyError) as actual:
        encoding.encode_single_token(b"missing")
    assert actual.value.args == expected.value.args


def test_native_decode_supports_reentrant_error_handler():
    import codecs

    encoding = Encoding(
        "reentrant-decode",
        pat_str=".",
        mergeable_ranks={b"\xff": 0, b"x": 1, b"y": 2},
        special_tokens={},
    )
    assert encoding._native_encoder is not None

    def replace(error):
        assert encoding.decode([2] * 128) == "y" * 128
        return "?", error.end

    name = "tokenicer_test_reentrant_decode"
    codecs.register_error(name, replace)
    assert encoding.decode([0, 1, 0, 1], errors=name) == "?x?x"
    assert encoding.decode_batch([[0], [1]], errors=name, threads=1) == ["?", "x"]


@pytest.mark.skipif(sys.version_info < (3, 13), reason="needs CPython 3.13")
def test_native_small_decode_batches_match_scalar_and_preserve_fallbacks():
    encoding = Encoding(
        "small-decode",
        pat_str=".",
        mergeable_ranks={b"a": 0, b"\xff": 1, b"b" * 16385: 2, b"ab": 4},
        special_tokens={"<eos>": 3},
    )
    decode_native = encoding._native_encoder.decode_small_batch
    rows = ([0] * 510, (0, 1), [])
    expected = ["a" * 510, "a\ufffd", ""]
    assert decode_native(rows) == expected
    batch_8k = [[4] * 512 for _ in range(8)]
    assert decode_native(batch_8k) == ["ab" * 512] * 8
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(encoding.decode_batch, [rows] * 32))
    assert results == [expected] * 32

    for batch in ([[0] * 4097], [[2]], [[0], [3]], [[]] * 17):
        assert decode_native(batch) is None
        assert encoding.decode_batch(batch, threads=1) == [
            encoding.decode(row) for row in batch
        ]
    with pytest.raises(UnicodeDecodeError):
        encoding.decode_batch([[1], [500]], errors="strict", threads=1)

    encoding.decode = lambda row, errors: "overridden"
    assert encoding.decode_batch([[0]], threads=1) == ["overridden"]


def test_native_decode_replaces_malformed_utf8_after_a_valid_prefix():
    spellings = [b"abc", b"\xf0\x9f", b"\x98\x80", b"\xff", b"\xe2\x82"]
    encoding = Encoding(
        "utf8-decode",
        pat_str=".",
        mergeable_ranks={piece: i for i, piece in enumerate(spellings)},
        special_tokens={},
    )
    assert encoding._native_encoder is not None
    rows = [[0, 1, 2], [0, 1, 3, 0, 4], [0] * 8192 + [4]]
    expected = [
        b"".join(spellings[i] for i in row).decode("utf-8", "replace") for row in rows
    ]
    assert [encoding.decode(row) for row in rows] == expected
    assert encoding.decode_batch(rows[:2], threads=1) == expected[:2]
    assert encoding.decode_batch(rows, threads=1) == expected


@pytest.mark.parametrize("long_token", [False, True], ids=["inline", "long-external"])
def test_native_decode_handles_reserved_inline_token_tags(long_token):
    spellings = [
        b"a",
        b"abcdefgh",
        b"abcdefg\x00",
        b"abcdefg\x07",
        b"abcdefg\xfe",
        b"abcdefg\xff",
        b"abcdefghijk",
    ]
    if long_token:
        spellings.append(b"x" * 256)
    encoding = Encoding(
        "inline-decode-tags",
        pat_str=".",
        mergeable_ranks={piece: i for i, piece in enumerate(spellings)},
        special_tokens={},
    )
    assert encoding._native_encoder is not None
    ids = list(range(len(spellings)))
    expected = b"".join(spellings)
    assert encoding.decode_bytes(ids) == expected
    assert encoding.decode(tuple(ids)) == expected.decode("utf-8", "replace")
    assert encoding.decode_batch([ids, []], threads=1) == [
        expected.decode("utf-8", "replace"),
        "",
    ]


@pytest.mark.parametrize("piece_size", [255, 256, 512, 65536])
def test_native_compact_decode_accepts_long_vocabulary_pieces(piece_size):
    piece = b"b" * piece_size
    encoding = Encoding(
        "long-compact-decode",
        pat_str=".",
        mergeable_ranks={b"a": 0, piece: 2},
        special_tokens={},
    )
    encoder = encoding._native_encoder
    compact = getattr(encoder, "_try_decode_compact", None)
    if compact is None:
        pytest.skip("compact decoding needs little-endian CPython 3.13 or 3.14")

    assert compact([0] * 128) == "a" * 128
    expected = "a" + piece.decode() + "a"
    assert compact([0, 2, 0]) == compact((0, 2, 0)) == expected
    assert encoder.decode_bytes([0, 2, 0]) == expected.encode()
    assert encoder._try_decode_compact_filtered([0, 2, 0], b"\x04") == "aa"
    assert compact([0, 1, 2]) is None


@pytest.mark.parametrize("special_id", [-1, 1 << 32])
def test_native_encoding_round_trips_configured_wide_special_ids(special_id):
    encoding = Encoding(
        "wide-special-id",
        pat_str=".",
        mergeable_ranks={b"a": 0},
        special_tokens={"<eos>": special_id},
    )
    assert encoding._native_encoder is not None
    text = "a<eos>a"
    ids = encoding.encode(text, allowed_special="all")
    assert ids == [0, special_id, 0]
    assert encoding.decode(iter(ids)) == text
    assert encoding.decode_bytes(iter(ids)) == text.encode()
    assert encoding.decode_batch([ids], threads=1) == [text]


@pytest.mark.parametrize("jit", [False, True], ids=["python", "native"])
def test_decode_special_tokens_with_iterators_and_index_only_ids(jit):
    class TokenID:
        __hash__ = None

        def __init__(self, value):
            self.value = value

        def __index__(self):
            return self.value

    encoding = Encoding(
        "decode-special-index",
        pat_str=".",
        mergeable_ranks={b"a": 0},
        special_tokens={"<eos>": 1},
        engine_config=EngineConfig(jit=jit),
    )
    if jit and encoding._native_encoder is None:
        pytest.skip("native engine unavailable")
    for decode, expected in (
        (encoding.decode, "a<eos>"),
        (encoding.decode_bytes, b"a<eos>"),
        (encoding.decode_tokens_bytes, [b"a", b"<eos>"]),
    ):
        assert decode(iter([0, 1])) == expected
        assert decode([TokenID(0), TokenID(1)]) == expected
        assert decode(iter([TokenID(0), TokenID(1)])) == expected
        with pytest.raises(TypeError):
            decode([0.0])
        with pytest.raises(KeyError) as error:
            decode([TokenID(2)])
        assert error.value.args == (2,)

    assert encoding.decode_single_token_bytes(TokenID(0)) == b"a"
    assert encoding.decode_single_token_bytes(TokenID(1)) == b"<eos>"
    with pytest.raises(TypeError):
        encoding.decode_single_token_bytes(0.0)
    with pytest.raises(KeyError) as error:
        encoding.decode_single_token_bytes(TokenID(2))
    assert error.value.args == (2,)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs POSIX fork")
@pytest.mark.filterwarnings("ignore:This process.*is multi-threaded:DeprecationWarning")
def test_fork_during_fallback_cache_write():
    import multiprocessing
    from threading import Event, Thread

    encoding = Encoding(
        "fallback-fork",
        pat_str=".",
        mergeable_ranks={b"a": 0, b"b": 1},
        special_tokens={},
        engine_config=EngineConfig(jit=False),
    )
    held = Event()
    release = Event()

    class PausedCache(dict):
        def __setitem__(self, key, value):
            if key == "a":
                held.set()
                assert release.wait(timeout=10)
            super().__setitem__(key, value)

    def encode_in_child():
        assert encoding.encode_ordinary("b") == [1]

    encoding._bpe_cache = PausedCache()
    worker = Thread(target=encoding.encode_ordinary, args=("a",))
    child = multiprocessing.get_context("fork").Process(target=encode_in_child)
    worker.start()
    try:
        assert held.wait(timeout=5)
        child.start()
        child.join(timeout=3)
        assert child.exitcode == 0
    finally:
        release.set()
        worker.join(timeout=5)
        if child.is_alive():
            child.kill()
            child.join(timeout=5)


def test_native_scalar_scratch_from_concurrent_threads():
    encoding = Encoding(
        "scalar-scratch", pat_str=".", mergeable_ranks={b"a": 0}, special_tokens={}
    )
    barrier = Barrier(8)

    def run(size):
        text = "a" * size
        ids = [0] * size
        barrier.wait(timeout=5)
        assert encoding.encode_ordinary(text) == ids
        assert encoding.decode(ids) == text

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(run, range(1024, 8193, 1024)))


def test_native_piece_cache_switches_encoders_on_each_request_thread():
    def encoder(name, token_id):
        ranks = {bytes([value]): value for value in range(256)}
        ranks[b"token"] = token_id
        return Encoding(
            name, pat_str=r"\S+|\s+", mergeable_ranks=ranks, special_tokens={}
        )

    first = encoder("first", 256)
    second = encoder("second", 257)
    assert first._native_encoder is not None and second._native_encoder is not None
    document = "token " * 90_000
    expected = [256, 32] * 90_000
    ready = Barrier(4)

    def encode_requests(_):
        ready.wait(timeout=5)
        assert first.encode_ordinary(document) == expected
        for _ in range(20):
            assert second.encode_ordinary("token") == [257]
            assert first.encode_ordinary("token") == [256]

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(encode_requests, range(4)))


def test_decode_fallback_does_not_repeat_native_decode():
    class Decoder:
        def decode_str(self, ids, errors):
            raise KeyError(ids[-1])

        def decode_bytes(self, ids):
            pytest.fail("decode() retried the native decoder")

    encoding = Encoding(
        "decode-only",
        pat_str=".",
        mergeable_ranks={b"a": 0},
        special_tokens={"<eos>": 1},
    )
    encoding._native_encoder = Decoder()
    assert encoding.decode([0, 1]) == "a<eos>"


@pytest.mark.parametrize("jit", [False, True], ids=["python", "native"])
def test_maximum_merge_rank_matches_across_piece_lengths(jit):
    encoding = Encoding(
        "maximum-rank",
        pat_str="a+",
        mergeable_ranks={b"a": 0, b"aa": 2**32 - 1},
        token_ids={b"a": 0, b"aa": 1},
        special_tokens={},
        engine_config=EngineConfig(jit=jit),
    )
    for length in (3, 4, 5, 64, 65):
        expected = [1] * (length // 2) + [0] * (length % 2)
        assert encoding.encode_single_piece(b"a" * length) == expected


@pytest.mark.parametrize(
    ("version", "expected"), [("0.8.0", False), ("0.9.0", True), ("unknown", False)]
)
def test_generic_native_streaming_checks_pypcre_version(monkeypatch, version, expected):
    monkeypatch.setattr(pcre, "__version__", version)
    encoding = Encoding(
        "generic-interpreted",
        pat_str=r"(*UTF)(*NO_JIT)\S+|\s+",
        mergeable_ranks={b"a": 0, b" ": 1},
        special_tokens={},
    )
    assert encoding._native_scan_is_linear is expected
    assert encoding.encode_ordinary("a " * 4096) == [0, 1] * 4096


def test_native_engine_is_active():
    encoding = Encoding(
        "native",
        pat_str=r"\p{L}+|\s+",
        mergeable_ranks={b"a": 0, b"b": 1, b"ab": 2, b" ": 3},
        special_tokens={},
    )
    assert encoding._native_encoder is not None
    assert encoding._backend is None


@pytest.mark.parametrize("setting", ["CC", "TOKENICER_NATIVE_MODULE"])
def test_native_jit_configuration_from_cold_cache(tmp_path, setting):
    compiler = shutil.which("cc") or shutil.which("gcc")
    if sys.platform == "win32" or compiler is None:
        pytest.skip("needs a POSIX C compiler")

    env = os.environ.copy()
    env["CC"] = shlex.quote(compiler)
    env.pop("TOKENICER_NATIVE_MODULE", None)
    if setting == "CC":
        env["CC"] = shlex.join([compiler, "-pipe"])
    else:
        external = tmp_path / "module.txt"
        external.write_text("invalid extension suffix", encoding="utf-8")
        env["TOKENICER_NATIVE_MODULE"] = str(external)

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from pathlib import Path
from threading import Event
from unittest.mock import patch

import tokenicer

with patch.object(Path, "home", return_value=Path(sys.argv[1])):
    assert tokenicer.abi() is not None
""",
            str(tmp_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    if setting == "TOKENICER_NATIVE_MODULE":
        assert "TOKENICER_NATIVE_MODULE could not be loaded" in result.stderr


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs POSIX fork")
def test_fork_during_cold_jit_build(tmp_path):
    env = os.environ.copy()
    env.pop("TOKENICER_NATIVE_MODULE", None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import multiprocessing
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Event
from unittest.mock import patch

import tokenicer
from tokenicer.engines import _jit

parent = os.getpid()
held = Event()
release = Event()
build_lock = _jit._build_lock

@contextmanager
def pause_parent_build(path):
    with build_lock(path):
        if os.getpid() == parent:
            held.set()
            assert release.wait(timeout=10)
        yield

def initialize():
    assert tokenicer.abi() is not None

@patch.object(Path, "home", staticmethod(lambda: Path(sys.argv[1])))
@patch.object(_jit, "_build_lock", pause_parent_build)
def test():
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(initialize)
        child = multiprocessing.get_context("fork").Process(target=initialize)
        try:
            assert held.wait(timeout=5)
            child.start()
        finally:
            release.set()
        try:
            future.result(timeout=10)
            child.join(timeout=5)
            assert child.exitcode == 0, child.exitcode
        finally:
            if child.is_alive():
                child.kill()
                child.join(timeout=5)

test()
""",
            str(tmp_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_native_bpe_matches_reference_on_random_vocabularies():
    random.seed(7)
    alphabet = b"abc"
    for _ in range(80):
        ranks = {bytes([value]): index for index, value in enumerate(alphabet)}
        next_rank = len(ranks)
        for _ in range(random.randint(0, 30)):
            length = random.randint(2, 4)
            token = bytes(random.choice(alphabet) for _ in range(length))
            if token not in ranks:
                ranks[token] = next_rank
                next_rank += 1
        encoding = Encoding(
            "random",
            pat_str=r"(?s).",
            mergeable_ranks=ranks,
            special_tokens={},
        )
        for _ in range(20):
            length = random.randint(1, 12)
            piece = bytes(random.choice(alphabet) for _ in range(length))
            assert encoding.encode_single_piece(piece) == _reference_bpe(piece, ranks)


def test_native_uses_exact_whole_piece_in_rank_vocabulary():
    ranks = {b"a": 0, b"b": 1, b"c": 2, b" ": 3, b"abc": 4}
    encoding = Encoding(
        "whole-piece", pat_str=r"\S+|\s+", mergeable_ranks=ranks, special_tokens={}
    )
    assert encoding._native_encoder is not None
    assert encoding.encode_ordinary("abc a") == [4, 3, 0]
    assert encoding._native_encoder.encode_single_piece(b"abc") == [4]


def test_segmented_native_batch_uses_exact_whole_pieces():
    ranks = {b"a": 0, b"b": 1, b"c": 2, b" ": 3, b"abc": 4}
    encoding = Encoding(
        "whole-piece", pat_str=r"\S+|\s+", mergeable_ranks=ranks, special_tokens={}
    )
    assert encoding._native_encoder is not None
    assert encoding.encode_ordinary_batch(["abc " * 18000], threads=4) == [
        [4, 3] * 18000
    ]


def test_marks_aware_scanner_preserves_exact_only_pieces():
    from tokenicer.engines.tiktoken import _pack_vocabulary
    from tokenicer.local_asset import _QWEN4_PRETOKENIZE

    pattern = _QWEN4_PRETOKENIZE.replace(r"\s", r"\p{White_Space}").replace(
        r"\S", r"\P{White_Space}"
    )
    ranks = {bytes([value]): value for value in range(256)}
    ranks.update({b"abc": 256, b" abc": 257})
    backend = native(EngineConfig())
    engine = backend.Encoder(pattern, *_pack_vocabulary(ranks), 256)
    block = "abc abc abcd a\u0301\n"
    expected = [256, 257, 32, 97, 98, 99, 100, 32, 97, 204, 129, 10]
    assert engine.encode_ordinary(block) == expected
    assert engine.encode_batch([block * 8000], 4) == [expected * 8000]


def test_native_matches_reference_pretokenization():
    ranks = {bytes([value]): value for value in range(256)}
    ranks[b"hello"] = 300
    ranks[b" world"] = 301
    pattern = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    encoding = Encoding(
        "ref", pat_str=pattern, mergeable_ranks=ranks, special_tokens={}
    )
    random.seed(11)
    alphabet = list("abcXYZ 0123.,!?\n\t") + ["é", "你", "😀", "\u00a0"]
    for _ in range(400):
        text = "".join(random.choice(alphabet) for _ in range(random.randint(0, 60)))
        assert encoding.encode_ordinary(text) == _reference_encode(text, pattern, ranks)


def test_native_batch_matches_sequential():
    ranks = {bytes([value]): value for value in range(256)}
    ranks[b"word"] = 300
    encoding = Encoding(
        "batch", pat_str=r"\p{L}+|\s+", mergeable_ranks=ranks, special_tokens={}
    )
    texts = [f"word {index} " * (index % 7) for index in range(300)]
    expected = [encoding.encode_ordinary(text) for text in texts]
    for threads in (1, 2, 4, 8):
        assert encoding.encode_ordinary_batch(texts, threads=threads) == expected


def test_native_marks_aware_qwen_scanner_matches_regex():
    from tokenicer.local_asset import _QWEN4_PRETOKENIZE

    pattern = _QWEN4_PRETOKENIZE.replace(r"\s", r"\p{White_Space}").replace(
        r"\S", r"\P{White_Space}"
    )
    pieces = [
        "a",
        "中",
        "ſ",
        "s",
        "1",
        "Ⅲ",
        "'",
        "?",
        "😀",
        "\ufe0f",
        "\u0301",
        "\u0903",
        "\u20dd",
        " ",
        "\u202f",
        "\r",
        "\n",
        "\t",
    ]
    rows = [
        "\u0301",
        "a\u0301b \u20ddA",
        "1\u0301!\r\n😀️",
        "😀!\u0903中 \u202f'ſ",
        *("".join(random.Random(index).choices(pieces, k=60)) for index in range(400)),
    ]
    ranks = {bytes([value]): value for value in range(256)}
    reference = pcre.compile(pattern)
    for text in rows:
        for piece in reference.findall(text):
            ranks.setdefault(piece.encode(), len(ranks))
    encoding = Encoding(
        "qwen-marks", pat_str=pattern, mergeable_ranks=ranks, special_tokens={}
    )
    assert encoding._native_encoder is not None
    expected = [_reference_encode(text, pattern, ranks) for text in rows]
    assert [encoding.encode_ordinary(text) for text in rows] == expected
    assert encoding.encode_ordinary_batch(rows, threads=4) == expected

    long_text = rows[2] * 8000
    expected_long = _reference_encode(long_text, pattern, ranks)
    assert encoding.encode_ordinary_batch([long_text], threads=4) == [expected_long]


def test_first_special_decodes_share_initialized_backend(monkeypatch):
    from tokenicer.engines import tiktoken

    encoding = Encoding(
        "special",
        pat_str=".",
        mergeable_ranks={b"a": 0},
        special_tokens={"<s>": 1},
    )
    backend = tiktoken.kernels(EngineConfig())
    bind = backend.bind_byte_pair_encoder
    binding = Event()
    release = Event()
    second_decode = Event()
    bind_count = 0

    def wait_to_bind(ranks):
        nonlocal bind_count
        binding.set()
        assert release.wait(timeout=5)
        bind_count += 1
        return bind(ranks)

    monkeypatch.setattr(backend, "bind_byte_pair_encoder", wait_to_bind)

    def decode_second():
        second_decode.set()
        return encoding.decode([1])

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(encoding.decode, [1])
        try:
            assert binding.wait(timeout=5)
            second = pool.submit(decode_second)
            assert second_decode.wait(timeout=5)
            assert encoding._backend is None
        finally:
            release.set()
        assert first.result(timeout=5) == "<s>"
        assert second.result(timeout=5) == "<s>"
    assert bind_count == 1


def test_failed_backend_binding_can_retry(monkeypatch):
    from tokenicer.engines import tiktoken

    encoding = Encoding(
        "special",
        pat_str=".",
        mergeable_ranks={b"a": 0},
        special_tokens={"<s>": 1},
    )
    backend = tiktoken.kernels(EngineConfig())

    def fail_to_bind(ranks):
        raise RuntimeError("could not bind")

    with monkeypatch.context() as patch:
        patch.setattr(backend, "bind_byte_pair_encoder", fail_to_bind)
        with pytest.raises(RuntimeError, match="could not bind"):
            encoding.decode([1])

    assert encoding.decode([1]) == "<s>"


def test_native_is_thread_safe():
    ranks = {bytes([value]): value for value in range(256)}
    encoding = Encoding(
        "threads", pat_str=r"\p{L}+|\s+", mergeable_ranks=ranks, special_tokens={}
    )
    texts = [f"thread {index} café 你好 😀 " * (index % 5) for index in range(200)]
    expected = [encoding.encode_ordinary(text) for text in texts]

    def run(worker):
        return [
            encoding.encode_ordinary(texts[(worker + step) % len(texts)])
            for step in range(200)
        ]

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run, range(8)))
    for worker, rows in enumerate(results):
        for step, row in enumerate(rows):
            assert row == expected[(worker + step) % len(texts)]


def test_native_encoder_lifecycle_is_stable():
    ranks = {bytes([value]): value for value in range(256)}
    for _ in range(200):
        encoding = Encoding(
            "life", pat_str=r"\p{L}+", mergeable_ranks=ranks, special_tokens={}
        )
        assert encoding.encode_ordinary("stable") == [
            ord("s"),
            ord("t"),
            ord("a"),
            ord("b"),
            ord("l"),
            ord("e"),
        ]
        del encoding


def test_native_encoder_releases_cached_id_objects():
    import gc
    import tracemalloc
    from array import array

    encoder_type = native(EngineConfig()).Encoder
    offsets = array("I", [0, 1])
    ranks = array("I", [0])
    ids = array("I", [3000])

    def encode():
        encoder = encoder_type(".", b"a", offsets, ranks, ids)
        return encoder.encode_single_piece(b"a")

    for _ in range(5):
        assert encode() == [3000]

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        gc.collect()
        before = tracemalloc.get_traced_memory()[0]
        for _ in range(500):
            assert encode() == [3000]
        gc.collect()
        after = tracemalloc.get_traced_memory()[0]
    finally:
        if not was_tracing:
            tracemalloc.stop()

    assert after - before < 4096, (before, after)


def test_cached_id_results_outlive_the_encoder_after_concurrent_first_use():
    encoding = Encoding(
        "cached-id", pat_str=".", mergeable_ranks={b"a": 3000}, special_tokens={}
    )
    encoder = encoding._native_encoder
    ready = Barrier(8)

    def encode(shared_encoder):
        ready.wait(timeout=5)
        return shared_encoder.encode_single_piece(b"a")

    with ThreadPoolExecutor(max_workers=8) as pool:
        calls = [pool.submit(encode, encoder) for _ in range(8)]
        results = [call.result(timeout=5) for call in calls]
    del encoder, encoding
    assert results == [[3000]] * 8


@pytest.mark.skipif(
    not sysconfig.get_config_var("Py_GIL_DISABLED"),
    reason="requires free-threaded CPython",
)
def test_other_workers_do_not_share_the_owners_cached_python_id():
    ranks = {index.to_bytes(2, "little"): index for index in range(1024)}
    ranks.update({b"a": 3000, b"b": 19384})
    encoding = Encoding(
        "cached-id",
        pat_str=".",
        mergeable_ranks=ranks,
        special_tokens={},
    )
    encoder = encoding._native_encoder
    owner = encoder.encode_ordinary("a")
    assert encoder.encode_ordinary("a")[0] is owner[0]
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(encoder.encode_batch, ["a"], 1).result(timeout=5)
        large = pool.submit(encoder.encode_batch, ["a" * 4096, "a"], 1).result(
            timeout=5
        )
        very_large = pool.submit(encoder.encode_batch, ["ab" * 16384, "aa"], 1).result(
            timeout=5
        )
    assert worker == [owner]
    assert worker[0][0] is not owner[0]
    assert large == [owner * 4096, owner]
    assert large[0][0] is large[1][0]
    assert large[1][0] is not owner[0]
    assert very_large == [[3000, 19384] * 16384, [3000, 3000]]
    # Both IDs have the same low 14 bits. They can both be reused in the
    # large per-batch cache, without sharing either with the owner thread.
    assert very_large[0][0] is very_large[0][2]
    assert very_large[0][1] is very_large[0][3]
    assert very_large[0][0] is not owner[0]
    assert very_large[1][0] is very_large[1][1]


def test_native_reports_missing_byte():
    encoding = Encoding(
        "missing",
        pat_str=r"(?s).+",
        mergeable_ranks={b"a": 0},
        special_tokens={},
    )
    with pytest.raises(KeyError) as error:
        encoding.encode_ordinary("ab")
    assert error.value.args == (b"b",)


def test_runtime_defaults_and_validation():
    assert RuntimeConfig().threads == 0
    assert RuntimeConfig(threads=4).threads == 4
    with pytest.raises(ValueError):
        RuntimeConfig(threads=-1)
    with pytest.raises(TypeError):
        RuntimeConfig(threads=True)


def test_default_threads_uses_physical_cores_with_cap():
    backend = native(EngineConfig())
    default = backend.default_threads()
    physical = backend.physical_cores()
    assert 1 <= default <= physical
    assert default <= 8
    assert default <= backend.cpu_count()


@pytest.mark.parametrize("jit", [False, True])
def test_encoding_discovers_automatic_workers_only_when_needed(monkeypatch, jit):
    from tokenicer.engines import tiktoken

    queries = []

    def discover_workers():
        queries.append(True)
        return 2

    target = native(EngineConfig()) if jit else tiktoken
    monkeypatch.setattr(target, "default_threads", discover_workers)
    encoding = Encoding(
        "inline",
        pat_str=".",
        mergeable_ranks={b"a": 97, b"b": 98},
        special_tokens={},
        runtime=RuntimeConfig(threads=1),
        engine_config=EngineConfig(jit=jit),
    )
    assert encoding.encode_ordinary_batch(["a", "b"]) == [[97], [98]]
    assert encoding.decode_batch([[97], [98]]) == ["a", "b"]
    assert queries == []

    monkeypatch.setattr(sys, "_is_gil_enabled", lambda: False, raising=False)
    assert encoding.decode_batch([[97], [98]], threads=0) == ["a", "b"]
    assert queries == []
    for _ in range(2):
        assert encoding.decode_batch([[97] * 4096] * 16, threads=0) == ["a" * 4096] * 16
    assert queries == [True]


def test_runtime_selects_batch_workers():
    ranks = {bytes([value]): value for value in range(256)}
    encoding = Encoding(
        "runtime",
        pat_str=r"\p{L}+|\s+",
        mergeable_ranks=ranks,
        special_tokens={},
        runtime=RuntimeConfig(threads=2),
    )
    texts = [f"runtime {index} " * (index % 5) for index in range(200)]
    expected = [encoding.encode_ordinary(text) for text in texts]
    assert encoding.encode_ordinary_batch(texts) == expected
    assert encoding.encode_ordinary_batch(texts, threads=1) == expected
    with pytest.raises(ValueError):
        encoding.encode_ordinary_batch(texts, threads=-1)


@pytest.mark.skipif(
    not os.path.isdir("/proc/self/task"), reason="needs /proc task accounting"
)
def test_batch_reuses_pool_threads():
    ranks = {bytes([value]): value for value in range(256)}
    encoding = Encoding(
        "pool", pat_str=r"\p{L}+|\s+", mergeable_ranks=ranks, special_tokens={}
    )
    texts = [f"pool {index} " * (index % 7) for index in range(300)]
    encoding.encode_ordinary_batch(texts, threads=4)
    before = len(os.listdir("/proc/self/task"))
    for _ in range(20):
        encoding.encode_ordinary_batch(texts, threads=4)
    assert len(os.listdir("/proc/self/task")) == before


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("cc") is None,
    reason="needs a POSIX C compiler",
)
def test_warmed_pool_respects_per_batch_threads(tmp_path):
    source = tmp_path / "pool_probe.c"
    source.write_text(
        """
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <time.h>
#include "tc_parallel.h"

static _Atomic int active, peak, completed, failed;

static void work(void *context, size_t index) {
    struct timespec delay = {0, 1000000};
    int current = atomic_fetch_add(&active, 1) + 1;
    int prior = atomic_load(&peak);

    while (current > prior &&
           !atomic_compare_exchange_weak(&peak, &prior, current)) {
    }
    nanosleep(&delay, NULL);
    atomic_fetch_sub(&active, 1);
    atomic_fetch_add(&completed, 1);
}

int main(void) {
    if (tc_parallel_for(128, 8, work, NULL, &failed) != 0 ||
        atomic_load(&completed) != 128 || atomic_load(&peak) < 2) {
        return 1;
    }
    atomic_store(&peak, 0);
    atomic_store(&completed, 0);
    if (tc_parallel_for(128, 2, work, NULL, &failed) != 0 ||
        atomic_load(&completed) != 128) {
        return 2;
    }
    printf("%d\\n", atomic_load(&peak));
    return 0;
}
""",
        encoding="utf-8",
    )
    native_dir = Path(__file__).resolve().parents[1] / "tokenicer" / "_native"
    executable = tmp_path / "pool_probe"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-pthread",
            "-I",
            str(native_dir),
            str(source),
            str(native_dir / "tc_parallel.c"),
            "-o",
            str(executable),
        ],
        check=True,
        timeout=30,
    )
    result = subprocess.check_output([str(executable)], text=True, timeout=10)
    assert 1 <= int(result) <= 2


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("cc") is None,
    reason="needs a POSIX C compiler",
)
def test_piece_cache_releases_large_tier_after_owner_or_workload_change(tmp_path):
    source = tmp_path / "cache_probe.c"
    source.write_text(
        """
#include <assert.h>
#include <string.h>

static size_t cleared_bytes;

static void *record_clear(void *target, int value, size_t length) {
    cleared_bytes += length;
    return memset(target, value, length);
}

#undef memset
#define memset record_clear
#include "tc_cache.c"

int main(void) {
    tc_cache *cache = tc_cache_acquire(1);
    const uint8_t piece[] = "token";
    uint32_t input_id = 42, returned_id;
    size_t returned_count;

    assert(cache != NULL);
    assert(cache->slots == TC_CACHE_TIER0_SLOTS);
    assert(tc_cache_allocate(cache, TC_CACHE_TIER3_SLOTS) == 0);
    tc_cache_put_on(cache, piece, 5, &input_id, 1);
    assert(tc_cache_acquire(1)->slots == TC_CACHE_TIER3_SLOTS);

    cache = tc_cache_acquire(2);
    assert(cache->slots == TC_CACHE_TIER0_SLOTS);
    assert(!tc_cache_get_on(cache, piece, 5, &returned_id, 1, &returned_count));
    cache = tc_cache_acquire_for_text(3, 128u << 10);
    assert(cache != NULL && cache->slots == TC_CACHE_TIER2_SLOTS);
    assert(tc_cache_acquire_for_text(3, 5)->slots == TC_CACHE_TIER2_SLOTS);
    cache = tc_cache_acquire_for_text(4, 512u << 10);
    assert(cache != NULL && cache->slots == TC_CACHE_TIER3_SLOTS);
    tc_cache_put_on(cache, piece, 5, &input_id, 1);

    /* Interleaving large requests preserves the larger cache and its hits. */
    for (int i = 0; i < 128; ++i) {
        assert(tc_cache_acquire(4)->slots == TC_CACHE_TIER3_SLOTS);
        assert(tc_cache_acquire_for_text(4, 512u << 10)->slots == TC_CACHE_TIER3_SLOTS);
    }
    assert(tc_cache_get_on(cache, piece, 5, &returned_id, 1, &returned_count));
    assert(returned_count == 1 && returned_id == 42);

    /* Use the highest tier seen across a sustained smaller workload. */
    for (int i = 0; i < 64; ++i) {
        cache = tc_cache_acquire_for_text(4, i % 2 == 0 ? (32u << 10) : 5);
    }
    assert(cache->slots == TC_CACHE_TIER1_SLOTS);
    for (int i = 0; i < 128; ++i) {
        cache = tc_cache_acquire(4);
    }
    assert(cache->slots == TC_CACHE_TIER0_SLOTS);
    cache = tc_cache_acquire_for_text(4, 512u << 10);
    assert(cache->slots == TC_CACHE_TIER3_SLOTS);

    /* Same-tier switches invalidate short and long keys, including at wrap. */
    const uint8_t long_piece[] = "dictionary";
    tc_cache_put_on(cache, piece, 5, &input_id, 1);
    tc_cache_put_on(cache, long_piece, 10, &input_id, 1);
    cleared_bytes = 0;
    for (int i = 0; i < 255; ++i) {
        cache = tc_cache_acquire_for_text(5 - i % 2, 512u << 10);
        assert(cache->slots == TC_CACHE_TIER3_SLOTS);
        assert(!tc_cache_get_on(cache, piece, 5, &returned_id, 1, &returned_count));
        assert(!tc_cache_get_on(cache, long_piece, 10, &returned_id, 1,
                                &returned_count));
        if (i < 254) {
            assert(cleared_bytes == 0);
        }
    }
    assert(cleared_bytes == TC_CACHE_TIER3_SLOTS * sizeof(tc_cache_entry));
    tc_cache_put_on(cache, long_piece, 10, &input_id, 1);
    assert(tc_cache_get_on(cache, long_piece, 10, &returned_id, 1, &returned_count));
    assert(returned_count == 1 && returned_id == 42);

    /* A warm worker cycling through 1 KiB rows should not flush the
     * whole working set once it fills the initial table. */
    cache = tc_cache_acquire_for_text(7, 1024);
    assert(cache->slots == TC_CACHE_TIER0_SLOTS);
    tc_cache_put_on(cache, long_piece, 10, &input_id, 1);
    for (uint32_t i = 0; i < TC_CACHE_TIER0_SLOTS; ++i) {
        uint8_t key[] = {'a', (uint8_t)i, (uint8_t)(i >> 8)};
        if (i % 64 == 0) {
            cache = tc_cache_acquire_for_text(7, 1024);
        }
        tc_cache_put_on(cache, key, sizeof(key), &i, 1);
    }
    assert(cache->slots == 2 * TC_CACHE_TIER0_SLOTS);
    assert(tc_cache_get_on(cache, long_piece, 10, &returned_id, 1,
                           &returned_count));
    assert(returned_count == 1 && returned_id == 42);
    for (int i = 0; i < 128; ++i) {
        cache = tc_cache_acquire_for_text(7, 1024);
        assert(cache->slots == 2 * TC_CACHE_TIER0_SLOTS);
    }
    for (uint32_t i = 0; i < TC_CACHE_TIER0_SLOTS; ++i) {
        uint8_t key[] = {'a', (uint8_t)i, (uint8_t)(i >> 8)};
        assert(tc_cache_get_on(cache, key, sizeof(key), &returned_id, 1,
                               &returned_count));
        assert(returned_count == 1 && returned_id == i);
    }
    for (int i = 0; i < 64; ++i) {
        cache = tc_cache_acquire_for_text(7, 63);
    }
    assert(cache->slots == TC_CACHE_TIER0_SLOTS);

    /* Exact pieces should consume table entries without using the ID arena.
     * Working sets across 16 KiB rows can grow beyond the 32k-slot tier. */
    cache = tc_cache_acquire_for_text(8, 16u << 10);
    for (uint32_t i = 0; i < 25000; ++i) {
        uint8_t key[] = {'a', (uint8_t)i, (uint8_t)(i >> 8)};
        if (i % 64 == 0) {
            cache = tc_cache_acquire_for_text(8, 16u << 10);
        }
        tc_cache_put_on(cache, key, sizeof(key), &i, 1);
    }
    assert(cache->slots == TC_CACHE_TIER2_SLOTS);
    assert(cache->id_used == 0);
    const uint32_t pair[] = {42, 17};
    uint32_t returned_pair[2];
    tc_cache_put_on(cache, long_piece, 10, pair, 2);
    assert(tc_cache_get_on(cache, long_piece, 10, returned_pair, 2, &returned_count));
    assert(returned_count == 2 && returned_pair[0] == 42 && returned_pair[1] == 17);
    assert(!tc_cache_get_on(cache, long_piece, 10, returned_pair, 1, &returned_count));
    assert(tc_cache_get_on(cache, (const uint8_t *)"a\\0\\0", 3, &returned_id, 1,
                           &returned_count));
    assert(returned_count == 1 && returned_id == 0);

    /* Use exact-sized buffers at both sides of the inline-key boundary. */
    for (size_t length = 1; length <= 16; ++length) {
        uint8_t *key = malloc(length);
        assert(key != NULL);
        for (size_t index = 0; index < length; ++index) {
            key[index] = (uint8_t)(0x80u + index);
        }
        uint32_t id = (uint32_t)length;
        tc_cache_put_on(cache, key, length, &id, 1);
        assert(tc_cache_get_on(cache, key, length, &returned_id, 1, &returned_count));
        assert(returned_count == 1 && returned_id == id);
        key[length - 1] ^= 1u;
        assert(!tc_cache_get_on(cache, key, length, &returned_id, 1, &returned_count));
        free(key);
    }
    return 0;
}
""",
        encoding="utf-8",
    )
    native_dir = Path(__file__).resolve().parents[1] / "tokenicer" / "_native"
    executable = tmp_path / "cache_probe"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-pthread",
            "-I",
            str(native_dir),
            str(source),
            "-o",
            str(executable),
        ],
        check=True,
        timeout=30,
    )
    subprocess.run([str(executable)], check=True, timeout=10)


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("cc") is None,
    reason="needs a POSIX C compiler",
)
def test_native_piece_cache_checked_out_only_when_needed_and_once_per_run(tmp_path):
    source = tmp_path / "cache_reads.c"
    source.write_text(
        """
#include <stdatomic.h>
#include <pthread.h>

static atomic_size_t reads;

static void *counted_getspecific(pthread_key_t key) {
    atomic_fetch_add(&reads, 1);
    return pthread_getspecific(key);
}

#define pthread_getspecific counted_getspecific
#include "tc_cache.c"

size_t take_cache_reads(void) {
    return atomic_exchange(&reads, 0);
}
""",
        encoding="utf-8",
    )
    repo = Path(__file__).resolve().parents[1]
    native_dir = repo / "tokenicer" / "_native"
    pcre_include = Path(pcre.__file__).resolve().parent / "include"
    module = tmp_path / "native_cache_probe.so"
    linker_flags = ["-undefined", "dynamic_lookup"] if sys.platform == "darwin" else []
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-fPIC",
            "-shared",
            "-pthread",
            *linker_flags,
            "-I",
            sysconfig.get_path("include"),
            "-I",
            str(pcre_include),
            "-I",
            str(native_dir),
            "-I",
            str(repo / "tokenicer" / "include"),
            str(source),
            *(
                str(path)
                for path in sorted(native_dir.glob("*.c"))
                if path.name != "tc_cache.c"
            ),
            "-o",
            str(module),
        ],
        check=True,
        timeout=30,
    )
    output = subprocess.check_output(
        [
            sys.executable,
            "-c",
            r"""
import ctypes
import sys

from tokenicer.engines import Encoding

counter = ctypes.CDLL(sys.argv[1]).take_cache_reads
counter.restype = ctypes.c_size_t
ranks = {bytes([value]): value for value in range(256)}
ranks[b"token"] = 256
direct = Encoding("direct", pat_str=".", mergeable_ranks=ranks, special_tokens={})
assert direct._native_encoder is not None
assert direct._native_encoder.encode_ordinary("a") == [97]
direct_reads = counter()

segmented = Encoding("segmented", pat_str=r"\S+|\s+", mergeable_ranks=ranks, special_tokens={})
native_encoder = segmented._native_encoder
assert native_encoder is not None
long_piece = b"0123456789abcdef" * 32_768
assert native_encoder.encode_ordinary(long_piece.decode()) == list(long_piece)
long_document_reads = counter()
assert native_encoder.encode_single_piece(long_piece) == list(long_piece)
long_piece_reads = counter()
assert native_encoder.encode_ordinary(long_piece.decode() + " token") == [*long_piece, 32, 256]
mixed_reads = counter()
assert native_encoder.encode_batch(["token " * 32_000], 4) == [[256, 32] * 32_000]
print(direct_reads, long_document_reads, long_piece_reads, mixed_reads, counter())
""",
            str(module),
        ],
        env={**os.environ, "TOKENICER_NATIVE_MODULE": str(module)},
        text=True,
        timeout=20,
    )
    (
        direct_reads,
        long_document_reads,
        long_piece_reads,
        mixed_reads,
        segmented_reads,
    ) = map(int, output.split())
    assert direct_reads == 0
    assert long_document_reads == 0
    assert long_piece_reads == 0
    assert mixed_reads == 1
    assert 0 < segmented_reads < 128


@pytest.mark.skipif(
    not hasattr(os, "sched_getaffinity") or not os.path.isdir("/proc/self/task"),
    reason="needs Linux affinity and /proc task accounting",
)
def test_automatic_batch_respects_cpu_affinity():
    if (os.cpu_count() or 1) == 1:
        pytest.skip("needs multiple logical CPUs")
    # A fresh process avoids an already warmed pool or cached default.
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"""
import os
from tokenicer.engines import Encoding

os.sched_setaffinity(0, {{min(os.sched_getaffinity(0))}})
encoder = Encoding(
    "automatic-budget", pat_str={QWEN_PATTERN!r},
    mergeable_ranks={{bytes([i]): i for i in range(256)}}, special_tokens={{}},
)
assert encoder._native_encoder is not None
before = len(os.listdir("/proc/self/task"))
for size in (8192, 32768):
    text = "a " * (size // 2)
    texts = [text] * 32
    assert encoder.encode_ordinary_batch(texts) == [list(text.encode())] * 32
    after = len(os.listdir("/proc/self/task"))
    assert after == before, (size, before, after)
""",
        ],
        check=True,
        timeout=30,
    )


def test_concurrent_batch_calls_are_thread_safe():
    ranks = {bytes([value]): value for value in range(256)}
    encoding = Encoding(
        "concurrent-batch",
        pat_str=QWEN_PATTERN,
        mergeable_ranks=ranks,
        special_tokens={},
        runtime=RuntimeConfig(threads=4),
    )
    texts = [f"batch {index} café 你好 😀 " * (index % 5) for index in range(200)]
    expected = [encoding.encode_ordinary(text) for text in texts]

    def run(threads):
        return encoding.encode_ordinary_batch(texts, threads=threads)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for rows in pool.map(run, [2, 4, 8, 4] * 4):
            assert rows == expected


@pytest.mark.skipif(
    not os.path.isdir("/proc/self/task"), reason="needs Linux task accounting"
)
@pytest.mark.parametrize(("long_pieces", "threads"), [(False, 4), (True, 4), (True, 0)])
def test_large_segmented_batch_uses_workers(long_pieces, threads):
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"""
import os
from tokenicer.engines import Encoding, EngineConfig, RuntimeConfig
from tokenicer.engines._jit import native

if {long_pieces!r}:
    ranks = {{b"a": 0, b"b": 1, b" ": 2, b"ab": 3, b"abab": 4, b"abababab": 5}}
    text = ("ab" * 4096 + " ") * 64
    expected = ([5] * 1024 + [2]) * 64
else:
    ranks = {{b"a": 0, b" ": 1, b" a": 2}}
    text = "a " * 600_000
    expected = [0] + [2] * 599_999 + [1]
encoding = Encoding(
    "long-segments", pat_str={QWEN_PATTERN!r}, mergeable_ranks=ranks,
    special_tokens={{}}, runtime=RuntimeConfig(threads=1),
)
assert encoding._native_encoder is not None
before = len(os.listdir("/proc/self/task"))
assert encoding.encode_ordinary_batch([text]) == [expected]
assert encoding.encode_ordinary_batch(["a"], threads=0) == [[0]]
assert len(os.listdir("/proc/self/task")) == before
assert encoding.encode_ordinary_batch([text], threads={threads}) == [expected]
if {threads} > 1 or native(EngineConfig()).default_threads() > 1:
    assert len(os.listdir("/proc/self/task")) > before
""",
        ],
        timeout=20,
        check=True,
    )


def test_segment_plan_preserves_long_matches_regex_context_and_document_order():
    pattern = r"(?<=,)x{255}(?=;)|(?<=,)y{256}(?=;)|(?<=;)z"
    ranks = {b"x": 0, b"y": 1, b"z": 2}
    encoding = Encoding(
        "long-segment-matches",
        pat_str=pattern,
        mergeable_ranks=ranks,
        special_tokens={},
    )
    doc = ("gap," + "x" * 255 + ";z" + "skip," + "y" * 256 + ";z") * 450
    texts = ["gap;z", doc, "unmatched"]
    expected = [[2], ([0] * 255 + [2] + [1] * 256 + [2]) * 450, []]
    assert encoding.encode_ordinary_batch(texts, threads=1) == expected
    assert encoding.encode_ordinary_batch(texts, threads=8) == expected


def test_segmented_large_batch_matches_sequential():
    ranks = {bytes([value]): value for value in range(256)}
    encoding = Encoding(
        "segmented",
        pat_str=r"\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+|\s+",
        mergeable_ranks=ranks,
        special_tokens={},
    )
    texts = [("hello world 12345, café 你好! " * 9000)[: 256 * 1024] for _ in range(4)]
    expected = [encoding.encode_ordinary(text) for text in texts]
    assert encoding.encode_ordinary_batch(texts) == expected


def test_mixed_generic_batch_keeps_short_rows_batched():
    encoding = Encoding(
        "mixed",
        pat_str=r"\S+|\s+",
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={},
    )
    encoding._native_scan_is_linear = False
    native_encoder = encoding._native_encoder
    calls = []

    class RecordingEncoder:
        def encode_batch(self, texts, threads):
            calls.append((texts, threads))
            return native_encoder.encode_batch(texts, threads)

    encoding._native_encoder = RecordingEncoder()
    texts = ["first", "second", "long " * 1024, "third", "fourth"]
    assert encoding.encode_ordinary_batch(texts, threads=2) == [
        list(text.encode()) for text in texts
    ]
    assert calls == [(["first", "second", "third", "fourth"], 2)]


@pytest.mark.parametrize("threads", [1, 2, 4])
def test_native_batch_reports_first_missing_byte_in_input_order(threads):
    encoding = Encoding(
        "batch-earliest-error",
        pat_str=r"\S+",
        mergeable_ranks={b"a": 0},
        special_tokens={},
    )
    encoder = encoding._native_encoder
    assert encoder is not None
    rows = ["a" * (1 << 18) + "x", "y"]
    with pytest.raises(KeyError) as error:
        encoder.encode_batch(rows, threads)
    assert error.value.args == (b"x",)


def test_mixed_generic_batch_collects_alternating_rows(monkeypatch):
    encoding = Encoding(
        "mixed-groups",
        pat_str=r"\S+",
        mergeable_ranks={b"a": 0, b"z": 1},
        special_tokens={},
    )
    encoding._native_scan_is_linear = False
    native = encoding._ordinary_batch_native
    fallback = encoding._ordinary_batch_fallback
    calls = []

    def encode_native(rows, threads):
        calls.append(("native", len(rows), threads))
        return native(rows, threads)

    def encode_fallback(rows, threads):
        calls.append(("fallback", len(rows), threads))
        return fallback(rows, threads)

    monkeypatch.setattr(encoding, "_ordinary_batch_native", encode_native)
    monkeypatch.setattr(encoding, "_ordinary_batch_fallback", encode_fallback)
    rows = ["a", "a" * 4200, "z", "z" * 4500, "az"]
    assert encoding.encode_ordinary_batch(rows, threads=4) == [
        [0],
        [0] * 4200,
        [1],
        [1] * 4500,
        [0, 1],
    ]
    assert calls == [("native", 3, 4), ("fallback", 2, 4)]

    with pytest.raises(KeyError) as error:
        encoding.encode_ordinary_batch(["a" * 4200 + "x", "y"], threads=4)
    assert error.value.args == (b"x",)


def test_native_decode_accepts_integer_index_protocol():
    class TokenID:
        def __init__(self, value):
            self.value = value

        def __index__(self):
            return self.value

    encoding = Encoding(
        "index-protocol",
        pat_str=".",
        mergeable_ranks={b"a": 0, b"b": 1},
        special_tokens={},
    )
    ids = [TokenID(0), TokenID(1)]
    assert encoding.decode(ids) == "ab"
    assert encoding.decode_bytes(ids) == b"ab"
    assert encoding.decode_batch([ids, ids], threads=2) == ["ab", "ab"]
    with pytest.raises(OverflowError):
        encoding.decode([TokenID(1 << 32)])
    with pytest.raises(TypeError):
        encoding.decode([0.0])


def test_native_special_tokens_round_trip():
    ranks = {bytes([value]): value for value in range(256)}
    encoding = Encoding(
        "special",
        pat_str=r"\p{L}+|\s+",
        mergeable_ranks=ranks,
        special_tokens={"<|endoftext|>": 1000, "<|im_end|>": 1001},
    )
    assert encoding.encode("hi<|im_end|>", allowed_special={"<|im_end|>"}) == [
        ord("h"),
        ord("i"),
        1001,
    ]
    with pytest.raises(ValueError):
        encoding.encode("hi<|im_end|>")
    assert encoding.decode([ord("h"), ord("i"), 1001]) == "hi<|im_end|>"


@pytest.mark.parametrize("jit", [False, True])
def test_tied_merge_priorities_preserve_emitted_ids(jit, monkeypatch):
    if jit:
        monkeypatch.setattr("tokenicer.engines.tiktoken.native", lambda config: None)
    encoding = Encoding(
        "equal priorities",
        pat_str=r"\S+",
        mergeable_ranks={b"a": 0, b"b": 0, b"c": 0, b"ab": 1, b"bc": 1},
        token_ids={b"a": 10, b"b": 11, b"c": 12, b"ab": 13, b"bc": 14},
        special_tokens={},
        engine_config=EngineConfig(jit=jit),
    )
    assert encoding.encode_ordinary("a b c ab bc abc") == [10, 11, 12, 13, 14, 13, 12]
    assert encoding.encode_single_piece(b"abc") == [13, 12]
    assert encoding.encode_ordinary("abc" * 256) == [13, 12] * 256


def test_compiled_fallback_accepts_wide_rank(monkeypatch):
    monkeypatch.setattr("tokenicer.engines.tiktoken.native", lambda config: None)
    ranks = {i.to_bytes(2, "big"): i + 256 for i in range(65536)}
    ranks.update({bytes([i]): i for i in range(256)})
    ranks[b"a"] = 1 << 31
    ids = {token: index for index, token in enumerate(ranks)}
    encoding = Encoding(
        "wide priority",
        pat_str=r"\S+",
        mergeable_ranks=ranks,
        token_ids=ids,
        special_tokens={},
    )
    assert encoding.encode_ordinary("a") == [ids[b"a"]]
    assert encoding.encode_ordinary("a" * 4096) == [ids[b"aa"]] * 2048


def test_fallback_piece_cache_skips_large_matches():
    encoding = Encoding(
        "cache admission",
        pat_str=r"(?s).+",
        mergeable_ranks={b"a": 0, b"b": 1},
        special_tokens={},
        engine_config=EngineConfig(jit=False),
    )
    assert encoding.encode_ordinary("a") == [0]
    assert encoding.encode_ordinary("a" * 4096 + "b") == [0] * 4096 + [1]
    assert list(encoding._bpe_cache) == ["a"]


def test_native_separate_merge_priority_and_token_ids():
    encoding = Encoding(
        "ids",
        pat_str=r"(?s).+",
        mergeable_ranks={b"a": 0, b"b": 1, b"ab": 2},
        token_ids={b"a": 10, b"b": 11, b"ab": 12},
        special_tokens={},
    )
    assert encoding.encode_ordinary("ab") == [12]
    assert encoding.encode_ordinary("a") == [10]
    assert encoding.decode([12]) == "ab"


@pytest.mark.parametrize("token_id", [-1, 1 << 32, -(1 << 64), 1 << 64])
def test_native_decode_rejects_ids_outside_uint32(token_id):
    encoding = Encoding(
        "decode-range", pat_str=".", mergeable_ranks={b"a": 0}, special_tokens={}
    )
    for decode, expected in ((encoding.decode_bytes, b"a"), (encoding.decode, "a")):
        assert decode([0]) == expected
        with pytest.raises(OverflowError):
            decode([token_id])


@pytest.mark.parametrize("token_id", [1, (1 << 32) - 1])
@pytest.mark.parametrize("second_token", [b"b", b"b" * 256])
def test_native_decode_reports_unknown_id_after_encode_error(token_id, second_token):
    encoding = Encoding(
        "decode-key",
        pat_str=".",
        mergeable_ranks={b"a": 0, second_token: 2},
        special_tokens={},
    )
    encoder = encoding._native_encoder

    with pytest.raises(KeyError) as encode_error:
        encoder.encode_single_piece(b"x")
    assert encode_error.value.args == (b"x",)

    for decode in (encoder.decode_bytes, encoder.decode_str):
        with pytest.raises(KeyError) as decode_error:
            decode([0, token_id, 2])
        assert decode_error.value.args == (token_id,)


def test_native_decode_falls_back_for_special_tokens():
    ranks = {bytes([value]): value for value in range(256)}
    encoding = Encoding(
        "special-decode",
        pat_str=r"\p{L}+|\s+",
        mergeable_ranks=ranks,
        special_tokens={"<|end|>": 1000},
    )
    assert encoding.decode([ord("a"), 1000, ord("b")]) == "a<|end|>b"


def _decode_ranks() -> dict[bytes, int]:
    ranks = {bytes([value]): value for value in range(256)}
    ranks[b"ab"] = 256
    ranks[b"abc"] = 257
    # Longer than four bytes exercises the exact-size grow path.
    ranks[b"abcdefgh"] = 258
    return ranks


def test_native_decode_spans_chunk_boundaries():
    """Ids are parsed in bounded chunks, so counts around 64k must still join."""
    encoding = Encoding(
        "chunked",
        pat_str=r"(?s).+",
        mergeable_ranks=_decode_ranks(),
        special_tokens={},
    )
    mixed = [0, 256, 257, 258, ord("z")]
    for count in (0, 1, 2, 65_535, 65_536, 65_537, 131_073):
        ids = [mixed[index % len(mixed)] for index in range(count)]
        expected = b"".join(
            encoding.decode_single_token_bytes(token) for token in ids
        )
        assert encoding.decode_bytes(ids) == expected
    # A vocabulary of long tokens grows to the exact length, not four times it.
    ids = [258] * 100_000
    assert encoding.decode_bytes(ids) == b"abcdefgh" * 100_000


def test_native_decode_peak_memory_is_bounded():
    """Decode scratch starts at three bytes per token, below the old five."""
    import ctypes
    import gc
    import threading

    class MallInfo2(ctypes.Structure):
        _fields_ = [
            (name, ctypes.c_size_t)
            for name in (
                "arena",
                "ordblks",
                "smblks",
                "hblks",
                "hblkhd",
                "usmblks",
                "fsmblks",
                "uordblks",
                "fordblks",
                "keepcost",
            )
        ]

    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.mallinfo2.restype = MallInfo2
    except (OSError, AttributeError):
        pytest.skip("mallinfo2 is not available on this platform")

    def heap() -> int:
        info = libc.mallinfo2()
        return info.uordblks + info.hblkhd

    encoding = Encoding(
        "bounded",
        pat_str=r"(?s).+",
        mergeable_ranks=_decode_ranks(),
        special_tokens={},
    )
    encoding.decode_bytes([0])  # warm the thread-local scratch
    count = 1_000_000
    ids = [0] * count
    before = heap()
    peak = before
    stop = threading.Event()

    def sample() -> None:
        nonlocal peak
        while not stop.is_set():
            peak = max(peak, heap())

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    output = encoding.decode_bytes(ids)
    stop.set()
    sampler.join()
    del output
    gc.collect()
    retained = heap() - before
    # CPython 3.13 and 3.14 decode compact lists without materializing ids, so
    # the peak is the three-byte scratch. Older builds also copy four bytes of
    # ids per token before decoding.
    inline = (3, 13) <= sys.version_info[:2] < (3, 15)
    bound = count * (4 if inline else 8)
    assert peak - before <= bound, peak - before
    assert retained <= (1 << 20), retained


QWEN_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
LLAMA3_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
KIMI_PATTERN = (
    r"[\p{Han}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*"
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+"
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


@pytest.mark.parametrize("pattern", [QWEN_PATTERN, LLAMA3_PATTERN, KIMI_PATTERN])
@pytest.mark.parametrize("jit", [False, True], ids=["python", "native"])
def test_known_patterns_use_unicode_white_space(pattern, jit):
    ranks = {bytes([value]): value for value in range(256)}
    ranks[" \u180e".encode()] = 256
    ranks[" \u1680".encode()] = 257
    encoding = Encoding(
        "unicode-whitespace",
        pat_str=pattern,
        mergeable_ranks=ranks,
        special_tokens={},
        engine_config=EngineConfig(jit=jit),
    )
    assert (encoding._native_encoder is not None) == jit

    # Rust's White_Space excludes U+180E (Mongolian vowel separator) and
    # includes U+1680 (Ogham space mark). Only U+180E joins the optional
    # ASCII space in the punctuation branch of the published patterns.
    text = " \u180ea"
    expected = [256, ord("a")]
    assert encoding.encode_ordinary(text) == expected
    ogham = " \u1680a"
    assert encoding.encode_ordinary(ogham) == list(ogham.encode())
    assert encoding.encode_ordinary_batch([text, text * 16384], threads=2) == [
        expected,
        expected * 16384,
    ]


@pytest.mark.parametrize("jit", [False, True], ids=["python", "native"])
def test_kimi_pattern_uses_han_script(jit):
    ranks = {bytes([value]): value for value in range(256)}
    ranks[b"$B"] = 256
    encoding = Encoding(
        "kimi-han-script",
        pat_str=KIMI_PATTERN,
        mergeable_ranks=ranks,
        special_tokens={},
        engine_config=EngineConfig(jit=jit),
    )
    assert (encoding._native_encoder is not None) == jit
    # U+30FB has Script=Common and Han in its Script_Extensions.
    assert encoding.encode_ordinary("・$B") == list("・$B".encode())
    assert encoding.encode_ordinary("中$B") == [*"中".encode(), 256]


@pytest.mark.parametrize("jit", [False, True], ids=["python", "native"])
def test_kimi_pattern_uses_release_unicode_categories(jit):
    ranks = {bytes([value]): value for value in range(256)}
    ranks[b"$A"] = 256
    encoding = Encoding(
        "kimi-unicode-categories",
        pat_str=KIMI_PATTERN,
        mergeable_ranks=ranks,
        special_tokens={"[BOS]": 257},
        engine_config=EngineConfig(jit=jit),
    )
    kawi = "\U00011f04"
    affected = kawi + "$A"
    expected = [*kawi.encode(), 256]
    assert encoding.encode_ordinary(affected) == expected
    assert encoding.encode(affected + "[BOS]", allowed_special="all") == [
        *expected,
        257,
    ]
    rows = ["$A", affected]
    assert encoding.encode_ordinary_batch(rows, threads=2) == [[256], expected]
    assert encoding.encode_ordinary_batch_flat(rows, threads=2) == [256, *expected]
    if jit:
        aligned = [
            (value, index, index + 1, 0) for index, value in enumerate(kawi.encode())
        ]
        aligned.append((256, 4, 6, 1))
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(encoding.encode_ordinary_aligned, [affected] * 16))
        assert results == [aligned] * 16
        # Exercise the segmented batch planner as well as short rows.
        repeat = 16_384
        rows = [(affected + "\n") * repeat, ("$A\n") * repeat]
        assert encoding.encode_ordinary_batch(rows, threads=4) == [
            [*expected, 10] * repeat,
            [256, 10] * repeat,
        ]


@pytest.mark.parametrize("threads", [1, 2])
def test_batch_repairs_surrogates_like_scalar_encode(threads):
    encoding = Encoding(
        "surrogates",
        pat_str=QWEN_PATTERN,
        mergeable_ranks={bytes([value]): value for value in range(256)},
        special_tokens={},
    )
    texts = ["abc", "\ud800", "", "\ud83d\ude00", "x\udc00y"]
    expected = [list(text.encode()) for text in ["abc", "�", "", "😀", "x�y"]]
    assert [encoding.encode_ordinary(text) for text in texts] == expected
    assert encoding.encode_ordinary_batch(texts, threads=threads) == expected


@pytest.mark.parametrize("pattern", [QWEN_PATTERN, LLAMA3_PATTERN])
def test_native_pretokenizer_uses_runtime_unicode_properties(pattern):
    # Cyrillic U+1C89 became a letter in Unicode 16. Kawi U+11F50
    # became a decimal digit in Unicode 15.
    # U+3C88 collides with U+1C89 in the bounded property cache.
    fragments = [
        "a\u1c89",
        "7\U00011f50!",
        "a\u3c88",
        "'\u017f",
        "plainASCIIword中Go!",
        "HELLOWorld𝟙tail",
        "ABC_δXYZñ",
    ]
    ranks = {bytes([value]): value for value in range(256)}
    for fragment in fragments:
        raw = fragment.encode()
        for start in range(len(raw)):
            for end in range(start + 2, len(raw) + 1):
                ranks.setdefault(raw[start:end], len(ranks))

    encoding = Encoding(
        "runtime-unicode", pat_str=pattern, mergeable_ranks=ranks, special_tokens={}
    )
    fallback = Encoding(
        "runtime-unicode-fallback",
        pat_str=pattern,
        mergeable_ranks=ranks,
        special_tokens={},
        engine_config=EngineConfig(jit=False),
    )
    # Include a large input so the native batch can build its split segments.
    texts = fragments + [("a " + " ".join(fragments) + " ") * 8192]
    expected = [fallback.encode_ordinary(text) for text in texts]
    ready = Barrier(len(texts))

    def encode_concurrently(text):
        ready.wait(timeout=10)
        return encoding.encode_ordinary(text)

    with ThreadPoolExecutor(max_workers=len(texts)) as pool:
        assert list(pool.map(encode_concurrently, texts)) == expected
    assert encoding.encode_ordinary_batch(texts, threads=2) == expected


@pytest.mark.parametrize("pattern", [QWEN_PATTERN, LLAMA3_PATTERN])
def test_fast_pretokenizer_matches_pcre(pattern):
    ranks = {bytes([value]): value for value in range(256)}
    ranks[b"ab"] = 300
    ranks[b"the"] = 301
    encoding = Encoding(
        "fast-split",
        pat_str=pattern,
        mergeable_ranks=ranks,
        special_tokens={},
    )
    random.seed(11)
    alphabet = (
        "abZ09 '.,!?\n\r\t\"-_()[]{}"
        "\u00e9\u4f60\u017f\u00a0\u3000\U0001d56c\U0001f600\u0648\u0301"
    )
    texts = [
        "",
        "a",
        "a  b",
        "a   b",
        "a  (",
        "  ",
        "   \n  ",
        "\n\n  x",
        "!!\n\n",
        "1234",
        "'s 'S '\u017f 're 'll",
        "\u4f60\u597d world",
    ]
    for _ in range(400):
        length = random.randint(0, 40)
        texts.append("".join(random.choice(alphabet) for _ in range(length)))
    for text in texts:
        expected = _reference_encode(text, pattern, ranks)
        assert encoding.encode_ordinary(text) == expected, text


def test_native_long_piece_with_late_or_no_merge_candidates():
    encoding = Encoding(
        "sparse-merge",
        pat_str=r"\S+",
        mergeable_ranks={b"a": 0, b"z": 1, b"zz": 2, b"zzz": 3},
        special_tokens={},
    )
    encoder = encoding._native_encoder
    if encoder is None:
        pytest.skip("native engine unavailable")

    prefix = b"a" * 65536
    assert encoder.encode_single_piece(prefix) == [0] * len(prefix)
    assert encoder.encode_single_piece(prefix + b"zzz") == [0] * len(prefix) + [3]
    with pytest.raises(KeyError) as error:
        encoder.encode_single_piece(prefix + b"x")
    assert error.value.args == (b"x",)
