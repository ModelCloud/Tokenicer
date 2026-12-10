# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic fuzz coverage for the native engine's memory-safety edges.

These tests feed adversarial input to every native entry point.  They are not
a substitute for the libFuzzer harness in ``tests/fuzz/``, but they run on
every CI job and catch the failure modes that matter here: truncated UTF-8,
oversized pieces, out-of-range ids, zero-length batches, and inputs that make
a regex engine backtrack.
"""

from __future__ import annotations

import random

import pcre
import pytest

from tokenicer.engines import Encoding, EngineConfig, RuntimeConfig
from tokenicer.engines._jit import native

pytestmark = pytest.mark.skipif(
    native(EngineConfig()) is None, reason="native tokenizer engine is unavailable"
)

_ALPHABET = (
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789"
    " \t\n\r"
    ".,;:!?'\"-_()[]{}"
    "\u00e9\u00fc\u00f1\u4f60\u597d\u3042\u30a2\uac00"
    "\U0001f600\U0001f4a9\u0301\u200d\u200b\u202e"
)


def _encoding() -> Encoding:
    ranks = {bytes([value]): value for value in range(256)}
    ranks.update({b"ab": 256, b"abc": 257, b"  ": 258})
    return Encoding(
        "fuzz",
        pat_str=r"\p{L}+|\p{N}+|\s+|[^\s\p{L}\p{N}]+",
        mergeable_ranks=ranks,
        special_tokens={"<|endoftext|>": 259},
        runtime=RuntimeConfig(threads=1),
    )


def _random_text(rng: random.Random, limit: int = 512) -> str:
    length = rng.randrange(0, limit)
    return "".join(rng.choice(_ALPHABET) for _ in range(length))


def test_fuzz_random_unicode_matches_reference():
    encoding = _encoding()
    rng = random.Random(20260101)
    for _ in range(300):
        text = _random_text(rng)
        ids = encoding.encode_ordinary(text)
        assert encoding.decode(ids) == text


def test_fuzz_truncated_and_invalid_utf8_pieces():
    encoding = _encoding()
    encoder = encoding._native_encoder
    samples = [
        b"\xf0\x9f\x98",  # truncated 4-byte sequence
        b"\xe4\xbd",  # truncated 3-byte sequence
        b"\xc3",  # truncated 2-byte sequence
        b"\x80\x80",  # stray continuation bytes
        b"\xed\xa0\x80",  # UTF-16 surrogate encoding
        b"\xff\xfe\xfd",
        b"",
    ]
    for piece in samples:
        try:
            encoder.encode_single_piece(piece)
        except KeyError:
            pass  # absent span is the documented failure


def test_fuzz_long_single_piece():
    encoding = _encoding()
    encoder = encoding._native_encoder
    rng = random.Random(7)
    for length in (1, 2, 3, 63, 64, 65, 4096, 65536):
        piece = bytes(rng.randrange(256) for _ in range(length))
        try:
            encoder.encode_single_piece(piece)
        except KeyError:
            pass


def test_fuzz_decode_out_of_range_ids():
    encoding = _encoding()
    encoder = encoding._native_encoder
    rng = random.Random(11)
    for _ in range(200):
        ids = [rng.randrange(0, 1 << 32) for _ in range(rng.randrange(0, 64))]
        try:
            encoder.decode_bytes(ids)
        except KeyError:
            pass


def test_fuzz_zero_length_and_mixed_batches():
    encoding = _encoding()
    rng = random.Random(13)
    for _ in range(50):
        texts = [_random_text(rng, 64) for _ in range(rng.randrange(0, 20))]
        texts += ["", "", "\x00\x00"]
        rng.shuffle(texts)
        batch = encoding.encode_ordinary_batch(texts)
        assert batch == [encoding.encode_ordinary(text) for text in texts]


def test_fuzz_adversarial_regex_subject():
    # Nested quantifiers are the classic backtracking trap; the engine must
    # either finish or fall back to PCRE2 without corrupting memory.
    encoding = Encoding(
        "adversarial",
        pat_str=r"(a+)+b|\p{L}+",
        mergeable_ranks={bytes([value]): value for value in range(256)},
        special_tokens={},
        runtime=RuntimeConfig(threads=1),
    )
    text = "a" * 20000
    try:
        ids = encoding.encode_ordinary(text)
    except (MemoryError, KeyError):
        # PCRE2's match limit is a clean error, not a crash.
        return
    assert encoding.decode(ids) == text


def test_fuzz_special_token_spellings():
    encoding = _encoding()
    rng = random.Random(17)
    for _ in range(50):
        text = _random_text(rng) + "<|endoftext|>" + _random_text(rng)
        assert encoding.encode(text, allowed_special="all")
        with pytest.raises(ValueError):
            encoding.encode(text)
