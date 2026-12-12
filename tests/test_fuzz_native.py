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


_SP_DRIVER = r"""
#define PY_SSIZE_T_CLEAN
#define TOKENICER_FUZZ_NO_ENTRY
#include <Python.h>
#include "fuzz_sentencepiece.c"

static PyObject *driver_init(PyObject *self, PyObject *capsule) {
    const TokenicerApi *api;
    (void)self;
    api = (const TokenicerApi *)PyCapsule_GetPointer(capsule, TOKENICER_ABI_CAPSULE);
    if (api == NULL) {
        return NULL;
    }
    return PyBool_FromLong(tokenicer_fuzz_sp_init(api));
}

static PyObject *driver_run(PyObject *self, PyObject *arg) {
    Py_buffer data;
    (void)self;
    if (PyObject_GetBuffer(arg, &data, PyBUF_SIMPLE) < 0) {
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    tokenicer_fuzz_sp_one((const uint8_t *)data.buf, (size_t)data.len);
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&data);
    Py_RETURN_NONE;
}

static PyObject *driver_counts(PyObject *self, PyObject *unused) {
    (void)self;
    (void)unused;
    return Py_BuildValue("nn", (Py_ssize_t)tokenicer_fuzz_sp_built,
                         (Py_ssize_t)tokenicer_fuzz_sp_encoded);
}

static PyMethodDef methods[] = {
    {"init", driver_init, METH_O, NULL},
    {"run", driver_run, METH_O, NULL},
    {"counts", driver_counts, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL},
};

static PyModuleDef_Slot slots[] = {
#ifdef Py_mod_gil
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL},
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_tokenicer_sp_fuzz", NULL, 0, methods, slots,
};

PyMODINIT_FUNC PyInit__tokenicer_sp_fuzz(void) { return PyModuleDef_Init(&module); }
"""


@pytest.fixture(scope="module")
def sp_fuzz(tmp_path_factory):
    """``tests/fuzz/fuzz_sentencepiece.c`` behind a small CPython driver."""
    import shutil
    import subprocess
    import sys
    import sysconfig
    from pathlib import Path

    import tokenicer

    backend = native(EngineConfig())
    if backend.abi_version() < 3:
        pytest.skip("native engine predates the SentencePiece ABI")
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("no C compiler")
    root = Path(__file__).resolve().parent
    build = tmp_path_factory.mktemp("sp_fuzz")
    source = build / "_tokenicer_sp_fuzz.c"
    source.write_text(_SP_DRIVER)
    target = build / ("_tokenicer_sp_fuzz" + sysconfig.get_config_var("EXT_SUFFIX"))
    command = [compiler, "-O1", "-g", "-fPIC", "-shared", "-Wall", "-I", sysconfig.get_paths()["include"]]
    command += ["-I", str(root.parent / "tokenicer" / "include"), "-I", str(root / "fuzz")]
    command += [str(source), "-o", str(target)]
    if sys.platform == "darwin":
        command.extend(["-undefined", "dynamic_lookup"])
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    sys.path.insert(0, str(build))
    try:
        import _tokenicer_sp_fuzz

        assert _tokenicer_sp_fuzz.init(tokenicer.abi())
        yield _tokenicer_sp_fuzz
    finally:
        sys.path.remove(str(build))
        sys.modules.pop("_tokenicer_sp_fuzz", None)


def _sp_texts(rng: random.Random):
    yield b""
    yield "A　ABﬁx  a".encode()
    yield b"\xe2\x96"  # truncated U+2581
    yield b"\xff\xfe\xc0\x80\xed\xa0\x80"  # invalid and surrogate UTF-8
    yield ("ab" * 5000).encode()
    yield (" " * 4096).encode()
    for _ in range(40):
        yield _random_text(rng, 256).encode()
        yield rng.randbytes(rng.randrange(0, 256))


def _coverage(sp_fuzz, run):
    built, encoded = sp_fuzz.counts()
    calls = run()
    after_built, after_encoded = sp_fuzz.counts()
    return calls, after_built - built, after_encoded - encoded


def test_fuzz_sentencepiece_abi_valid_charsmap(sp_fuzz):
    calls, built, encoded = _coverage(sp_fuzz, lambda: _run_valid_charsmap(sp_fuzz))
    # Most flips leave a usable trie; the rest must fail cleanly.
    assert built == calls and encoded > calls // 2, (calls, built, encoded)


def _run_valid_charsmap(sp_fuzz):
    calls = 0
    rng = random.Random(23)
    texts = list(_sp_texts(rng))
    for mode in range(128):
        mode &= ~8  # the built-in charsmap, flipped at a chosen byte
        for text in texts[:: 1 + mode % 7]:
            flip = rng.randrange(0, 0x10000)
            sp_fuzz.run(bytes([mode | (rng.random() < 0.3) << 7]) + flip.to_bytes(2, "little") + text)
            calls += 1
    return calls


def test_fuzz_sentencepiece_abi_untrusted_charsmap(sp_fuzz):
    calls, built, encoded = _coverage(sp_fuzz, lambda: _run_untrusted_charsmap(sp_fuzz))
    assert built > calls // 4 and encoded > 0, (calls, built, encoded)


def _run_untrusted_charsmap(sp_fuzz):
    import struct

    from test_sentencepiece_native import darts

    rng = random.Random(29)
    texts = list(_sp_texts(rng))
    charsmaps = [b"", b"\x00", b"\x04\x00\x00\x00", b"\xff\xff\xff\xff" + bytes(8)]
    for _ in range(30):
        mapping = {
            _random_text(rng, 4).encode(): _random_text(rng, 4).encode() for _ in range(rng.randrange(1, 6))
        }
        mapping.pop(b"", None)
        if mapping:
            charsmaps.append(darts(mapping))
    for charsmap in list(charsmaps):
        for _ in range(4):
            mutated = bytearray(charsmap or b"\0")
            mutated[rng.randrange(len(mutated))] ^= 1 << rng.randrange(8)
            charsmaps.append(bytes(mutated))
        charsmaps.append(charsmap[: rng.randrange(len(charsmap) + 1)])
    # A units table that claims more bytes than the blob holds.
    charsmaps.append(struct.pack("<I", 1 << 20) + bytes(64))
    calls = 0
    for index, charsmap in enumerate(charsmaps):
        mode = 8 | (index & 0xF7)
        for text in texts[:: 1 + index % 11]:
            sp_fuzz.run(bytes([mode]) + len(charsmap).to_bytes(2, "little") + charsmap + text)
            calls += 1
    return calls


def test_fuzz_sentencepiece_abi_random_inputs(sp_fuzz):
    rng = random.Random(31)
    for _ in range(3000):
        sp_fuzz.run(rng.randbytes(rng.randrange(0, 600)))
