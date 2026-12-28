# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise the ABI v3 SentencePiece entries from a real CPython extension.

The probe is compiled against ``tokenicer/include/tokenicer_abi.h`` and takes
the table from the ``tokenicer.abi()`` capsule. Its results must equal the
Python ``SentencePieceProcessor`` for the same ``tokenizer.model``.
"""

from __future__ import annotations

import random
import shutil
import struct
import subprocess
import sys
import sysconfig
import textwrap
from array import array
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from string import hexdigits
from threading import Barrier

import pytest

import tokenicer
from tokenicer.engines import EngineConfig
from tokenicer.engines._jit import native
from tokenicer.engines.sentencepiece import SentencePieceProcessor
from tokenicer.engines.sentencepiece_model_pb2 import (
    BYTE,
    NORMAL,
    UNKNOWN,
    USER_DEFINED,
    ModelProto,
)


_BACKEND = native(EngineConfig())
pytestmark = pytest.mark.skipif(
    _BACKEND is None or _BACKEND.abi_version() < 3, reason="native tokenizer engine is unavailable"
)

_PROBE = textwrap.dedent(
    r"""
    #define PY_SSIZE_T_CLEAN
    #include <Python.h>
    #include <stdlib.h>
    #include <string.h>
    #include "tokenicer_abi.h"

    static const TokenicerApi *get_api(PyObject *capsule) {
        const TokenicerApi *api =
            (const TokenicerApi *)PyCapsule_GetPointer(capsule, TOKENICER_ABI_CAPSULE);
        if (api != NULL && api->version != TOKENICER_ABI_VERSION) {
            PyErr_SetString(PyExc_RuntimeError, "unexpected ABI version");
            return NULL;
        }
        return api;
    }

    static void destroy_processor(PyObject *handle) {
        PyObject *capsule = (PyObject *)PyCapsule_GetContext(handle);
        const TokenicerApi *api =
            (const TokenicerApi *)PyCapsule_GetPointer(capsule, TOKENICER_ABI_CAPSULE);
        api->sp_destroy(PyCapsule_GetPointer(handle, "tokenicer.test_sp"));
        Py_DECREF(capsule);
    }

    /* create(capsule, pieces, offsets, types, scores, model_type, unk_id,
     *        flags, unk_surface, charsmap, normalizer_flags,
     *        denormalizer_charsmap, denormalizer_flags) */
    static PyObject *probe_create(PyObject *self, PyObject *args) {
        PyObject *capsule;
        Py_buffer pieces, offsets, types, scores, surface, charsmap, dcharsmap;
        int model_type, unk_id;
        unsigned int flags, nflags, dflags;
        tokenicer_sentencepiece_spec spec;
        tokenicer_sentencepiece *processor;
        const TokenicerApi *api;
        char error[256] = "";
        PyObject *handle;

        (void)self;
        if (!PyArg_ParseTuple(args, "Oy*y*y*y*iiIy*y*Iy*I", &capsule, &pieces,
                              &offsets, &types, &scores, &model_type, &unk_id,
                              &flags, &surface, &charsmap, &nflags, &dcharsmap,
                              &dflags)) {
            return NULL;
        }
        api = get_api(capsule);
        memset(&spec, 0, sizeof(spec));
        spec.struct_size = sizeof(spec);
        spec.pieces = pieces.buf;
        spec.pieces_length = (size_t)pieces.len;
        spec.piece_offsets = offsets.buf;
        spec.piece_count = (uint32_t)(offsets.len / 4 - 1);
        spec.piece_types = types.buf;
        spec.piece_scores = scores.buf;
        spec.model_type = model_type;
        spec.unk_id = unk_id;
        spec.flags = flags;
        spec.unk_surface = surface.buf;
        spec.unk_surface_length = (size_t)surface.len;
        spec.charsmap = charsmap.buf;
        spec.charsmap_length = (size_t)charsmap.len;
        spec.normalizer_flags = nflags;
        spec.denormalizer_charsmap = dcharsmap.buf;
        spec.denormalizer_charsmap_length = (size_t)dcharsmap.len;
        spec.denormalizer_flags = dflags;
        processor = api == NULL ? NULL : api->sp_create(&spec, error, sizeof(error));
        PyBuffer_Release(&pieces);
        PyBuffer_Release(&offsets);
        PyBuffer_Release(&types);
        PyBuffer_Release(&scores);
        PyBuffer_Release(&surface);
        PyBuffer_Release(&charsmap);
        PyBuffer_Release(&dcharsmap);
        if (api == NULL) {
            return NULL;
        }
        if (processor == NULL) {
            PyErr_SetString(PyExc_ValueError, error);
            return NULL;
        }
        handle = PyCapsule_New(processor, "tokenicer.test_sp", NULL);
        if (handle == NULL || PyCapsule_SetContext(handle, capsule) < 0 ||
            PyCapsule_SetDestructor(handle, destroy_processor) < 0) {
            Py_XDECREF(handle);
            api->sp_destroy(processor);
            return NULL;
        }
        Py_INCREF(capsule);
        return handle;
    }

    static int unpack(PyObject *handle, const TokenicerApi **api,
                      tokenicer_sentencepiece **processor) {
        *processor = PyCapsule_GetPointer(handle, "tokenicer.test_sp");
        if (*processor == NULL) {
            return -1;
        }
        *api = get_api(PyCapsule_GetContext(handle));
        return *api == NULL ? -1 : 0;
    }

    /* Run a capacity-protocol call: probe with zero capacity, then fill. */
    typedef int (*fill_fn)(const TokenicerApi *, const tokenicer_sentencepiece *,
                           const void *, size_t, uint8_t *, size_t, size_t *);

    static int fill_normalize(const TokenicerApi *api, const tokenicer_sentencepiece *p,
                              const void *in, size_t n, uint8_t *b, size_t c, size_t *o) {
        return api->sp_normalize(p, (const uint8_t *)in, n, b, c, o);
    }

    static int fill_decode(const TokenicerApi *api, const tokenicer_sentencepiece *p,
                           const void *in, size_t n, uint8_t *b, size_t c, size_t *o) {
        return api->sp_decode(p, (const uint32_t *)in, n, b, c, o);
    }

    static PyObject *run_fill(PyObject *handle, fill_fn fill, const void *input,
                              size_t count) {
        const TokenicerApi *api;
        tokenicer_sentencepiece *processor;
        size_t needed = 0, written = 0;
        uint8_t *buffer;
        int first, second = 0;
        PyObject *result;

        if (unpack(handle, &api, &processor) < 0) {
            return NULL;
        }
        Py_BEGIN_ALLOW_THREADS
        first = fill(api, processor, input, count, NULL, 0, &needed);
        Py_END_ALLOW_THREADS
        if (first != 0 && first != -3) {
            return Py_BuildValue("(iy#)", first, "", (Py_ssize_t)0);
        }
        buffer = (uint8_t *)malloc(needed ? needed : 1);
        if (buffer == NULL) {
            return PyErr_NoMemory();
        }
        if (needed) {
            /* One byte short must ask for more again. */
            size_t again = 0;
            if (fill(api, processor, input, count, buffer, needed - 1, &again) != -3 ||
                again != needed) {
                free(buffer);
                PyErr_SetString(PyExc_AssertionError, "short buffer did not report its size");
                return NULL;
            }
        }
        Py_BEGIN_ALLOW_THREADS
        second = fill(api, processor, input, count, buffer, needed, &written);
        Py_END_ALLOW_THREADS
        result = Py_BuildValue("(iy#)", second, (const char *)buffer, (Py_ssize_t)written);
        free(buffer);
        return result;
    }

    static PyObject *probe_normalize(PyObject *self, PyObject *args) {
        PyObject *handle;
        Py_buffer text;
        PyObject *result;
        (void)self;
        if (!PyArg_ParseTuple(args, "Oy*", &handle, &text)) {
            return NULL;
        }
        result = run_fill(handle, fill_normalize, text.len ? text.buf : NULL, (size_t)text.len);
        PyBuffer_Release(&text);
        return result;
    }

    static PyObject *probe_decode(PyObject *self, PyObject *args) {
        PyObject *handle;
        Py_buffer ids;
        PyObject *result;
        (void)self;
        if (!PyArg_ParseTuple(args, "Oy*", &handle, &ids)) {
            return NULL;
        }
        result = run_fill(handle, fill_decode, ids.len ? ids.buf : NULL, (size_t)ids.len / 4);
        PyBuffer_Release(&ids);
        return result;
    }

    static PyObject *ids_list(const tokenicer_buffer *buffer) {
        PyObject *list = PyList_New((Py_ssize_t)buffer->length);
        size_t i;
        for (i = 0; list != NULL && i < buffer->length; i++) {
            PyList_SET_ITEM(list, (Py_ssize_t)i,
                            PyLong_FromUnsignedLong((unsigned long)buffer->ids[i]));
        }
        return list;
    }

    /* encode(handle, text) -> (rc, ids); appends after a sentinel id. */
    static PyObject *probe_encode(PyObject *self, PyObject *args) {
        PyObject *handle;
        Py_buffer text;
        const TokenicerApi *api;
        tokenicer_sentencepiece *processor;
        tokenicer_buffer out = {0};
        uint32_t *initial;
        int rc;
        PyObject *result;

        (void)self;
        if (!PyArg_ParseTuple(args, "Oy*", &handle, &text)) {
            return NULL;
        }
        if (unpack(handle, &api, &processor) < 0) {
            PyBuffer_Release(&text);
            return NULL;
        }
        initial = (uint32_t *)malloc(sizeof(uint32_t));
        if (initial == NULL) {
            PyBuffer_Release(&text);
            return PyErr_NoMemory();
        }
        initial[0] = 4242;
        out.ids = initial;
        out.length = 1;
        out.capacity = 1;
        Py_BEGIN_ALLOW_THREADS
        rc = api->sp_encode(processor, text.len ? text.buf : NULL, (size_t)text.len, &out);
        Py_END_ALLOW_THREADS
        PyBuffer_Release(&text);
        if (out.length == 0 || out.ids[0] != 4242 || (rc != 0 && out.length != 1)) {
            api->buffer_free(&out);
            PyErr_SetString(PyExc_AssertionError, "sp_encode changed the caller prefix");
            return NULL;
        }
        out.ids++;
        out.length--;
        result = ids_list(&out);
        out.ids--;
        out.length++;
        api->buffer_free(&out);
        return result == NULL ? NULL : Py_BuildValue("(iN)", rc, result);
    }

    /* segment(handle, normalized) -> (rc, ids, ends) */
    static PyObject *probe_segment(PyObject *self, PyObject *args) {
        PyObject *handle;
        Py_buffer text;
        const TokenicerApi *api;
        tokenicer_sentencepiece *processor;
        tokenicer_buffer ids = {0}, ends = {0};
        int rc;
        PyObject *a, *b;

        (void)self;
        if (!PyArg_ParseTuple(args, "Oy*", &handle, &text)) {
            return NULL;
        }
        if (unpack(handle, &api, &processor) < 0) {
            PyBuffer_Release(&text);
            return NULL;
        }
        Py_BEGIN_ALLOW_THREADS
        rc = api->sp_segment(processor, text.len ? text.buf : NULL, (size_t)text.len, &ids, &ends);
        Py_END_ALLOW_THREADS
        PyBuffer_Release(&text);
        a = ids_list(&ids);
        b = ids_list(&ends);
        api->buffer_free(&ids);
        api->buffer_free(&ends);
        if (a == NULL || b == NULL) {
            Py_XDECREF(a);
            Py_XDECREF(b);
            return NULL;
        }
        return Py_BuildValue("(iNN)", rc, a, b);
    }

    static PyObject *probe_misuse(PyObject *self, PyObject *args) {
        PyObject *handle;
        const TokenicerApi *api;
        tokenicer_sentencepiece *processor;
        tokenicer_sentencepiece_spec spec;
        tokenicer_buffer out = {0};
        tokenicer_buffer bad = {NULL, 0, 4};
        size_t length = 0;
        uint8_t byte = 0;
        uint32_t id = 0;
        char error[64] = "";
        int null_spec, short_spec, bad_type;

        (void)self;
        if (!PyArg_ParseTuple(args, "O", &handle) || unpack(handle, &api, &processor) < 0) {
            return NULL;
        }
        null_spec = api->sp_create(NULL, error, sizeof(error)) == NULL;
        memset(&spec, 0, sizeof(spec));
        spec.struct_size = sizeof(spec) - 1;
        short_spec = api->sp_create(&spec, error, sizeof(error)) == NULL;
        spec.struct_size = sizeof(spec);
        spec.model_type = 9;
        bad_type = api->sp_create(&spec, error, sizeof(error)) == NULL;
        api->sp_destroy(NULL);
        return Py_BuildValue(
            "(iiiiiiiiiiiiis)", null_spec, short_spec, bad_type,
            api->sp_normalize(NULL, &byte, 1, &byte, 1, &length),
            api->sp_normalize(processor, NULL, 1, &byte, 1, &length),
            api->sp_normalize(processor, &byte, 1, NULL, 1, &length),
            api->sp_normalize(processor, &byte, 1, &byte, 1, NULL),
            api->sp_encode(NULL, &byte, 1, &out),
            api->sp_encode(processor, &byte, 1, NULL),
            api->sp_encode(processor, &byte, 1, &bad),
            api->sp_segment(processor, &byte, 1, &out, &out),
            api->sp_decode(NULL, &id, 1, &byte, 1, &length),
            api->sp_decode(processor, NULL, 1, &byte, 1, &length),
            error);
    }

    static PyMethodDef methods[] = {
        {"create", probe_create, METH_VARARGS, NULL},
        {"normalize", probe_normalize, METH_VARARGS, NULL},
        {"encode", probe_encode, METH_VARARGS, NULL},
        {"segment", probe_segment, METH_VARARGS, NULL},
        {"decode", probe_decode, METH_VARARGS, NULL},
        {"misuse", probe_misuse, METH_VARARGS, NULL},
        {NULL, NULL, 0, NULL},
    };

    static PyModuleDef_Slot slots[] = {
    #if PY_VERSION_HEX >= 0x030D0000
        {Py_mod_gil, Py_MOD_GIL_NOT_USED},
    #endif
        {0, NULL},
    };

    static struct PyModuleDef module = {
        PyModuleDef_HEAD_INIT, "_tokenicer_sp_probe", NULL, 0, methods, slots,
    };

    PyMODINIT_FUNC PyInit__tokenicer_sp_probe(void) {
        return PyModuleDef_Init(&module);
    }
    """
)


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("no C compiler")
    include = Path(__file__).resolve().parent.parent / "tokenicer" / "include"
    build = tmp_path_factory.mktemp("sp_abi")
    source = build / "_tokenicer_sp_probe.c"
    source.write_text(_PROBE)
    target = build / ("_tokenicer_sp_probe" + sysconfig.get_config_var("EXT_SUFFIX"))
    command = [compiler, "-O2", "-fPIC", "-shared", "-Wall", "-I", sysconfig.get_paths()["include"]]
    command += ["-I", str(include), str(source), "-o", str(target)]
    if sys.platform == "darwin":
        command.extend(["-undefined", "dynamic_lookup"])
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    sys.path.insert(0, str(build))
    try:
        import _tokenicer_sp_probe

        yield _tokenicer_sp_probe
    finally:
        sys.path.remove(str(build))
        sys.modules.pop("_tokenicer_sp_probe", None)


def _spec(raw: bytes):
    """ABI arguments for a serialized ModelProto."""
    proto = ModelProto.FromString(raw)
    pieces = [piece.piece.encode() for piece in proto.pieces]
    offsets = array("I", [0])
    for piece in pieces:
        offsets.append(offsets[-1] + len(piece))
    trainer = proto.trainer_spec
    spec = proto.normalizer_spec
    denormalizer = proto.denormalizer_spec
    flags = (1 if trainer.byte_fallback else 0) | (2 if trainer.treat_whitespace_as_suffix else 0)

    def normalizer_flags(item):
        return (
            (1 if item.add_dummy_prefix else 0)
            | (2 if item.remove_extra_whitespaces else 0)
            | (4 if item.escape_whitespaces else 0)
        )

    return (
        b"".join(pieces),
        offsets.tobytes(),
        bytes(piece.type for piece in proto.pieces),
        array("f", [piece.score for piece in proto.pieces]).tobytes(),
        trainer.model_type,
        trainer.unk_id,
        flags,
        trainer.unk_surface.encode(),
        spec.precompiled_charsmap,
        normalizer_flags(spec),
        denormalizer.precompiled_charsmap,
        normalizer_flags(denormalizer),
    )


def _plain_byte_piece(vocab, piece_id):
    if vocab.types[piece_id] != BYTE or piece_id in vocab.byte_values:
        return True
    name = vocab.pieces[piece_id].piece
    digits = name[3:5]
    return name[:5].isascii() and len(name) >= 4 and all(char in hexdigits for char in digits)


def _models():
    from tests.test_sentencepiece_native import _load_outcomes, _random_model

    rng = random.Random(2026)
    models = []
    while len(models) < 40:
        raw = _random_model(rng, 1 + len(models) % 2)
        loaded = _load_outcomes(raw)
        if loaded is not None and loaded[1]._model.unk_id >= 0:
            models.append((raw, loaded[1]))
    return models


def test_abi_sentencepiece_matches_python_processor(probe):
    rng = random.Random(9)
    for raw, python_sp in _models():
        handle = probe.create(tokenicer.abi(), *_spec(raw))
        model = python_sp._model
        size = python_sp.GetPieceSize()
        for _ in range(25):
            from tests.test_sentencepiece_native import _random_text

            text = _random_text(rng, limit=40)
            data = text.encode()
            normalized = model.normalizer.normalize(text)
            assert probe.normalize(handle, data) == (0, normalized)
            ids = python_sp.encode(text)
            if any(i < 0 for i in ids):
                assert probe.encode(handle, data) == (-2, [])
                continue
            assert probe.encode(handle, data) == (0, ids)
            pieces = model.encoder.encode(normalized)
            rc, piece_ids, ends = probe.segment(handle, normalized)
            assert rc == 0
            assert piece_ids == [piece_id for _, piece_id in pieces]
            assert ends == [sum(len(piece) for piece, _ in pieces[: i + 1]) for i in range(len(pieces))]
            assert probe.decode(handle, array("I", ids).tobytes()) == (0, python_sp.decode(ids).encode())
            random_ids = [rng.randrange(size) for _ in range(rng.randrange(1, 10))]
            try:
                expected = (0, python_sp.decode(random_ids).encode())
            except (RuntimeError, ValueError):
                expected = (-2, b"")
            if not all(_plain_byte_piece(model.vocab, i) for i in random_ids):
                # The ABI decodes only ASCII hex byte names (documented).
                expected = (-2, b"")
            assert probe.decode(handle, array("I", random_ids).tobytes()) == expected
        assert probe.decode(handle, array("I", [size]).tobytes()) == (-2, b"")


def test_abi_sentencepiece_release_model(probe):
    pytest.importorskip("datashoal")
    from benchmarks.engine_corpus import corpus_rows, model_path

    for name in ("t5", "llama"):
        try:
            path = model_path(name, None)
        except Exception as error:  # noqa: BLE001 - offline runs skip
            pytest.skip(f"{name} vocabulary unavailable: {error}")
        raw = Path(path).read_bytes()
        handle = probe.create(tokenicer.abi(), *_spec(raw))
        python_sp = SentencePieceProcessor(model_file=path)
        for _, text in corpus_rows()[:200]:
            ids = python_sp.encode(text)
            assert probe.encode(handle, text.encode()) == (0, ids)
            assert probe.decode(handle, array("I", ids).tobytes()) == (0, python_sp.decode(ids).encode())


def test_abi_sentencepiece_character_model(probe):
    proto = ModelProto()
    proto.trainer_spec.model_type = 4
    proto.pieces.add(piece="<unk>", type=UNKNOWN)
    proto.pieces.add(piece="▁", type=NORMAL)
    proto.pieces.add(piece="a", type=NORMAL)
    proto.pieces.add(piece="aa", type=NORMAL)
    proto.pieces.add(piece="é", type=NORMAL)
    proto.pieces.add(piece="<u>", type=USER_DEFINED)
    proto.pieces.add(piece="<u>v", type=USER_DEFINED)
    raw = proto.SerializeToString()
    handle = probe.create(tokenicer.abi(), *_spec(raw))
    # CHAR reads a scalar or the longest user-defined symbol. It does not merge aa.
    text = "aaé<u>v🦔🦃<u>".encode()
    ids = [1, 2, 2, 4, 6, 0, 5]
    assert probe.encode(handle, text) == (0, ids)
    sp = SentencePieceProcessor(model_proto=raw)
    assert probe.decode(handle, array("I", ids).tobytes()) == (
        0,
        sp.decode(ids).encode(),
    )


def test_abi_sentencepiece_reports_errors(probe):
    proto = ModelProto()
    proto.trainer_spec.model_type = 2
    proto.pieces.add(piece="<unk>", score=0.0, type=UNKNOWN)
    proto.pieces.add(piece="a", score=-1.0, type=NORMAL)
    raw = proto.SerializeToString()
    handle = probe.create(tokenicer.abi(), *_spec(raw))
    misuse = probe.misuse(handle)
    assert misuse[:3] == (1, 1, 1)
    assert misuse[3:-1] == (-1,) * 10
    assert "model type" in misuse[-1]
    # An empty user-defined piece is rejected like the Python loader's IndexError.
    proto.pieces.add(piece="", score=0.0, type=USER_DEFINED)
    with pytest.raises(ValueError, match="non-empty"):
        probe.create(tokenicer.abi(), *_spec(proto.SerializeToString()))
    # A model without an unknown id cannot hand back an id for "z".
    proto = ModelProto()
    proto.trainer_spec.model_type = 1
    proto.trainer_spec.unk_id = -1
    proto.pieces.add(piece="a", score=-1.0, type=NORMAL)
    handle = probe.create(tokenicer.abi(), *_spec(proto.SerializeToString()))
    assert probe.encode(handle, b"z") == (-2, [])
    assert probe.segment(handle, b"z") == (-2, [], [])
    # A charsmap that indexes past its trie is -4, never a read out of bounds.
    proto = ModelProto()
    proto.trainer_spec.model_type = 2
    proto.pieces.add(piece="<unk>", score=0.0, type=UNKNOWN)
    proto.normalizer_spec.precompiled_charsmap = struct.pack("<II", 4, 0xFFFFFC00)
    handle = probe.create(tokenicer.abi(), *_spec(proto.SerializeToString()))
    assert probe.normalize(handle, b"ab") == (-4, b"")
    assert probe.encode(handle, b"ab") == (-4, [])


def test_abi_sentencepiece_is_thread_safe(probe):
    raw, python_sp = _models()[3]
    handle = probe.create(tokenicer.abi(), *_spec(raw))
    texts = ["a b c ▁x", "你好 é", "ab" * 300, "", "  x  "]
    expected = [
        (
            probe.normalize(handle, text.encode()),
            probe.encode(handle, text.encode()),
            probe.segment(handle, python_sp._model.normalizer.normalize(text)),
        )
        for text in texts
    ]
    ids = [result[1][1] for result in expected]
    decoded = [probe.decode(handle, array("I", row).tobytes()) for row in ids]
    ready = Barrier(8)

    def run(_):
        ready.wait(timeout=10)
        rows = []
        for _ in range(20):
            rows.append(
                (
                    [
                        (
                            probe.normalize(handle, text.encode()),
                            probe.encode(handle, text.encode()),
                            probe.segment(handle, python_sp._model.normalizer.normalize(text)),
                        )
                        for text in texts
                    ],
                    [probe.decode(handle, array("I", row).tobytes()) for row in ids],
                )
            )
        return rows

    with ThreadPoolExecutor(8) as pool:
        for rows in pool.map(run, range(8)):
            assert rows == [(expected, decoded)] * 20
