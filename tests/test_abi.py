# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise the published C ABI from a real CPython extension.

The probe is compiled against ``tokenicer/include/tokenicer_abi.h`` and gets
the API table from the ``tokenicer.abi()`` capsule, which is exactly how a
third-party extension is expected to consume it.
"""

from __future__ import annotations

import array
import os
import shutil
import subprocess
import sys
import sysconfig
import textwrap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pcre
import pytest

import tokenicer
from tokenicer.engines import Encoding, EngineConfig
from tokenicer.engines._jit import native


pytestmark = pytest.mark.skipif(
    native(EngineConfig()) is None, reason="native tokenizer engine is unavailable"
)

_PROBE = textwrap.dedent(
    r"""
    #define PY_SSIZE_T_CLEAN
    #include <Python.h>
    #include "tokenicer_abi.h"
    #if defined(__APPLE__)
    #include <malloc/malloc.h>
    #endif

    static int append_ids(PyObject *list, const uint32_t *ids, size_t count) {
        size_t i;
        for (i = 0; i < count; i++) {
            PyObject *value = PyLong_FromUnsignedLong((unsigned long)ids[i]);
            if (value == NULL) {
                return -1;
            }
            if (PyList_Append(list, value) < 0) {
                Py_DECREF(value);
                return -1;
            }
            Py_DECREF(value);
        }
        return 0;
    }

    static const TokenicerApi *get_api(PyObject *capsule) {
        const TokenicerApi *api =
            (const TokenicerApi *)PyCapsule_GetPointer(capsule, TOKENICER_ABI_CAPSULE);
        if (api == NULL) {
            return NULL;
        }
        if (api->version != TOKENICER_ABI_VERSION) {
            PyErr_SetString(PyExc_RuntimeError, "unexpected ABI version");
            return NULL;
        }
        return api;
    }

    static PyObject *probe_roundtrip(PyObject *self, PyObject *args) {
        PyObject *capsule, *pattern_obj, *texts_obj, *seq = NULL;
        PyObject *single = NULL, *batch = NULL, *decoded = NULL, *result = NULL;
        Py_buffer blob, offsets, ranks, ids;
        const char *pattern;
        Py_ssize_t pattern_length;
        const TokenicerApi *api = NULL;
        tokenicer_encoder *encoder = NULL;
        tokenicer_buffer buffer = {0};
        tokenicer_batch flat = {0};
        const uint8_t **texts = NULL;
        size_t *lengths = NULL;
        Py_ssize_t count = 0, index;
        uint32_t vocabulary;
        uint8_t *decode_buffer = NULL;
        size_t decode_capacity = 0;
        char error[256];
        int threads = 0;
        int rc;

        (void)self;
        if (!PyArg_ParseTuple(args, "OOy*y*y*y*Oi", &capsule, &pattern_obj,
                              &blob, &offsets, &ranks, &ids, &texts_obj,
                              &threads)) {
            return NULL;
        }
        pattern = PyUnicode_AsUTF8AndSize(pattern_obj, &pattern_length);
        if (pattern == NULL) {
            goto done;
        }
        if (offsets.len < 8 || offsets.len % 4 != 0) {
            PyErr_SetString(PyExc_ValueError, "bad offsets buffer");
            goto done;
        }
        vocabulary = (uint32_t)(offsets.len / 4) - 1;
        if (ranks.len != (Py_ssize_t)vocabulary * 4 ||
            ids.len != (Py_ssize_t)vocabulary * 4) {
            PyErr_SetString(PyExc_ValueError, "ranks/ids must match offsets");
            goto done;
        }
        api = get_api(capsule);
        if (api == NULL) {
            goto done;
        }
        error[0] = '\0';
        encoder = api->create(pattern, (size_t)pattern_length, blob.buf,
                              (size_t)blob.len, offsets.buf, vocabulary,
                              ranks.buf, ids.buf, error, sizeof(error));
        if (encoder == NULL) {
            PyErr_SetString(PyExc_RuntimeError,
                            error[0] ? error : "create failed");
            goto done;
        }
        seq = PySequence_Fast(texts_obj, "texts must be a sequence");
        if (seq == NULL) {
            goto done;
        }
        count = PySequence_Fast_GET_SIZE(seq);
        texts = (const uint8_t **)calloc((size_t)(count ? count : 1),
                                         sizeof(*texts));
        lengths = (size_t *)calloc((size_t)(count ? count : 1),
                                   sizeof(*lengths));
        if (texts == NULL || lengths == NULL) {
            PyErr_NoMemory();
            goto done;
        }
        for (index = 0; index < count; index++) {
            Py_ssize_t length = 0;
            const char *text = PyUnicode_AsUTF8AndSize(
                PySequence_Fast_GET_ITEM(seq, index), &length);
            if (text == NULL) {
                goto done;
            }
            texts[index] = (const uint8_t *)text;
            lengths[index] = (size_t)length;
        }

        single = PyList_New(count);
        if (single == NULL) {
            goto done;
        }
        for (index = 0; index < count; index++) {
            PyObject *row = PyList_New(0);
            if (row == NULL) {
                goto done;
            }
            buffer.length = 0;
            rc = api->encode(encoder, texts[index], lengths[index], &buffer);
            if (rc != 0) {
                Py_DECREF(row);
                PyErr_Format(PyExc_RuntimeError, "encode failed: %d", rc);
                goto done;
            }
            if (append_ids(row, buffer.ids, buffer.length) != 0) {
                Py_DECREF(row);
                goto done;
            }
            PyList_SET_ITEM(single, index, row);
        }

        Py_BEGIN_ALLOW_THREADS
        rc = api->encode_batch(encoder, count ? texts : NULL,
                               count ? lengths : NULL, (size_t)count, threads,
                               &flat);
        Py_END_ALLOW_THREADS
        if (rc != 0) {
            PyErr_Format(PyExc_RuntimeError, "encode_batch failed: %d", rc);
            goto done;
        }
        if (flat.count != (size_t)count || flat.offsets == NULL ||
            (count == 0 && (flat.offsets[0] != 0 || flat.ids != NULL ||
                            flat.counts != NULL))) {
            PyErr_SetString(PyExc_AssertionError, "invalid batch count or offsets");
            goto done;
        }
        batch = PyList_New(count);
        if (batch == NULL) {
            goto done;
        }
        for (index = 0; index < count; index++) {
            PyObject *row = PyList_New(0);
            if (row == NULL) {
                goto done;
            }
            if (append_ids(row, flat.ids + flat.offsets[index],
                           flat.counts[index]) != 0) {
                Py_DECREF(row);
                goto done;
            }
            PyList_SET_ITEM(batch, index, row);
        }

        decoded = PyList_New(count);
        if (decoded == NULL) {
            goto done;
        }
        for (index = 0; index < count; index++) {
            size_t length = 0;
            PyObject *text;
            for (;;) {
                rc = api->decode(encoder, flat.ids + flat.offsets[index],
                                 flat.counts[index], decode_buffer,
                                 decode_capacity, &length);
                if (rc != -3) {
                    break;
                }
                /* The ABI reports the exact byte length on -3, so grow once. */
                if (length <= decode_capacity) {
                    rc = -1;
                    break;
                }
                {
                    uint8_t *grown = (uint8_t *)realloc(decode_buffer, length);
                    if (grown == NULL) {
                        rc = -1;
                        break;
                    }
                    decode_buffer = grown;
                    decode_capacity = length;
                }
            }
            if (rc != 0) {
                PyErr_Format(PyExc_RuntimeError, "decode failed: %d", rc);
                goto done;
            }
            text = PyUnicode_DecodeUTF8((const char *)decode_buffer,
                                        (Py_ssize_t)length, "replace");
            if (text == NULL) {
                goto done;
            }
            PyList_SET_ITEM(decoded, index, text);
        }

        result = PyTuple_Pack(3, single, batch, decoded);

    done:
        free(texts);
        free(lengths);
        free(decode_buffer);
        if (encoder != NULL && api != NULL) {
            api->destroy(encoder);
        }
        if (seq != NULL) {
            Py_DECREF(seq);
        }
        Py_XDECREF(single);
        Py_XDECREF(batch);
        Py_XDECREF(decoded);
        return result;
    }

    static PyObject *probe_misuse(PyObject *self, PyObject *args) {
        PyObject *capsule, *result;
        const TokenicerApi *api;
        tokenicer_encoder *encoder;
        tokenicer_buffer buffer = {0};
        tokenicer_batch flat = {0};
        uint32_t ids[2] = {0, 0};
        uint32_t offsets[2] = {0, 1};
        uint32_t ranks[1] = {0};
        uint32_t token_ids[1] = {0};
        uint32_t unknown[1] = {999999u};
        uint8_t blob[1] = {'a'};
        uint8_t out[1];
        size_t length = 0;
        long codes[7];

        (void)self;
        if (!PyArg_ParseTuple(args, "O", &capsule)) {
            return NULL;
        }
        api = get_api(capsule);
        if (api == NULL) {
            return NULL;
        }
        /* NULL pattern must be rejected, not dereferenced. */
        codes[0] = api->create(NULL, 0, blob, 1, offsets, 1, ranks, token_ids,
                               NULL, 0) == NULL;
        /* Zero vocabulary must be rejected. */
        codes[1] = api->create("a", 1, blob, 1, offsets, 0, ranks, token_ids,
                               NULL, 0) == NULL;
        /* NULL output buffer must be rejected. */
        codes[2] = api->encode(NULL, (const uint8_t *)"a", 1, NULL);
        /* NULL encoder is rejected before any id lookup. */
        codes[3] = api->decode(NULL, ids, 1, out, sizeof(out), &length);
        /* Destroy/free on empty handles must be no-ops. */
        api->destroy(NULL);
        api->buffer_free(NULL);
        api->batch_free(NULL);
        api->buffer_free(&buffer);
        api->batch_free(&flat);
        codes[4] = buffer.ids == NULL && flat.ids == NULL;
        codes[5] = api->max_id(NULL);

        encoder = api->create("a", 1, blob, 1, offsets, 1, ranks, token_ids,
                              NULL, 0);
        if (encoder == NULL) {
            PyErr_SetString(PyExc_RuntimeError, "encoder creation failed");
            return NULL;
        }
        /* Unknown id is reported as -2. */
        codes[6] = api->decode(encoder, unknown, 1, out, sizeof(out), &length);
        api->destroy(encoder);

        result = Py_BuildValue("(lllllll)", codes[0], codes[1], codes[2],
                               codes[3], codes[4], codes[5], codes[6]);
        return result;
    }

    static PyObject *probe_decode_copy_width(PyObject *self, PyObject *capsule) {
        const TokenicerApi *api = get_api(capsule);
        const uint8_t blob[] = "hello!";
        const uint32_t offsets[] = {0, 6};
        const uint32_t rank = 0, id = 0;
        uint8_t output[9];
        int valid = 1;

        (void)self;
        if (api == NULL) {
            return NULL;
        }
        tokenicer_encoder *encoder = api->create(
            ".", 1, blob, 6, offsets, 1, &rank, &id, NULL, 0);
        if (encoder == NULL) {
            PyErr_SetString(PyExc_RuntimeError, "encoder creation failed");
            return NULL;
        }
        for (size_t capacity = 5; capacity <= 8; capacity++) {
            size_t length = 0;
            memset(output, '!', sizeof(output));
            int rc = api->decode(encoder, &id, 1, output, capacity, &length);
            valid &= output[capacity] == '!';
            if (capacity < 6) {
                valid &= rc == -3;
            } else {
                valid &= rc == 0 && length == 6 && memcmp(output, blob, length) == 0;
            }
        }
        api->destroy(encoder);
        return PyBool_FromLong(valid);
    }

    static PyObject *probe_create_errors(PyObject *self, PyObject *capsule) {
        const TokenicerApi *api = get_api(capsule);
        const uint8_t blob[] = {'a'};
        const uint32_t offsets[] = {0, 1};
        const uint32_t rank = 0, id = 7;
        char empty_vocab[64] = {0};
        char bad_regex[128] = {0};
        char limited[3] = {'?', '?', '!'};
        tokenicer_encoder *encoder;

        (void)self;
        if (api == NULL) {
            return NULL;
        }
        encoder = api->create(".", 1, blob, 1, offsets, 0, &rank, &id,
                              empty_vocab, sizeof(empty_vocab));
        if (encoder != NULL) {
            api->destroy(encoder);
            PyErr_SetString(PyExc_AssertionError, "accepted empty vocabulary");
            return NULL;
        }
        encoder = api->create("(", 1, blob, 1, offsets, 1, &rank, &id,
                              bad_regex, sizeof(bad_regex));
        if (encoder != NULL) {
            api->destroy(encoder);
            PyErr_SetString(PyExc_AssertionError, "accepted invalid regex");
            return NULL;
        }
        encoder = api->create(".", 1, blob, 1, offsets, 0, &rank, &id,
                              limited, 2);
        if (encoder != NULL) {
            api->destroy(encoder);
            PyErr_SetString(PyExc_AssertionError, "accepted empty vocabulary");
            return NULL;
        }

        return Py_BuildValue("(ssi)", empty_vocab, bad_regex,
            limited[0] == empty_vocab[0] && limited[1] == 0 && limited[2] == '!');
    }

    static void destroy_piece_encoder(PyObject *capsule) {
        PyObject *abi_capsule = PyCapsule_GetContext(capsule);
        const TokenicerApi *api = get_api(abi_capsule);
        tokenicer_encoder *encoder =
            PyCapsule_GetPointer(capsule, "tokenicer.test_encoder");
        api->destroy(encoder);
        Py_DECREF(abi_capsule);
    }

    static PyObject *probe_piece_encoder(PyObject *self, PyObject *capsule) {
        const TokenicerApi *api = get_api(capsule);
        const uint8_t blob[] = {'a', 'b', 'a', 'b', 0xff};
        const uint32_t offsets[] = {0, 1, 2, 4, 5};
        const uint32_t ranks[] = {0, 1, 2, 3};
        const uint32_t ids[] = {3, 4, 19, 9};
        tokenicer_encoder *encoder;
        PyObject *handle;

        (void)self;
        if (api == NULL) {
            return NULL;
        }
        encoder = api->create(".", 1, blob, sizeof(blob), offsets, 4, ranks,
                              ids, NULL, 0);
        if (encoder == NULL) {
            PyErr_SetString(PyExc_RuntimeError, "encoder creation failed");
            return NULL;
        }
        handle = PyCapsule_New(encoder, "tokenicer.test_encoder", NULL);
        if (handle == NULL ||
            PyCapsule_SetContext(handle, capsule) < 0 ||
            PyCapsule_SetDestructor(handle, destroy_piece_encoder) < 0) {
            Py_XDECREF(handle);
            api->destroy(encoder);
            return NULL;
        }
        Py_INCREF(capsule);
        return handle;
    }

    static PyObject *probe_piece(PyObject *self, PyObject *args) {
        PyObject *capsule, *first, *second, *result;
        const TokenicerApi *api;
        tokenicer_encoder *encoder;
        const uint8_t *first_bytes, *second_bytes;
        size_t first_length, second_length;
        tokenicer_buffer out = {0};
        int rc;

        (void)self;
        if (!PyArg_ParseTuple(args, "OSS", &capsule, &first, &second)) {
            return NULL;
        }
        encoder = PyCapsule_GetPointer(capsule, "tokenicer.test_encoder");
        if (encoder == NULL) {
            return NULL;
        }
        api = get_api(PyCapsule_GetContext(capsule));
        if (api == NULL) {
            return NULL;
        }
        first_length = (size_t)PyBytes_GET_SIZE(first);
        first_bytes = first_length ? (const uint8_t *)PyBytes_AS_STRING(first) : NULL;
        second_length = (size_t)PyBytes_GET_SIZE(second);
        second_bytes = second_length ? (const uint8_t *)PyBytes_AS_STRING(second) : NULL;

        Py_BEGIN_ALLOW_THREADS
        rc = api->encode_single_piece(encoder, first_bytes, first_length, &out);
        if (rc == 0) {
            rc = api->encode_single_piece(encoder, second_bytes, second_length, &out);
        }
        Py_END_ALLOW_THREADS

        result = PyList_New(0);
        if (result == NULL || append_ids(result, out.ids, out.length) < 0) {
            Py_XDECREF(result);
            api->buffer_free(&out);
            return NULL;
        }
        api->buffer_free(&out);
        return Py_BuildValue("(iN)", rc, result);
    }

    static PyObject *probe_encode_rollback(PyObject *self, PyObject *args) {
        const TokenicerApi *api;
        PyObject *capsule;
        tokenicer_encoder *encoder;
        tokenicer_buffer buffer = {0};
        tokenicer_buffer before;
        const uint8_t blob[] = {'a'};
        const uint32_t offsets[] = {0, 1};
        const uint32_t ranks[] = {0};
        const uint32_t ids[] = {7};
        uint8_t text[128];
        int empty_ok, seeded, spare_ok, grow_ok, append_ok;
        int result, single_piece;

        (void)self;
        if (!PyArg_ParseTuple(args, "Op", &capsule, &single_piece)) {
            return NULL;
        }
        api = get_api(capsule);
        if (api == NULL) {
            return NULL;
        }
        int (*encode)(const tokenicer_encoder *, const uint8_t *, size_t,
                      tokenicer_buffer *) =
            single_piece ? api->encode_single_piece : api->encode;
        encoder = api->create(".", 1, blob, sizeof(blob), offsets,
                              1, ranks, ids, NULL, 0);
        if (encoder == NULL) {
            PyErr_SetString(PyExc_RuntimeError, "encoder creation failed");
            return NULL;
        }
        for (size_t i = 0; i < sizeof(text); ++i) {
            text[i] = 'a';
        }
        text[sizeof(text) - 1] = 'b';

        Py_BEGIN_ALLOW_THREADS
        result = encode(encoder, text + sizeof(text) - 1, 1, &buffer);
        empty_ok = result == -2 && buffer.ids == NULL &&
                   buffer.length == 0 && buffer.capacity == 0;
        seeded = encode(encoder, text, 1, &buffer) == 0;
        before = buffer;
        result = encode(encoder, text + sizeof(text) - 2, 2, &buffer);
        spare_ok = seeded && result == -2 && buffer.ids == before.ids &&
                   buffer.length == before.length && buffer.capacity == before.capacity &&
                   buffer.ids[0] == 7;
        result = encode(encoder, text, sizeof(text), &buffer);
        grow_ok = seeded && result == -2 && buffer.ids == before.ids &&
                  buffer.length == before.length && buffer.capacity == before.capacity &&
                  buffer.ids[0] == 7;
        text[sizeof(text) - 1] = 'a';
        result = encode(encoder, text, sizeof(text), &buffer);
        append_ok = seeded && result == 0 && buffer.length == sizeof(text) + 1 &&
                    buffer.ids[0] == 7 && buffer.ids[sizeof(text)] == 7;
        api->buffer_free(&buffer);
        api->destroy(encoder);
        Py_END_ALLOW_THREADS
        return Py_BuildValue("(iiii)", empty_ok, spare_ok, grow_ok, append_ok);
    }

    static PyObject *probe_batch_storage(PyObject *self, PyObject *args) {
        enum { token_length = 8192 };
        uint8_t vocabulary[2 * token_length];
        const char pattern[] = ".{8192}";
        const uint32_t offsets[] = {0, token_length, 2 * token_length};
        const uint32_t ranks[] = {0, 1};
        const uint32_t ids[] = {7, 13};
        PyObject *capsule;
        const char *document;
        Py_ssize_t length;
        int threads, null_empty;
        tokenicer_batch batch = {0};
        size_t used_bytes = 0, allocated_bytes = 0;
        int ordered = 0;

        (void)self;
        if (!PyArg_ParseTuple(args, "Oy#ii", &capsule, &document, &length,
                              &threads, &null_empty)) {
            return NULL;
        }
        const TokenicerApi *api = get_api(capsule);
        if (api == NULL) {
            return NULL;
        }
        memset(vocabulary, 'a', token_length);
        memset(vocabulary + token_length, 'A', token_length);
        tokenicer_encoder *encoder = api->create(
            pattern, sizeof(pattern) - 1, vocabulary, sizeof(vocabulary), offsets, 2,
            ranks, ids, NULL, 0);
        if (encoder == NULL) {
            PyErr_SetString(PyExc_RuntimeError, "encoder creation failed");
            return NULL;
        }
        const uint8_t *texts[] = {
            (const uint8_t *)document,
            null_empty ? NULL : (const uint8_t *)"",
            vocabulary + token_length
        };
        const size_t lengths[] = {(size_t)length, 0, token_length};
        const size_t long_count = lengths[0] / token_length;
        int rc;
        Py_BEGIN_ALLOW_THREADS
        rc = api->encode_batch(encoder, texts, lengths, 3, threads, &batch);
        if (rc == 0 && batch.count == 3 && batch.ids != NULL &&
            batch.offsets != NULL && batch.counts != NULL &&
            batch.offsets[0] == 0 && batch.offsets[1] == long_count &&
            batch.offsets[2] == long_count && batch.offsets[3] == long_count + 1 &&
            batch.counts[0] == long_count && batch.counts[1] == 0 &&
            batch.counts[2] == 1 && batch.ids[long_count] == 13) {
            ordered = 1;
            for (size_t index = 0; index < long_count; index++) {
                ordered = ordered && batch.ids[index] == 7;
            }
            used_bytes = batch.offsets[3] * sizeof(*batch.ids);
    #if defined(__APPLE__)
            allocated_bytes = malloc_size(batch.ids);
    #endif
        }
        api->batch_free(&batch);
        api->destroy(encoder);
        Py_END_ALLOW_THREADS
        return Py_BuildValue("(iiKK)", rc, ordered, (unsigned long long)used_bytes,
                             (unsigned long long)allocated_bytes);
    }

    static PyObject *probe_batch_work(PyObject *self, PyObject *args) {
        uint8_t token[256];
        const uint32_t offsets[] = {0, sizeof(token)};
        const uint32_t rank = 0, id = 7;
        PyObject *capsule;
        const char *document;
        Py_ssize_t length;
        int rows;
        int valid = 0;
        tokenicer_batch batch = {0};

        (void)self;
        if (!PyArg_ParseTuple(args, "Oy#i", &capsule, &document, &length, &rows)) {
            return NULL;
        }
        const TokenicerApi *api = get_api(capsule);
        if (api == NULL) {
            return NULL;
        }
        if (rows <= 0) {
            PyErr_SetString(PyExc_ValueError, "batch must have rows");
            return NULL;
        }
        const uint8_t **texts = calloc((size_t)rows, sizeof(*texts));
        size_t *lengths = calloc((size_t)rows, sizeof(*lengths));
        if (texts == NULL || lengths == NULL) {
            free(texts);
            free(lengths);
            return PyErr_NoMemory();
        }
        memset(token, 'a', sizeof(token));
        texts[rows / 2] = length > 0 ? (const uint8_t *)document : NULL;
        lengths[rows / 2] = (size_t)length;
        size_t total = (size_t)length / sizeof(token);
        Py_BEGIN_ALLOW_THREADS
        tokenicer_encoder *encoder = api->create(
            ".{256}", 6, token, sizeof(token), offsets, 1, &rank, &id, NULL, 0);
        if (encoder != NULL &&
            api->encode_batch(encoder, texts, lengths, (size_t)rows, 8, &batch) == 0 &&
            batch.count == (size_t)rows && batch.offsets != NULL &&
            batch.counts != NULL && (total == 0 || batch.ids != NULL)) {
            size_t cursor = 0;
            valid = 1;
            for (int index = 0; index < rows; index++) {
                size_t count = index == rows / 2 ? total : 0;
                valid = valid && batch.offsets[index] == cursor && batch.counts[index] == count;
                cursor += count;
            }
            valid = valid && batch.offsets[rows] == total;
            for (size_t index = 0; valid && index < total; index++) {
                valid = batch.ids[index] == id;
            }
        }
        api->batch_free(&batch);
        api->destroy(encoder);
        Py_END_ALLOW_THREADS
        free(texts);
        free(lengths);
        return PyBool_FromLong(valid);
    }

    static PyObject *probe_scalar_storage(PyObject *self, PyObject *args) {
        PyObject *capsule;
        const char *document;
        Py_ssize_t length;
        int single_piece;
        tokenicer_buffer out = {0};
        const uint32_t ranks[] = {0, 1};
        const uint32_t ids[] = {17, 19};

        (void)self;
        if (!PyArg_ParseTuple(args, "Oy#i", &capsule, &document, &length,
                              &single_piece)) {
            return NULL;
        }
        const TokenicerApi *api = get_api(capsule);
        if (api == NULL) {
            return NULL;
        }
        size_t width = single_piece ? (size_t)length : 8192;
        const char *pattern = single_piece ? ".+" : ".{8192}|.";
        const uint32_t offsets[] = {0, (uint32_t)width, (uint32_t)width + 1};
        tokenicer_encoder *encoder = api->create(
            pattern, strlen(pattern), (const uint8_t *)document,
            width + !single_piece, offsets, single_piece ? 1 : 2,
            ranks, ids, NULL, 0);
        if (encoder == NULL) {
            PyErr_SetString(PyExc_RuntimeError, "encoder creation failed");
            return NULL;
        }

        int status = 0, valid = 0, rollback = 1;
        size_t capacity;
        Py_BEGIN_ALLOW_THREADS
        if (single_piece) {
            status = api->encode_single_piece(
                encoder, (const uint8_t *)document, (size_t)length, &out);
        } else {
            status = api->encode(encoder, (const uint8_t *)document, 1, &out);
            if (status == 0) {
                status = api->encode(encoder, (const uint8_t *)document, (size_t)length, &out);
            }
        }
        if (status == 0) {
            size_t expected = single_piece ? 1 : (size_t)length / width + 1;
            valid = out.length == expected;
            for (size_t i = 0; valid && i < out.length; ++i) {
                valid = out.ids[i] == ids[!single_piece && i == 0];
            }
        }

        if (valid && single_piece) {
            tokenicer_buffer before = out;
            status = api->encode_single_piece(
                encoder, (const uint8_t *)document, (size_t)length, &out);
            valid = status == 0 && out.ids == before.ids &&
                out.capacity == before.capacity && out.length == 2 &&
                out.ids[0] == ids[0] && out.ids[1] == ids[0];
        }

        if (valid && !single_piece) {
            uint8_t *invalid = malloc((size_t)length);
            rollback = 0;
            if (invalid != NULL) {
                memcpy(invalid, document, (size_t)length);
                memset(invalid + (size_t)length - width, 'b', width);
                tokenicer_buffer before = out;
                int failed = api->encode(encoder, invalid, (size_t)length, &out);
                rollback = failed == -2 && out.ids == before.ids &&
                    out.capacity == before.capacity && out.length == before.length;
                for (size_t i = 0; rollback && i < out.length; ++i) {
                    rollback = out.ids[i] == ids[i == 0];
                }
                free(invalid);
            }
        }
        capacity = out.capacity;
        api->buffer_free(&out);
        api->destroy(encoder);
        Py_END_ALLOW_THREADS
        return Py_BuildValue("(iiiK)", status, valid, rollback,
                             (unsigned long long)capacity);
    }

    static PyObject *probe_merged_piece_storage(PyObject *self, PyObject *args) {
        PyObject *capsule;
        const char *document;
        Py_ssize_t length;
        int seeded;
        const uint8_t vocabulary[] = "aaaaaaaaaaaaaaa";
        const uint32_t offsets[] = {0, 1, 3, 7, 15};
        const uint32_t ranks[] = {0, 1, 2, 3};
        const uint32_t ids[] = {17, 19, 21, 23};
        tokenicer_buffer out = {0};

        (void)self;
        if (!PyArg_ParseTuple(args, "Oy#p", &capsule, &document, &length, &seeded)) {
            return NULL;
        }
        const TokenicerApi *api = get_api(capsule);
        if (api == NULL) {
            return NULL;
        }
        tokenicer_encoder *encoder = api->create(
            ".+", 2, vocabulary, sizeof(vocabulary) - 1,
            offsets, 4, ranks, ids, NULL, 0);
        if (encoder == NULL) {
            PyErr_SetString(PyExc_RuntimeError, "encoder creation failed");
            return NULL;
        }

        int result = 0;
        int valid = 0;
        size_t capacity;
        Py_BEGIN_ALLOW_THREADS
        if (seeded) {
            result = api->encode_single_piece(encoder, vocabulary, 1, &out);
        }
        if (result == 0) {
            result = api->encode_single_piece(
                encoder, (const uint8_t *)document, (size_t)length, &out);
        }
        if (result == 0) {
            valid = out.length == (size_t)length / 8 + (size_t)seeded;
            for (size_t index = 0; valid && index < out.length; ++index) {
                valid = out.ids[index] == ids[seeded && index == 0 ? 0 : 3];
            }
        }
        capacity = out.capacity;
        api->buffer_free(&out);
        api->destroy(encoder);
        Py_END_ALLOW_THREADS
        return Py_BuildValue("(iiK)", result, valid, (unsigned long long)capacity);
    }

    static PyObject *probe_saved_unigram(PyObject *self, PyObject *capsule) {
        const TokenicerApi *api = get_api(capsule);
        const uint8_t vocabulary[] = "<unk>abab";
        const uint32_t offsets[] = {0, 5, 6, 7, 9};
        const double scores[] = {-12, -1, -1, -2.00000001};
        int32_t byte_ids[256];
        tokenicer_buffer ids = {0};
        tokenicer_alignment aligned = {0};
        tokenicer_saved_unigram *model;
        int result, valid;

        (void)self;
        if (api == NULL) {
            return NULL;
        }
        for (size_t i = 0; i < 256; i++) {
            byte_ids[i] = -1;
        }
        byte_ids[0xc3] = 2;
        byte_ids[0xce] = 2;
        byte_ids[0xa9] = 1;
        model = api->saved_unigram_create(
            vocabulary, sizeof(vocabulary) - 1, offsets, 4, scores, 0, byte_ids);
        if (model == NULL) {
            PyErr_SetString(PyExc_RuntimeError, "saved Unigram model creation failed");
            return NULL;
        }
        result = api->saved_unigram_encode(model, (const uint8_t *)"ab", 2, &ids);
        valid = result == 0 && ids.length == 2 && ids.ids[0] == 1 && ids.ids[1] == 2;
        result = api->saved_unigram_encode(model, (const uint8_t *)"\xff", 1, &ids);
        valid = valid && result == -2 && ids.length == 2;
        const uint32_t expected[] = {1, 2, 1, 2, 0, 0, 1, 2};
        result = api->saved_unigram_encode_merged_next(
            model, (const uint8_t *)"ab  ab", 6, ' ', &ids);
        valid = valid && result == 0 && ids.length == 8 &&
                memcmp(ids.ids, expected, sizeof(expected)) == 0;
        result = api->saved_unigram_encode_merged_next(
            model, (const uint8_t *)"ab \xff", 4, ' ', &ids);
        valid = valid && result == -2 && ids.length == 8 &&
                memcmp(ids.ids, expected, sizeof(expected)) == 0;
        valid = valid && api->saved_unigram_encode_merged_next(
            model, (const uint8_t *)"ab", 2, 128, &ids) == -1 &&
            api->saved_unigram_encode_merged_next(model, NULL, 0, ' ', &ids) == 0 &&
            ids.length == 8;
        const uint8_t input[] = {'a', 0xc3, 0xa9, 0xce, 0xa9, 'b'};
        const uint32_t aligned_ids[] = {1, 2, 1, 2, 1, 2};
        result = api->saved_unigram_encode_aligned(model, input, sizeof(input), &aligned);
        valid = valid && result == 0 && aligned.count == 6;
        for (size_t i = 0; valid && i < aligned.count; i++) {
            const tokenicer_aligned_token *item = &aligned.tokens[i];
            valid = item->id == aligned_ids[i] && item->piece_index == 0 &&
                item->start == (i == 0 ? 0u : i == 5 ? 3u : 1u) &&
                item->end == (i == 0 ? 1u : i == 5 ? 4u : 3u);
        }
        api->alignment_free(&aligned);
        valid = valid &&
            api->saved_unigram_encode_aligned(model, NULL, 0, &aligned) == 0 &&
            aligned.tokens == NULL && aligned.count == 0 &&
            api->saved_unigram_encode_aligned(NULL, input, sizeof(input), &aligned) == -1 &&
            api->saved_unigram_encode_aligned(model, input, sizeof(input), NULL) == -1 &&
            api->saved_unigram_encode_aligned(model, (const uint8_t *)"a\xff", 2,
                                              &aligned) == -2 &&
            aligned.tokens == NULL && aligned.count == 0;
        api->alignment_free(&aligned);
        api->buffer_free(&ids);
        api->saved_unigram_destroy(model);
        return PyBool_FromLong(valid);
    }

    static PyObject *probe_pair_bpe(PyObject *self, PyObject *capsule) {
        const TokenicerApi *api = get_api(capsule);
        uint32_t merges[] = {3, 1, 4, 1, 2, 3, 1, 1, 5};
        uint32_t symbols[] = {1, 2, 1, 2};
        uint32_t overlapping[] = {1, 1, 1};
        uint32_t characters[] = {'a', 1, 1, 'b', 2, 2};
        uint32_t byte_ids[] = {0, 0, 10, 11, 20, 21, 30, 31, 40, 41, 50, 51};
        const char pattern[] = "\\S+";
        const uint8_t invalid_utf8[] = {0xc0};
        const tokenicer_pair_bpe_text_spec spec = {
            sizeof(spec), pattern, sizeof(pattern) - 1, characters, 2,
            byte_ids, 6
        };
        tokenicer_buffer encoded = {0};
        size_t count = 0, overlap_count = 0, unchanged = 1234;
        tokenicer_pair_bpe *table;
        tokenicer_pair_bpe *invalid;
        int result, overlap_result, invalid_result, encode_result, utf_status;

        (void)self;
        if (api == NULL) {
            return NULL;
        }
        Py_BEGIN_ALLOW_THREADS
        table = api->pair_bpe_create(merges, 3, &spec);
        invalid = api->pair_bpe_create(NULL, 1, NULL);
        result = api->pair_bpe_segment(table, symbols, 4, &count);
        overlap_result = api->pair_bpe_segment(table, overlapping, 3, &overlap_count);
        invalid_result = api->pair_bpe_segment(table, NULL, 4, &unchanged);
        encode_result = api->pair_bpe_encode(table, (const uint8_t *)"ab a", 4, &encoded);
        if (encode_result == 0) {
            encode_result = api->pair_bpe_encode(table, (const uint8_t *)"a", 1, &encoded);
        }
        utf_status = api->pair_bpe_encode(table, invalid_utf8, sizeof(invalid_utf8),
                                         &encoded);
        api->pair_bpe_destroy(table);
        api->pair_bpe_destroy(invalid);
        Py_END_ALLOW_THREADS
        if (invalid != NULL || result != 0 || overlap_result != 0 ||
            invalid_result != -1 || unchanged != 1234 || count != 2 ||
            overlap_count != 2 || encode_result != 0 || utf_status != -2 ||
            encoded.length != 3 || encoded.ids[0] != 31 || encoded.ids[1] != 11 ||
            encoded.ids[2] != 11) {
            api->buffer_free(&encoded);
            PyErr_SetString(PyExc_AssertionError, "Unexpected pair BPE result");
            return NULL;
        }
        api->buffer_free(&encoded);
        return Py_BuildValue("((II)(II))", symbols[0], symbols[1],
                             overlapping[0], overlapping[1]);
    }

    static PyObject *probe_exact_bpe(PyObject *self, PyObject *capsule) {
        const TokenicerApi *api = get_api(capsule);
        const char pattern[] = "\\p{L}+";
        const uint8_t blob[] = "abcabab caaab";
        const uint32_t offsets[] = {0, 1, 2, 3, 5, 9, 11, 13};
        const uint32_t ranks[] = {0, UINT32_MAX, 1, 3, 0, 0, 0};
        const uint32_t ids[] = {10, 11, 12, 13, 14, 15, 16};
        const uint8_t text[] = "aa aac abca ab";
        const uint32_t expected[] = {15, 10, 10, 12, 13, 12, 10, 13};
        tokenicer_buffer out = {0};
        tokenicer_encoder *encoder, *invalid;
        int valid = 0;
        (void)self;
        if (!api) {
            return NULL;
        }
        Py_BEGIN_ALLOW_THREADS
        encoder = api->create_exact(pattern, sizeof(pattern) - 1,
                                   blob, sizeof(blob) - 1, offsets, 7,
                                   ranks, ids, 4, NULL, 0);
        invalid = api->create_exact(pattern, sizeof(pattern) - 1,
                                   blob, sizeof(blob) - 1, offsets, 7,
                                   ranks, ids, 8, NULL, 0);
        if (encoder && !invalid &&
            api->encode(encoder, text, sizeof(text) - 1, &out) == 0 &&
            out.length == sizeof(expected) / sizeof(expected[0]) &&
            memcmp(out.ids, expected, sizeof(expected)) == 0 &&
            api->encode_single_piece(encoder, (const uint8_t *)"ab c", 4, &out) == 0 &&
            out.length == sizeof(expected) / sizeof(expected[0]) + 1 &&
            out.ids[out.length - 1] == 14) {
            valid = 1;
        }
        api->buffer_free(&out);
        api->destroy(encoder);
        api->destroy(invalid);
        Py_END_ALLOW_THREADS
        return PyBool_FromLong(valid);
    }

    static PyObject *probe_aligned_bpe(PyObject *self, PyObject *capsule) {
        const TokenicerApi *api = get_api(capsule);
        const char pattern[] = "\\p{L}+";
        const uint8_t blob[] = {'a', 'b', 0xc3, 0xa9, 'a', 'b'};
        const uint32_t offsets[] = {0, 1, 2, 3, 4, 6};
        const uint32_t ranks[] = {0, 1, 2, 3, 0};
        const uint32_t ids[] = {7, 8, 9, 10, 11};
        const uint8_t text[] = {'a','b','!',0xc3,0xa9,'b'};
        const uint8_t missing[] = {'a','!','x'};
        const uint8_t invalid[] = {'a','!',0xc3};
        tokenicer_encoder *encoder;
        tokenicer_alignment out = {0};
        int valid = 0;

        (void)self;
        if (api == NULL) {
            return NULL;
        }
        Py_BEGIN_ALLOW_THREADS
        encoder = api->create_exact(pattern, sizeof(pattern) - 1,
                                    blob, sizeof(blob), offsets, 5, ranks,
                                    ids, 4, NULL, 0);
        if (encoder != NULL &&
            api->encode_aligned(encoder, text, sizeof(text), &out) == 0 &&
            out.count == 4 && out.tokens[0].id == 11 &&
            out.tokens[0].start == 0 && out.tokens[0].end == 2 &&
            out.tokens[0].piece_index == 0 && out.tokens[1].id == 9 &&
            out.tokens[1].start == 3 && out.tokens[1].end == 4 &&
            out.tokens[1].piece_index == 1 && out.tokens[2].id == 10 &&
            out.tokens[2].start == 4 && out.tokens[2].end == 5 &&
            out.tokens[2].piece_index == 1 && out.tokens[3].id == 8 &&
            out.tokens[3].start == 5 && out.tokens[3].end == 6 &&
            out.tokens[3].piece_index == 1) {
            api->alignment_free(&out);
            valid =
                api->encode_aligned(encoder, missing, sizeof(missing), &out) == -2 &&
                out.tokens == NULL && out.count == 0 &&
                api->encode_aligned(encoder, invalid, sizeof(invalid), &out) == -2 &&
                out.tokens == NULL && out.count == 0 &&
                api->encode_aligned(encoder, NULL, 0, &out) == 0 &&
                out.tokens == NULL && out.count == 0 &&
                api->encode_aligned(encoder, NULL, 1, &out) == -1 &&
                api->encode_aligned(encoder, NULL, 0, NULL) == -1 &&
                api->encode_aligned_chars(encoder, invalid, sizeof(invalid), &out) == -2 &&
                out.tokens == NULL && out.count == 0 &&
                api->encode_aligned_chars(NULL, text, sizeof(text), &out) == -1 &&
                out.tokens == NULL && out.count == 0 &&
                api->encode_aligned_chars(encoder, text, sizeof(text), &out) == 0 &&
                out.count == 4 && out.tokens[0].start == 0 && out.tokens[0].end == 2 &&
                out.tokens[1].start == 3 && out.tokens[1].end == 4 &&
                out.tokens[2].start == 3 && out.tokens[2].end == 4 &&
                out.tokens[3].start == 4 && out.tokens[3].end == 5;
        }
        api->alignment_free(&out);
        api->alignment_free(&out);
        api->destroy(encoder);
        Py_END_ALLOW_THREADS
        return PyBool_FromLong(valid);
    }

    static PyObject *probe_table(PyObject *self, PyObject *ignored) {
        PyObject *module = PyImport_ImportModule("tokenicer");
        PyObject *capsule;
        const TokenicerApi *api;
        PyObject *result;

        (void)self;
        (void)ignored;
        if (module == NULL) {
            return NULL;
        }
        capsule = PyObject_CallMethod(module, "abi", NULL);
        Py_DECREF(module);
        if (capsule == NULL) {
            return NULL;
        }
        api = get_api(capsule);
        if (api == NULL) {
            Py_DECREF(capsule);
            return NULL;
        }
        /* Contract 1: every advertised capability must be callable. */
        result = Py_BuildValue(
            "(iiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiii)", api->version, api->create != NULL,
            api->destroy != NULL, api->encode != NULL,
            api->encode_batch != NULL, api->decode != NULL,
            api->buffer_free != NULL, api->batch_free != NULL,
            api->max_id != NULL, api->default_threads != NULL,
            api->encode_single_piece != NULL, api->sp_create != NULL,
            api->sp_destroy != NULL, api->sp_normalize != NULL,
            api->sp_encode != NULL, api->sp_segment != NULL,
            api->sp_decode != NULL, api->encode_wordpiece != NULL,
            api->saved_unigram_create != NULL,
            api->saved_unigram_destroy != NULL, api->saved_unigram_encode != NULL,
            api->pair_bpe_create != NULL, api->pair_bpe_destroy != NULL,
            api->pair_bpe_segment != NULL, api->pair_bpe_encode != NULL,
            api->create_exact != NULL, api->encode_aligned != NULL,
            api->alignment_free != NULL, api->encode_aligned_chars != NULL,
            api->decode_filtered != NULL, api->create_guarded != NULL,
            api->saved_unigram_encode_merged_next != NULL,
            api->validate_bpe_splits != NULL,
            api->saved_unigram_encode_aligned != NULL,
            api->decode_wordpiece != NULL);
        Py_DECREF(capsule);
        return result;
    }

    /*
     * The pre-tokenizer is a UTF pattern and PCRE2's JIT match performs no
     * UTF check of its own.  Every non-UTF-8 subject must be rejected with a
     * clean -2 instead of reaching the matcher.
     */
    static PyObject *probe_invalid_utf8(PyObject *self, PyObject *capsule) {
        static const char pattern[] = "\\p{L}+|\\s+";
        static const uint8_t blob[] = {'a', 'b', 'a', 'b', ' '};
        static const uint32_t offsets[] = {0, 1, 2, 4, 5};
        static const uint32_t ranks[] = {0, 1, 2, 3};
        static const uint32_t ids[] = {0, 1, 2, 3};
        static const uint8_t valid[] = "ab ab";
        static const uint8_t bad[] = {'a', 'b', 0xff, 'a', 'b'};
        static const uint8_t trunc[] = {0xe2, 0x96};
        static const uint8_t overlong[] = {0xc0, 0x80};
        static const uint8_t surrogate[] = {0xed, 0xa0, 0x80};
        static const uint8_t continuation[] = {0x80};
        const TokenicerApi *api = get_api(capsule);
        tokenicer_encoder *encoder;
        tokenicer_buffer out = {0};
        tokenicer_batch batch = {0};
        const uint8_t *texts[1];
        size_t lengths[1];
        int valid_rc, bad_rc, trunc_rc, over_rc, sur_rc, cont_rc, batch_rc;

        (void)self;
        if (api == NULL) {
            return NULL;
        }
        encoder = api->create(pattern, sizeof(pattern) - 1, blob, sizeof(blob),
                              offsets, 4, ranks, ids, NULL, 0);
        if (encoder == NULL) {
            PyErr_SetString(PyExc_RuntimeError, "encoder creation failed");
            return NULL;
        }
        Py_BEGIN_ALLOW_THREADS
        valid_rc = api->encode(encoder, valid, sizeof(valid) - 1, &out);
        api->buffer_free(&out);
        bad_rc = api->encode(encoder, bad, sizeof(bad), &out);
        api->buffer_free(&out);
        trunc_rc = api->encode(encoder, trunc, sizeof(trunc), &out);
        api->buffer_free(&out);
        over_rc = api->encode(encoder, overlong, sizeof(overlong), &out);
        api->buffer_free(&out);
        sur_rc = api->encode(encoder, surrogate, sizeof(surrogate), &out);
        api->buffer_free(&out);
        cont_rc = api->encode(encoder, continuation, sizeof(continuation), &out);
        api->buffer_free(&out);
        texts[0] = bad;
        lengths[0] = sizeof(bad);
        batch_rc = api->encode_batch(encoder, texts, lengths, 1, 1, &batch);
        api->batch_free(&batch);
        Py_END_ALLOW_THREADS
        api->destroy(encoder);
        return PyBool_FromLong(valid_rc == 0 && bad_rc == -2 && trunc_rc == -2 &&
                               over_rc == -2 && sur_rc == -2 && cont_rc == -2 &&
                               batch_rc == -2);
    }

    static PyObject *probe_wordpiece(PyObject *self, PyObject *capsule) {
        const uint8_t blob[] = "ab##c";
        const uint32_t offsets[] = {0, 2, 5};
        const uint32_t ids[] = {1, 2};
        const uint8_t word[] = "abc";
        const uint8_t prefix[] = "##";
        uint32_t output[3];
        size_t length = 0;
        const TokenicerApi *api = get_api(capsule);

        (void)self;
        if (api == NULL) {
            return NULL;
        }
        tokenicer_encoder *encoder = api->create(".", 1, blob, sizeof(blob) - 1,
                                                   offsets, 2, ids, ids, NULL, 0);
        if (encoder == NULL) {
            PyErr_SetString(PyExc_RuntimeError, "encoder creation failed");
            return NULL;
        }
        int status = api->encode_wordpiece(encoder, word, 3, prefix, 2, 3,
                                           UINT32_MAX, output, 2, &length);
        int success = status == 0 && length == 2 && output[0] == 1 && output[1] == 2;
        int short_rc = api->encode_wordpiece(encoder, word, 3, prefix, 2, 3,
                                             UINT32_MAX, output, 1, &length);
        api->destroy(encoder);
        return PyBool_FromLong(success && short_rc == -3 && length == 0);
    }

    static PyObject *probe_decode_filtered(PyObject *self, PyObject *capsule) {
        const uint8_t blob[] = "hello<>world";
        const uint32_t offsets[] = {0, 5, 7, 12};
        const uint32_t vocab[] = {1, 2, 3};
        const uint32_t row[] = {1, 8, 2, 3, 2, 1};
        const uint8_t skip[] = {1u << 2, 1};
        uint8_t output[15];
        size_t length = 0;
        const TokenicerApi *api = get_api(capsule);
        (void)self;
        if (api == NULL) {
            return NULL;
        }
        tokenicer_encoder *encoder = api->create(".", 1, blob, sizeof(blob) - 1,
                                                  offsets, 3, vocab, vocab, NULL, 0);
        if (encoder == NULL) {
            PyErr_SetString(PyExc_RuntimeError, "encoder creation failed");
            return NULL;
        }
        int ok;
        Py_BEGIN_ALLOW_THREADS
        ok = api->decode_filtered(encoder, row, 6, skip, 2, NULL, 0, &length) == -3 &&
             length == sizeof(output) &&
             api->decode_filtered(encoder, row, 6, skip, 2, output, 3, &length) == -3 &&
             length == sizeof(output) &&
             api->decode_filtered(encoder, row, 6, skip, 2, output, sizeof(output), &length) == 0 &&
             length == sizeof(output) && memcmp(output, "helloworldhello", length) == 0 &&
             api->decode_filtered(encoder, row, 6, skip, 1, output, sizeof(output), &length) == -2 &&
             api->decode_filtered(encoder, row, 6, NULL, 1, output, sizeof(output), &length) == -1;
        Py_END_ALLOW_THREADS
        api->destroy(encoder);
        return PyBool_FromLong(ok);
    }

    static PyObject *probe_decode_wordpiece(PyObject *self, PyObject *capsule) {
        /*
         * Public IDs 0 and 2 have non-first surfaces at 0 and 2 and
         * first-token surfaces at 3 and 5. IDs 1 and 4 are intentionally
         * absent to exercise holes.
         */
        static const char blob[] = "xzXZ";
        static const uint32_t offsets[] = {0, 1, 2, 3, 4};
        static const uint32_t token_ids[] = {0, 2, 3, 5};
        static const uint32_t ranks[] = {0, 1, 2, 3};
        static const uint32_t row[] = {1, 99, 4, 0, 2, 1};
        static const uint8_t skip[] = {1u << 0, 0};
        uint8_t output[32];
        size_t length = 0;
        const TokenicerApi *api = get_api(capsule);
        (void)self;
        if (api == NULL) {
            return NULL;
        }
        tokenicer_encoder *encoder = api->create(
            ".", 1, (const uint8_t *)blob, sizeof(blob) - 1, offsets, 4,
            ranks, token_ids, NULL, 0);
        if (encoder == NULL) {
            PyErr_SetString(PyExc_RuntimeError, "encoder creation failed");
            return NULL;
        }
        int ok;
        Py_BEGIN_ALLOW_THREADS
        /*
         * ID 1 is a hole; ID 99 and synthetic IDs >= 3 are skipped. The first
         * retained ID 0 uses surface 3 ("X"), then ID 2 uses "z" -> "Xz".
         * Skipping ID 0 makes ID 2 the first retained ID, using surface 5
         * ("Z").
         */
        ok = api->decode_wordpiece(encoder,
                                   row, 6, 3, NULL, 0, NULL, 0,
                                   &length) == -3 &&
             length == 2 &&
             api->decode_wordpiece(encoder,
                                   row, 6, 3, NULL, 0, output, 1,
                                   &length) == -3 &&
             length == 2 &&
             api->decode_wordpiece(encoder,
                                   row, 6, 3, NULL, 0, output,
                                   sizeof(output), &length) == 0 &&
             length == 2 && memcmp(output, "Xz", 2) == 0 &&
             api->decode_wordpiece(encoder,
                                   row, 6, 3, skip, 2, output,
                                   sizeof(output), &length) == 0 &&
             length == 1 && output[0] == 'Z' &&
             api->decode_wordpiece(encoder,
                                   NULL, 0, 3, NULL, 0, output,
                                   sizeof(output), &length) == 0 &&
             length == 0 &&
             api->decode_wordpiece(encoder,
                                   row, 6, 0, NULL, 0, output,
                                   sizeof(output), &length) == -1 &&
             api->decode_wordpiece(encoder,
                                   row, 6, 3, NULL, 1, output,
                                   sizeof(output), &length) == -1 &&
             api->decode_wordpiece(encoder, row, 6, 3, NULL, 0, output,
                                   sizeof(output), NULL) == -1 &&
             api->decode_wordpiece(NULL, row, 6, 3,
                                   NULL, 0, output, sizeof(output),
                                   &length) == -1;
        Py_END_ALLOW_THREADS
        api->destroy(encoder);
        return PyBool_FromLong(ok);
    }

    static PyObject *probe_guarded_bpe(PyObject *self, PyObject *capsule) {
        const uint8_t blob[] = { 'a', 0xc2, 0x80, 0xc2, 0x80, 'a' };
        const uint8_t affected[] = { 0xc2, 0x80, 'a' };
        const uint8_t malformed[] = { 0xc2, 0x80, 0xff };
        const uint8_t plain[] = { 'a', 'a' };
        const uint32_t offsets[] = {0, 1, 2, 3, 6};
        const uint32_t vocab[] = {0, 1, 2, 3};
        uint8_t bits[TOKENICER_UNICODE_GUARD_BYTES] = {0};
        const TokenicerApi *api = get_api(capsule);
        tokenicer_buffer output = {0};
        tokenicer_alignment aligned = {0};
        (void)self;
        if (api == NULL) {
            return NULL;
        }
        bits[0x80 >> 3] = 1;
        tokenicer_encoder *encoder = api->create_guarded(
            ".", 1, blob, sizeof(blob), offsets, 4, vocab, vocab, 3,
            ".+", 2, bits, sizeof(bits), NULL, 0);
        if (encoder == NULL) {
            PyErr_SetString(PyExc_RuntimeError, "guarded encoder creation failed");
            return NULL;
        }
        bits[0x80 >> 3] = 0;  /* The encoder owns its copy. */
        int ok = api->encode(encoder, plain, sizeof(plain), &output) == 0 &&
                 output.length == 2 && output.ids[0] == 0 && output.ids[1] == 0 &&
                 api->encode(encoder, affected, sizeof(affected), &output) == 0 &&
                 output.length == 3 && output.ids[2] == 3 &&
                 api->encode(encoder, malformed, sizeof(malformed), &output) == -2 &&
                 output.length == 3 &&
                 api->encode_aligned_chars(encoder, affected, sizeof(affected), &aligned) == 0 &&
                 aligned.count == 1 && aligned.tokens[0].id == 3 &&
                 aligned.tokens[0].start == 0 && aligned.tokens[0].end == 2;
        api->buffer_free(&output);
        api->alignment_free(&aligned);
        api->destroy(encoder);
        bits[0] = 1;
        encoder = api->create_guarded(
            ".", 1, blob, sizeof(blob), offsets, 4, vocab, vocab, 3,
            ".+", 2, bits, sizeof(bits), NULL, 0);
        if (encoder != NULL) {
            api->destroy(encoder);
            ok = 0;
        }
        return PyBool_FromLong(ok);
    }

    static PyObject *probe_validate_bpe_splits(PyObject *self, PyObject *capsule) {
        const uint8_t blob[] = {'a', 'a', 'a', 'a', 'a', 'a', 'b'};
        const uint32_t offsets[] = {0, 1, 3, 6, 7};
        const uint32_t ranks[] = {0, 2, 1, 0};
        const uint32_t ids[] = {0, 1, 2, 3};
        const uint8_t leftmost[] = {0, 1, 2};
        const uint8_t rightmost[] = {0, 1, 1};
        const uint8_t bad[] = {0, 1, 3};
        const TokenicerApi *api = get_api(capsule);
        (void)self;
        if (api == NULL) {
            return NULL;
        }
        tokenicer_encoder *encoder = api->create_exact(
            ".", 1, blob, sizeof(blob), offsets, 4, ranks, ids, 3, NULL, 0);
        if (encoder == NULL) {
            PyErr_SetString(PyExc_RuntimeError, "split validation encoder creation failed");
            return NULL;
        }
        int ok;
        Py_BEGIN_ALLOW_THREADS
        ok = api->validate_bpe_splits(encoder, leftmost, 3) == 1 &&
             api->validate_bpe_splits(encoder, rightmost, 3) == 0 &&
             api->validate_bpe_splits(encoder, bad, 3) == -1 &&
             api->validate_bpe_splits(encoder, leftmost, 2) == -1 &&
             api->validate_bpe_splits(encoder, NULL, 3) == -1 &&
             api->validate_bpe_splits(NULL, leftmost, 3) == -1;
        Py_END_ALLOW_THREADS
        api->destroy(encoder);
        return PyBool_FromLong(ok);
    }

    static PyMethodDef methods[] = {
        {"validate_bpe_splits", probe_validate_bpe_splits, METH_O, "Check declared BPE splits."},
        {"guarded_bpe", probe_guarded_bpe, METH_O, "Select an alternate regex by Unicode scalar."},
        {"wordpiece", probe_wordpiece, METH_O, "segment a WordPiece word"},
        {"decode_copy_width", probe_decode_copy_width, METH_O, "Decode with bounded output."},
        {"decode_filtered", probe_decode_filtered, METH_O, "Decode through a skip bitset."},
        {"decode_wordpiece", probe_decode_wordpiece, METH_O, "Decode WordPiece table rows."},
        {"invalid_utf8", probe_invalid_utf8, METH_O, "reject non-UTF-8 subjects"},
        {"roundtrip", probe_roundtrip, METH_VARARGS, "encode/decode via ABI"},
        {"create_errors", probe_create_errors, METH_O, "encoder diagnostics"},
        {"misuse", probe_misuse, METH_VARARGS, "argument validation"},
        {"encode_rollback", probe_encode_rollback, METH_VARARGS, "buffer ownership on error"},
        {"pair_bpe", probe_pair_bpe, METH_O, "segment pair-ranked symbols"},
        {"exact_bpe", probe_exact_bpe, METH_O, "encode whole-piece BPE entries"},
        {"aligned_bpe", probe_aligned_bpe, METH_O, "report raw BPE byte alignments"},
        {"table", probe_table, METH_NOARGS, "table completeness"},
        {"saved_unigram", probe_saved_unigram, METH_O, "encode saved Unigram with doubles"},
        {"batch_storage", probe_batch_storage, METH_VARARGS, "batch output ownership"},
        {"batch_work", probe_batch_work, METH_VARARGS, "batch worker selection"},
        {"merged_piece_storage", probe_merged_piece_storage, METH_VARARGS, "merged piece storage"},
        {"scalar_storage", probe_scalar_storage, METH_VARARGS, "scalar buffer ownership"},
        {"piece_encoder", probe_piece_encoder, METH_O, "create encoder"},
        {"piece", probe_piece, METH_VARARGS, "encode two pre-split pieces"},
        {NULL, NULL, 0, NULL},
    };

    static PyModuleDef_Slot slots[] = {
    #if PY_VERSION_HEX >= 0x030D0000
        {Py_mod_gil, Py_MOD_GIL_NOT_USED},
    #endif
        {0, NULL},
    };

    static struct PyModuleDef module = {
        PyModuleDef_HEAD_INIT, "_tokenicer_abi_probe", NULL, 0, methods, slots,
    };

    PyMODINIT_FUNC PyInit__tokenicer_abi_probe(void) {
        return PyModuleDef_Init(&module);
    }
    """
)


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("no C compiler")
    root = Path(__file__).resolve().parent.parent
    include = root / "tokenicer" / "include" / "tokenicer_abi.h"
    if not include.is_file():
        pytest.skip("tokenicer_abi.h is not installed")
    build = tmp_path_factory.mktemp("abi")
    source = build / "_tokenicer_abi_probe.c"
    source.write_text(_PROBE)
    target = build / ("_tokenicer_abi_probe" + sysconfig.get_config_var("EXT_SUFFIX"))
    command = [
        compiler,
        "-O2",
        "-fPIC",
        "-shared",
        "-I",
        sysconfig.get_paths()["include"],
        "-I",
        str(include.parent),
        str(source),
        "-o",
        str(target),
    ]
    if sys.platform == "darwin":
        command.extend(["-undefined", "dynamic_lookup"])
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    sys.path.insert(0, str(build))
    try:
        import _tokenicer_abi_probe

        yield _tokenicer_abi_probe
    finally:
        sys.path.remove(str(build))
        sys.modules.pop("_tokenicer_abi_probe", None)


@pytest.mark.parametrize(
    ("tokens", "ranks", "texts", "expected"),
    [
        ([b"a"], [2**32 - 1], ["a", "aaaa", "aaaaa"], [[0], [0] * 4, [0] * 5]),
        (
            [b"a", b"aa"],
            [0, 2**32 - 1],
            ["aaa", "aaaa", "aaaaa"],
            [[1, 0], [1, 1], [1, 1, 0]],
        ),
    ],
    ids=["single-byte-rank", "merge-rank"],
)
def test_abi_maximum_rank_is_valid(probe, tokens, ranks, texts, expected):
    blob = b"".join(tokens)
    offsets = [0]
    for token in tokens:
        offsets.append(offsets[-1] + len(token))

    single, batch, decoded = probe.roundtrip(
        tokenicer.abi(),
        "a+",
        blob,
        array.array("I", offsets).tobytes(),
        array.array("I", ranks).tobytes(),
        array.array("I", range(len(tokens))).tobytes(),
        texts,
        1,
    )

    assert single == batch == expected
    assert decoded == texts


@pytest.mark.parametrize("reverse", [False, True])
def test_abi_duplicate_byte_spellings_use_lowest_rank_then_id(probe, reverse):
    entries = [
        (b"a", 20, 0),
        (b"b", 21, 1),
        (b"c", 22, 2),
        (b"bc", 5, 3),
        (b"ab", 1, 7),
        (b"ab", 10, 8),
        (b"aba", 1, 9),
        (b"aba", 10, 10),
        (b"x", 18, 11),
        (b"x", 18, 12),
    ]
    if reverse:
        entries.reverse()
    offsets = [0]
    for token, _, _ in entries:
        offsets.append(offsets[-1] + len(token))
    texts = ["x", "ab", "abc", "aba", "abax"]
    expected = [[11], [7], [7, 2], [9], [9, 11]]

    single, batch, decoded = probe.roundtrip(
        tokenicer.abi(),
        ".+",
        b"".join(token for token, _, _ in entries),
        array.array("I", offsets).tobytes(),
        array.array("I", [rank for _, rank, _ in entries]).tobytes(),
        array.array("I", [token_id for _, _, token_id in entries]).tobytes(),
        texts,
        4,
    )

    assert single == batch == expected
    assert decoded == texts


def test_abi_rejects_duplicate_token_ids(probe):
    with pytest.raises(RuntimeError, match="duplicate token id"):
        probe.roundtrip(
            tokenicer.abi(),
            ".",
            b"ab",
            array.array("I", [0, 1, 2]).tobytes(),
            array.array("I", [0, 1]).tobytes(),
            array.array("I", [0, 0]).tobytes(),
            ["ab"],
            1,
        )


def _vocabulary():
    ranks = {b"a": 0, b"b": 1, b"ab": 2, b" ": 3}
    blob = b"".join(ranks)
    offsets = [0]
    for token in ranks:
        offsets.append(offsets[-1] + len(token))
    order = list(ranks)
    return (
        blob,
        array.array("I", offsets).tobytes(),
        array.array("I", [ranks[t] for t in order]).tobytes(),
        array.array("I", [ranks[t] for t in order]).tobytes(),
    )


def test_abi_roundtrip_matches_python_engine(probe):
    blob, offsets, ranks, ids = _vocabulary()
    encoding = Encoding(
        "abi",
        pat_str=r"\p{L}+|\s+",
        mergeable_ranks={b"a": 0, b"b": 1, b"ab": 2, b" ": 3},
        special_tokens={},
    )
    texts = ["ab a", "a b", "", "abab ab", "  "]
    expected = [encoding.encode_ordinary(text) for text in texts]

    single, batch, decoded = probe.roundtrip(
        tokenicer.abi(),
        r"\p{L}+|\s+",
        blob,
        offsets,
        ranks,
        ids,
        texts,
        0,
    )

    assert single == expected
    assert batch == expected
    assert decoded == texts


def test_abi_empty_batch_has_terminal_offset(probe):
    assert probe.roundtrip(tokenicer.abi(), ".", *_vocabulary(), [], 0) == ([], [], [])


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("null_empty", [False, True])
def test_abi_batch_owns_compact_ordered_storage(probe, threads, null_empty):
    # Keep the arena large without thousands of regex callbacks on PyPcre 0.8.
    document = b"a" * (8192 * 256)
    status, ordered, used, allocated = probe.batch_storage(
        tokenicer.abi(), document, threads, null_empty
    )
    assert status == 0
    assert ordered
    assert used == 4 * (256 + 1)
    if sys.platform == "darwin":
        assert used <= allocated < used * 2


@pytest.mark.parametrize("shape", ["empty", "padded"])
@pytest.mark.skipif(
    sys.platform not in {"darwin", "linux"}, reason="needs native thread accounting"
)
def test_empty_abi_rows_do_not_inflate_worker_selection(probe, shape):
    script = textwrap.dedent(
        """
        import os
        import subprocess
        import sys

        import _tokenicer_abi_probe as probe
        import tokenicer

        def native_threads():
            if sys.platform == "linux":
                return len(os.listdir("/proc/self/task"))
            command = ["ps", "-M", "-p", str(os.getpid())]
            return len(subprocess.check_output(command, timeout=5).splitlines()) - 1

        capsule = tokenicer.abi()
        if sys.argv[1] == "empty":
            before = native_threads()
            assert probe.batch_work(capsule, b"", 128)
            assert native_threads() == before
        else:
            document = b"a" * (512 * 1024)
            assert probe.batch_work(capsule, document, 1)
            before = native_threads()
            assert probe.batch_work(capsule, document, 16)
            assert native_threads() == before
        """
    )
    root = Path(__file__).resolve().parent.parent
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(Path(probe.__file__).parent), str(root)))
    result = subprocess.run(
        [sys.executable, "-c", script, shape],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("length", [256, 65536], ids=["per-row", "segmented"])
@pytest.mark.skipif(
    sys.platform not in {"darwin", "linux"}, reason="needs process RSS accounting"
)
def test_sparse_abi_batch_peak_is_bounded_by_output_metadata(probe, length):
    script = textwrap.dedent(
        """
        import resource
        import sys

        import _tokenicer_abi_probe as probe
        import tokenicer

        capsule = tokenicer.abi()
        document = b"a" * int(sys.argv[1])

        def peak_rss():
            value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return value * 1024 if sys.platform == "linux" else value

        before = peak_rss()
        assert probe.batch_work(capsule, document, 1_000_000)
        print(peak_rss() - before)
        """
    )
    root = Path(__file__).resolve().parent.parent
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(Path(probe.__file__).parent), str(root)))
    result = subprocess.run(
        [sys.executable, "-c", script, str(length)],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    # The result needs about 16 MiB of row metadata on 64-bit systems.
    # Leave room for the input-sized ID arena, planning and allocator overhead.
    assert int(result.stdout) < 28 * 1024 * 1024


@pytest.mark.parametrize("single_piece", [False, True])
def test_abi_scalar_output_does_not_reserve_one_id_per_input_byte(probe, single_piece):
    document = b"a" * (2 * 1024 * 1024)
    status, valid, rollback, capacity = probe.scalar_storage(
        tokenicer.abi(), document, single_piece
    )
    assert status == 0
    assert valid and rollback
    assert capacity <= (64 if single_piece else 512)


def test_abi_short_exact_pieces_need_only_small_output_storage(probe):
    document = b"a" * 128
    status, valid, rollback, capacity = probe.scalar_storage(
        tokenicer.abi(), document, True
    )
    assert status == 0
    assert valid and rollback
    assert capacity <= 64


@pytest.mark.parametrize("seeded", [False, True])
def test_abi_large_merged_piece_owns_compact_storage(probe, seeded):
    document = b"a" * (256 * 1024)
    status, valid, capacity = probe.merged_piece_storage(
        tokenicer.abi(), document, seeded
    )
    assert status == 0
    assert valid
    assert len(document) // 8 + seeded <= capacity <= len(document) // 4


def test_abi_encodes_pre_split_pieces(probe):
    encoder = probe.piece_encoder(tokenicer.abi())
    split, _, _ = probe.roundtrip(tokenicer.abi(), ".", *_vocabulary(), ["ab"], 1)
    assert split == [[0, 1]]
    assert probe.piece(encoder, b"", b"") == (0, [])
    assert probe.piece(encoder, b"ab", b"\xff") == (0, [19, 9])
    assert probe.piece(encoder, b"ab", b"a?") == (-2, [19])
    assert probe.piece(encoder, b"ab", b"a" * 80 + b"?") == (-2, [19])


def test_abi_pre_split_pieces_share_an_encoder_across_threads(probe):
    encoder = probe.piece_encoder(tokenicer.abi())
    ready = Barrier(4)
    piece = b"ab" * 40

    def encode(_):
        ready.wait(timeout=5)
        return [probe.piece(encoder, piece, b"ab") for _ in range(25)]

    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(encode, range(4))) == [[(0, [19] * 41)] * 25] * 4


@pytest.mark.parametrize("single_piece", [False, True], ids=["ordinary", "pre-split"])
def test_abi_encode_failure_keeps_caller_buffer(probe, single_piece):
    assert probe.encode_rollback(tokenicer.abi(), single_piece) == (1, 1, 1, 1)


def test_abi_create_diagnostics(probe):
    empty_vocab, bad_regex, truncated = probe.create_errors(tokenicer.abi())
    assert "vocabulary" in empty_vocab
    assert "parenthesis" in bad_regex
    assert truncated


def test_abi_decode_respects_output_capacity(probe):
    assert probe.decode_copy_width(tokenicer.abi())


def test_abi_rejects_invalid_utf8(probe):
    """A non-UTF-8 subject must not reach the JIT pre-tokenizer."""
    assert probe.invalid_utf8(tokenicer.abi())


def test_abi_rejects_invalid_arguments(probe):
    (
        null_pattern,
        zero_vocab,
        null_out,
        null_encoder,
        freed,
        max_id,
        unknown_id,
    ) = probe.misuse(tokenicer.abi())
    assert null_pattern == 1
    assert zero_vocab == 1
    assert null_out == -1
    assert null_encoder == -1
    assert freed == 1
    assert max_id == 0
    assert unknown_id == -2


def test_abi_header_and_module_versions_match():
    """Contract 1: the published header and the live table agree on the version."""
    import pcre

    header = (
        Path(__file__).resolve().parent.parent
        / "tokenicer"
        / "include"
        / "tokenicer_abi.h"
    )
    match = pcre.search(
        r"#define\s+TOKENICER_ABI_VERSION\s+(\d+)", header.read_text(encoding="utf-8")
    )
    assert match is not None
    assert int(match.group(1)) == native(EngineConfig()).abi_version()


def test_wordpiece_abi_segments_and_checks_capacity(probe):
    assert probe.wordpiece(tokenicer.abi())


def test_abi_saved_unigram_preserves_score_precision(probe):
    assert probe.saved_unigram(tokenicer.abi())


def test_abi_table_is_complete(probe):
    """Contract 1: every advertised capability is present and callable."""
    version, *present = probe.table()
    assert version == native(EngineConfig()).abi_version() == 15
    assert len(present) == 34
    assert all(present), present


def test_abi_validates_bpe_splits_and_argument_bounds(probe):
    assert probe.validate_bpe_splits(tokenicer.abi())


def test_abi_selects_guarded_regex_for_encoding_and_alignment(probe):
    assert probe.guarded_bpe(tokenicer.abi())


def test_abi_decodes_filtered_ids_and_reports_exact_capacity(probe):
    assert probe.decode_filtered(tokenicer.abi())


def test_abi_decodes_wordpiece_first_token_surfaces(probe):
    assert probe.decode_wordpiece(tokenicer.abi())


def test_abi_reports_byte_and_character_offsets_and_clears_failed_alignment(probe):
    assert probe.aligned_bpe(tokenicer.abi())


def test_abi_exact_bpe_does_not_merge_exact_only_subspans(probe):
    assert probe.exact_bpe(tokenicer.abi())


def test_abi_pair_bpe_preserves_simultaneous_merges(probe):
    from tokenicer import abi

    assert probe.pair_bpe(abi()) == ((3, 3), (5, 1))


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("cc") is None,
    reason="requires a POSIX C11 compiler",
)
def test_pypcre_v2_consumer_accepts_append_only_v3(tmp_path):
    source = tmp_path / "pypcre_prefix.c"
    source.write_text(
        r"""
#include "pypcre_abi.h"
#include "tc_regex.h"

static pypcre_pattern *compile(const char *pattern, size_t len,
                             uint32_t flags, char *err, size_t errlen) {
    return (pypcre_pattern *)pattern;
}
static void free_pattern(pypcre_pattern *pattern) {}
static int next_match(pypcre_pattern *pattern, const uint8_t *subject, size_t len,
                      size_t *off, size_t *start, size_t *end) { return 0; }
static int each_match(pypcre_pattern *pattern, const uint8_t *subject, size_t len,
                      pypcre_match_callback callback, void *context) { return 0; }

int main(void) {
    struct {
        PyPcreApi prefix;
        void *new_fields[3];
    } extended = {
        .prefix = {.version = 3, .compile = compile, .free = free_pattern,
                   .next_match = next_match, .for_each_match = each_match},
    };
    if (tc_regex_bind_api(&extended) != 0) return 1;
    extended.prefix.version = 2;
    if (tc_regex_bind_api(&extended) != 0) return 2;
    extended.prefix.version = 1;
    if (tc_regex_bind_api(&extended) == 0) return 3;
    extended.prefix.version = 3;
    extended.prefix.for_each_match = NULL;
    if (tc_regex_bind_api(&extended) == 0) return 4;
    return 0;
}
""",
        encoding="utf-8",
    )
    native = Path(__file__).resolve().parents[1] / "tokenicer" / "_native"
    include = Path(pcre.__file__).resolve().parent / "include"
    executable = tmp_path / "pypcre_prefix"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-I",
            str(native),
            "-I",
            str(include),
            str(source),
            str(native / "tc_regex.c"),
            "-o",
            str(executable),
        ],
        check=True,
    )
    subprocess.run([str(executable)], check=True, timeout=10)
