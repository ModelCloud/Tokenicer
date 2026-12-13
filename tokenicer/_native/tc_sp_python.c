/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * CPython binding for the SentencePiece engine (tc_sentencepiece.c).
 *
 * Both types are created complete by tp_new and have no __init__, so an
 * object cannot be re-initialized while another thread uses it.  Every hot
 * call converts its arguments, releases the GIL for the C work, and builds
 * the Python result after reacquiring it.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "tc_sentencepiece.h"
#include "tc_sp_python.h"

#ifndef Py_BEGIN_CRITICAL_SECTION
/* Before 3.13 the GIL serializes access to the list. */
#define Py_BEGIN_CRITICAL_SECTION(op) {
#define Py_END_CRITICAL_SECTION() }
#endif

typedef struct {
    PyObject_HEAD
    tc_sp_normalizer *normalizer;
} TcSpNormalizerObject;

typedef struct {
    PyObject_HEAD
    tc_sp_model *model;
} TcSpModelObject;

static PyTypeObject TcSpNormalizerType;
static PyTypeObject TcSpModelType;

/* Map an engine code to the exception the Python reference raises. */
static PyObject *tc_sp_raise(int code, const char *index_message) {
    if (code == TC_SP_INDEX) {
        PyErr_SetString(PyExc_IndexError, index_message);
    } else {
        PyErr_SetString(PyExc_MemoryError,
                        "Tokenicer SentencePiece engine could not complete the request");
    }
    return NULL;
}

static int tc_sp_get_uint32_buffer(PyObject *object, Py_buffer *view,
                                   const char *name) {
    if (PyObject_GetBuffer(object, view, PyBUF_SIMPLE) != 0) {
        return -1;
    }
    if (view->len % 4 != 0) {
        PyErr_Format(PyExc_ValueError, "%s must be a uint32 buffer", name);
        PyBuffer_Release(view);
        return -1;
    }
    return 0;
}

/* ------------------------------------------------------------------------ */
/* Normalizer                                                               */
/* ------------------------------------------------------------------------ */

static PyObject *TcSpNormalizer_new(PyTypeObject *type, PyObject *args,
                                    PyObject *keywords) {
    static char *names[] = {"charsmap", "user_blob", "user_offsets", "flags",
                            NULL};
    Py_buffer charsmap;
    Py_buffer user_blob;
    Py_buffer user_offsets;
    PyObject *user_offsets_obj;
    unsigned int flags;
    uint32_t user_count;
    char error[256];
    tc_sp_normalizer *normalizer;
    TcSpNormalizerObject *self;

    if (!PyArg_ParseTupleAndKeywords(args, keywords, "y*y*OI", names,
                                     &charsmap, &user_blob, &user_offsets_obj,
                                     &flags)) {
        return NULL;
    }
    if (tc_sp_get_uint32_buffer(user_offsets_obj, &user_offsets,
                                "user_offsets") != 0) {
        PyBuffer_Release(&charsmap);
        PyBuffer_Release(&user_blob);
        return NULL;
    }
    if (user_offsets.len == 0 || user_offsets.len / 4 - 1 > UINT32_MAX - 1 ||
        (size_t)user_blob.len > UINT32_MAX) {
        PyErr_SetString(PyExc_ValueError,
                        "user_offsets must hold count + 1 uint32 offsets");
        goto fail;
    }
    user_count = (uint32_t)(user_offsets.len / 4 - 1);
    error[0] = '\0';
    Py_BEGIN_ALLOW_THREADS
    normalizer = tc_sp_normalizer_create(
        (const uint8_t *)charsmap.buf, (size_t)charsmap.len,
        (const uint8_t *)user_blob.buf, (size_t)user_blob.len,
        (const uint32_t *)user_offsets.buf, user_count, flags, error,
        sizeof(error));
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&charsmap);
    PyBuffer_Release(&user_blob);
    PyBuffer_Release(&user_offsets);
    if (normalizer == NULL) {
        PyErr_SetString(PyExc_ValueError,
                        error[0] ? error : "invalid SentencePiece normalizer");
        return NULL;
    }
    self = (TcSpNormalizerObject *)type->tp_alloc(type, 0);
    if (self == NULL) {
        tc_sp_normalizer_free(normalizer);
        return NULL;
    }
    self->normalizer = normalizer;
    return (PyObject *)self;

fail:
    PyBuffer_Release(&charsmap);
    PyBuffer_Release(&user_blob);
    PyBuffer_Release(&user_offsets);
    return NULL;
}

static void TcSpNormalizer_dealloc(TcSpNormalizerObject *self) {
    tc_sp_normalizer_free(self->normalizer);
    self->normalizer = NULL;
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static const char tc_sp_array_index[] = "array index out of range";

static PyObject *tc_sp_normalized_bytes(tc_sp_bytes *out) {
    PyObject *result = PyBytes_FromStringAndSize(
        out->length ? (const char *)out->data : "", (Py_ssize_t)out->length);
    tc_sp_bytes_free(out);
    return result;
}

/* normalize(text: str) -> bytes */
static PyObject *TcSpNormalizer_normalize(TcSpNormalizerObject *self,
                                          PyObject *text) {
    const char *data;
    Py_ssize_t length;
    tc_sp_bytes out = {NULL, 0, 0};
    int result;

    if (!PyUnicode_Check(text)) {
        PyErr_SetString(PyExc_TypeError, "text must be str");
        return NULL;
    }
    data = PyUnicode_AsUTF8AndSize(text, &length);
    if (data == NULL) {
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    result = tc_sp_normalize(self->normalizer, (const uint8_t *)data,
                             (size_t)length, &out);
    Py_END_ALLOW_THREADS
    if (result != TC_SP_OK) {
        tc_sp_bytes_free(&out);
        return tc_sp_raise(result, tc_sp_array_index);
    }
    return tc_sp_normalized_bytes(&out);
}

/* normalize_bytes(data: bytes) -> bytes; the C ABI accepts any bytes. */
static PyObject *TcSpNormalizer_normalize_bytes(TcSpNormalizerObject *self,
                                                PyObject *arg) {
    Py_buffer view;
    tc_sp_bytes out = {NULL, 0, 0};
    int result;

    if (PyObject_GetBuffer(arg, &view, PyBUF_SIMPLE) != 0) {
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    result = tc_sp_normalize(self->normalizer, (const uint8_t *)view.buf,
                             (size_t)view.len, &out);
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&view);
    if (result != TC_SP_OK) {
        tc_sp_bytes_free(&out);
        return tc_sp_raise(result, tc_sp_array_index);
    }
    return tc_sp_normalized_bytes(&out);
}

static PyMethodDef TcSpNormalizer_methods[] = {
    {"normalize", (PyCFunction)TcSpNormalizer_normalize, METH_O,
     "Normalize str to SentencePiece-normalized UTF-8 bytes."},
    {"normalize_bytes", (PyCFunction)TcSpNormalizer_normalize_bytes, METH_O,
     "Normalize raw bytes (the C ABI path)."},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject TcSpNormalizerType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "tokenicer._toknicer.SentencePieceNormalizer",
    .tp_basicsize = sizeof(TcSpNormalizerObject),
    .tp_dealloc = (destructor)TcSpNormalizer_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Immutable SentencePiece normalizer.",
    .tp_methods = TcSpNormalizer_methods,
    .tp_new = TcSpNormalizer_new,
};

/* ------------------------------------------------------------------------ */
/* Model                                                                    */
/* ------------------------------------------------------------------------ */

static PyObject *TcSpModel_new(PyTypeObject *type, PyObject *args,
                               PyObject *keywords) {
    static char *names[] = {"blob", "offsets", "types", "scores",
                            "model_type", "trainer_unk_id", "flags",
                            "unk_surface", NULL};
    Py_buffer blob;
    Py_buffer offsets;
    Py_buffer types;
    Py_buffer scores;
    Py_buffer unk_surface;
    PyObject *offsets_obj;
    PyObject *scores_obj;
    int model_type;
    int trainer_unk_id;
    unsigned int flags;
    uint32_t count;
    char error[256];
    tc_sp_model *model;
    TcSpModelObject *self;

    if (!PyArg_ParseTupleAndKeywords(args, keywords, "y*Oy*OiiIy*", names,
                                     &blob, &offsets_obj, &types, &scores_obj,
                                     &model_type, &trainer_unk_id, &flags,
                                     &unk_surface)) {
        return NULL;
    }
    if (tc_sp_get_uint32_buffer(offsets_obj, &offsets, "offsets") != 0) {
        PyBuffer_Release(&blob);
        PyBuffer_Release(&types);
        PyBuffer_Release(&unk_surface);
        return NULL;
    }
    if (tc_sp_get_uint32_buffer(scores_obj, &scores, "scores") != 0) {
        PyBuffer_Release(&blob);
        PyBuffer_Release(&types);
        PyBuffer_Release(&unk_surface);
        PyBuffer_Release(&offsets);
        return NULL;
    }
    if (offsets.len < 8 || (size_t)blob.len > UINT32_MAX ||
        offsets.len / 4 - 1 >= INT32_MAX) {
        PyErr_SetString(PyExc_ValueError,
                        "offsets must hold count + 1 uint32 offsets");
        goto fail;
    }
    count = (uint32_t)(offsets.len / 4 - 1);
    if (types.len != (Py_ssize_t)count || scores.len != (Py_ssize_t)count * 4) {
        PyErr_SetString(PyExc_ValueError,
                        "types and scores must be parallel to the pieces");
        goto fail;
    }
    error[0] = '\0';
    Py_BEGIN_ALLOW_THREADS
    model = tc_sp_model_create(
        (const uint8_t *)blob.buf, (size_t)blob.len,
        (const uint32_t *)offsets.buf, count, (const uint8_t *)types.buf,
        (const float *)scores.buf, model_type, (int32_t)trainer_unk_id, flags,
        (const uint8_t *)unk_surface.buf, (size_t)unk_surface.len, error,
        sizeof(error));
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&blob);
    PyBuffer_Release(&offsets);
    PyBuffer_Release(&types);
    PyBuffer_Release(&scores);
    PyBuffer_Release(&unk_surface);
    if (model == NULL) {
        PyErr_SetString(PyExc_ValueError,
                        error[0] ? error : "invalid SentencePiece model");
        return NULL;
    }
    self = (TcSpModelObject *)type->tp_alloc(type, 0);
    if (self == NULL) {
        tc_sp_model_free(model);
        return NULL;
    }
    self->model = model;
    return (PyObject *)self;

fail:
    PyBuffer_Release(&blob);
    PyBuffer_Release(&offsets);
    PyBuffer_Release(&types);
    PyBuffer_Release(&scores);
    PyBuffer_Release(&unk_surface);
    return NULL;
}

static void TcSpModel_dealloc(TcSpModelObject *self) {
    tc_sp_model_free(self->model);
    self->model = NULL;
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static const char tc_sp_list_index[] = "list index out of range";

static PyObject *tc_sp_ids_to_list(const int32_t *ids, size_t length) {
    PyObject *list = PyList_New((Py_ssize_t)length);
    size_t i;
    if (list == NULL) {
        return NULL;
    }
    for (i = 0; i < length; i++) {
        PyObject *item = PyLong_FromLong((long)ids[i]);
        if (item == NULL) {
            Py_DECREF(list);
            return NULL;
        }
        PyList_SET_ITEM(list, (Py_ssize_t)i, item);
    }
    return list;
}

static int tc_sp_encode_bytes_ids(TcSpModelObject *self, const uint8_t *data,
                                  size_t length, tc_sp_ids *ids) {
    int result;
    Py_BEGIN_ALLOW_THREADS
    result = tc_sp_encode_ids(self->model, data, length, ids);
    Py_END_ALLOW_THREADS
    return result;
}

/* encode_ids(data: bytes) -> list[int] */
static PyObject *TcSpModel_encode_ids(TcSpModelObject *self, PyObject *arg) {
    Py_buffer view;
    tc_sp_ids ids = {NULL, 0, 0};
    int result;
    PyObject *list;

    if (PyObject_GetBuffer(arg, &view, PyBUF_SIMPLE) != 0) {
        return NULL;
    }
    result = tc_sp_encode_bytes_ids(self, (const uint8_t *)view.buf,
                                    (size_t)view.len, &ids);
    PyBuffer_Release(&view);
    if (result != TC_SP_OK) {
        tc_sp_ids_free(&ids);
        return tc_sp_raise(result, tc_sp_list_index);
    }
    list = tc_sp_ids_to_list(ids.ids, ids.length);
    tc_sp_ids_free(&ids);
    return list;
}

/*
 * encode_text_ids(normalizer, text: str) -> list[int]
 * Normalize and segment in one GIL-free section.
 */
static PyObject *TcSpModel_encode_text_ids(TcSpModelObject *self,
                                           PyObject *args) {
    PyObject *normalizer_obj;
    PyObject *text;
    const char *data;
    Py_ssize_t length;
    tc_sp_bytes normalized = {NULL, 0, 0};
    tc_sp_ids ids = {NULL, 0, 0};
    int result;
    PyObject *list;
    const tc_sp_normalizer *normalizer;

    if (!PyArg_ParseTuple(args, "O!U", &TcSpNormalizerType, &normalizer_obj,
                          &text)) {
        return NULL;
    }
    normalizer = ((TcSpNormalizerObject *)normalizer_obj)->normalizer;
    data = PyUnicode_AsUTF8AndSize(text, &length);
    if (data == NULL) {
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    result = tc_sp_normalize(normalizer, (const uint8_t *)data, (size_t)length,
                             &normalized);
    if (result == TC_SP_OK) {
        result = tc_sp_encode_ids(self->model, normalized.data,
                                  normalized.length, &ids);
        /* Distinguish a normalizer index error from an encoder one. */
        if (result == TC_SP_INDEX) {
            result = TC_SP_INDEX - 100;
        }
    }
    Py_END_ALLOW_THREADS
    tc_sp_bytes_free(&normalized);
    if (result != TC_SP_OK) {
        tc_sp_ids_free(&ids);
        if (result == TC_SP_INDEX - 100) {
            return tc_sp_raise(TC_SP_INDEX, tc_sp_list_index);
        }
        return tc_sp_raise(result, tc_sp_array_index);
    }
    list = tc_sp_ids_to_list(ids.ids, ids.length);
    tc_sp_ids_free(&ids);
    return list;
}

/* encode(data: bytes) -> list[tuple[bytes, int]] */
static PyObject *TcSpModel_encode(TcSpModelObject *self, PyObject *arg) {
    Py_buffer view;
    tc_sp_spans spans = {NULL, 0, 0};
    int result;
    PyObject *list;
    size_t i;

    if (PyObject_GetBuffer(arg, &view, PyBUF_SIMPLE) != 0) {
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    result = tc_sp_segment(self->model, (const uint8_t *)view.buf,
                           (size_t)view.len, &spans);
    Py_END_ALLOW_THREADS
    if (result != TC_SP_OK) {
        PyBuffer_Release(&view);
        tc_sp_spans_free(&spans);
        return tc_sp_raise(result, tc_sp_list_index);
    }
    list = PyList_New((Py_ssize_t)spans.length);
    for (i = 0; list != NULL && i < spans.length; i++) {
        const tc_sp_span *span = &spans.items[i];
        PyObject *item = Py_BuildValue(
            "(y#l)", (const char *)view.buf + span->start,
            (Py_ssize_t)(span->end - span->start), (long)span->id);
        if (item == NULL) {
            Py_CLEAR(list);
            break;
        }
        PyList_SET_ITEM(list, (Py_ssize_t)i, item);
    }
    PyBuffer_Release(&view);
    tc_sp_spans_free(&spans);
    return list;
}

/*
 * Copy exact ints out of a list.  Returns 1 on success, 0 when the list
 * holds anything the Python reference must interpret, -1 on error.
 */
static int tc_sp_read_ids(PyObject *list, int64_t **out, size_t *count) {
    Py_ssize_t size;
    Py_ssize_t i;
    int64_t *ids;
    int status = 1;

    *out = NULL;
    *count = 0;
    Py_BEGIN_CRITICAL_SECTION(list);
    size = PyList_GET_SIZE(list);
    ids = (int64_t *)malloc((size_t)(size ? size : 1) * sizeof(int64_t));
    if (ids == NULL) {
        status = -1;
    }
    for (i = 0; status == 1 && i < size; i++) {
        PyObject *item = PyList_GET_ITEM(list, i);
        int overflow = 0;
        long long value;
        if (!PyLong_CheckExact(item)) {
            status = 0;
            break;
        }
#if PY_VERSION_HEX >= 0x030C0000 && !defined(Py_LIMITED_API)
        if (PyUnstable_Long_IsCompact((PyLongObject *)item)) {
            ids[i] = (int64_t)PyUnstable_Long_CompactValue((PyLongObject *)item);
            continue;
        }
#endif
        value = PyLong_AsLongLongAndOverflow(item, &overflow);
        if (overflow || (value == -1 && PyErr_Occurred())) {
            PyErr_Clear();
            status = 0;
            break;
        }
        ids[i] = (int64_t)value;
    }
    Py_END_CRITICAL_SECTION();
    if (status != 1) {
        free(ids);
        if (status < 0) {
            PyErr_NoMemory();
        }
        return status;
    }
    *out = ids;
    *count = (size_t)size;
    return 1;
}

/*
 * decode(ids: list[int], denormalizer: SentencePieceNormalizer | None)
 *     -> str | None
 *
 * None asks the caller to run the Python reference, which then raises the
 * reference error (invalid id, malformed byte piece) or handles id objects
 * that are not exact ints.
 */
static PyObject *TcSpModel_decode(TcSpModelObject *self, PyObject *args) {
    PyObject *list;
    PyObject *denormalizer_obj;
    const tc_sp_normalizer *denormalizer = NULL;
    int64_t *ids;
    size_t count;
    tc_sp_bytes decoded = {NULL, 0, 0};
    tc_sp_bytes normalized = {NULL, 0, 0};
    int status;
    int result;
    PyObject *text;

    if (!PyArg_ParseTuple(args, "OO", &list, &denormalizer_obj)) {
        return NULL;
    }
    if (!PyList_CheckExact(list)) {
        Py_RETURN_NONE;
    }
    if (denormalizer_obj != Py_None) {
        if (!PyObject_TypeCheck(denormalizer_obj, &TcSpNormalizerType)) {
            PyErr_SetString(PyExc_TypeError,
                            "denormalizer must be a SentencePieceNormalizer");
            return NULL;
        }
        denormalizer = ((TcSpNormalizerObject *)denormalizer_obj)->normalizer;
    }
    status = tc_sp_read_ids(list, &ids, &count);
    if (status <= 0) {
        if (status < 0) {
            return NULL;
        }
        Py_RETURN_NONE;
    }
    Py_BEGIN_ALLOW_THREADS
    result = tc_sp_decode(self->model, ids, count, &decoded);
    if (result == TC_SP_OK && denormalizer != NULL) {
        result = tc_sp_normalize(denormalizer, decoded.data, decoded.length,
                                 &normalized);
    }
    Py_END_ALLOW_THREADS
    free(ids);
    if (result == TC_SP_INVALID_ID || result == TC_SP_UNSUPPORTED) {
        tc_sp_bytes_free(&decoded);
        tc_sp_bytes_free(&normalized);
        Py_RETURN_NONE;
    }
    if (result != TC_SP_OK) {
        tc_sp_bytes_free(&decoded);
        tc_sp_bytes_free(&normalized);
        return tc_sp_raise(result, tc_sp_array_index);
    }
    if (denormalizer != NULL) {
        text = PyUnicode_DecodeUTF8(
            normalized.length ? (const char *)normalized.data : "",
            (Py_ssize_t)normalized.length, "replace");
    } else {
        text = PyUnicode_DecodeUTF8(
            decoded.length ? (const char *)decoded.data : "",
            (Py_ssize_t)decoded.length, NULL);
        if (text == NULL && PyErr_ExceptionMatches(PyExc_UnicodeDecodeError)) {
            /* Pieces from a parsed model are valid UTF-8; stay exact. */
            PyErr_Clear();
            tc_sp_bytes_free(&decoded);
            Py_RETURN_NONE;
        }
    }
    tc_sp_bytes_free(&decoded);
    tc_sp_bytes_free(&normalized);
    return text;
}

static PyObject *TcSpModel_get_unk_id(TcSpModelObject *self, void *closure) {
    (void)closure;
    return PyLong_FromLong((long)tc_sp_model_unk_id(self->model));
}

static PyMethodDef TcSpModel_methods[] = {
    {"encode_ids", (PyCFunction)TcSpModel_encode_ids, METH_O,
     "Segment normalized bytes into ids."},
    {"encode_text_ids", (PyCFunction)TcSpModel_encode_text_ids, METH_VARARGS,
     "Normalize text and segment it into ids."},
    {"encode", (PyCFunction)TcSpModel_encode, METH_O,
     "Segment normalized bytes into (piece, id) pairs."},
    {"decode", (PyCFunction)TcSpModel_decode, METH_VARARGS,
     "Decode exact int ids, or return None for the Python reference."},
    {NULL, NULL, 0, NULL},
};

static PyGetSetDef TcSpModel_getset[] = {
    {"unk_id", (getter)TcSpModel_get_unk_id, NULL, "Resolved unknown id.", NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

static PyTypeObject TcSpModelType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "tokenicer._toknicer.SentencePieceModel",
    .tp_basicsize = sizeof(TcSpModelObject),
    .tp_dealloc = (destructor)TcSpModel_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Immutable SentencePiece vocabulary and segmenter.",
    .tp_methods = TcSpModel_methods,
    .tp_getset = TcSpModel_getset,
    .tp_new = TcSpModel_new,
};

/* utf8_replace(data: bytes) -> bytes, the C ABI's decode replacement. */
static PyObject *tc_sp_module_utf8_replace(PyObject *module, PyObject *arg) {
    Py_buffer view;
    tc_sp_bytes out = {NULL, 0, 0};
    int result;
    (void)module;
    if (PyObject_GetBuffer(arg, &view, PyBUF_SIMPLE) != 0) {
        return NULL;
    }
    result = tc_sp_utf8_replace((const uint8_t *)view.buf, (size_t)view.len, &out);
    PyBuffer_Release(&view);
    if (result != TC_SP_OK) {
        tc_sp_bytes_free(&out);
        return PyErr_NoMemory();
    }
    return tc_sp_normalized_bytes(&out);
}

static PyTypeObject TcSavedUnigramType;

static PyObject *TcSavedUnigram_new(PyTypeObject *type, PyObject *args,
                                    PyObject *keywords) {
    static char *names[] = {"blob", "offsets", "scores", "unk_id", "byte_ids", NULL};
    Py_buffer blob, offsets, scores, byte_ids;
    int unk_id;
    tc_sp_model *model = NULL;

    if (!PyArg_ParseTupleAndKeywords(args, keywords, "y*y*y*iy*", names,
                                     &blob, &offsets, &scores, &unk_id, &byte_ids)) {
        return NULL;
    }
    if (offsets.len >= 8 && offsets.len % 4 == 0 &&
        (uintptr_t)offsets.buf % _Alignof(uint32_t) == 0 &&
        offsets.len / 4 - 1 < INT32_MAX && scores.len % sizeof(double) == 0 &&
        (size_t)scores.len / sizeof(double) == (size_t)offsets.len / 4 - 1 &&
        (byte_ids.len == 0 || byte_ids.len == 256 * sizeof(int32_t))) {
        Py_BEGIN_ALLOW_THREADS
        model = tc_sp_saved_unigram_create(
            blob.buf, (size_t)blob.len, offsets.buf, (uint32_t)(offsets.len / 4 - 1),
            scores.buf, unk_id, byte_ids.len ? byte_ids.buf : NULL);
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&blob);
    PyBuffer_Release(&offsets);
    PyBuffer_Release(&scores);
    PyBuffer_Release(&byte_ids);
    if (model == NULL) {
        PyErr_SetString(PyExc_ValueError, "invalid saved Unigram model");
        return NULL;
    }
    TcSpModelObject *self = (TcSpModelObject *)type->tp_alloc(type, 0);
    if (self == NULL) {
        tc_sp_model_free(model);
        return NULL;
    }
    self->model = model;
    return (PyObject *)self;
}

static PyObject *TcSavedUnigram_encode_merged_next(TcSpModelObject *self,
                                                   PyObject *args) {
    PyObject *text;
    int delimiter;
    Py_ssize_t length;
    tc_sp_ids ids = {NULL, 0, 0};

    if (!PyArg_ParseTuple(args, "Ui", &text, &delimiter)) {
        return NULL;
    }
    if (delimiter < 0 || delimiter > 127) {
        PyErr_SetString(PyExc_ValueError, "delimiter must be an ASCII byte");
        return NULL;
    }
    const char *data = PyUnicode_AsUTF8AndSize(text, &length);
    if (data == NULL) {
        return NULL;
    }
    int status;
    Py_BEGIN_ALLOW_THREADS
    status = tc_sp_saved_unigram_encode_merged_next(
        self->model, (const uint8_t *)data, (size_t)length, (uint8_t)delimiter, &ids);
    Py_END_ALLOW_THREADS
    if (status != TC_SP_OK) {
        tc_sp_ids_free(&ids);
        return tc_sp_raise(status, tc_sp_list_index);
    }
    PyObject *result = tc_sp_ids_to_list(ids.ids, ids.length);
    tc_sp_ids_free(&ids);
    return result;
}

static PyObject *TcSavedUnigram_encode_aligned(TcSpModelObject *self, PyObject *arg) {
    Py_ssize_t length;
    const char *data = PyUnicode_AsUTF8AndSize(arg, &length);
    if (data == NULL) {
        return NULL;
    }
    tc_sp_spans spans = {0};
    int status;
    Py_BEGIN_ALLOW_THREADS
    status = tc_sp_saved_unigram_align(self->model, (const uint8_t *)data,
                                       (size_t)length, &spans);
    Py_END_ALLOW_THREADS
    if (status != TC_SP_OK) {
        return tc_sp_raise(status, tc_sp_list_index);
    }
    /* There is at most one output ID per input byte. */
    PyObject *result = PyList_New((Py_ssize_t)spans.length);
    if (result != NULL) {
        for (size_t i = 0; i < spans.length; i++) {
            const tc_sp_span *span = &spans.items[i];
            PyObject *item = Py_BuildValue("(inn)", (int)span->id,
                                           (Py_ssize_t)span->start,
                                           (Py_ssize_t)span->end);
            if (item == NULL) {
                Py_CLEAR(result);
                break;
            }
            PyList_SET_ITEM(result, (Py_ssize_t)i, item);
        }
    }
    tc_sp_spans_free(&spans);
    return result;
}

static PyMethodDef TcSavedUnigram_methods[] = {
    {"encode_ids", (PyCFunction)TcSpModel_encode_ids, METH_O,
     "Encode pre-tokenized UTF-8 text as saved Unigram token IDs."},
    {"encode_merged_next", (PyCFunction)TcSavedUnigram_encode_merged_next, METH_VARARGS,
     "Split Unicode text before each ASCII delimiter and encode the pieces."},
    {"encode_aligned", (PyCFunction)TcSavedUnigram_encode_aligned, METH_O,
     "Encode one normalized piece with Unicode scalar offsets."},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject TcSavedUnigramType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "tokenicer._toknicer.SavedUnigram",
    .tp_basicsize = sizeof(TcSpModelObject),
    .tp_dealloc = (destructor)TcSpModel_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Immutable saved Unigram segmenter with double-precision scores.",
    .tp_methods = TcSavedUnigram_methods,
    .tp_new = TcSavedUnigram_new,
};

static PyMethodDef tc_sp_module_methods[] = {
    {"sentencepiece_utf8_replace", tc_sp_module_utf8_replace, METH_O,
     "Replace ill-formed UTF-8 like bytes.decode('utf-8', 'replace')."},
    {NULL, NULL, 0, NULL},
};

int tc_sp_register(PyObject *module) {
    if (PyType_Ready(&TcSpNormalizerType) < 0 ||
        PyType_Ready(&TcSpModelType) < 0) {
        return -1;
    }
    Py_INCREF(&TcSpNormalizerType);
    if (PyModule_AddObject(module, "SentencePieceNormalizer",
                           (PyObject *)&TcSpNormalizerType) < 0) {
        Py_DECREF(&TcSpNormalizerType);
        return -1;
    }
    Py_INCREF(&TcSpModelType);
    if (PyModule_AddObject(module, "SentencePieceModel",
                           (PyObject *)&TcSpModelType) < 0) {
        Py_DECREF(&TcSpModelType);
        return -1;
    }
    if (PyModule_AddType(module, &TcSavedUnigramType) < 0) {
        return -1;
    }
    return PyModule_AddFunctions(module, tc_sp_module_methods);
}
