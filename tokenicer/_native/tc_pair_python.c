/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "tc_bpe.h"
#include "tc_pair_python.h"

typedef struct {
    PyObject_HEAD
    tokenicer_pair_bpe *table;
} TcPairBPEObject;

static void TcPairBPE_dealloc(TcPairBPEObject *self) {
    tc_pair_bpe_destroy(self->table);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static uint32_t *tc_pair_copy_buffer(const Py_buffer *input) {
    uint32_t *copy = NULL;
    if (input->len) {
        copy = malloc((size_t)input->len);
        if (copy != NULL) {
            memcpy(copy, input->buf, (size_t)input->len);
        }
    }
    return copy;
}

static PyObject *TcPairBPE_new(PyTypeObject *type, PyObject *args,
                               PyObject *kwargs) {
    Py_buffer input = {0};
    Py_buffer characters = {0};
    Py_buffer outputs = {0};
    const char *pattern = NULL;
    Py_ssize_t pattern_length = 0;
    tokenicer_pair_bpe_text_spec spec = {0};
    uint32_t *merges = NULL, *character_symbols = NULL, *output_ids = NULL;
    tokenicer_pair_bpe *table;
    TcPairBPEObject *self = NULL;
    uint32_t count;
    static char *names[] = {"merges", "pattern", "characters", "outputs", NULL};

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "y*|s#y*y*", names, &input,
                                     &pattern, &pattern_length, &characters,
                                     &outputs)) {
        return NULL;
    }
    if ((size_t)input.len % (3 * sizeof(uint32_t)) != 0 ||
        (size_t)input.len / (3 * sizeof(uint32_t)) > UINT32_MAX ||
        (size_t)characters.len % (3 * sizeof(uint32_t)) != 0 ||
        (size_t)characters.len / (3 * sizeof(uint32_t)) > UINT32_MAX ||
        (size_t)outputs.len % (2 * sizeof(uint32_t)) != 0 ||
        (size_t)outputs.len / (2 * sizeof(uint32_t)) > UINT32_MAX) {
        PyErr_SetString(PyExc_ValueError, "Invalid pair-ranked BPE buffers");
        goto done;
    }
    merges = tc_pair_copy_buffer(&input);
    character_symbols = tc_pair_copy_buffer(&characters);
    output_ids = tc_pair_copy_buffer(&outputs);
    if ((input.len && merges == NULL) ||
        (characters.len && character_symbols == NULL) ||
        (outputs.len && output_ids == NULL)) {
        PyErr_NoMemory();
        goto done;
    }
    count = (uint32_t)((size_t)input.len / (3 * sizeof(uint32_t)));
    spec = (tokenicer_pair_bpe_text_spec){
        sizeof(spec), pattern, (size_t)pattern_length, character_symbols,
        (uint32_t)((size_t)characters.len / (3 * sizeof(uint32_t))), output_ids,
        (uint32_t)((size_t)outputs.len / (2 * sizeof(uint32_t)))
    };
    Py_BEGIN_ALLOW_THREADS
    table = tc_pair_bpe_create(merges, count, pattern ? &spec : NULL);
    Py_END_ALLOW_THREADS
    if (table == NULL) {
        PyErr_SetString(PyExc_ValueError, "Could not create the pair-ranked table");
        goto done;
    }
    self = (TcPairBPEObject *)type->tp_alloc(type, 0);
    if (self == NULL) {
        tc_pair_bpe_destroy(table);
        goto done;
    }
    self->table = table;

done:
    PyBuffer_Release(&input);
    PyBuffer_Release(&characters);
    PyBuffer_Release(&outputs);
    free(merges);
    free(character_symbols);
    free(output_ids);
    return (PyObject *)self;
}

static PyObject *tc_pair_list(const uint32_t *items, size_t count) {
    PyObject *result;
    size_t i;
    if (count > PY_SSIZE_T_MAX) {
        return PyErr_NoMemory();
    }
    result = PyList_New((Py_ssize_t)count);
    for (i = 0; result != NULL && i < count; i++) {
        PyObject *value = PyLong_FromUnsignedLong(items[i]);
        if (value == NULL) {
            Py_CLEAR(result);
            break;
        }
        PyList_SET_ITEM(result, (Py_ssize_t)i, value);
    }
    return result;
}

static PyObject *TcPairBPE_segment(TcPairBPEObject *self, PyObject *arg) {
    Py_buffer input;
    uint32_t stack_symbols[128];
    uint32_t *symbols = stack_symbols;
    size_t count, output_count;
    int status;
    PyObject *result;

    if (PyObject_GetBuffer(arg, &input, PyBUF_SIMPLE) != 0) {
        return NULL;
    }
    count = (size_t)input.len / sizeof(*symbols);
    if ((size_t)input.len % sizeof(*symbols) != 0 || count > INT32_MAX) {
        PyBuffer_Release(&input);
        PyErr_SetString(PyExc_ValueError, "Expected a uint32 symbol sequence");
        return NULL;
    }
    if (count > 128) {
        symbols = malloc((size_t)input.len);
        if (symbols == NULL) {
            PyBuffer_Release(&input);
            return PyErr_NoMemory();
        }
    }
    if (count) {
        memcpy(symbols, input.buf, (size_t)input.len);
    }
    PyBuffer_Release(&input);
    Py_BEGIN_ALLOW_THREADS
    status = tc_pair_bpe_segment(self->table, symbols, count, &output_count);
    Py_END_ALLOW_THREADS
    result = status == 0 ? tc_pair_list(symbols, output_count) : PyErr_NoMemory();
    if (symbols != stack_symbols) {
        free(symbols);
    }
    return result;
}

static PyObject *TcPairBPE_encode(TcPairBPEObject *self, PyObject *text) {
    tokenicer_buffer output = {0};
    Py_ssize_t length;
    const char *utf8 = PyUnicode_AsUTF8AndSize(text, &length);
    int status;
    PyObject *result;

    if (utf8 == NULL) {
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    status = tc_pair_bpe_encode(self->table, (const uint8_t *)utf8, (size_t)length,
                                &output);
    Py_END_ALLOW_THREADS
    result = status == 0 ? tc_pair_list(output.ids, output.length) : PyErr_NoMemory();
    free(output.ids);
    return result;
}

static PyMethodDef TcPairBPE_methods[] = {
    {"encode", (PyCFunction)TcPairBPE_encode, METH_O,
     "Split text and emit pair-BPE token IDs."},
    {"segment", (PyCFunction)TcPairBPE_segment, METH_O,
     "Segment a uint32 symbol sequence."},
    {NULL, NULL, 0, NULL}
};

static PyTypeObject TcPairBPEType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "tokenicer._toknicer.PairBPE",
    .tp_basicsize = sizeof(TcPairBPEObject),
    .tp_dealloc = (destructor)TcPairBPE_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = TcPairBPE_methods,
    .tp_new = TcPairBPE_new,
};

int tc_pair_register(PyObject *module) {
    if (PyType_Ready(&TcPairBPEType) < 0) {
        return -1;
    }
    return PyModule_AddObjectRef(module, "PairBPE", (PyObject *)&TcPairBPEType);
}
