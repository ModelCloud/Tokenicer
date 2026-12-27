/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * CPython binding for the Tokenicer BPE engine.
 *
 * Design rules:
 *   - The Python-visible object is immutable after __init__.
 *   - Every hot loop runs with the GIL released and touches only C memory.
 *   - All C allocations are owned by one function and freed on every path.
 *   - No Python API is called while the GIL is released.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
#else
#include <pthread.h>
#endif

#include "tc_encoder.h"
#include "tc_bpe.h"
#include "tc_cache.h"
#include "tc_parallel.h"
#include "tc_regex.h"
#include "tc_abi.h"
#include "tc_sp_python.h"
#include "tc_pair_python.h"
#include "pypcre_abi.h"

/* The module and the published C ABI share one version number. */
#define TC_ABI_VERSION TOKENICER_ABI_VERSION

typedef struct {
    PyObject_HEAD
    tc_encoder *encoder;
    _Atomic(PyObject *) *shared_ids;
    uint32_t shared_count;
#ifdef Py_GIL_DISABLED
    _Atomic uint64_t shared_owner;
#endif
} TcEncoderObject;

/*
 * Reusable per-thread buffers for encode/decode.  Both paths run once per
 * request and a fresh malloc/free per call is a measurable share of the cost.
 */
typedef struct {
    uint8_t *bytes;
    size_t capacity;
    uint32_t *ids;
    size_t ids_capacity;
} tc_decode_scratch;

static tc_decode_scratch *tc_decode_scratch_get(void);
static int tc_decode_scratch_reserve(tc_decode_scratch *scratch,
                                     size_t capacity);
static int tc_scratch_ids_reserve(tc_decode_scratch *scratch,
                                  size_t capacity);
static void tc_scratch_trim(tc_decode_scratch *scratch);

static void tc_shared_ids_clear(TcEncoderObject *self) {
    uint32_t index;

    for (index = 0; index < self->shared_count; index++) {
        PyObject *item = atomic_load_explicit(&self->shared_ids[index],
                                            memory_order_acquire);
        Py_XDECREF(item);
    }
    free(self->shared_ids);
    self->shared_ids = NULL;
    self->shared_count = 0;
}

static void tc_shared_ids_build(TcEncoderObject *self) {
    uint32_t max_id;
    uint32_t size;
    uint32_t index;
    _Atomic(PyObject *) *slots;

    tc_shared_ids_clear(self);
    if (PY_VERSION_HEX < 0x030C0000 || self->encoder == NULL) {
        return;
    }
    max_id = tc_encoder_max_id(self->encoder);
    if (max_id == 0 || max_id >= (1u << 20)) {
        return;
    }
    /* One lazily populated slot per ID, owned for this encoder lifetime. */
    size = max_id + 1u;
    slots = (_Atomic(PyObject *) *)calloc(size, sizeof(*slots));
    if (slots == NULL) {
        return;
    }
    for (index = 0; index < size; index++) {
        atomic_init(&slots[index], NULL);
    }
    self->shared_ids = slots;
    self->shared_count = size;
#ifdef Py_GIL_DISABLED
    atomic_init(&self->shared_owner, 0);
#endif
}

/* Entries borrow from the output lists still owned by the current batch. */
#define TC_BATCH_ID_SLOTS 1024u
#define TC_LARGE_BATCH_BANK_BITS 13u
#define TC_LARGE_BATCH_BANK_SIZE (1u << TC_LARGE_BATCH_BANK_BITS)
#define TC_LARGE_BATCH_ID_SLOTS (2u * TC_LARGE_BATCH_BANK_SIZE)
#define TC_PYTHON_SMALL_IDS 257u
typedef struct {
    uint32_t id;
    PyObject *value;
} tc_batch_id_slot;

typedef struct {
    tc_batch_id_slot *slots;
    size_t mask;
} tc_batch_id_cache;

static inline tc_batch_id_slot *tc_batch_id_slot_for(const tc_batch_id_cache *cache,
                                                     uint32_t id) {
    if (cache->mask == TC_LARGE_BATCH_ID_SLOTS - 1u) {
        size_t home = id & (TC_LARGE_BATCH_BANK_SIZE - 1u);
        tc_batch_id_slot *first = &cache->slots[home];
        if (first->value != NULL && first->id != id) {
            /* Preserve the first entry and give collisions a separate index. */
            uint32_t mixed = id * UINT32_C(0x9e3779b1);
            size_t alternate = mixed >> (32u - TC_LARGE_BATCH_BANK_BITS);
            return &cache->slots[TC_LARGE_BATCH_BANK_SIZE + alternate];
        }
        return first;
    }
    return &cache->slots[id & cache->mask];
}

static uint32_t tc_id_cache_count(TcEncoderObject *self, size_t length) {
#ifdef Py_GIL_DISABLED
    if (length != 0 && self->shared_count != 0) {
        /* The first thread state to return IDs may reuse cached PyLongs.
         * Other threads allocate their own to avoid contending on refcounts. */
        uint64_t current = PyThreadState_GetID(PyThreadState_Get());
        uint64_t owner =
            atomic_load_explicit(&self->shared_owner, memory_order_relaxed);
        if (owner == 0 &&
            atomic_compare_exchange_strong_explicit(
                &self->shared_owner, &owner, current,
                memory_order_relaxed, memory_order_relaxed)) {
            owner = current;
        }
        if (owner != current) {
            return 0;
        }
    }
#else
    (void)length;
#endif
    return self->shared_count;
}

static PyObject *tc_ids_to_list(TcEncoderObject *self, const uint32_t *ids,
                                size_t length, uint32_t shared_count,
                                const tc_batch_id_cache *local) {
    PyObject *list = PyList_New((Py_ssize_t)length);
    size_t index;

    if (list == NULL) {
        return NULL;
    }
    for (index = 0; index < length; index++) {
        uint32_t id = ids[index];
        PyObject *item = NULL;
        if (id < shared_count) {
            item = atomic_load_explicit(&self->shared_ids[id],
                                        memory_order_acquire);
            if (item == NULL) {
                PyObject *fresh = PyLong_FromUnsignedLong((unsigned long)id);
                PyObject *expected = NULL;
                if (fresh == NULL) {
                    Py_DECREF(list);
                    return NULL;
                }
                if (atomic_compare_exchange_strong_explicit(
                        &self->shared_ids[id], &expected, fresh,
                        memory_order_acq_rel, memory_order_acquire)) {
                    /* Transfer the original reference to the encoder. */
                    item = fresh;
                } else {
                    Py_DECREF(fresh);
                    item = expected;
                }
            }
            Py_INCREF(item);
        } else {
            tc_batch_id_slot *slot =
                local == NULL ? NULL : tc_batch_id_slot_for(local, id);
            if (slot != NULL && slot->value != NULL && slot->id == id) {
                item = Py_NewRef(slot->value);
            } else {
                item = PyLong_FromUnsignedLong((unsigned long)id);
                if (item == NULL) {
                    Py_DECREF(list);
                    return NULL;
                }
                if (slot != NULL) {
                    slot->id = id;
                    slot->value = item;
                }
            }
        }
        PyList_SET_ITEM(list, (Py_ssize_t)index, item);
    }
    return list;
}

static PyObject *tc_error_from_code(int code) {
    if (code == -2) {
        size_t length = 0;
        const uint8_t *missing = tc_bpe_last_missing(&length);
        PyObject *key = PyBytes_FromStringAndSize((const char *)missing,
                                                  (Py_ssize_t)length);
        if (key == NULL) {
            return NULL;
        }
        PyErr_SetObject(PyExc_KeyError, key);
        Py_DECREF(key);
        return NULL;
    } else {
        PyErr_SetString(PyExc_MemoryError,
                        "Tokenicer native encoder could not complete the request");
    }
    return NULL;
}

static int TcEncoder_init(TcEncoderObject *self, PyObject *args,
                          PyObject *keywords) {
    PyObject *pattern_obj;
    PyObject *blob_obj;
    PyObject *offsets_obj;
    PyObject *ranks_obj;
    PyObject *token_ids_obj = NULL;
    PyObject *ranked_count_obj = NULL;
    PyObject *alternate_obj = NULL;
    PyObject *guard_obj = NULL;
    Py_buffer blob_view;
    Py_buffer offsets_view;
    Py_buffer ranks_view;
    Py_buffer token_ids_view;
    int has_token_ids = 0;
    const char *pattern;
    const char *alternate = NULL;
    Py_ssize_t pattern_length, alternate_length = 0;
    uint32_t count, ranked_count;
    char error[256];
    tc_encoder *encoder;

    (void)keywords;
    if (!PyArg_ParseTuple(args, "OOOO|OOOO", &pattern_obj, &blob_obj,
                          &offsets_obj, &ranks_obj, &token_ids_obj,
                          &ranked_count_obj, &alternate_obj, &guard_obj)) {
        return -1;
    }
    if (!PyUnicode_Check(pattern_obj)) {
        PyErr_SetString(PyExc_TypeError, "pattern must be str");
        return -1;
    }
    pattern = PyUnicode_AsUTF8AndSize(pattern_obj, &pattern_length);
    if (pattern == NULL) {
        return -1;
    }
    if (alternate_obj != NULL) {
        if (!PyUnicode_Check(alternate_obj) || guard_obj == NULL ||
            !PyBytes_Check(guard_obj)) {
            PyErr_SetString(PyExc_TypeError,
                            "alternate pattern and Unicode guard must be str and bytes");
            return -1;
        }
        alternate = PyUnicode_AsUTF8AndSize(alternate_obj, &alternate_length);
        if (alternate == NULL) {
            return -1;
        }
    }
    if (PyObject_GetBuffer(blob_obj, &blob_view, PyBUF_SIMPLE) != 0) {
        return -1;
    }
    if (PyObject_GetBuffer(offsets_obj, &offsets_view, PyBUF_SIMPLE) != 0) {
        PyBuffer_Release(&blob_view);
        return -1;
    }
    if (PyObject_GetBuffer(ranks_obj, &ranks_view, PyBUF_SIMPLE) != 0) {
        PyBuffer_Release(&blob_view);
        PyBuffer_Release(&offsets_view);
        return -1;
    }
    if (offsets_view.len < 8 || offsets_view.len % 4 != 0) {
        PyErr_SetString(PyExc_ValueError,
                        "offsets must be a uint32 buffer with at least one span");
        goto fail;
    }
    count = (uint32_t)(offsets_view.len / 4) - 1;
    ranked_count = count;
    if (ranked_count_obj != NULL) {
        unsigned long value = PyLong_AsUnsignedLong(ranked_count_obj);
        if (PyErr_Occurred()) {
            goto fail;
        }
        if (value > count) {
            PyErr_SetString(PyExc_ValueError, "ranked vocabulary exceeds total vocabulary");
            goto fail;
        }
        ranked_count = (uint32_t)value;
    }
    if (ranks_view.len != (Py_ssize_t)count * 4) {
        PyErr_SetString(PyExc_ValueError,
                        "ranks must be a uint32 buffer parallel to offsets");
        goto fail;
    }
    if (token_ids_obj != NULL) {
        if (PyObject_GetBuffer(token_ids_obj, &token_ids_view,
                               PyBUF_SIMPLE) != 0) {
            goto fail;
        }
        has_token_ids = 1;
        if (token_ids_view.len != (Py_ssize_t)count * 4) {
            PyErr_SetString(
                PyExc_ValueError,
                "token_ids must be a uint32 buffer parallel to offsets");
            goto fail;
        }
    }
    error[0] = '\0';
    encoder = tc_encoder_create(
        pattern, (size_t)pattern_length, (const uint8_t *)blob_view.buf,
        (size_t)blob_view.len, (const uint32_t *)offsets_view.buf, count,
        (const uint32_t *)ranks_view.buf,
        (const uint32_t *)(has_token_ids ? token_ids_view.buf
                                         : ranks_view.buf),
        ranked_count, error, sizeof(error));
    if (has_token_ids) {
        PyBuffer_Release(&token_ids_view);
    }
    PyBuffer_Release(&blob_view);
    PyBuffer_Release(&offsets_view);
    PyBuffer_Release(&ranks_view);
    if (encoder == NULL) {
        PyErr_SetString(PyExc_ValueError,
                        error[0] ? error : "invalid tokenizer vocabulary");
        return -1;
    }
    if (alternate != NULL && tc_encoder_add_regex_guard(
            encoder, alternate, (size_t)alternate_length,
            (const uint8_t *)PyBytes_AS_STRING(guard_obj),
            (size_t)PyBytes_GET_SIZE(guard_obj), error, sizeof(error)) != 0) {
        tc_encoder_free(encoder);
        PyErr_SetString(PyExc_ValueError,
                        error[0] ? error : "invalid alternate tokenizer pattern");
        return -1;
    }
    tc_encoder_free(self->encoder);
    self->encoder = encoder;
    tc_shared_ids_build(self);
    return 0;

fail:
    if (has_token_ids) {
        PyBuffer_Release(&token_ids_view);
    }
    PyBuffer_Release(&blob_view);
    PyBuffer_Release(&offsets_view);
    PyBuffer_Release(&ranks_view);
    return -1;
}

static void TcEncoder_dealloc(TcEncoderObject *self) {
    tc_shared_ids_clear(self);
    tc_encoder_free(self->encoder);
    self->encoder = NULL;
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *TcEncoder_encode_ordinary(TcEncoderObject *self,
                                           PyObject *args) {
    PyObject *text_obj;
    const char *text;
    Py_ssize_t length;
    tc_buffer buffer;
    int result;
    PyObject *list;
    tc_decode_scratch *scratch;

    if (!PyArg_ParseTuple(args, "O", &text_obj)) {
        return NULL;
    }
    if (!PyUnicode_Check(text_obj)) {
        PyErr_SetString(PyExc_TypeError, "text must be str");
        return NULL;
    }
    if (self->encoder == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "encoder is not initialized");
        return NULL;
    }
    text = PyUnicode_AsUTF8AndSize(text_obj, &length);
    if (text == NULL) {
        return NULL;
    }
    scratch = tc_decode_scratch_get();
    if (scratch == NULL ||
        tc_scratch_ids_reserve(scratch, length ? (size_t)length : 1) != 0) {
        PyErr_NoMemory();
        return NULL;
    }
    buffer.ids = scratch->ids;
    buffer.length = 0;
    buffer.capacity = length ? (size_t)length : 1;
    Py_BEGIN_ALLOW_THREADS
    result = tc_encode_ordinary(self->encoder, (const uint8_t *)text,
                                (size_t)length, &buffer);
    Py_END_ALLOW_THREADS
    if (result != 0) {
        tc_scratch_trim(scratch);
        return tc_error_from_code(result);
    }
    list = tc_ids_to_list(self, buffer.ids, buffer.length,
                          tc_id_cache_count(self, buffer.length), NULL);
    tc_scratch_trim(scratch);
    return list;
}

static PyObject *tc_encoder_encode_aligned(TcEncoderObject *self, PyObject *row,
                                           int character_offsets) {
    Py_ssize_t length;
    if (!PyUnicode_Check(row)) {
        PyErr_SetString(PyExc_TypeError, "text must be str");
        return NULL;
    }
    if (self->encoder == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "encoder is not initialized");
        return NULL;
    }
    const char *text = PyUnicode_AsUTF8AndSize(row, &length);
    if (text == NULL) {
        return NULL;
    }
    tokenicer_alignment alignment;
    int result;
    int project = character_offsets && !PyUnicode_IS_ASCII(row);
    Py_BEGIN_ALLOW_THREADS
    result = project
                 ? tc_encode_aligned_chars(self->encoder, (const uint8_t *)text,
                                           (size_t)length, &alignment)
                 : tc_encode_aligned(self->encoder, (const uint8_t *)text,
                                     (size_t)length, &alignment);
    Py_END_ALLOW_THREADS
    if (result != 0) {
        return tc_error_from_code(result);
    }
    /* At most one token is emitted per input byte. */
    PyObject *list = PyList_New((Py_ssize_t)alignment.count);
    if (list != NULL) {
        for (size_t index = 0; index < alignment.count; index++) {
            tokenicer_aligned_token token = alignment.tokens[index];
            PyObject *item = Py_BuildValue("(Innn)", (unsigned int)token.id,
                                            (Py_ssize_t)token.start,
                                            (Py_ssize_t)token.end,
                                            (Py_ssize_t)token.piece_index);
            if (item == NULL) {
                Py_CLEAR(list);
                break;
            }
            PyList_SET_ITEM(list, (Py_ssize_t)index, item);
        }
    }
    tc_alignment_free(&alignment);
    return list;
}

static PyObject *TcEncoder_encode_aligned(TcEncoderObject *self, PyObject *row) {
    return tc_encoder_encode_aligned(self, row, 0);
}

static PyObject *TcEncoder_encode_aligned_chars(TcEncoderObject *self, PyObject *row) {
    return tc_encoder_encode_aligned(self, row, 1);
}

static PyObject *TcEncoder_encode_single_piece(TcEncoderObject *self,
                                               PyObject *args) {
    Py_buffer piece_view;
    tc_buffer buffer;
    int result;
    PyObject *list;

    if (!PyArg_ParseTuple(args, "y*", &piece_view)) {
        return NULL;
    }
    if (self->encoder == NULL) {
        PyBuffer_Release(&piece_view);
        PyErr_SetString(PyExc_RuntimeError, "encoder is not initialized");
        return NULL;
    }
    tc_buffer_init(&buffer);
    Py_BEGIN_ALLOW_THREADS
    result = tc_encode_single_piece(self->encoder,
                                    (const uint8_t *)piece_view.buf,
                                    (size_t)piece_view.len, &buffer);
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&piece_view);
    if (result != 0) {
        tc_buffer_free(&buffer);
        return tc_error_from_code(result);
    }
    list = tc_ids_to_list(self, buffer.ids, buffer.length,
                          tc_id_cache_count(self, buffer.length), NULL);
    tc_buffer_free(&buffer);
    return list;
}

static PyObject *TcEncoder_encode_wordpieces(TcEncoderObject *self, PyObject *args) {
    typedef struct {
        const char *text;
        size_t length;
    } Word;
    PyObject *words, *continuation, *result = NULL;
    const char *prefix;
    Py_ssize_t prefix_length, max_chars;
    unsigned int unknown;
    size_t capacity = 0, written = 0;
    int status = 0;
    Word local_words[128];
    Word *views = local_words;
    uint32_t local_output[128];
    uint32_t *output = local_output;

    if (!PyArg_ParseTuple(args, "O!UnI", &PyTuple_Type, &words,
                          &continuation, &max_chars, &unknown)) {
        return NULL;
    }
    if (self->encoder == NULL || max_chars < 0) {
        PyErr_SetString(PyExc_ValueError, "invalid WordPiece arguments");
        return NULL;
    }
    prefix = PyUnicode_AsUTF8AndSize(continuation, &prefix_length);
    if (prefix == NULL) {
        return NULL;
    }

    size_t count = (size_t)PyTuple_GET_SIZE(words);
    if (count > sizeof(local_words) / sizeof(*local_words)) {
        if (count > SIZE_MAX / sizeof(*views) ||
            (views = malloc(count * sizeof(*views))) == NULL) {
            return PyErr_NoMemory();
        }
    }
    for (size_t i = 0; i < count; i++) {
        PyObject *word = PyTuple_GET_ITEM(words, (Py_ssize_t)i);
        Py_ssize_t length;
        const char *text = PyUnicode_AsUTF8AndSize(word, &length);
        if (text == NULL) {
            goto done;
        }
        size_t chars = (size_t)PyUnicode_GET_LENGTH(word);
        size_t slots = chars > (size_t)max_chars ? 1 : chars;
        if (slots > SIZE_MAX / sizeof(*output) - capacity) {
            PyErr_NoMemory();
            goto done;
        }
        capacity += slots;
        views[i] = (Word){text, (size_t)length};
    }
    if (capacity > sizeof(local_output) / sizeof(*local_output)) {
        output = malloc(capacity * sizeof(*output));
        if (output == NULL) {
            PyErr_NoMemory();
            goto done;
        }
    }
    Py_BEGIN_ALLOW_THREADS
    for (size_t i = 0; i < count; i++) {
        size_t length;
        status = tc_encode_wordpiece(
            self->encoder, (const uint8_t *)views[i].text, views[i].length,
            (const uint8_t *)prefix, (size_t)prefix_length, (size_t)max_chars,
            (uint32_t)unknown, output + written, capacity - written, &length);
        if (status != 0) {
            break;
        }
        written += length;
    }
    Py_END_ALLOW_THREADS
    if (status == 0) {
        result = tc_ids_to_list(self, output, written, tc_id_cache_count(self, written), NULL);
    } else if (status == -2) {
        result = Py_NewRef(Py_None);
    } else {
        PyErr_NoMemory();
    }
done:
    if (views != local_words) {
        free(views);
    }
    if (output != local_output) {
        free(output);
    }
    return result;
}

static PyObject *TcEncoder_encode_batch(TcEncoderObject *self, PyObject *args) {
    enum { stack_rows = 16 };
    PyObject *texts_obj;
    int threads = 0;
    PyObject *sequence;
    Py_ssize_t count;
    Py_ssize_t index;
    const uint8_t *local_texts[stack_rows];
    size_t local_lengths[stack_rows];
    const uint8_t **texts = local_texts;
    size_t *lengths = local_lengths;
    tc_batch batch;
    const tc_batch_id_cache *batch_cache = NULL;
    uint32_t shared_count;
    size_t total_ids = 0;
#ifdef Py_GIL_DISABLED
    tc_batch_id_cache local_cache;
    tc_batch_id_slot local[TC_BATCH_ID_SLOTS];
    tc_batch_id_slot *heap_cache = NULL;
#endif
    PyObject *result = NULL;
    int status;

    if (!PyArg_ParseTuple(args, "O|i", &texts_obj, &threads)) {
        return NULL;
    }
    if (self->encoder == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "encoder is not initialized");
        return NULL;
    }
    sequence = PySequence_Fast(texts_obj, "texts must be a sequence of str");
    if (sequence == NULL) {
        return NULL;
    }
    count = PySequence_Fast_GET_SIZE(sequence);
    if (count == 0) {
        Py_DECREF(sequence);
        return PyList_New(0);
    }
    if (count > stack_rows) {
        texts = (const uint8_t **)calloc((size_t)count, sizeof(*texts));
        lengths = (size_t *)calloc((size_t)count, sizeof(*lengths));
        if (texts == NULL || lengths == NULL) {
            PyErr_NoMemory();
            goto done;
        }
    }
    for (index = 0; index < count; index++) {
        PyObject *item = PySequence_Fast_GET_ITEM(sequence, index);
        Py_ssize_t length = 0;
        const char *text;
        if (!PyUnicode_Check(item)) {
            PyErr_SetString(PyExc_TypeError, "texts must contain only str");
            goto done;
        }
        text = PyUnicode_AsUTF8AndSize(item, &length);
        if (text == NULL) {
            goto done;
        }
        texts[index] = (const uint8_t *)text;
        lengths[index] = (size_t)length;
    }
    Py_BEGIN_ALLOW_THREADS
    status = tc_encode_batch_rows(self->encoder, texts, lengths, (size_t)count,
                                  threads, &batch);
    Py_END_ALLOW_THREADS
    if (status != 0) {
        tc_error_from_code(status);
        goto done;
    }
    result = PyList_New(count);
    if (result == NULL) {
        tc_batch_free(&batch);
        goto done;
    }
#ifdef Py_GIL_DISABLED
    for (index = 0; index < count; index++) {
        total_ids += batch.counts[index];
    }
#endif
    shared_count = tc_id_cache_count(self, total_ids);
#ifdef Py_GIL_DISABLED
    if (shared_count == 0 && total_ids >= 4 * TC_BATCH_ID_SLOTS) {
        if (total_ids >= 2 * TC_LARGE_BATCH_ID_SLOTS) {
            heap_cache = calloc(TC_LARGE_BATCH_ID_SLOTS, sizeof(*heap_cache));
        }
        if (heap_cache != NULL) {
            local_cache = (tc_batch_id_cache){heap_cache, TC_LARGE_BATCH_ID_SLOTS - 1};
            /* CPython already shares small integers across threads. Read them
             * from the encoder's ID table without probing the batch cache. */
            shared_count = self->shared_count < TC_PYTHON_SMALL_IDS
                               ? self->shared_count : TC_PYTHON_SMALL_IDS;
        } else {
            memset(local, 0, sizeof(local));
            local_cache = (tc_batch_id_cache){local, TC_BATCH_ID_SLOTS - 1};
        }
        batch_cache = &local_cache;
    }
#endif
    for (index = 0; index < count; index++) {
        PyObject *ids = tc_ids_to_list(self, batch.ids + batch.offsets[index],
                                       batch.counts[index], shared_count,
                                       batch_cache);
        if (ids == NULL) {
            Py_CLEAR(result);
            break;
        }
        PyList_SET_ITEM(result, index, ids);
    }
    tc_batch_free(&batch);
#ifdef Py_GIL_DISABLED
    free(heap_cache);
#endif

done:
    if (count > stack_rows) {
        free(texts);
        free(lengths);
    }
    Py_DECREF(sequence);
    return result;
}

static PyObject *TcEncoder_encode_batch_flat(TcEncoderObject *self,
                                             PyObject *args) {
    enum { stack_rows = 16 };
    PyObject *texts_obj;
    int threads = 0;
    PyObject *sequence;
    Py_ssize_t count;
    Py_ssize_t index;
    const uint8_t *local_texts[stack_rows];
    size_t local_lengths[stack_rows];
    const uint8_t **texts = local_texts;
    size_t *lengths = local_lengths;
    tc_batch batch;
    size_t total_ids;
    uint32_t shared_count;
    PyObject *result = NULL;
    int status;

    if (!PyArg_ParseTuple(args, "O|i", &texts_obj, &threads)) {
        return NULL;
    }
    if (self->encoder == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "encoder is not initialized");
        return NULL;
    }
    sequence = PySequence_Fast(texts_obj, "texts must be a sequence of str");
    if (sequence == NULL) {
        return NULL;
    }
    count = PySequence_Fast_GET_SIZE(sequence);
    if (count == 0) {
        Py_DECREF(sequence);
        return PyList_New(0);
    }
    if (count > stack_rows) {
        texts = (const uint8_t **)calloc((size_t)count, sizeof(*texts));
        lengths = (size_t *)calloc((size_t)count, sizeof(*lengths));
        if (texts == NULL || lengths == NULL) {
            PyErr_NoMemory();
            goto done;
        }
    }
    for (index = 0; index < count; index++) {
        PyObject *item = PySequence_Fast_GET_ITEM(sequence, index);
        Py_ssize_t length = 0;
        const char *text;
        if (!PyUnicode_Check(item)) {
            PyErr_SetString(PyExc_TypeError, "texts must contain only str");
            goto done;
        }
        text = PyUnicode_AsUTF8AndSize(item, &length);
        if (text == NULL) {
            goto done;
        }
        texts[index] = (const uint8_t *)text;
        lengths[index] = (size_t)length;
    }
    Py_BEGIN_ALLOW_THREADS
    status = tc_encode_batch(self->encoder, texts, lengths, (size_t)count,
                             threads, &batch);
    Py_END_ALLOW_THREADS
    if (status != 0) {
        tc_error_from_code(status);
        goto done;
    }
    total_ids = batch.offsets[batch.count];
    shared_count = tc_id_cache_count(self, total_ids);
    result = tc_ids_to_list(self, batch.ids, total_ids, shared_count, NULL);
    tc_batch_free(&batch);

done:
    if (count > stack_rows) {
        free(texts);
        free(lengths);
    }
    Py_DECREF(sequence);
    return result;
}

static int tc_parse_ids(PyObject *tokens_obj, uint32_t **ids_out,
                        Py_ssize_t *count_out) {
    PyObject *sequence;
    Py_ssize_t count;
    Py_ssize_t index;
    uint32_t *ids;

    *ids_out = NULL;
    *count_out = 0;
    sequence = PySequence_Fast(tokens_obj, "tokens must be a sequence of int");
    if (sequence == NULL) {
        return -1;
    }
    count = PySequence_Fast_GET_SIZE(sequence);
    ids = (uint32_t *)malloc((size_t)(count ? count : 1) * sizeof(uint32_t));
    if (ids == NULL) {
        Py_DECREF(sequence);
        PyErr_NoMemory();
        return -1;
    }
    for (index = 0; index < count; index++) {
        PyObject *item = PySequence_Fast_GET_ITEM(sequence, index);
        PyObject *indexed = NULL;
        unsigned long value;
#if PY_VERSION_HEX >= 0x030C0000 && !defined(Py_LIMITED_API)
        /*
         * Token ids are small non-negative ints, which CPython stores in a
         * single compact digit.  Reading that digit avoids the general
         * overflow-checked conversion for every token.
         */
        if (PyLong_CheckExact(item) &&
            PyUnstable_Long_IsCompact((PyLongObject *)item)) {
            Py_ssize_t compact =
                PyUnstable_Long_CompactValue((PyLongObject *)item);
            if (compact >= 0 && (unsigned long)compact <= 0xfffffffful) {
                ids[index] = (uint32_t)compact;
                continue;
            }
        }
#endif
        if (!PyLong_Check(item)) {
            if (PyList_Check(sequence)) {
                /* __index__ can change the caller's list. Keep our own
                 * references before invoking it or reading later items. */
                PyObject *snapshot = PyList_AsTuple(sequence);
                Py_DECREF(sequence);
                if (snapshot == NULL) {
                    free(ids);
                    return -1;
                }
                sequence = snapshot;
                if (PyTuple_GET_SIZE(sequence) != count) {
                    free(ids);
                    Py_DECREF(sequence);
                    PyErr_SetString(PyExc_RuntimeError, "token list changed during decoding");
                    return -1;
                }
                item = PyTuple_GET_ITEM(sequence, index);
            }
            indexed = PyNumber_Index(item);
            if (indexed == NULL) {
                free(ids);
                Py_DECREF(sequence);
                return -1;
            }
            item = indexed;
        }
        value = PyLong_AsUnsignedLong(item);
        Py_XDECREF(indexed);
        if (value == (unsigned long)-1 && PyErr_Occurred()) {
            free(ids);
            Py_DECREF(sequence);
            return -1;
        }
        if (value > 0xfffffffful) {
            free(ids);
            Py_DECREF(sequence);
            PyErr_SetString(PyExc_OverflowError, "token id does not fit uint32");
            return -1;
        }
        ids[index] = (uint32_t)value;
    }
    Py_DECREF(sequence);
    *ids_out = ids;
    *count_out = count;
    return 0;
}

#if defined(_WIN32)
static DWORD tc_decode_index = FLS_OUT_OF_INDEXES;
static INIT_ONCE tc_decode_once = INIT_ONCE_STATIC_INIT;
#else
static pthread_key_t tc_decode_key;
static pthread_once_t tc_decode_once = PTHREAD_ONCE_INIT;
static int tc_decode_key_status;
#endif

static void tc_decode_scratch_free(void *value) {
    tc_decode_scratch *scratch = (tc_decode_scratch *)value;
    if (scratch != NULL) {
        free(scratch->bytes);
        free(scratch->ids);
        free(scratch);
    }
}

#if defined(_WIN32)
static void WINAPI tc_decode_thread_exit(void *value) {
    tc_decode_scratch_free(value);
}

static BOOL CALLBACK tc_decode_key_init(PINIT_ONCE once, PVOID parameter,
                                        PVOID *context) {
    (void)once;
    (void)parameter;
    (void)context;
    tc_decode_index = FlsAlloc(tc_decode_thread_exit);
    return tc_decode_index != FLS_OUT_OF_INDEXES;
}
#else
static void tc_decode_thread_exit(void *value) {
    tc_decode_scratch_free(value);
}

static void tc_decode_key_init(void) {
    tc_decode_key_status = pthread_key_create(&tc_decode_key, tc_decode_thread_exit);
}
#endif

static tc_decode_scratch *tc_decode_scratch_get(void) {
    tc_decode_scratch *scratch;

#if defined(_WIN32)
    if (!InitOnceExecuteOnce(&tc_decode_once, tc_decode_key_init, NULL, NULL)) {
        return NULL;
    }
    scratch = (tc_decode_scratch *)FlsGetValue(tc_decode_index);
#else
    if (pthread_once(&tc_decode_once, tc_decode_key_init) != 0 ||
        tc_decode_key_status != 0) {
        return NULL;
    }
    scratch = (tc_decode_scratch *)pthread_getspecific(tc_decode_key);
#endif
    if (scratch != NULL) {
        return scratch;
    }
    scratch = (tc_decode_scratch *)calloc(1, sizeof(*scratch));
    if (scratch == NULL) {
        return NULL;
    }
#if defined(_WIN32)
    if (!FlsSetValue(tc_decode_index, scratch)) {
#else
    if (pthread_setspecific(tc_decode_key, scratch) != 0) {
#endif
        tc_decode_scratch_free(scratch);
        return NULL;
    }
    return scratch;
}

static int tc_decode_scratch_reserve(tc_decode_scratch *scratch,
                                     size_t capacity) {
    uint8_t *grown;

    if (capacity <= scratch->capacity) {
        return 0;
    }
    grown = (uint8_t *)realloc(scratch->bytes, capacity);
    if (grown == NULL) {
        return -1;
    }
    scratch->bytes = grown;
    scratch->capacity = capacity;
    return 0;
}

static int tc_scratch_ids_reserve(tc_decode_scratch *scratch,
                                  size_t capacity) {
    uint32_t *grown;

    if (capacity <= scratch->ids_capacity) {
        return 0;
    }
    if (capacity > SIZE_MAX / sizeof(uint32_t)) {
        return -1;
    }
    grown = (uint32_t *)realloc(scratch->ids,
                                capacity * sizeof(uint32_t));
    if (grown == NULL) {
        return -1;
    }
    scratch->ids = grown;
    scratch->ids_capacity = capacity;
    return 0;
}

/* Retain small buffers for repeated calls and release large requests promptly. */
static void tc_scratch_trim(tc_decode_scratch *scratch) {
    const size_t reuse_limit = 1u << 20;
    if (scratch->capacity > reuse_limit) {
        free(scratch->bytes);
        scratch->bytes = NULL;
        scratch->capacity = 0;
    }
    if (scratch->ids_capacity > reuse_limit / sizeof(uint32_t)) {
        free(scratch->ids);
        scratch->ids = NULL;
        scratch->ids_capacity = 0;
    }
}

static int tc_wordpiece_push(tc_decode_scratch *scratch, size_t *count,
                             uint32_t id) {
    if (*count >= scratch->ids_capacity) {
        size_t capacity = scratch->ids_capacity ? scratch->ids_capacity : 64;
        if (capacity > SIZE_MAX / 2) {
            capacity = *count + 1;
        } else {
            capacity *= 2;
        }
        if (capacity <= *count || capacity > SIZE_MAX / sizeof(uint32_t)) {
            return -1;
        }
        if (tc_scratch_ids_reserve(scratch, capacity) != 0) {
            return -1;
        }
    }
    scratch->ids[(*count)++] = id;
    return 0;
}

/*
 * Read one public WordPiece token ID. In strict mode an out-of-range value
 * raises OverflowError, matching SavedGraph's unsigned 32-bit validation.
 * Otherwise out-of-range values are marked invalid and skipped.
 */
static int tc_wordpiece_read_id(PyObject *item, int strict, int *valid,
                                uint32_t *id) {
    PyObject *indexed = NULL;
    PyObject *number = item;
    int overflow = 0;
    long long value;

    *valid = 0;
    if (!PyLong_CheckExact(number)) {
        indexed = PyNumber_Index(item);
        if (indexed == NULL) {
            return -1;
        }
        number = indexed;
    }
#if PY_VERSION_HEX >= 0x030C0000 && !defined(Py_LIMITED_API)
    if (PyUnstable_Long_IsCompact((PyLongObject *)number)) {
        Py_ssize_t compact =
            PyUnstable_Long_CompactValue((PyLongObject *)number);
        if (compact >= 0 && (unsigned long long)compact <= 0xffffffffULL) {
            *id = (uint32_t)compact;
            *valid = 1;
            Py_XDECREF(indexed);
            return 0;
        }
        if (strict) {
            Py_XDECREF(indexed);
            PyErr_SetString(
                PyExc_OverflowError,
                "token ID does not fit in an unsigned 32-bit integer");
            return -1;
        }
        Py_XDECREF(indexed);
        return 0;
    }
#endif
    value = PyLong_AsLongLongAndOverflow(number, &overflow);
    if (value == -1 && PyErr_Occurred()) {
        Py_XDECREF(indexed);
        return -1;
    }
    if (overflow != 0 || value < 0 || (unsigned long long)value > 0xffffffffULL) {
        if (strict) {
            Py_XDECREF(indexed);
            PyErr_SetString(
                PyExc_OverflowError,
                "token ID does not fit in an unsigned 32-bit integer");
            return -1;
        }
    } else {
        *id = (uint32_t)value;
        *valid = 1;
    }
    Py_XDECREF(indexed);
    return 0;
}

static int tc_parse_wordpiece_ids(PyObject *tokens_obj,
                                  tc_decode_scratch *scratch, int strict,
                                  size_t *count_out) {
    PyObject *sequence = NULL;
    PyObject *iterator = NULL;
    size_t count = 0;
    int status = -1;

    if (PyList_CheckExact(tokens_obj)) {
        sequence = PyList_AsTuple(tokens_obj);
        if (sequence == NULL) {
            return -1;
        }
    } else if (PyTuple_CheckExact(tokens_obj)) {
        sequence = tokens_obj;
        Py_INCREF(sequence);
    }
    if (sequence != NULL) {
        Py_ssize_t length = PyTuple_GET_SIZE(sequence);
        if (length > 0 &&
            tc_scratch_ids_reserve(scratch, (size_t)length) != 0) {
            PyErr_NoMemory();
            goto done;
        }
        for (Py_ssize_t index = 0; index < length; index++) {
            uint32_t id;
            int valid;
            if (tc_wordpiece_read_id(PyTuple_GET_ITEM(sequence, index), strict,
                                     &valid, &id) != 0) {
                goto done;
            }
            if (!valid) {
                continue;
            }
            if (tc_wordpiece_push(scratch, &count, id) != 0) {
                PyErr_NoMemory();
                goto done;
            }
        }
    } else {
        iterator = PyObject_GetIter(tokens_obj);
        if (iterator == NULL) {
            goto done;
        }
        for (;;) {
            PyObject *item = PyIter_Next(iterator);
            uint32_t id;
            int valid;
            if (item == NULL) {
                if (PyErr_Occurred()) {
                    goto done;
                }
                break;
            }
            if (tc_wordpiece_read_id(item, strict, &valid, &id) != 0) {
                Py_DECREF(item);
                goto done;
            }
            Py_DECREF(item);
            if (!valid) {
                continue;
            }
            if (tc_wordpiece_push(scratch, &count, id) != 0) {
                PyErr_NoMemory();
                goto done;
            }
        }
    }
    *count_out = count;
    status = 0;
done:
    Py_XDECREF(iterator);
    Py_XDECREF(sequence);
    return status;
}

/* This loop uses CPython 3.12–3.14's compact-integer layout. */
#if PY_VERSION_HEX >= 0x030C0000 && PY_VERSION_HEX < 0x030F0000 && \
    !defined(Py_LIMITED_API) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#define TC_PY_INLINE_DECODE 1

/*
 * Read a compact non-negative token id.  A compact PyLong uses sign tags 0, 1,
 * and 2 for positive, zero, and negative values, so only positives carry a
 * digit.  Returns 0 when the item needs the general decoder.
 */
static inline int tc_inline_id(PyObject *item, uint32_t max_id, uint32_t *id) {
    const PyLongObject *number;
    uintptr_t tag;

    if (!PyLong_CheckExact(item)) {
        return 0;
    }
    number = (const PyLongObject *)item;
    tag = number->long_value.lv_tag;
    if (tag >= (2u << _PyLong_NON_SIZE_BITS) || (tag & 2u)) {
        return 0;
    }
    *id = (tag & 1u) ? 0 : number->long_value.ob_digit[0];
    return *id <= max_id;
}

/* Keep the list locked while borrowing Python integer objects. No Python
 * callbacks or allocations occur between acquiring and releasing the lock. */
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
static inline int tc_inline_decode_row_impl(PyObject *row, const uint64_t *table,
                                const uint8_t *blob, uint32_t max_id,
                                uint8_t *buffer, size_t capacity,
                                size_t start_index, size_t start_position,
                                size_t *resume_index, size_t *resume_position,
                                size_t *ids_left, size_t *length,
                                const uint8_t *skip_bits, size_t skip_bytes) {
    int list = PyList_CheckExact(row);
    int grow = 0;
    int fallback = 0;
    if (!list && !PyTuple_CheckExact(row)) {
        return 0;
    }
    size_t index = start_index, position = start_position, count;
#ifdef Py_GIL_DISABLED
    Py_BEGIN_CRITICAL_SECTION(row);
#endif
    count = (size_t)(list ? PyList_GET_SIZE(row) : PyTuple_GET_SIZE(row));
    PyObject *const *items = list ? ((PyListObject *)row)->ob_item
                                  : ((PyTupleObject *)row)->ob_item;
    if (index <= count && count <= *ids_left) {
        for (; index < count; index++) {
            PyObject *item = items[index];
            const PyLongObject *number;
            uintptr_t tag;
            uint32_t id;

            if (!PyLong_CheckExact(item)) {
                break;
            }
            number = (const PyLongObject *)item;
            tag = number->long_value.lv_tag;
            if (tag >= (2u << _PyLong_NON_SIZE_BITS) || (tag & 2u)) {
                break;
            }
            id = (tag & 1u) ? 0 : number->long_value.ob_digit[0];
            if (tc_skip_decode_id(id, skip_bits, skip_bytes)) {
                continue;
            }
            if (id > max_id) {
                break;
            }
            int size = tc_decode_inline_entry(table[id], blob, buffer + position,
                                               capacity - position);
            if (size == -3) {
                /*
                 * Report the exact row length so the caller can grow once.
                 * Only do that when every remaining item is a compact id and
                 * the whole row is representable; otherwise fall back.
                 */
                size_t total = position;
                size_t probe = index;
                int complete = 1;
                for (; probe < count; probe++) {
                    uint32_t rest_id;
                    if (!tc_inline_id(items[probe], skip_bytes ? UINT32_MAX : max_id, &rest_id)) {
                        complete = 0;
                        break;
                    }
                    if (tc_skip_decode_id(rest_id, skip_bits, skip_bytes)) {
                        continue;
                    }
                    if ((skip_bytes && rest_id > max_id) || table[rest_id] == UINT64_MAX) {
                        complete = 0;
                        break;
                    }
                    size_t piece_length = tc_decode_inline_size(table[rest_id]);
                    if (piece_length > SIZE_MAX - total) {
                        complete = 0;
                        break;
                    }
                    total += piece_length;
                }
                if (complete && probe == count) {
                    *length = total;
                    *resume_index = index;
                    *resume_position = position;
                    grow = 1;
                } else {
                    fallback = 1;
                }
                index = count;
                break;
            }
            if (size < 0) {
                /* Unknown or invalid entry: let the general decoder report it. */
                break;
            }
            position += (size_t)size;
        }
    }
#ifdef Py_GIL_DISABLED
    Py_END_CRITICAL_SECTION();
#endif
    if (grow) {
        return -3;
    }
    if (fallback) {
        return 0;
    }
    *length = position;
    if (index != count) {
        return 0;
    }
    *ids_left -= count;
    return 1;
}
#if defined(__GNUC__)
__attribute__((noinline))
#endif
static int tc_inline_decode_row(PyObject *row, const uint64_t *table,
                                const uint8_t *blob, uint32_t max_id,
                                uint8_t *buffer, size_t capacity,
                                size_t start_index, size_t start_position,
                                size_t *resume_index, size_t *resume_position,
                                size_t *ids_left, size_t *length) {
    return tc_inline_decode_row_impl(row, table, blob, max_id, buffer, capacity,
                                     start_index, start_position, resume_index,
                                     resume_position, ids_left, length, NULL, 0);
}

#if defined(__GNUC__)
__attribute__((noinline))
#endif
static int tc_inline_decode_filtered_row(PyObject *row, const uint64_t *table,
                                         const uint8_t *blob, uint32_t max_id,
                                         uint8_t *buffer, size_t capacity,
                                         size_t start_index, size_t start_position,
                                         size_t *resume_index, size_t *resume_position,
                                         size_t *ids_left, size_t *length,
                                         const uint8_t *skip_bits, size_t skip_bytes) {
    return tc_inline_decode_row_impl(row, table, blob, max_id, buffer, capacity,
                                     start_index, start_position, resume_index,
                                     resume_position, ids_left, length,
                                     skip_bits, skip_bytes);
}

/*
 * Decode a WordPiece row directly from a list or tuple of compact integers.
 * Returns 1 when complete, -3 when the buffer was too small (with *length set
 * to the exact size), 0 to request the general decoder, or -1 on error.
 */
static int tc_inline_wordpiece_row(PyObject *row, const uint64_t *table,
                                   const uint8_t *blob, uint32_t max_id,
                                   uint32_t first_offset, uint8_t *buffer,
                                   size_t capacity, size_t *length,
                                   const uint8_t *skip_bits, size_t skip_bytes,
                                   int strict) {
    int list = PyList_CheckExact(row);
    int fallback = 0;
    int overflow_error = 0;
    int size_error = 0;
    int value_error = 0;
    int fits = 1;
    int first = 1;
    size_t index;
    size_t count;
    size_t total = 0;

    if (!list && !PyTuple_CheckExact(row)) {
        return 0;
    }
#ifdef Py_GIL_DISABLED
    Py_BEGIN_CRITICAL_SECTION(row);
#endif
    count = (size_t)(list ? PyList_GET_SIZE(row) : PyTuple_GET_SIZE(row));
    PyObject *const *items = list ? ((PyListObject *)row)->ob_item
                                  : ((PyTupleObject *)row)->ob_item;
    for (index = 0; index < count; index++) {
        PyObject *item = items[index];
        const PyLongObject *number;
        uintptr_t tag;
        long long value;
        int overflow = 0;
        uint32_t id;
        uint64_t target_id;
        uint64_t entry;
        size_t size;

        if (!PyLong_CheckExact(item)) {
            fallback = 1;
            break;
        }
        number = (const PyLongObject *)item;
        tag = number->long_value.lv_tag;
        if (tag < (2u << _PyLong_NON_SIZE_BITS) && !(tag & 2u)) {
            value = (tag & 1u) ? 0 : (long long)number->long_value.ob_digit[0];
        } else {
            value = PyLong_AsLongLongAndOverflow(item, &overflow);
            if (value == -1 && PyErr_Occurred()) {
                value_error = 1;
                break;
            }
        }
        if (overflow != 0 || value < 0 ||
            (unsigned long long)value > 0xffffffffULL) {
            if (strict) {
                overflow_error = 1;
                break;
            }
            continue;
        }
        id = (uint32_t)value;
        if (tc_skip_decode_id(id, skip_bits, skip_bytes) ||
            id >= first_offset) {
            continue;
        }
        target_id = (uint64_t)id +
                    (first ? (uint64_t)first_offset : 0);
        if (target_id > max_id) {
            continue;
        }
        entry = table[target_id];
        if (entry == UINT64_MAX) {
            continue;
        }
        size = tc_decode_inline_size(entry);
        if (size > SIZE_MAX - total) {
            size_error = 1;
            break;
        }
        if (fits) {
            if (size <= capacity - total) {
                int written = tc_decode_inline_entry(
                    entry, blob, buffer + total, capacity - total);
                if (written < 0) {
                    size_error = 1;
                    break;
                }
            } else {
                fits = 0;
            }
        }
        total += size;
        first = 0;
    }
#ifdef Py_GIL_DISABLED
    Py_END_CRITICAL_SECTION();
#endif
    if (fallback) {
        return 0;
    }
    if (value_error) {
        return -1;
    }
    if (overflow_error) {
        PyErr_SetString(
            PyExc_OverflowError,
            "token ID does not fit in an unsigned 32-bit integer");
        return -1;
    }
    if (size_error) {
        PyErr_NoMemory();
        return -1;
    }
    *length = total;
    return fits ? 1 : -3;
}

#endif

static uint8_t *tc_decode_ids(TcEncoderObject *self, PyObject *tokens_obj,
                              size_t *length, tc_decode_scratch **scratch_out,
                              int compact_only, const uint8_t *skip_bits,
                              size_t skip_bytes) {
    uint32_t *ids = NULL;
    uint32_t unknown_id;
    Py_ssize_t count = 0;
    tc_decode_scratch *scratch;
    int result;

    if (self->encoder == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "encoder is not initialized");
        return NULL;
    }
#ifdef TC_PY_INLINE_DECODE
    int exact_list = PyList_CheckExact(tokens_obj);
    if (exact_list || PyTuple_CheckExact(tokens_obj)) {
        uint32_t max_id;
        const uint8_t *blob;
        const uint64_t *table = tc_encoder_inline_decode_table(self->encoder,
                                                               &max_id, &blob);
        size_t hint = (size_t)(exact_list ? PyList_GET_SIZE(tokens_obj)
                                          : PyTuple_GET_SIZE(tokens_obj));
        /* The actual length is checked again under the row lock. Size for
         * the common case and use the general decoder if the guess is short. */
        size_t ids_left = SIZE_MAX;
        scratch = tc_decode_scratch_get();
        if (table != NULL && scratch != NULL &&
            hint <= (SIZE_MAX - 16) / TC_DECODE_BYTES_PER_TOKEN &&
            tc_decode_scratch_reserve(
                scratch, hint * TC_DECODE_BYTES_PER_TOKEN + 16) == 0) {
            size_t resume_index = 0, resume_position = 0;
            int grew = 0;
            for (;;) {
                int row;
                if (skip_bytes) {
                    row = tc_inline_decode_filtered_row(
                        tokens_obj, table, blob, max_id, scratch->bytes,
                        scratch->capacity, resume_index, resume_position,
                        &resume_index, &resume_position, &ids_left, length,
                        skip_bits, skip_bytes);
                } else {
                    // Keep the common unfiltered loop free of bitset checks.
                    row = tc_inline_decode_row(
                        tokens_obj, table, blob, max_id, scratch->bytes,
                        scratch->capacity, resume_index, resume_position,
                        &resume_index, &resume_position, &ids_left, length);
                }
                if (row == 1) {
                    if (*length <= PY_SSIZE_T_MAX) {
                        *scratch_out = scratch;
                        return scratch->bytes;
                    }
                    break;
                }
                /*
                 * -3 carries the exact row length, so grow once. The prefix
                 * survives realloc, so immutable rows can resume where they
                 * stopped. Compact-only callers allow just one retry.
                 */
                if (row != -3 || (compact_only && grew) ||
                    *length <= scratch->capacity ||
                    tc_decode_scratch_reserve(scratch, *length) != 0) {
                    break;
                }
                grew = 1;
                if (compact_only && exact_list) {
                    /* The caller owns this list. Read a fresh snapshot after
                     * growing rather than combining two lock acquisitions. */
                    resume_index = 0;
                    resume_position = 0;
                }
            }
        }
        if (compact_only && scratch != NULL) {
            tc_scratch_trim(scratch);
        }
    }
#endif
    if (compact_only) {
        return NULL;
    }
    if (tc_parse_ids(tokens_obj, &ids, &count) != 0) {
        return NULL;
    }
    scratch = tc_decode_scratch_get();
    if (scratch == NULL ||
        (size_t)count > (SIZE_MAX - 16) / TC_DECODE_BYTES_PER_TOKEN ||
        tc_decode_scratch_reserve(
            scratch, (size_t)count * TC_DECODE_BYTES_PER_TOKEN + 16) != 0) {
        free(ids);
        PyErr_NoMemory();
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    for (;;) {
        result = tc_encoder_decode_into(self->encoder, ids, (size_t)count,
                                        scratch->bytes, scratch->capacity,
                                        length, &unknown_id);
        if (result != -3) {
            break;
        }
        /* ``length`` is exact on -3, so one grow suffices. */
        if (*length <= scratch->capacity ||
            tc_decode_scratch_reserve(scratch, *length) != 0) {
            result = -1;
            break;
        }
    }
    Py_END_ALLOW_THREADS
    free(ids);
    if (result != 0 || *length > PY_SSIZE_T_MAX) {
        tc_scratch_trim(scratch);
    }
    if (result == -2) {
        PyObject *key = PyLong_FromUnsignedLong(unknown_id);
        if (key != NULL) {
            PyErr_SetObject(PyExc_KeyError, key);
            Py_DECREF(key);
        }
        return NULL;
    }
    if (result != 0) {
        tc_error_from_code(result);
        return NULL;
    }
    if (*length > PY_SSIZE_T_MAX) {
        PyErr_NoMemory();
        return NULL;
    }
    *scratch_out = scratch;
    return scratch->bytes;
}

static PyObject *TcEncoder_decode_bytes(TcEncoderObject *self, PyObject *args) {
    PyObject *tokens_obj;
    uint8_t *bytes;
    size_t length = 0;
    PyObject *output;
    tc_decode_scratch *scratch;

    if (!PyArg_ParseTuple(args, "O", &tokens_obj)) {
        return NULL;
    }
    bytes = tc_decode_ids(self, tokens_obj, &length, &scratch, 0, NULL, 0);
    if (bytes == NULL) {
        return NULL;
    }
    output = PyBytes_FromStringAndSize((const char *)bytes, (Py_ssize_t)length);
    tc_scratch_trim(scratch);
    return output;
}

static PyObject *tc_decode_utf8(const char *bytes, Py_ssize_t length,
                               const char *errors) {
    if (strcmp(errors, "replace") != 0) {
        return PyUnicode_DecodeUTF8(bytes, length, errors);
    }

    /* CPython can pre-size the Unicode output when using its default strict
     * handler. Retry malformed output with the requested replacement policy. */
    PyObject *text = PyUnicode_DecodeUTF8(bytes, length, NULL);
    if (text == NULL && PyErr_ExceptionMatches(PyExc_UnicodeDecodeError)) {
        PyErr_Clear();
        return PyUnicode_DecodeUTF8(bytes, length, errors);
    }
    return text;
}

static PyObject *tc_decode_str(TcEncoderObject *self, PyObject *tokens_obj,
                              const char *errors, int compact_only,
                              const uint8_t *skip_bits, size_t skip_bytes) {
    uint8_t *bytes;
    size_t length = 0;
    size_t capacity;
    PyObject *output;
    tc_decode_scratch *scratch;

    bytes = tc_decode_ids(self, tokens_obj, &length, &scratch, compact_only,
                          skip_bits, skip_bytes);
    if (bytes == NULL) {
        if (compact_only && !PyErr_Occurred()) {
            Py_RETURN_NONE;
        }
        return NULL;
    }
    /* A registered error handler can invoke this decoder again. */
    capacity = scratch->capacity;
    scratch->bytes = NULL;
    scratch->capacity = 0;
    output = tc_decode_utf8((const char *)bytes, (Py_ssize_t)length, errors);
    if (scratch->bytes == NULL) {
        scratch->bytes = bytes;
        scratch->capacity = capacity;
    } else {
        free(bytes);
    }
    tc_scratch_trim(scratch);
    return output;
}

static PyObject *TcEncoder_decode_str(TcEncoderObject *self, PyObject *args) {
    PyObject *tokens_obj;
    const char *errors = "replace";
    if (!PyArg_ParseTuple(args, "O|s", &tokens_obj, &errors)) {
        return NULL;
    }
    return tc_decode_str(self, tokens_obj, errors, 0, NULL, 0);
}

static PyObject *TcEncoder_decode_wordpiece(TcEncoderObject *self,
                                            PyObject *args) {
    PyObject *tokens_obj;
    PyObject *skip_obj = Py_None;
    unsigned long first_offset_arg;
    int strict = 0;
    uint32_t first_offset;
    uint32_t max_id;
    const uint8_t *skip_bits = NULL;
    size_t skip_bytes = 0;
    tc_decode_scratch *scratch;
    size_t length = 0;
    size_t capacity;
    uint8_t *bytes;
    PyObject *output;
    int result = 0;
    int have_bytes = 0;

    if (!PyArg_ParseTuple(args, "Ok|Op", &tokens_obj, &first_offset_arg,
                          &skip_obj, &strict)) {
        return NULL;
    }
    if (self->encoder == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "encoder is not initialized");
        return NULL;
    }
    if (first_offset_arg == 0 || first_offset_arg > UINT32_MAX) {
        PyErr_SetString(PyExc_ValueError,
                        "first_offset must be a positive 32-bit token ID");
        return NULL;
    }
    first_offset = (uint32_t)first_offset_arg;
    max_id = tc_encoder_max_id(self->encoder);
    if (first_offset > max_id) {
        PyErr_SetString(PyExc_ValueError,
                        "first_offset exceeds the decode table");
        return NULL;
    }
    if (skip_obj != Py_None) {
        if (!PyBytes_CheckExact(skip_obj)) {
            PyErr_SetString(PyExc_TypeError,
                            "decode skip mask must be bytes or None");
            return NULL;
        }
        skip_bits = (const uint8_t *)PyBytes_AS_STRING(skip_obj);
        skip_bytes = (size_t)PyBytes_GET_SIZE(skip_obj);
    }
    scratch = tc_decode_scratch_get();
    if (scratch == NULL) {
        PyErr_NoMemory();
        return NULL;
    }

#ifdef TC_PY_INLINE_DECODE
    if (PyList_CheckExact(tokens_obj) || PyTuple_CheckExact(tokens_obj)) {
        uint32_t table_max_id;
        const uint8_t *blob;
        const uint64_t *table = tc_encoder_inline_decode_table(
            self->encoder, &table_max_id, &blob);
        if (table != NULL) {
            size_t hint = (size_t)(PyList_CheckExact(tokens_obj)
                                       ? PyList_GET_SIZE(tokens_obj)
                                       : PyTuple_GET_SIZE(tokens_obj));
            if (hint <= (SIZE_MAX - 16) / TC_DECODE_BYTES_PER_TOKEN &&
                tc_decode_scratch_reserve(
                    scratch, hint * TC_DECODE_BYTES_PER_TOKEN + 16) == 0) {
                for (int attempt = 0; attempt < 2; attempt++) {
                    result = tc_inline_wordpiece_row(
                        tokens_obj, table, blob, table_max_id, first_offset,
                        scratch->bytes, scratch->capacity, &length, skip_bits,
                        skip_bytes, strict);
                    if (result == 1) {
                        have_bytes = 1;
                        break;
                    }
                    if (result == -1) {
                        tc_scratch_trim(scratch);
                        return NULL;
                    }
                    if (result == 0 || length <= scratch->capacity ||
                        tc_decode_scratch_reserve(scratch, length) != 0) {
                        break;
                    }
                }
            }
        }
    }
#endif

    if (!have_bytes) {
        size_t count = 0;
        if (tc_parse_wordpiece_ids(tokens_obj, scratch, strict, &count) != 0) {
            tc_scratch_trim(scratch);
            return NULL;
        }
        if (count > (SIZE_MAX - 16) / TC_DECODE_BYTES_PER_TOKEN ||
            tc_decode_scratch_reserve(
                scratch, count * TC_DECODE_BYTES_PER_TOKEN + 16) != 0) {
            tc_scratch_trim(scratch);
            PyErr_NoMemory();
            return NULL;
        }
        for (;;) {
            Py_BEGIN_ALLOW_THREADS
            result = tc_encoder_decode_wordpiece(
                self->encoder, scratch->ids, count, first_offset, skip_bits,
                skip_bytes, scratch->bytes, scratch->capacity, &length);
            Py_END_ALLOW_THREADS
            if (result != -3) {
                break;
            }
            if (length <= scratch->capacity ||
                tc_decode_scratch_reserve(scratch, length) != 0) {
                result = -1;
                break;
            }
        }
        if (result != 0) {
            tc_scratch_trim(scratch);
            if (result == -1) {
                PyErr_NoMemory();
                return NULL;
            }
            tc_error_from_code(result);
            return NULL;
        }
    }
    if (length > PY_SSIZE_T_MAX) {
        tc_scratch_trim(scratch);
        PyErr_NoMemory();
        return NULL;
    }
    capacity = scratch->capacity;
    bytes = scratch->bytes;
    scratch->bytes = NULL;
    scratch->capacity = 0;
    output = tc_decode_utf8((const char *)bytes, (Py_ssize_t)length, "replace");
    if (scratch->bytes == NULL) {
        scratch->bytes = bytes;
        scratch->capacity = capacity;
    } else {
        free(bytes);
    }
    tc_scratch_trim(scratch);
    return output;
}

#ifdef TC_PY_INLINE_DECODE
static PyObject *TcEncoder_try_decode_compact(TcEncoderObject *self,
                                              PyObject *tokens_obj) {
    return tc_decode_str(self, tokens_obj, "replace", 1, NULL, 0);
}

static PyObject *TcEncoder_try_decode_compact_strict(TcEncoderObject *self,
                                                     PyObject *tokens_obj) {
    return tc_decode_str(self, tokens_obj, "strict", 1, NULL, 0);
}

static PyObject *TcEncoder_try_decode_compact_filtered(TcEncoderObject *self,
                                                       PyObject *args) {
    PyObject *tokens_obj, *skip;
    int strict = 0;
    if (!PyArg_ParseTuple(args, "OO|p", &tokens_obj, &skip, &strict)) {
        return NULL;
    }
    if (!PyBytes_CheckExact(skip)) {
        PyErr_SetString(PyExc_TypeError, "decode skip mask must be bytes");
        return NULL;
    }
    return tc_decode_str(self, tokens_obj, strict ? "strict" : "replace", 1,
                          (const uint8_t *)PyBytes_AS_STRING(skip),
                          (size_t)PyBytes_GET_SIZE(skip));
}
#endif

#if PY_VERSION_HEX >= 0x030D0000 && !defined(Py_LIMITED_API)
#define TC_SMALL_DECODE_ROWS 16u
#define TC_SMALL_DECODE_STACK_IDS 512u
#define TC_SMALL_DECODE_MAX_IDS 4096u
#define TC_SMALL_DECODE_MAX_BYTES (4u * TC_SMALL_DECODE_MAX_IDS)

static size_t tc_read_small_ids(PyObject *row, uint32_t *ids, size_t capacity) {
    int list = PyList_CheckExact(row);
    if (!list && !PyTuple_CheckExact(row)) {
        return SIZE_MAX;
    }

    size_t count;
    size_t i = 0;
    Py_BEGIN_CRITICAL_SECTION(row);
    count = (size_t)(list ? PyList_GET_SIZE(row) : PyTuple_GET_SIZE(row));
    if (count <= capacity) {
        for (; i < count; i++) {
            PyObject *item =
                list ? PyList_GET_ITEM(row, i) : PyTuple_GET_ITEM(row, i);
            if (!PyLong_CheckExact(item) ||
                !PyUnstable_Long_IsCompact((PyLongObject *)item)) {
                break;
            }
            Py_ssize_t id = PyUnstable_Long_CompactValue((PyLongObject *)item);
            if (id < 0 || (size_t)id > UINT32_MAX) {
                break;
            }
            ids[i] = (uint32_t)id;
        }
    }
    Py_END_CRITICAL_SECTION();
    return i == count ? count : SIZE_MAX;
}

static PyObject *TcEncoder_decode_small_batch(TcEncoderObject *self,
                                              PyObject *rows) {
    uint32_t stack_ids[TC_SMALL_DECODE_STACK_IDS];
    uint8_t stack_bytes[4 * TC_SMALL_DECODE_STACK_IDS];
    uint32_t *heap_ids = NULL;
    uint32_t *ids = stack_ids;
    uint8_t *bytes = stack_bytes;
    size_t id_capacity = TC_SMALL_DECODE_STACK_IDS;
    size_t byte_capacity = sizeof(stack_bytes);
    size_t total = 0;
    size_t input_offsets[TC_SMALL_DECODE_ROWS + 1] = {0};
    size_t output_offsets[TC_SMALL_DECODE_ROWS + 1] = {0};
    Py_ssize_t count, i;
    PyObject *result = Py_None;

    if (PyList_CheckExact(rows)) {
        /* Copy a bounded number of row references before inspecting them. */
        rows = PyList_GetSlice(rows, 0, TC_SMALL_DECODE_ROWS + 1);
        if (rows == NULL) {
            return NULL;
        }
    } else if (PyTuple_CheckExact(rows)) {
        Py_INCREF(rows);
    } else {
        Py_RETURN_NONE;
    }

    count = PySequence_Fast_GET_SIZE(rows);
    if (self->encoder == NULL || count > TC_SMALL_DECODE_ROWS) {
        goto done;
    }
    /* Reject over-budget batches before copying any IDs. These lengths are
     * estimates: the read below checks again while holding each list's lock. */
    for (i = 0; i < count; i++) {
        PyObject *row = PySequence_Fast_GET_ITEM(rows, i);
        size_t length;
        if (PyList_CheckExact(row)) {
            length = (size_t)PyList_Size(row);
        } else if (PyTuple_CheckExact(row)) {
            length = (size_t)PyTuple_GET_SIZE(row);
        } else {
            goto done;
        }
        if (length > TC_SMALL_DECODE_MAX_IDS - total) {
            goto done;
        }
        total += length;
    }
#ifdef TC_PY_INLINE_DECODE
    uint32_t max_id;
    const uint8_t *blob;
    const uint64_t *table =
        tc_encoder_inline_decode_table(self->encoder, &max_id, &blob);
    uint8_t inline_bytes[TC_SMALL_DECODE_MAX_BYTES];
    if (table != NULL) {
        size_t ids_left = TC_SMALL_DECODE_MAX_IDS;
        for (i = 0; i < count; i++) {
            size_t start = output_offsets[i];
            size_t length;
            size_t resume_index = 0, resume_position = 0;
            if (tc_inline_decode_row(PySequence_Fast_GET_ITEM(rows, i), table,
                                     blob, max_id, inline_bytes + start,
                                     sizeof(inline_bytes) - start, 0, 0,
                                     &resume_index, &resume_position, &ids_left,
                                     &length) != 1) {
                goto done;
            }
            output_offsets[i + 1] = start + length;
        }
        bytes = inline_bytes;
        goto make_result;
    }
#endif
    if (total > id_capacity) {
        heap_ids = malloc(total * sizeof(*heap_ids) + TC_SMALL_DECODE_MAX_BYTES);
        if (heap_ids == NULL) {
            goto done;
        }
        ids = heap_ids;
        bytes = (uint8_t *)(heap_ids + total);
        id_capacity = total;
        byte_capacity = TC_SMALL_DECODE_MAX_BYTES;
    }
    for (i = 0; i < count; i++) {
        size_t start = input_offsets[i];
        size_t length = tc_read_small_ids(PySequence_Fast_GET_ITEM(rows, i),
                                          ids + start, id_capacity - start);
        if (length == SIZE_MAX) {
            goto done;
        }
        input_offsets[i + 1] = start + length;
    }

    Py_BEGIN_ALLOW_THREADS
    for (i = 0; i < count; i++) {
        size_t start = output_offsets[i];
        size_t length;
        if (tc_encoder_decode_into(self->encoder, ids + input_offsets[i],
                                   input_offsets[i + 1] - input_offsets[i],
                                   bytes + start, byte_capacity - start,
                                   &length, NULL) != 0) {
            break;
        }
        output_offsets[i + 1] = start + length;
    }
    Py_END_ALLOW_THREADS
    if (i != count) {
        goto done;
    }

#ifdef TC_PY_INLINE_DECODE
make_result:
#endif
    result = PyList_New(count);
    if (result == NULL) {
        goto done;
    }
    for (i = 0; i < count; i++) {
        PyObject *text = tc_decode_utf8(
            (const char *)bytes + output_offsets[i],
            (Py_ssize_t)(output_offsets[i + 1] - output_offsets[i]), "replace");
        if (text == NULL) {
            Py_CLEAR(result);
            goto done;
        }
        PyList_SET_ITEM(result, i, text);
    }
done:
    free(heap_ids);
    Py_DECREF(rows);
    if (result == Py_None) {
        Py_RETURN_NONE;
    }
    return result;
}
#endif

static PyObject *TcEncoder_validate_bpe_splits(TcEncoderObject *self,
                                               PyObject *splits) {
    if (!PyBytes_Check(splits)) {
        PyErr_SetString(PyExc_TypeError, "BPE splits must be immutable bytes");
        return NULL;
    }
    const uint8_t *data = (const uint8_t *)PyBytes_AS_STRING(splits);
    size_t count = (size_t)PyBytes_GET_SIZE(splits);
    int result;
    Py_BEGIN_ALLOW_THREADS
    result = tc_encoder_validate_bpe_splits(self->encoder, data, count);
    Py_END_ALLOW_THREADS
    if (result < 0) {
        PyErr_SetString(PyExc_ValueError, "invalid BPE split table");
        return NULL;
    }
    return PyBool_FromLong(result);
}

static PyMethodDef TcEncoder_methods[] = {
    {"_validate_bpe_splits", (PyCFunction)TcEncoder_validate_bpe_splits, METH_O,
     "Validate saved merge splits against the ranked vocabulary."},
    {"encode_ordinary", (PyCFunction)TcEncoder_encode_ordinary, METH_VARARGS,
     "Encode ordinary text, treating special-token spellings as text."},
    {"encode_wordpieces", (PyCFunction)TcEncoder_encode_wordpieces, METH_VARARGS,
     "Greedily segment pre-tokenized WordPiece words."},
    {"encode_aligned", (PyCFunction)TcEncoder_encode_aligned, METH_O,
     "Encode ordinary text as (id, byte start, byte end, piece index) rows."},
    {"encode_aligned_chars", (PyCFunction)TcEncoder_encode_aligned_chars, METH_O,
     "Encode ordinary text as (id, character start, character end, piece index) rows."},
    {"encode_single_piece", (PyCFunction)TcEncoder_encode_single_piece,
     METH_VARARGS, "Merge one already-split UTF-8 piece."},
    {"encode_batch", (PyCFunction)TcEncoder_encode_batch, METH_VARARGS,
     "Encode a sequence of strings, optionally across worker threads."},
    {"encode_batch_flat", (PyCFunction)TcEncoder_encode_batch_flat,
     METH_VARARGS,
     "Encode a sequence of strings into one flat id list."},
    {"decode_bytes", (PyCFunction)TcEncoder_decode_bytes, METH_VARARGS,
     "Concatenate the byte strings for a sequence of token ids."},
    {"decode_str", (PyCFunction)TcEncoder_decode_str, METH_VARARGS,
     "Decode token ids straight to str, avoiding an intermediate bytes copy."},
    {"decode_wordpiece", (PyCFunction)TcEncoder_decode_wordpiece, METH_VARARGS,
     "Decode WordPiece ids with the first-token table offset."},
#ifdef TC_PY_INLINE_DECODE
    {"_try_decode_compact", (PyCFunction)TcEncoder_try_decode_compact, METH_O,
     "Decode known compact IDs or return None without coercing token IDs."},
    {"_try_decode_compact_strict", (PyCFunction)TcEncoder_try_decode_compact_strict,
     METH_O, "Decode known compact IDs with strict UTF-8 validation."},
    {"_try_decode_compact_filtered",
     (PyCFunction)TcEncoder_try_decode_compact_filtered, METH_VARARGS,
     "Decode compact IDs after skipping IDs marked in an immutable bitset."},
#endif
#if PY_VERSION_HEX >= 0x030D0000 && !defined(Py_LIMITED_API)
    {"decode_small_batch", (PyCFunction)TcEncoder_decode_small_batch, METH_O,
     "Decode a small batch of ordinary token IDs to strings."},
#endif
    {NULL, NULL, 0, NULL},
};

static PyTypeObject TcEncoderType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "tokenicer._toknicer.Encoder",
    .tp_basicsize = sizeof(TcEncoderObject),
    .tp_dealloc = (destructor)TcEncoder_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Immutable native BPE encoder.",
    .tp_methods = TcEncoder_methods,
    .tp_init = (initproc)TcEncoder_init,
    .tp_new = PyType_GenericNew,
};

static PyObject *tc_module_cpu_count(PyObject *module, PyObject *args) {
    (void)module;
    (void)args;
    return PyLong_FromLong((long)tc_cpu_count());
}

static PyObject *tc_module_physical_cores(PyObject *module, PyObject *args) {
    (void)module;
    (void)args;
    return PyLong_FromLong((long)tc_physical_core_count());
}

static PyObject *tc_module_default_threads(PyObject *module, PyObject *args) {
    (void)module;
    (void)args;
    return PyLong_FromLong((long)tc_default_threads());
}

static PyObject *tc_abi_version(PyObject *module, PyObject *args) {
    (void)module;
    (void)args;
    return PyLong_FromLong(TC_ABI_VERSION);
}

static PyMethodDef module_methods[] = {
    {"cpu_count", tc_module_cpu_count, METH_NOARGS, "Usable CPU count."},
    {"physical_cores", tc_module_physical_cores, METH_NOARGS,
     "Physical cores available to the process."},
    {"default_threads", tc_module_default_threads, METH_NOARGS,
     "Optimal batch worker count for this host."},
    {"abi_version", tc_abi_version, METH_NOARGS, "Native ABI version."},
    {NULL, NULL, 0, NULL},
};

static void tc_abi_capsule_destroy(PyObject *capsule) {
    PyObject *module = (PyObject *)PyCapsule_GetContext(capsule);
    Py_XDECREF(module);
}

static int module_exec(PyObject *module) {
    PyObject *pypcre;
    PyObject *capsule;
    const PyPcreApi *api;

    pypcre = PyImport_ImportModule("pcre");
    if (pypcre == NULL) {
        return -1;
    }
    capsule = PyObject_GetAttrString(pypcre, "_abi");
    Py_DECREF(pypcre);
    if (capsule == NULL) {
        return -1;
    }
    api = (const PyPcreApi *)PyCapsule_GetPointer(capsule, PYPCRE_ABI_CAPSULE);
    Py_DECREF(capsule);
    if (api == NULL) {
        return -1;
    }
    if (tc_regex_bind_api(api) != 0) {
        PyErr_SetString(PyExc_ImportError,
                        "PyPcre exposes an incompatible C ABI version");
        return -1;
    }
    if (PyType_Ready(&TcEncoderType) < 0) {
        return -1;
   }
    Py_INCREF(&TcEncoderType);
    if (PyModule_AddObject(module, "Encoder", (PyObject *)&TcEncoderType) < 0) {
        Py_DECREF(&TcEncoderType);
        return -1;
   }
    if (tc_sp_register(module) < 0 || tc_pair_register(module) < 0) {
        return -1;
    }
    {
        /*
         * Publish the C ABI.  The capsule owns a module reference so the
         * shared object stays mapped while a consumer holds the capsule.
         */
        PyObject *abi = PyCapsule_New((void *)tc_abi_table(),
                                      TOKENICER_ABI_CAPSULE,
                                      tc_abi_capsule_destroy);
        if (abi == NULL) {
            return -1;
        }
        Py_INCREF(module);
        if (PyCapsule_SetContext(abi, module) != 0) {
            Py_DECREF(module);
            Py_DECREF(abi);
            return -1;
        }
        if (PyModule_AddObject(module, "_abi", abi) < 0) {
            Py_DECREF(abi);
            return -1;
        }
    }
    return 0;
}

static PyModuleDef_Slot module_slots[] = {
    {Py_mod_exec, module_exec},
#if PY_VERSION_HEX >= 0x030D0000
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL},
};

static struct PyModuleDef module_def = {
    PyModuleDef_HEAD_INIT,
    .m_name = "tokenicer._toknicer",
    .m_doc = "GIL-free Tokenicer BPE and SentencePiece engine.",
    .m_size = 0,
    .m_methods = module_methods,
    .m_slots = module_slots,
};

PyMODINIT_FUNC PyInit__toknicer(void) {
    return PyModuleDef_Init(&module_def);
}
