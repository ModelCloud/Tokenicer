/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai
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
#include "pypcre_abi.h"

#define TC_ABI_VERSION 1

/*
 * Shared, immortal PyLong objects for token ids.
 *
 * Building a Python list of token ids is otherwise one allocation per token,
 * which is the dominant cost at high request concurrency.  CPython 3.12+
 * supports immortal objects: their refcount never changes, so any number of
 * threads can share one object without touching a cache line.  We create each
 * id once, publish it atomically, and reuse it forever.
 *
 * When the runtime does not export _Py_SetImmortal (older CPython, non-CPython
 * hosts) the cache stays disabled and the encoder falls back to plain PyLong
 * allocation, which is still correct.
 */
#if PY_VERSION_HEX >= 0x030C0000 && !defined(_MSC_VER) && !defined(Py_LIMITED_API)
extern void _Py_SetImmortal(PyObject *) __attribute__((weak));
#define TC_CAN_IMMORTALIZE 1
#endif

static int tc_immortal_available(void) {
#if defined(TC_CAN_IMMORTALIZE)
    return _Py_SetImmortal != NULL;
#else
    return 0;
#endif
}

typedef struct {
    PyObject_HEAD
    tc_encoder *encoder;
    _Atomic(PyObject *) *shared_ids;
    uint32_t shared_count;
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

static void tc_shared_ids_clear(TcEncoderObject *self) {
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
    if (self->encoder == NULL || !tc_immortal_available()) {
        return;
    }
    max_id = tc_encoder_max_id(self->encoder);
    if (max_id == 0 || max_id >= (1u << 20)) {
        return;
    }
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
}

static PyObject *tc_ids_to_list(TcEncoderObject *self, const uint32_t *ids,
                                size_t length) {
    PyObject *list;
    size_t index;

    list = PyList_New((Py_ssize_t)length);
    if (list == NULL) {
        return NULL;
    }
    for (index = 0; index < length; index++) {
        uint32_t id = ids[index];
        PyObject *item = NULL;
        if (self->shared_ids != NULL && id < self->shared_count) {
            item = atomic_load_explicit(&self->shared_ids[id],
                                        memory_order_acquire);
            if (item == NULL) {
                PyObject *fresh = PyLong_FromUnsignedLong((unsigned long)id);
                if (fresh == NULL) {
                    Py_DECREF(list);
                    return NULL;
                }
#if defined(TC_CAN_IMMORTALIZE)
                _Py_SetImmortal(fresh);
#endif
                {
                    PyObject *expected = NULL;
                    if (!atomic_compare_exchange_strong_explicit(
                            &self->shared_ids[id], &expected, fresh,
                            memory_order_acq_rel, memory_order_acquire)) {
                        /* Another thread published first; `fresh` stays
                         * immortal and is intentionally never freed. */
                        item = expected;
                    } else {
                        item = fresh;
                    }
                }
            }
            Py_INCREF(item);
        } else {
            item = PyLong_FromUnsignedLong((unsigned long)id);
            if (item == NULL) {
                Py_DECREF(list);
                return NULL;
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
    Py_buffer blob_view;
    Py_buffer offsets_view;
    Py_buffer ranks_view;
    Py_buffer token_ids_view;
    int has_token_ids = 0;
    const char *pattern;
    Py_ssize_t pattern_length;
    uint32_t count;
    char error[256];
    tc_encoder *encoder;

    (void)keywords;
    if (!PyArg_ParseTuple(args, "OOOO|O", &pattern_obj, &blob_obj,
                          &offsets_obj, &ranks_obj, &token_ids_obj)) {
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
        error, sizeof(error));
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
    {
        tc_decode_scratch *scratch = tc_decode_scratch_get();
        if (scratch == NULL ||
            tc_scratch_ids_reserve(scratch, length ? (size_t)length : 1) != 0) {
            PyErr_NoMemory();
            return NULL;
        }
        buffer.ids = scratch->ids;
        buffer.length = 0;
        buffer.capacity = length ? (size_t)length : 1;
    }
    Py_BEGIN_ALLOW_THREADS
    result = tc_encode_ordinary(self->encoder, (const uint8_t *)text,
                                (size_t)length, &buffer);
    Py_END_ALLOW_THREADS
    if (result != 0) {
        return tc_error_from_code(result);
    }
    list = tc_ids_to_list(self, buffer.ids, buffer.length);
    return list;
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
    list = tc_ids_to_list(self, buffer.ids, buffer.length);
    tc_buffer_free(&buffer);
    return list;
}

typedef struct {
    const tc_encoder *encoder;
    const uint8_t *const *texts;
    const size_t *lengths;
    tc_buffer *buffers;
    _Atomic int *status;
} TcBatchContext;

static void tc_batch_worker(void *raw, size_t index) {
    TcBatchContext *context = (TcBatchContext *)raw;

    if (atomic_load_explicit(context->status, memory_order_relaxed)) {
        return;
    }
    {
        int result = tc_encode_ordinary(context->encoder,
                                        context->texts[index],
                                        context->lengths[index],
                                        &context->buffers[index]);
        if (result != 0) {
            atomic_store_explicit(context->status, result,
                                  memory_order_relaxed);
        }
    }
}

typedef struct {
    size_t doc;
    size_t first_piece;
    size_t last_piece;
    tc_buffer *buffer;
} TcRunTask;

typedef struct {
    const tc_encoder *encoder;
    const uint8_t *const *texts;
    const size_t *lengths;
    const tc_segment *pieces;
    const size_t *piece_offsets;
    const TcRunTask *tasks;
    _Atomic int *status;
} TcRunContext;

typedef struct {
    const tc_encoder *encoder;
    const uint8_t *const *texts;
    const size_t *lengths;
    tc_segment *pieces;
    const size_t *piece_offsets;
    size_t *piece_counts;
    _Atomic int *status;
} TcSplitContext;

static void tc_split_worker(void *raw, size_t index) {
    TcSplitContext *context = (TcSplitContext *)raw;
    size_t used = 0;

    if (atomic_load_explicit(context->status, memory_order_relaxed)) {
        return;
    }
    if (tc_encode_segments(context->encoder, context->texts[index],
                           context->lengths[index], 1,
                           context->pieces + context->piece_offsets[index],
                           context->lengths[index] + 2, &used) != 0) {
        atomic_store_explicit(context->status, -1, memory_order_relaxed);
        return;
    }
    context->piece_counts[index] = used;
}

static void tc_run_worker(void *raw, size_t index) {
    TcRunContext *context = (TcRunContext *)raw;
    const TcRunTask *task = &context->tasks[index];
    size_t offset = context->piece_offsets[task->doc];
    size_t piece;

    if (atomic_load_explicit(context->status, memory_order_relaxed)) {
        return;
    }
    tc_cache_hint(tc_encoder_identity(context->encoder),
                  context->lengths[task->doc]);
    for (piece = task->first_piece; piece < task->last_piece; piece++) {
        const tc_segment *range = &context->pieces[offset + piece];
        int result = tc_encode_single_piece(
            context->encoder, context->texts[task->doc] + range->start,
            range->end - range->start, task->buffer);
        if (result != 0) {
            atomic_store_explicit(context->status, result,
                                  memory_order_relaxed);
            return;
        }
    }
}

/*
 * Few large documents cannot fill the pool by document alone.  Run the
 * pre-tokenizer once, then encode contiguous runs of pieces in parallel.
 * Splitting at exact piece boundaries preserves the token ids.
 */
static PyObject *tc_encode_batch_segmented(TcEncoderObject *self,
                                           const uint8_t **texts,
                                           const size_t *lengths,
                                           Py_ssize_t count,
                                           size_t total_bytes, int threads) {
    PyObject *result = NULL;
    tc_segment *pieces = NULL;
    size_t *piece_offsets = NULL;
    size_t *piece_counts = NULL;
    TcRunTask *tasks = NULL;
    tc_buffer *buffers = NULL;
    uint32_t *run_arena = NULL;
    uint32_t *doc_arena = NULL;
    size_t total_pieces = 0;
    size_t max_pieces = 0;
    size_t total_runs = 0;
    size_t arena_offset = 0;
    size_t doc_offset = 0;
    size_t pieces_per_run;
    Py_ssize_t doc;
    size_t index;
    _Atomic int status;

    if (count < 1 || threads < 2) {
        return NULL;
    }
    pieces_per_run = (total_bytes / 4) / ((size_t)threads * 2);
    if (pieces_per_run < 64) {
        pieces_per_run = 64;
    } else if (pieces_per_run > 1024) {
        pieces_per_run = 1024;
    }

    piece_offsets = (size_t *)calloc((size_t)count, sizeof(*piece_offsets));
    piece_counts = (size_t *)calloc((size_t)count, sizeof(*piece_counts));
    if (piece_offsets == NULL || piece_counts == NULL) {
        PyErr_NoMemory();
        goto done;
    }
    for (doc = 0; doc < count; doc++) {
        size_t limit = lengths[doc] + 2;
        piece_offsets[doc] = max_pieces;
        max_pieces += limit;
    }
    if (max_pieces == 0) {
        PyErr_NoMemory();
        goto done;
    }
    pieces = (tc_segment *)calloc(max_pieces, sizeof(*pieces));
    if (pieces == NULL) {
        PyErr_NoMemory();
        goto done;
    }

    {
        _Atomic int split_status;
        TcSplitContext split;
        atomic_init(&split_status, 0);
        split.encoder = self->encoder;
        split.texts = texts;
        split.lengths = lengths;
        split.pieces = pieces;
        split.piece_offsets = piece_offsets;
        split.piece_counts = piece_counts;
        split.status = &split_status;
        Py_BEGIN_ALLOW_THREADS
        (void)tc_parallel_for((size_t)count, threads, tc_split_worker, &split,
                              &split_status);
        Py_END_ALLOW_THREADS
        if (atomic_load_explicit(&split_status, memory_order_relaxed)) {
            PyErr_SetString(PyExc_RuntimeError,
                            "tokenizer piece split failed");
            goto done;
        }
    }
    for (doc = 0; doc < count; doc++) {
        total_pieces += piece_counts[doc];
    }
    if (total_pieces == 0) {
        PyErr_SetString(PyExc_RuntimeError,
                        "tokenizer piece split produced no work");
        goto done;
    }

    for (doc = 0; doc < count; doc++) {
        total_runs += (piece_counts[doc] + pieces_per_run - 1) / pieces_per_run;
    }
    if (total_runs == 0) {
        PyErr_SetString(PyExc_RuntimeError,
                        "tokenizer piece split produced no runs");
        goto done;
    }

    tasks = (TcRunTask *)calloc(total_runs, sizeof(*tasks));
    buffers = (tc_buffer *)calloc(total_runs, sizeof(*buffers));
    run_arena =
        (uint32_t *)malloc((total_bytes ? total_bytes : 1) * sizeof(uint32_t));
    if (tasks == NULL || buffers == NULL || run_arena == NULL) {
        PyErr_NoMemory();
        goto done;
    }

    index = 0;
    for (doc = 0; doc < count; doc++) {
        size_t first = 0;
        size_t offset = piece_offsets[doc];
        while (first < piece_counts[doc]) {
            size_t last = first + pieces_per_run;
            size_t capacity;
            if (last > piece_counts[doc]) {
                last = piece_counts[doc];
            }
            capacity = pieces[offset + last - 1].end -
                       pieces[offset + first].start;
            tasks[index].doc = (size_t)doc;
            tasks[index].first_piece = first;
            tasks[index].last_piece = last;
            tasks[index].buffer = &buffers[index];
            buffers[index].ids = run_arena + arena_offset;
            buffers[index].capacity = capacity;
            buffers[index].length = 0;
            arena_offset += capacity;
            index++;
            first = last;
        }
    }

    atomic_init(&status, 0);
    {
        TcRunContext context;
        context.encoder = self->encoder;
        context.texts = texts;
        context.lengths = lengths;
        context.pieces = pieces;
        context.piece_offsets = piece_offsets;
        context.tasks = tasks;
        context.status = &status;
        Py_BEGIN_ALLOW_THREADS
        (void)tc_parallel_for(total_runs, threads, tc_run_worker, &context,
                              &status);
        Py_END_ALLOW_THREADS
    }
    if (atomic_load_explicit(&status, memory_order_relaxed)) {
        tc_error_from_code(atomic_load_explicit(&status, memory_order_relaxed));
        goto done;
    }

    doc_arena =
        (uint32_t *)malloc((total_bytes ? total_bytes : 1) * sizeof(uint32_t));
    if (doc_arena == NULL) {
        PyErr_NoMemory();
        goto done;
    }
    result = PyList_New(count);
    if (result == NULL) {
        goto done;
    }
    index = 0;
    for (doc = 0; doc < count; doc++) {
        tc_buffer output;
        size_t first = 0;
        output.ids = doc_arena + doc_offset;
        output.length = 0;
        output.capacity = lengths[doc];
        while (first < piece_counts[doc]) {
            tc_buffer *run = &buffers[index++];
            if (run->length > output.capacity - output.length) {
                Py_CLEAR(result);
                PyErr_SetString(PyExc_RuntimeError,
                                "tokenizer run output overflow");
                goto done;
            }
            memcpy(output.ids + output.length, run->ids,
                   run->length * sizeof(uint32_t));
            output.length += run->length;
            first += pieces_per_run;
        }
        {
            PyObject *ids = tc_ids_to_list(self, output.ids, output.length);
            if (ids == NULL) {
                Py_CLEAR(result);
                goto done;
            }
            PyList_SET_ITEM(result, doc, ids);
        }
        doc_offset += lengths[doc];
    }

done:
    free(pieces);
    free(piece_offsets);
    free(piece_counts);
    free(tasks);
    free(buffers);
    free(run_arena);
    free(doc_arena);
    return result;
}

static PyObject *TcEncoder_encode_batch(TcEncoderObject *self, PyObject *args) {
    PyObject *texts_obj;
    int threads = 0;
    PyObject *sequence;
    Py_ssize_t count;
    Py_ssize_t index;
    size_t total_bytes = 0;
    const uint8_t **texts = NULL;
    size_t *lengths = NULL;
    tc_buffer *buffers = NULL;
    uint32_t *arena = NULL;
    PyObject *result = NULL;
    TcBatchContext context;
    _Atomic int status;
    int arena_external = 0;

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
    texts = (const uint8_t **)calloc((size_t)count, sizeof(*texts));
    lengths = (size_t *)calloc((size_t)count, sizeof(*lengths));
    buffers = (tc_buffer *)calloc((size_t)count, sizeof(*buffers));
    if (texts == NULL || lengths == NULL || buffers == NULL) {
        PyErr_NoMemory();
        goto done;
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
        total_bytes += (size_t)length;
        tc_buffer_init(&buffers[index]);
    }
    /*
     * One token is at least one byte, so total_bytes is a safe upper bound.
     * Give every item a slice of one arena instead of allocating a buffer per
     * item; this removes per-item malloc/realloc from the batch hot path.
     */
    {
        tc_decode_scratch *scratch = tc_decode_scratch_get();
        if (scratch == NULL ||
            tc_scratch_ids_reserve(scratch, total_bytes ? total_bytes : 1) !=
                0) {
            PyErr_NoMemory();
            goto done;
        }
        arena = scratch->ids;
        arena_external = 1;
    }
    {
        size_t arena_offset = 0;
        for (index = 0; index < count; index++) {
            buffers[index].ids = arena + arena_offset;
            buffers[index].capacity = lengths[index];
            buffers[index].length = 0;
            arena_offset += lengths[index];
        }
    }
    if (threads <= 0) {
        /*
         * Auto mode: a few small items are faster inline than paying for
         * worker wake-up and cache traffic, but a few large items still
         * benefit from parallel work.  Batches of large documents also
         * benefit from a wider fan-out than the small-document default.
         */
        if (count < 2 || (count < 8 && total_bytes < 65536)) {
            threads = 1;
        } else {
            size_t average = total_bytes / (size_t)count;
            int optimal = tc_default_threads();
            if (average >= 65536 && count <= 8) {
                /* Few large documents: the piece-run split needs a wider
                 * pool than the document count. */
                optimal = tc_default_threads();
            } else if (average >= 32768) {
                /* Each worker should keep several documents in its cache. */
                optimal = count < 4 ? (int)count : 4;
            } else if (average >= 8192) {
                /* Medium documents: more workers win despite colder caches. */
                int wide = tc_cpu_count();
                if (wide > 32) {
                    wide = 32;
                }
                if (wide > optimal) {
                    optimal = wide;
                }
            }
            threads = optimal;
        }
    }
    /*
     * Few large documents cannot fill the pool by document alone.  Split
     * them at exact piece boundaries so the BPE/cache work fans out.
     */
    if (threads >= 2 && count <= 8 && count < (Py_ssize_t)threads &&
        total_bytes / (size_t)count >= 65536) {
        result = tc_encode_batch_segmented(self, texts, lengths, count,
                                           total_bytes, threads);
        goto done;
    }
    if (threads > (int)count) {
        threads = (int)count;
    }
    atomic_init(&status, 0);
    context.encoder = self->encoder;
    context.texts = texts;
    context.lengths = lengths;
    context.buffers = buffers;
    context.status = &status;
    Py_BEGIN_ALLOW_THREADS
    (void)tc_parallel_for((size_t)count, threads, tc_batch_worker, &context,
                          &status);
    Py_END_ALLOW_THREADS
    if (atomic_load_explicit(&status, memory_order_relaxed)) {
        tc_error_from_code(atomic_load_explicit(&status, memory_order_relaxed));
        goto done;
    }
    result = PyList_New(count);
    if (result == NULL) {
        goto done;
    }
    for (index = 0; index < count; index++) {
        PyObject *ids =
            tc_ids_to_list(self, buffers[index].ids, buffers[index].length);
        if (ids == NULL) {
            Py_CLEAR(result);
            goto done;
        }
        PyList_SET_ITEM(result, index, ids);
    }

done:
    if (arena != NULL && !arena_external) {
        free(arena);
    } else if (arena == NULL && buffers != NULL) {
        for (index = 0; index < count; index++) {
            tc_buffer_free(&buffers[index]);
        }
    }
    free(buffers);
    free(lengths);
    free(texts);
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
        unsigned long value;
        if (!PyLong_Check(item)) {
            free(ids);
            Py_DECREF(sequence);
            PyErr_SetString(PyExc_TypeError, "tokens must be integers");
            return -1;
        }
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
        value = PyLong_AsUnsignedLongMask(item);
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
#else
static pthread_key_t tc_decode_key;
static pthread_once_t tc_decode_once = PTHREAD_ONCE_INIT;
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
#else
static void tc_decode_thread_exit(void *value) {
    tc_decode_scratch_free(value);
}

static void tc_decode_key_init(void) {
    (void)pthread_key_create(&tc_decode_key, tc_decode_thread_exit);
}
#endif

static tc_decode_scratch *tc_decode_scratch_get(void) {
    tc_decode_scratch *scratch;

#if defined(_WIN32)
    if (tc_decode_index == FLS_OUT_OF_INDEXES) {
        tc_decode_index = FlsAlloc(tc_decode_thread_exit);
        if (tc_decode_index == FLS_OUT_OF_INDEXES) {
            return NULL;
        }
    }
    scratch = (tc_decode_scratch *)FlsGetValue(tc_decode_index);
#else
    (void)pthread_once(&tc_decode_once, tc_decode_key_init);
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
    (void)FlsSetValue(tc_decode_index, scratch);
#else
    (void)pthread_setspecific(tc_decode_key, scratch);
#endif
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
    grown = (uint32_t *)realloc(scratch->ids,
                                capacity * sizeof(uint32_t));
    if (grown == NULL) {
        return -1;
    }
    scratch->ids = grown;
    scratch->ids_capacity = capacity;
    return 0;
}

static uint8_t *tc_decode_ids(TcEncoderObject *self, PyObject *tokens_obj,
                              size_t *length) {
    uint32_t *ids = NULL;
    Py_ssize_t count = 0;
    tc_decode_scratch *scratch;
    int result;

    if (self->encoder == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "encoder is not initialized");
        return NULL;
    }
    if (tc_parse_ids(tokens_obj, &ids, &count) != 0) {
        return NULL;
    }
    scratch = tc_decode_scratch_get();
    if (scratch == NULL ||
        tc_decode_scratch_reserve(scratch, (size_t)count * 4 + 16) != 0) {
        free(ids);
        PyErr_NoMemory();
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    for (;;) {
        result = tc_encoder_decode_into(self->encoder, ids, (size_t)count,
                                        scratch->bytes, scratch->capacity,
                                        length);
        if (result != -3) {
            break;
        }
        if (tc_decode_scratch_reserve(scratch, scratch->capacity * 2) != 0) {
            result = -1;
            break;
        }
    }
    Py_END_ALLOW_THREADS
    free(ids);
    if (result != 0) {
        tc_error_from_code(result);
        return NULL;
    }
    return scratch->bytes;
}

static PyObject *TcEncoder_decode_bytes(TcEncoderObject *self, PyObject *args) {
    PyObject *tokens_obj;
    uint8_t *bytes;
    size_t length = 0;
    PyObject *output;

    if (!PyArg_ParseTuple(args, "O", &tokens_obj)) {
        return NULL;
    }
    bytes = tc_decode_ids(self, tokens_obj, &length);
    if (bytes == NULL) {
        return NULL;
    }
    output = PyBytes_FromStringAndSize((const char *)bytes, (Py_ssize_t)length);
    return output;
}

static PyObject *TcEncoder_decode_str(TcEncoderObject *self, PyObject *args) {
    PyObject *tokens_obj;
    const char *errors = "replace";
    uint8_t *bytes;
    size_t length = 0;
    PyObject *output;

    if (!PyArg_ParseTuple(args, "O|s", &tokens_obj, &errors)) {
        return NULL;
    }
    bytes = tc_decode_ids(self, tokens_obj, &length);
    if (bytes == NULL) {
        return NULL;
    }
    output = PyUnicode_DecodeUTF8((const char *)bytes, (Py_ssize_t)length,
                                  errors);
    return output;
}

static PyMethodDef TcEncoder_methods[] = {
    {"encode_ordinary", (PyCFunction)TcEncoder_encode_ordinary, METH_VARARGS,
     "Encode ordinary text, treating special-token spellings as text."},
    {"encode_single_piece", (PyCFunction)TcEncoder_encode_single_piece,
     METH_VARARGS, "Merge one already-split UTF-8 piece."},
    {"encode_batch", (PyCFunction)TcEncoder_encode_batch, METH_VARARGS,
     "Encode a sequence of strings, optionally across worker threads."},
    {"decode_bytes", (PyCFunction)TcEncoder_decode_bytes, METH_VARARGS,
     "Concatenate the byte strings for a sequence of token ids."},
    {"decode_str", (PyCFunction)TcEncoder_decode_str, METH_VARARGS,
     "Decode token ids straight to str, avoiding an intermediate bytes copy."},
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
    .m_doc = "GIL-free Tokenicer BPE engine.",
    .m_size = 0,
    .m_methods = module_methods,
    .m_slots = module_slots,
};

PyMODINIT_FUNC PyInit__toknicer(void) {
    return PyModuleDef_Init(&module_def);
}
