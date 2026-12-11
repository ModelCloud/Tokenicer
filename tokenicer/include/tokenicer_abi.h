/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Stable C ABI for calling Tokenicer's native BPE engine from another
 * CPython extension, without going through Python objects.
 *
 * Call ``tokenicer.abi()`` for the ``tokenicer._abi`` PyCapsule:
 *
 *     PyObject *capsule = PyObject_CallMethod(tokenicer_module, "abi", NULL);
 *     // Check capsule for NULL before reading the table.
 *     const TokenicerApi *api =
 *         PyCapsule_GetPointer(capsule, TOKENICER_ABI_CAPSULE);
 *
 * Keep a reference to the capsule for as long as you use the table.
 *
 * Every function is safe to call without the GIL.  An encoder is immutable
 * after creation and may be shared by any number of threads.  Output buffers
 * belong to the caller and are never retained by the library.
 */

#ifndef TOKENICER_ABI_H
#define TOKENICER_ABI_H

#include <stddef.h>
#include <stdint.h>

#define TOKENICER_ABI_VERSION 2
#define TOKENICER_ABI_CAPSULE "tokenicer._abi"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tokenicer_encoder tokenicer_encoder;

/* Caller-owned growable id buffer.  Free with ``buffer_free``. */
typedef struct {
    uint32_t *ids;
    size_t length;
    size_t capacity;
} tokenicer_buffer;

/*
 * Flat batch result.  Item i occupies
 * ``ids[offsets[i] .. offsets[i] + counts[i])``.
 *
 * ``offsets`` has ``count + 1`` entries, so ``offsets[count]`` is the total
 * number of ids.  A successful empty batch has ``offsets[0] == 0`` and NULL
 * ``ids`` and ``counts``.  Free any successful result with ``batch_free``.
 */
typedef struct {
    uint32_t *ids;
    size_t *offsets;
    size_t *counts;
    size_t count;
} tokenicer_batch;

typedef struct {
    int version;

    /*
     * Build an encoder.
     *
     *   pattern/pattern_length  UTF-8 pre-tokenizer regex (PCRE2 syntax)
     *   blob/blob_length        concatenated token bytes
     *   offsets                 count + 1 byte offsets into ``blob``
     *   ranks                   merge priority per token
     *   token_ids               emitted id per token
     *
     * ``offsets``, ``ranks`` and ``token_ids`` are uint32 arrays.  Every
     * buffer is copied; the caller may free them immediately. Merge ranks
     * may use any uint32 value, including UINT32_MAX.
     * When multiple IDs have the same bytes, encoding uses the lowest rank,
     * then the lowest ID for ties. Each distinct ID remains decodable.
     *
     * Returns NULL on invalid input or allocation failure.  When ``errbuf``
     * is supplied it receives a NUL-terminated diagnostic.
     */
    tokenicer_encoder *(*create)(const char *pattern, size_t pattern_length,
                                 const uint8_t *blob, size_t blob_length,
                                 const uint32_t *offsets, uint32_t count,
                                 const uint32_t *ranks,
                                 const uint32_t *token_ids, char *errbuf,
                                 size_t errcap);

    void (*destroy)(tokenicer_encoder *encoder);

    /*
     * Encode ordinary text (special-token spellings are plain text).
     *
     * Appends to ``out`` and grows it as needed.  Returns 0, -1 on allocation
     * failure, or -2 when the vocabulary cannot represent a byte span.  On
     * failure ``out`` is left unchanged.
     */
    int (*encode)(const tokenicer_encoder *encoder, const uint8_t *text,
                  size_t length, tokenicer_buffer *out);

    /*
     * Encode ``count`` documents. An empty item may use NULL with length zero.
     *
     * ``threads`` <= 0 picks the optimal fan-out, 1 runs inline, and larger
     * values limit the participants, including the caller. Empty items have
     * no scheduling work. Returns 0, -1 on allocation failure, or -2 on an
     * unrepresentable byte span. ``out`` is zeroed on failure.
     */
    int (*encode_batch)(const tokenicer_encoder *encoder,
                        const uint8_t *const *texts, const size_t *lengths,
                        size_t count, int threads, tokenicer_batch *out);

    /*
     * Decode ``count`` ids into a caller-owned buffer.
     *
     * Returns 0 and sets ``*out_len``; -1 on invalid arguments; -2 when an id
     * is not in the mergeable vocabulary; -3 when ``capacity`` is too small,
     * in which case the caller grows the buffer and retries.
     */
    int (*decode)(const tokenicer_encoder *encoder, const uint32_t *ids,
                  size_t count, uint8_t *buffer, size_t capacity,
                  size_t *out_len);

    void (*buffer_free)(tokenicer_buffer *buffer);
    void (*batch_free)(tokenicer_batch *batch);

    /* Largest id the vocabulary can emit (0 for an empty table). */
    uint32_t (*max_id)(const tokenicer_encoder *encoder);

    /* Optimal batch worker count for this host (at least 1). */
    int (*default_threads)(void);

    /*
     * ABI v2: BPE-encode one already split sequence of bytes without invoking
     * the pre-tokenizer. The piece need not be UTF-8.
     *
     * Appends to out and grows it as needed. Initialize out to zero or reuse
     * a buffer previously filled by encode or encode_single_piece, and
     * release it with buffer_free. A NULL piece with length 0 is a no-op.
     *
     * Returns 0, -1 on invalid arguments or insufficient storage, and -2
     * for unrepresentable bytes. On failure, the fields and logical contents
     * of out are unchanged.
     */
    int (*encode_single_piece)(const tokenicer_encoder *encoder,
                               const uint8_t *piece, size_t length,
                               tokenicer_buffer *out);
} TokenicerApi;

#ifdef __cplusplus
}
#endif

#endif /* TOKENICER_ABI_H */
