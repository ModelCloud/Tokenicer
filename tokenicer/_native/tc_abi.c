/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Public C ABI table.  Every entry validates its arguments so a consumer
 * cannot hand the engine a NULL pointer or a half-initialized buffer.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tc_abi.h"
#include "tc_encoder.h"
#include "tc_parallel.h"

static tokenicer_encoder *tc_abi_create(const char *pattern,
                                        size_t pattern_length,
                                        const uint8_t *blob,
                                        size_t blob_length,
                                        const uint32_t *offsets, uint32_t count,
                                        const uint32_t *ranks,
                                        const uint32_t *token_ids, char *errbuf,
                                        size_t errcap) {
    const char *problem = NULL;
    if (pattern == NULL) {
        problem = "missing pre-tokenizer pattern";
    } else if (count == 0) {
        problem = "empty vocabulary";
    } else if (offsets == NULL || ranks == NULL || token_ids == NULL ||
               (blob_length && blob == NULL)) {
        problem = "missing vocabulary buffers";
    }
    if (problem != NULL) {
        if (errbuf != NULL && errcap != 0) {
            snprintf(errbuf, errcap, "%s", problem);
        }
        return NULL;
    }
    return (tokenicer_encoder *)tc_encoder_create(
        pattern, pattern_length, blob, blob_length, offsets, count, ranks,
        token_ids, errbuf, errcap);
}

static void tc_abi_destroy(tokenicer_encoder *encoder) {
    tc_encoder_free((tc_encoder *)encoder);
}

#define TC_ABI_SHORT_PIECE_SIZE 256

static int tc_abi_append_short_piece(const tc_encoder *encoder,
                                     const uint8_t *piece, size_t length,
                                     tokenicer_buffer *out) {
    uint32_t staging[TC_ABI_SHORT_PIECE_SIZE];
    tc_buffer pending = {staging, 0, TC_ABI_SHORT_PIECE_SIZE};

    /* Each input byte can emit at most one ID, so pending cannot grow. */
    int result = tc_encode_single_piece(encoder, piece, length, &pending);
    if (result != 0) {
        return result;
    }
    if (pending.length > out->capacity - out->length) {
        tc_buffer destination = {out->ids, out->length, out->capacity};
        if (tc_buffer_reserve(&destination, out->length + pending.length) != 0) {
            return -1;
        }
        out->ids = destination.ids;
        out->capacity = destination.capacity;
    }
    memcpy(out->ids + out->length, staging, pending.length * sizeof(*staging));
    out->length += pending.length;
    return 0;
}

static void tc_abi_compact_piece(tc_buffer *pending, size_t length) {
    const size_t minimum_saving = (64u * 1024u) / sizeof(*pending->ids);
    size_t capacity = pending->capacity;
    uint32_t *ids;

    if (length > capacity / 2 || capacity - length < minimum_saving) {
        return;
    }
    /* Keep the same doubling increments as a growing token buffer. */
    do {
        capacity /= 2;
    } while (capacity / 2 >= length);

    ids = realloc(pending->ids, capacity * sizeof(*ids));
    if (ids != NULL) {
        pending->ids = ids;
        pending->capacity = capacity;
    }
}

static int tc_abi_append(const tokenicer_encoder *encoder, const uint8_t *text,
                         size_t length, tokenicer_buffer *out,
                         int single_piece) {
    const tc_encoder *native = (const tc_encoder *)encoder;
    tc_buffer pending = {0};
    size_t available;
    int result;

    if (encoder == NULL || out == NULL || (length != 0 && text == NULL) ||
        out->length > out->capacity ||
        (out->capacity != 0 && out->ids == NULL) ||
        out->capacity > SIZE_MAX / sizeof(*out->ids) ||
        length > SIZE_MAX - out->length) {
        return -1;
    }
    if (length == 0) {
        return 0;
    }

    available = out->capacity - out->length;
    if (length <= available) {
        /* The borrowed tail can hold every possible ID for this input. */
        tc_buffer borrowed = {out->ids, out->length, out->capacity};
        result = single_piece
            ? tc_encode_single_piece(native, text, length, &borrowed)
            : tc_encode_ordinary(native, text, length, &borrowed);
        if (result == 0) {
            out->length = borrowed.length;
        }
        return result;
    }

    if (single_piece && length <= TC_ABI_SHORT_PIECE_SIZE) {
        return tc_abi_append_short_piece(native, text, length, out);
    }

    /* Stage output until success so a failure preserves the caller's buffer. */
    if (single_piece) {
        result = tc_encode_single_piece(native, text, length, &pending);
    } else if (length >= 65536) {
        result = tc_encode_ordinary_growing(native, text, length, &pending);
    } else {
        result = tc_encode_ordinary(native, text, length, &pending);
    }
    if (result != 0) {
        tc_buffer_free(&pending);
        return result;
    }
    if (pending.length <= available) {
        if (pending.length != 0) {
            memcpy(out->ids + out->length, pending.ids,
                   pending.length * sizeof(*out->ids));
        }
        out->length += pending.length;
        tc_buffer_free(&pending);
        return 0;
    }

    if (out->length != 0) {
        if (tc_buffer_reserve(&pending, out->length + pending.length) != 0) {
            tc_buffer_free(&pending);
            return -1;
        }
        memmove(pending.ids + out->length, pending.ids,
                pending.length * sizeof(*out->ids));
        memcpy(pending.ids, out->ids, out->length * sizeof(*out->ids));
    }
    if (single_piece) {
        tc_abi_compact_piece(&pending, out->length + pending.length);
    }
    free(out->ids);
    out->ids = pending.ids;
    out->capacity = pending.capacity;
    out->length += pending.length;
    return 0;
}

static int tc_abi_encode(const tokenicer_encoder *encoder, const uint8_t *text,
                         size_t length, tokenicer_buffer *out) {
    return tc_abi_append(encoder, text, length, out, 0);
}

static int tc_abi_encode_single_piece(const tokenicer_encoder *encoder,
                                     const uint8_t *piece, size_t length,
                                     tokenicer_buffer *out) {
    return tc_abi_append(encoder, piece, length, out, 1);
}

static int tc_abi_encode_batch(const tokenicer_encoder *encoder,
                               const uint8_t *const *texts,
                               const size_t *lengths, size_t count,
                               int threads, tokenicer_batch *out) {
    return tc_encode_batch((const tc_encoder *)encoder, texts, lengths, count,
                           threads, (tc_batch *)out);
}

static int tc_abi_decode(const tokenicer_encoder *encoder, const uint32_t *ids,
                         size_t count, uint8_t *buffer, size_t capacity,
                         size_t *out_len) {
    return tc_encoder_decode_into((const tc_encoder *)encoder, ids, count,
                                  buffer, capacity, out_len, NULL);
}

static void tc_abi_buffer_free(tokenicer_buffer *buffer) {
    if (buffer == NULL) {
        return;
    }
    free(buffer->ids);
    buffer->ids = NULL;
    buffer->length = 0;
    buffer->capacity = 0;
}

static void tc_abi_batch_free(tokenicer_batch *batch) {
    tc_batch_free((tc_batch *)batch);
}

static uint32_t tc_abi_max_id(const tokenicer_encoder *encoder) {
    return tc_encoder_max_id((const tc_encoder *)encoder);
}

static int tc_abi_default_threads(void) {
    return tc_default_threads();
}

/*
 * The table is immutable and lives for the lifetime of the shared object.
 * Keeping it out of the module state means a consumer can cache the pointer
 * for as long as it holds the capsule reference.
 */
static const TokenicerApi tc_abi = {
    TOKENICER_ABI_VERSION,
    tc_abi_create,
    tc_abi_destroy,
    tc_abi_encode,
    tc_abi_encode_batch,
    tc_abi_decode,
    tc_abi_buffer_free,
    tc_abi_batch_free,
    tc_abi_max_id,
    tc_abi_default_threads,
    tc_abi_encode_single_piece,
};

const TokenicerApi *tc_abi_table(void) {
    return &tc_abi;
}
