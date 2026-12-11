/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Public C ABI table.  Every entry validates its arguments so a consumer
 * cannot hand the engine a NULL pointer or a half-initialized buffer.
 */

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
    if (pattern == NULL || count == 0 || offsets == NULL || ranks == NULL ||
        token_ids == NULL || (blob_length && blob == NULL)) {
        if (errbuf != NULL && errcap != 0) {
            errbuf[0] = '\0';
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

static int tc_abi_append(const tokenicer_encoder *encoder, const uint8_t *text,
                         size_t length, tokenicer_buffer *out,
                         int (*encode)(const tc_encoder *, const uint8_t *,
                                       size_t, tc_buffer *)) {
    tc_buffer buffer;
    int grow;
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

    /* Each input byte produces at most one ID. If that allowance needs more
     * storage, keep the caller's original allocation until encoding succeeds. */
    grow = length > out->capacity - out->length;
    buffer.ids = grow ? NULL : out->ids;
    buffer.length = out->length;
    buffer.capacity = grow ? 0 : out->capacity;
    if (grow && tc_buffer_reserve(&buffer, buffer.length + length) != 0) {
        return -1;
    }
    result = encode((const tc_encoder *)encoder, text, length, &buffer);
    if (result != 0) {
        if (grow) {
            tc_buffer_free(&buffer);
        }
        return result;
    }
    if (grow) {
        if (out->length != 0) {
            memcpy(buffer.ids, out->ids, out->length * sizeof(*out->ids));
        }
        free(out->ids);
        out->ids = buffer.ids;
        out->capacity = buffer.capacity;
    }
    out->length = buffer.length;
    return 0;
}

static int tc_abi_encode(const tokenicer_encoder *encoder, const uint8_t *text,
                         size_t length, tokenicer_buffer *out) {
    return tc_abi_append(encoder, text, length, out, tc_encode_ordinary);
}

static int tc_abi_encode_single_piece(const tokenicer_encoder *encoder,
                                     const uint8_t *piece, size_t length,
                                     tokenicer_buffer *out) {
    return tc_abi_append(encoder, piece, length, out, tc_encode_single_piece);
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
