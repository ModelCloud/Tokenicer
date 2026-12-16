/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Encoder: immutable PyPcre pre-tokenizer plus immutable BPE table.
 */

#ifndef TOKENICER_TC_ENCODER_H
#define TOKENICER_TC_ENCODER_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "tokenicer_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tc_encoder tc_encoder;

typedef struct {
    uint32_t *ids;
    size_t length;
    size_t capacity;
} tc_buffer;

void tc_buffer_init(tc_buffer *buffer);
void tc_buffer_free(tc_buffer *buffer);
int tc_buffer_reserve(tc_buffer *buffer, size_t capacity);

tc_encoder *tc_encoder_create(const char *pattern, size_t pattern_length,
                              const uint8_t *blob, size_t blob_length,
                              const uint32_t *offsets, uint32_t count,
                              const uint32_t *ranks,
                              const uint32_t *token_ids, uint32_t ranked_count,
                              char *errbuf, size_t errcap);
/* Configure an encoder before publishing it to any caller. */
int tc_encoder_add_regex_guard(tc_encoder *encoder, const char *pattern,
                               size_t length, const uint8_t *bits,
                               size_t byte_count, char *error, size_t errcap);
void tc_encoder_free(tc_encoder *encoder);

/* Largest token id the vocabulary can emit (0 when the table is empty). */
uint32_t tc_encoder_max_id(const tc_encoder *encoder);

int tc_encoder_validate_bpe_splits(const tc_encoder *encoder,
                                   const uint8_t *splits, size_t count);

/* Process-unique identity, stable for the lifetime of the encoder. */
uint64_t tc_encoder_identity(const tc_encoder *encoder);

/*
 * Encode ordinary text (special-token spellings are ordinary text here).
 * Returns 0, or -1 when the vocabulary cannot represent a byte span.
 */
int tc_encode_ordinary(const tc_encoder *encoder, const uint8_t *text,
                       size_t length, tc_buffer *out);

/* Grow owned storage as pieces are emitted. Never pass a borrowed slice. */
int tc_encode_ordinary_growing(const tc_encoder *encoder, const uint8_t *text,
                               size_t length, tc_buffer *out);

int tc_encode_aligned(const tc_encoder *encoder, const uint8_t *text,
                       size_t length, tokenicer_alignment *out);
int tc_encode_aligned_chars(const tc_encoder *encoder, const uint8_t *text,
                             size_t length, tokenicer_alignment *out);
void tc_alignment_free(tokenicer_alignment *out);

int tc_encode_wordpiece(const tc_encoder *encoder, const uint8_t *text,
                        size_t length, const uint8_t *prefix, size_t prefix_length,
                        size_t max_chars, uint32_t unknown, uint32_t *output,
                        size_t capacity, size_t *out_len);

int tc_encode_single_piece(const tc_encoder *encoder, const uint8_t *piece,
                           size_t length, tc_buffer *out);

/*
 * Concatenate token bytes for `ids`.  Allocates `*out` (free with free()).
 * Returns 0, or -2 when an id is not in the mergeable vocabulary.
 */
int tc_encoder_decode(const tc_encoder *encoder, const uint32_t *ids,
                      size_t count, uint8_t **out, size_t *out_len);

/* The returned table and blob are owned by the encoder. */
const uint64_t *tc_encoder_inline_decode_table(const tc_encoder *encoder,
                                               uint32_t *max_id,
                                               const uint8_t **blob);

#define TC_DECODE_EXTERNAL_TAG 254u
#define TC_DECODE_EXTERNAL_MAX_LENGTH 0xffffffu

/*
 * Initial decode output estimate per token.  Byte-level BPE tokens are mostly
 * one to four bytes, so three covers the common case; a longer average costs
 * one exact-size grow instead of reserving five bytes for every token.
 */
#define TC_DECODE_BYTES_PER_TOKEN 3u

/* Byte length an inline table entry expands to. */
static inline size_t tc_decode_inline_size(uint64_t entry) {
    unsigned tag = (unsigned)(entry >> 56);
    if (tag < TC_DECODE_EXTERNAL_TAG) {
        return tag < 8 ? tag : 8;
    }
    return (size_t)((entry >> 32) & TC_DECODE_EXTERNAL_MAX_LENGTH);
}

/*
 * The high byte contains the size for entries of fewer than eight bytes.
 * An eight-byte entry occupies the entire word unless its last byte would
 * collide with a size or reserved tag. External entries carry a 32-bit blob
 * offset, a 24-bit length, and an 8-bit tag. UINT64_MAX marks an absent token.
 */
static inline int tc_decode_inline_entry(uint64_t entry, const uint8_t *blob,
                                         uint8_t *output, size_t capacity) {
    unsigned tag = (unsigned)(entry >> 56);
    if (tag < TC_DECODE_EXTERNAL_TAG) {
        unsigned size = tag < 8 ? tag : 8;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        if (capacity >= sizeof(entry)) {
            memcpy(output, &entry, sizeof(entry));
            return (int)size;
        }
#endif
        if (size > capacity) {
            return -3;
        }
        for (unsigned i = 0; i < size; i++) {
            output[i] = (uint8_t)(entry >> (8u * i));
        }
        return (int)size;
    }
    if (entry == UINT64_MAX) {
        return -2;
    }
    unsigned size = (unsigned)((entry >> 32) & TC_DECODE_EXTERNAL_MAX_LENGTH);
    if (size > capacity) {
        return -3;
    }
    memcpy(output, blob + (uint32_t)entry, size);
    return (int)size;
}

/*
 * Decode into a caller-owned buffer. Returns 0, -1, -2 (unknown ID), or -3
 * when capacity is too small. On -2, unknown_id receives the first unknown
 * ID if supplied.
 */
static inline int tc_skip_decode_id(uint32_t id, const uint8_t *skip_bits,
                                    size_t skip_bytes) {
    size_t byte = id >> 3;
    return byte < skip_bytes && (skip_bits[byte] & (1u << (id & 7u)));
}

int tc_encoder_decode_into(const tc_encoder *encoder, const uint32_t *ids,
                           size_t count, uint8_t *buffer, size_t capacity,
                           size_t *out_len, uint32_t *unknown_id);
int tc_encoder_decode_filtered(const tc_encoder *encoder, const uint32_t *ids,
                               size_t count, const uint8_t *skip_bits,
                               size_t skip_bytes, uint8_t *buffer,
                               size_t capacity, size_t *out_len);
int tc_encoder_decode_wordpiece(const tc_encoder *encoder, const uint32_t *ids,
                                size_t count, uint32_t first_offset,
                                const uint8_t *skip_bits, size_t skip_bytes,
                                uint8_t *buffer, size_t capacity,
                                size_t *out_len);

/*
 * Flat result of a batch encode.  `ids` holds every item back to back;
 * item i occupies ids[offsets[i] .. offsets[i] + counts[i]).
 *
 * `offsets` has count + 1 entries, so the total id count is offsets[count].
 */
typedef struct {
    uint32_t *ids;
    size_t *offsets;
    size_t *counts;
    size_t count;
} tc_batch;

/*
 * Encode `count` documents in one call.
 *
 * `threads` <= 0 picks the optimal fan-out for the host and batch shape,
 * 1 runs inline, and larger values are honored up to `count`.
 *
 * Returns 0, -1 on allocation failure, or -2 when the vocabulary cannot
 * represent a byte span.  `out` is zeroed on failure.
 */
int tc_encode_batch(const tc_encoder *encoder, const uint8_t *const *texts,
                    const size_t *lengths, size_t count, int threads,
                    tc_batch *out);

/* Temporary result for callers that read each row using its offset and count.
 * There may be gaps between rows, and offsets[count] can exceed the ID count. */
int tc_encode_batch_rows(const tc_encoder *encoder, const uint8_t *const *texts,
                         const size_t *lengths, size_t count, int threads,
                         tc_batch *out);

void tc_batch_free(tc_batch *batch);

#ifdef __cplusplus
}
#endif

#endif /* TOKENICER_TC_ENCODER_H */
