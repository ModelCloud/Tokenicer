/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tc_encoder.h"

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tc_bpe.h"
#include "tc_cache.h"
#include "tc_fast_split.h"
#include "tc_regex.h"
#include "tc_scan.h"

struct tc_encoder {
    tc_regex *regex;
    tc_bpe *bpe;
    /*
     * Token id -> bytes.  When the blob fits 24 bits and every token is
     * shorter than 256 bytes (the usual case) the pair packs into one 32-bit
     * word, halving the table and keeping more of it in L2.
     */
    uint32_t *dec32; /* (length << 24) | offset */
    uint64_t *dec64; /* (offset << 32) | length */
    int dec_packed;
    uint32_t max_id;
    const uint8_t *dec_blob;
    uint64_t id;
    int fast_digits; /* 0 = PCRE2 only, else \p{N}{1,fast_digits} */
};

static _Atomic uint64_t tc_encoder_counter = 1;

/*
 * The fast scanner reproduces exactly these two pattern spellings.  Any
 * other pattern (including future model families) keeps using PCRE2, so the
 * fast path can never change token ids for a pattern it was not written for.
 */
static int tc_fast_pattern_digits(const char *pattern, size_t length) {
#if defined(TC_DISABLE_FAST)
    (void)pattern;
    (void)length;
    return 0;
#else
    static const char qwen[] =
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}|"
        " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    static const char llama[] =
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}|"
        " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

    if (length == sizeof(qwen) - 1 && memcmp(pattern, qwen, length) == 0) {
        return 1;
    }
    if (length == sizeof(llama) - 1 && memcmp(pattern, llama, length) == 0) {
        return 3;
    }
    return 0;
#endif
}

void tc_buffer_init(tc_buffer *buffer) {
    if (buffer != NULL) {
        buffer->ids = NULL;
        buffer->length = 0;
        buffer->capacity = 0;
    }
}

void tc_buffer_free(tc_buffer *buffer) {
    if (buffer == NULL) {
        return;
    }
    free(buffer->ids);
    buffer->ids = NULL;
    buffer->length = 0;
    buffer->capacity = 0;
}

int tc_buffer_reserve(tc_buffer *buffer, size_t capacity) {
    uint32_t *grown;
    size_t next;

    if (buffer == NULL) {
        return -1;
    }
    if (capacity <= buffer->capacity) {
        return 0;
    }
    next = buffer->capacity ? buffer->capacity : 64;
    while (next < capacity) {
        if (next > (size_t)-1 / 2) {
            return -1;
        }
        next *= 2;
    }
    if (next > (size_t)-1 / sizeof(uint32_t)) {
        return -1;
    }
    grown = (uint32_t *)realloc(buffer->ids, next * sizeof(uint32_t));
    if (grown == NULL) {
        return -1;
    }
    buffer->ids = grown;
    buffer->capacity = next;
    return 0;
}

tc_encoder *tc_encoder_create(const char *pattern, size_t pattern_length,
                              const uint8_t *blob, size_t blob_length,
                              const uint32_t *offsets, uint32_t count,
                              const uint32_t *ranks,
                              const uint32_t *token_ids, char *errbuf,
                              size_t errcap) {
    tc_encoder *encoder;

    encoder = (tc_encoder *)calloc(1, sizeof(*encoder));
    if (encoder == NULL) {
        if (errbuf && errcap) {
            snprintf(errbuf, errcap, "out of memory");
        }
        return NULL;
    }
    encoder->id = atomic_fetch_add_explicit(&tc_encoder_counter, 1,
                                            memory_order_relaxed);
    encoder->regex =
        tc_regex_create(pattern, pattern_length, errbuf, errcap);
    if (encoder->regex == NULL) {
        free(encoder);
        return NULL;
    }
    encoder->fast_digits =
        tc_fast_pattern_digits(pattern, pattern_length);
    encoder->bpe =
        tc_bpe_create(blob, blob_length, offsets, count, ranks, token_ids);
    if (encoder->bpe == NULL) {
        if (errbuf && errcap) {
            snprintf(errbuf, errcap, "invalid vocabulary");
        }
        tc_regex_free(encoder->regex);
        free(encoder);
        return NULL;
    }
    encoder->max_id = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (token_ids[i] > encoder->max_id) {
            encoder->max_id = token_ids[i];
        }
    }
    {
        uint32_t max_span = 0;
        for (uint32_t i = 0; i < count; i++) {
            uint32_t span = offsets[i + 1] - offsets[i];
            if (span > max_span) {
                max_span = span;
            }
        }
        encoder->dec_packed =
            blob_length < (1u << 24) && max_span < 256u;
        if (encoder->dec_packed) {
            encoder->dec32 = (uint32_t *)malloc(
                (size_t)(encoder->max_id + 1) * sizeof(uint32_t));
            if (encoder->dec32 == NULL) {
                tc_encoder_free(encoder);
                return NULL;
            }
            memset(encoder->dec32, 0xff,
                   (size_t)(encoder->max_id + 1) * sizeof(uint32_t));
            for (uint32_t i = 0; i < count; i++) {
                encoder->dec32[token_ids[i]] =
                    ((uint32_t)(offsets[i + 1] - offsets[i]) << 24) |
                    offsets[i];
            }
        } else {
            encoder->dec64 = (uint64_t *)malloc(
                (size_t)(encoder->max_id + 1) * sizeof(uint64_t));
            if (encoder->dec64 == NULL) {
                tc_encoder_free(encoder);
                return NULL;
            }
            memset(encoder->dec64, 0xff,
                   (size_t)(encoder->max_id + 1) * sizeof(uint64_t));
            for (uint32_t i = 0; i < count; i++) {
                encoder->dec64[token_ids[i]] =
                    ((uint64_t)offsets[i] << 32) |
                    (uint64_t)(offsets[i + 1] - offsets[i]);
            }
        }
    }
    encoder->dec_blob = tc_bpe_blob(encoder->bpe);
    return encoder;
}

void tc_encoder_free(tc_encoder *encoder) {
    if (encoder == NULL) {
        return;
    }
    tc_bpe_free(encoder->bpe);
    free(encoder->dec32);
    free(encoder->dec64);
    tc_regex_free(encoder->regex);
    free(encoder);
}

uint32_t tc_encoder_max_id(const tc_encoder *encoder) {
    return encoder == NULL ? 0 : encoder->max_id;
}

uint64_t tc_encoder_identity(const tc_encoder *encoder) {
    return encoder == NULL ? 0 : encoder->id;
}

int tc_encoder_decode_into(const tc_encoder *encoder, const uint32_t *ids,
                           size_t count, uint8_t *buffer, size_t capacity,
                           size_t *out_len) {
    size_t index;
    size_t position = 0;

    if (encoder == NULL || out_len == NULL || (count && ids == NULL) ||
        (capacity && buffer == NULL)) {
        return -1;
    }
    *out_len = 0;
    if (encoder->dec_packed) {
        for (index = 0; index < count; index++) {
            uint32_t token_id = ids[index];
            uint32_t entry;
            uint32_t offset;
            uint32_t length;
            if (token_id > encoder->max_id) {
                return -2;
            }
            entry = encoder->dec32[token_id];
            if (entry == UINT32_MAX) {
                return -2;
            }
            offset = entry & 0xffffffu;
            length = entry >> 24;
            if (length > capacity - position) {
                return -3;
            }
            memcpy(buffer + position, encoder->dec_blob + offset, length);
            position += length;
        }
    } else {
        for (index = 0; index < count; index++) {
            uint32_t token_id = ids[index];
            uint64_t entry;
            uint32_t offset;
            uint32_t length;
            if (token_id > encoder->max_id) {
                return -2;
            }
            entry = encoder->dec64[token_id];
            if (entry == UINT64_MAX) {
                return -2;
            }
            offset = (uint32_t)(entry >> 32);
            length = (uint32_t)entry;
            if (length > capacity - position) {
                return -3;
            }
            memcpy(buffer + position, encoder->dec_blob + offset, length);
            position += length;
        }
    }
    *out_len = position;
    return 0;
}

int tc_encoder_decode(const tc_encoder *encoder, const uint32_t *ids,
                      size_t count, uint8_t **out, size_t *out_len) {
    size_t capacity;
    size_t length = 0;
    uint8_t *buffer;
    int result;

    if (encoder == NULL || out == NULL || out_len == NULL ||
        (count && ids == NULL)) {
        return -1;
    }
    *out = NULL;
    *out_len = 0;
    /*
     * Most byte-level BPE tokens are 1-4 bytes.  Start from a 4-bytes-per-token
     * estimate and grow only when a token is longer.
     */
    if (count > (SIZE_MAX - 16) / 4) {
        return -1;
    }
    capacity = count * 4 + 16;
    buffer = (uint8_t *)malloc(capacity);
    if (buffer == NULL) {
        return -1;
    }
    for (;;) {
        result = tc_encoder_decode_into(encoder, ids, count, buffer, capacity,
                                        &length);
        if (result != -3) {
            break;
        }
        if (capacity > (SIZE_MAX - 16) / 2) {
            free(buffer);
            return -1;
        }
        {
            uint8_t *grown = (uint8_t *)realloc(buffer, capacity * 2);
            if (grown == NULL) {
                free(buffer);
                return -1;
            }
            buffer = grown;
            capacity *= 2;
        }
    }
    if (result != 0) {
        free(buffer);
        return result;
    }
    *out = buffer;
    *out_len = length;
    return 0;
}

typedef struct {
    const tc_encoder *encoder;
    const uint8_t *text;
    tc_buffer *out;
    tc_cache *cache;
    int error;
} tc_encode_context;

static inline int tc_encode_piece(void *raw, size_t start, size_t end) {
    tc_encode_context *context = (tc_encode_context *)raw;
    size_t piece_length;
    size_t produced = 0;

    if (end <= start) {
        return 0;
    }
    piece_length = end - start;
    /* Single- and two-byte pieces are direct table lookups. */
    if (piece_length <= 2 &&
        tc_bpe_encode_trivial(context->encoder->bpe, context->text + start,
                              piece_length,
                              context->out->ids + context->out->length,
                              context->out->capacity - context->out->length,
                              &produced)) {
        context->out->length += produced;
        return 0;
    }
    /* The caller reserved room for the whole subject, so no per-piece grow. */
    if (tc_cache_get_on(context->cache, context->text + start, piece_length,
                        context->out->ids + context->out->length,
                        context->out->capacity - context->out->length,
                        &produced)) {
        context->out->length += produced;
        return 0;
    }
    {
        int result = tc_bpe_encode(
            context->encoder->bpe, context->text + start, piece_length,
            context->out->ids + context->out->length,
            context->out->capacity - context->out->length, &produced);
        if (result != 0) {
            context->error = result;
            return 1;
        }
    }
    tc_cache_put_on(context->cache, context->text + start, piece_length,
                    context->out->ids + context->out->length, produced);
    context->out->length += produced;
    return 0;
}

int tc_encode_ordinary(const tc_encoder *encoder, const uint8_t *text,
                       size_t length, tc_buffer *out) {
    tc_encode_context context;
    int result;

    if (encoder == NULL || out == NULL || (length && text == NULL)) {
        return -1;
    }
    context.encoder = encoder;
    context.text = text;
    context.out = out;
    context.cache = tc_cache_acquire(encoder->id);
    context.error = 0;
    tc_cache_hint(encoder->id, length);
    if (tc_buffer_reserve(out, out->length + length) != 0) {
        return -1;
    }
    if (encoder->fast_digits > 0) {
        size_t saved = out->length;
        result = tc_scan_for_each(text, length, encoder->fast_digits,
                                  tc_encode_piece, &context);
        if (result == 0) {
            return context.error;
        }
        /* Invalid UTF-8: discard partial work and let PCRE2 decide. */
        out->length = saved;
        context.error = 0;
    }
    result = tc_regex_for_each(encoder->regex, text, length, tc_encode_piece,
                               &context);
    if (result != 0) {
        return result;
    }
    return context.error;
}

typedef struct {
    size_t pieces_per_segment;
    size_t seen;
    size_t segment_start;
    size_t segment_end;
    tc_segment *segments;
    size_t max_segments;
    size_t count;
    int overflow;
} tc_split_context;

static int tc_split_piece(void *raw, size_t start, size_t end) {
    tc_split_context *context = (tc_split_context *)raw;

    if (context->seen == 0) {
        context->segment_start = start;
    }
    context->seen++;
    context->segment_end = end;
    if (context->seen >= context->pieces_per_segment) {
        if (context->count >= context->max_segments) {
            context->overflow = 1;
            return 1;
        }
        context->segments[context->count].start = context->segment_start;
        context->segments[context->count].end = context->segment_end;
        context->count++;
        context->seen = 0;
    }
    return 0;
}

int tc_encode_segments(const tc_encoder *encoder, const uint8_t *text,
                       size_t length, size_t pieces_per_segment,
                       tc_segment *segments, size_t max_segments,
                       size_t *segment_count) {
    tc_split_context context;
    int result;

    if (encoder == NULL || segments == NULL || segment_count == NULL ||
        (length && text == NULL)) {
        return -1;
    }
    if (pieces_per_segment == 0) {
        pieces_per_segment = 1;
    }
    context.pieces_per_segment = pieces_per_segment;
    context.seen = 0;
    context.segment_start = 0;
    context.segment_end = 0;
    context.segments = segments;
    context.max_segments = max_segments;
    context.count = 0;
    context.overflow = 0;
    if (encoder->fast_digits > 0) {
        result = tc_fast_for_each(text, length, encoder->fast_digits,
                                  tc_split_piece, &context);
        if (result == 0) {
            goto finish;
        }
        /* Invalid UTF-8: restart the split with PCRE2. */
        context.seen = 0;
        context.segment_start = 0;
        context.segment_end = 0;
        context.count = 0;
        context.overflow = 0;
    }
    result = tc_regex_for_each(encoder->regex, text, length, tc_split_piece,
                               &context);
    if (result != 0) {
        return result;
    }
finish:
    if (context.overflow) {
        return -1;
    }
    if (context.seen > 0) {
        if (context.count >= max_segments) {
            return -1;
        }
        context.segments[context.count].start = context.segment_start;
        context.segments[context.count].end = context.segment_end;
        context.count++;
    }
    *segment_count = context.count;
    return 0;
}

int tc_encode_single_piece(const tc_encoder *encoder, const uint8_t *piece,
                           size_t length, tc_buffer *out) {
    size_t produced = 0;
    tc_cache *cache;

    if (encoder == NULL || out == NULL || (length && piece == NULL)) {
        return -1;
    }
    if (length <= 2 &&
        tc_bpe_encode_trivial(encoder->bpe, piece, length,
                              out->ids + out->length,
                              out->capacity - out->length, &produced)) {
        out->length += produced;
        return 0;
    }
    if (tc_buffer_reserve(out, out->length + length) != 0) {
        return -1;
    }
    cache = tc_cache_acquire(encoder->id);
    if (tc_cache_get_on(cache, piece, length, out->ids + out->length,
                        out->capacity - out->length, &produced)) {
        out->length += produced;
        return 0;
    }
    {
        int result = tc_bpe_encode(encoder->bpe, piece, length,
                                   out->ids + out->length,
                                   out->capacity - out->length, &produced);
        if (result != 0) {
            return result;
        }
    }
    tc_cache_put_on(cache, piece, length, out->ids + out->length, produced);
    out->length += produced;
    return 0;
}
