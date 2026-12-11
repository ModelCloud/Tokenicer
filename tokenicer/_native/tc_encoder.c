/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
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
#include "tc_parallel.h"
#include "tc_regex.h"
#include "tc_scan.h"

struct tc_encoder {
    tc_regex *regex;
    tc_unicode_classifier *classifier;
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
    /*
     * A vocabulary id of UINT32_MAX makes max_id + 1 wrap to zero, which
     * would allocate an empty decode table and then write past it.  Reject it
     * instead of trusting the caller's id range.
     */
    if (encoder->max_id == UINT32_MAX ||
        (size_t)encoder->max_id + 1 > (size_t)-1 / sizeof(uint64_t)) {
        if (errbuf && errcap) {
            snprintf(errbuf, errcap, "token id is too large");
        }
        tc_encoder_free(encoder);
        return NULL;
    }
    /*
     * Ids are normally dense (0..count-1).  A sparse id far beyond the
     * vocabulary size would make the dense decode table enormous, so cap it
     * instead of letting a crafted graph trigger a multi-gigabyte memset.
     */
    if ((size_t)encoder->max_id + 1 > (size_t)count * 16 + 4096) {
        if (errbuf && errcap) {
            snprintf(errbuf, errcap, "token id is too large");
        }
        tc_encoder_free(encoder);
        return NULL;
    }
    {
        size_t id_count = (size_t)encoder->max_id + 1;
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
            encoder->dec32 =
                (uint32_t *)malloc(id_count * sizeof(uint32_t));
            if (encoder->dec32 == NULL) {
                tc_encoder_free(encoder);
                return NULL;
            }
            memset(encoder->dec32, 0xff, id_count * sizeof(uint32_t));
            for (uint32_t i = 0; i < count; i++) {
                if (encoder->dec32[token_ids[i]] != UINT32_MAX) {
                    goto duplicate_token_id;
                }
                encoder->dec32[token_ids[i]] =
                    ((uint32_t)(offsets[i + 1] - offsets[i]) << 24) |
                    offsets[i];
            }
        } else {
            encoder->dec64 =
                (uint64_t *)malloc(id_count * sizeof(uint64_t));
            if (encoder->dec64 == NULL) {
                tc_encoder_free(encoder);
                return NULL;
            }
            memset(encoder->dec64, 0xff, id_count * sizeof(uint64_t));
            for (uint32_t i = 0; i < count; i++) {
                if (encoder->dec64[token_ids[i]] != UINT64_MAX) {
                    goto duplicate_token_id;
                }
                encoder->dec64[token_ids[i]] =
                    ((uint64_t)offsets[i] << 32) |
                    (uint64_t)(offsets[i + 1] - offsets[i]);
            }
        }
    }
    encoder->dec_blob = tc_bpe_blob(encoder->bpe);
    if (encoder->fast_digits > 0) {
        encoder->classifier = tc_unicode_create();
        if (encoder->classifier == NULL) {
            encoder->fast_digits = 0;
        }
    }
    return encoder;

duplicate_token_id:
    if (errbuf && errcap) {
        snprintf(errbuf, errcap, "duplicate token id");
    }
    tc_encoder_free(encoder);
    return NULL;
}

void tc_encoder_free(tc_encoder *encoder) {
    if (encoder == NULL) {
        return;
    }
    tc_unicode_free(encoder->classifier);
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
                           size_t *out_len, uint32_t *unknown_id) {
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
                goto unknown;
            }
            entry = encoder->dec32[token_id];
            if (entry == UINT32_MAX) {
                goto unknown;
            }
            offset = entry & 0xffffffu;
            length = entry >> 24;
            if (length <= 4 && position + 4 <= capacity) {
                uint32_t word;
                memcpy(&word, encoder->dec_blob + offset, 4);
                memcpy(buffer + position, &word, 4);
                position += length;
                continue;
            }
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
                goto unknown;
            }
            entry = encoder->dec64[token_id];
            if (entry == UINT64_MAX) {
                goto unknown;
            }
            offset = (uint32_t)(entry >> 32);
            length = (uint32_t)entry;
            if (length <= 4 && position + 4 <= capacity) {
                uint32_t word;
                memcpy(&word, encoder->dec_blob + offset, 4);
                memcpy(buffer + position, &word, 4);
                position += length;
                continue;
            }
            if (length > capacity - position) {
                return -3;
            }
            memcpy(buffer + position, encoder->dec_blob + offset, length);
            position += length;
        }
    }
    *out_len = position;
    return 0;

unknown:
    if (unknown_id != NULL) {
        *unknown_id = ids[index];
    }
    return -2;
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
                                        &length, NULL);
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
        result = tc_scan_for_each(encoder->classifier, text, length,
                                  encoder->fast_digits,
                                  tc_encode_piece, &context);
        if (result == 0) {
            return context.error;
        }
        /* The scanner could not finish. Restart with the original regex. */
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
        result = tc_fast_for_each(encoder->classifier, text, length,
                                  encoder->fast_digits,
                                  tc_split_piece, &context);
        if (result == 0) {
            goto finish;
        }
        /* The scanner could not finish. Restart with the original regex. */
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

/* ------------------------------------------------------------------ */
/* Batch encode                                                        */
/* ------------------------------------------------------------------ */

typedef struct {
    size_t length;
    uint8_t missing[TC_MAX_MISSING_SPAN];
} tc_batch_error;

static void tc_batch_record_error(_Atomic int *status, tc_batch_error *error,
                                  int result) {
    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(status, &expected, result,
                                                memory_order_relaxed,
                                                memory_order_relaxed) && result == -2) {
        const uint8_t *missing = tc_bpe_last_missing(&error->length);
        memcpy(error->missing, missing, error->length);
    }
}

static int tc_batch_result(const _Atomic int *status, const tc_batch_error *error) {
    int result = atomic_load_explicit(status, memory_order_relaxed);
    /* The worker pool has joined the job before reading its winner's bytes. */
    if (result == -2) {
        tc_bpe_set_missing(error->missing, error->length);
    }
    return result;
}

/*
 * The per-document and piece-run paths write each item at its worst-case
 * offset (its byte length).  Move the ids down so the public layout is
 * contiguous, and keep offsets[count] == total ids.
 */
static void tc_batch_compact(tc_batch *out) {
    size_t write = 0;
    size_t index;

    for (index = 0; index < out->count; index++) {
        size_t length = out->counts[index];
        uint32_t *source = out->ids + out->offsets[index];
        if (source != out->ids + write && length != 0) {
            memmove(out->ids + write, source,
                    length * sizeof(uint32_t));
        }
        out->offsets[index] = write;
        write += length;
    }
    out->offsets[out->count] = write;
}

typedef struct {
    const tc_encoder *encoder;
    const uint8_t *const *texts;
    const size_t *lengths;
    tc_buffer *buffers;
    _Atomic int *status;
    tc_batch_error *error;
} tc_batch_context;

static void tc_batch_worker(void *raw, size_t index) {
    tc_batch_context *context = (tc_batch_context *)raw;
    int result;

    if (atomic_load_explicit(context->status, memory_order_relaxed)) {
        return;
    }
    result = tc_encode_ordinary(context->encoder, context->texts[index],
                                context->lengths[index],
                                &context->buffers[index]);
    if (result != 0) {
        tc_batch_record_error(context->status, context->error, result);
    }
}

typedef struct {
    size_t doc;
    size_t first_piece;
    size_t last_piece;
    tc_buffer *buffer;
} tc_run_task;

typedef struct {
    const tc_encoder *encoder;
    const uint8_t *const *texts;
    const size_t *lengths;
    const tc_segment *pieces;
    const size_t *piece_offsets;
    const tc_run_task *tasks;
    _Atomic int *status;
    tc_batch_error *error;
} tc_run_context;

typedef struct {
    const tc_encoder *encoder;
    const uint8_t *const *texts;
    const size_t *lengths;
    tc_segment *pieces;
    const size_t *piece_offsets;
    size_t *piece_counts;
    _Atomic int *status;
} tc_batch_split_context;

static void tc_split_worker(void *raw, size_t index) {
    tc_batch_split_context *context = (tc_batch_split_context *)raw;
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
    tc_run_context *context = (tc_run_context *)raw;
    const tc_run_task *task = &context->tasks[index];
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
            tc_batch_record_error(context->status, context->error, result);
            return;
        }
    }
}

/*
 * Few large documents cannot fill the pool by document alone.  Run the
 * pre-tokenizer once, then encode contiguous runs of pieces in parallel.
 * Splitting at exact piece boundaries preserves the token ids.
 */
static int tc_encode_batch_segmented(const tc_encoder *encoder,
                                     const uint8_t *const *texts,
                                     const size_t *lengths, size_t count,
                                     size_t total_bytes, int threads,
                                     tc_batch *out) {
    tc_segment *pieces = NULL;
    size_t *piece_offsets = NULL;
    size_t *piece_counts = NULL;
    tc_run_task *tasks = NULL;
    tc_buffer *buffers = NULL;
    size_t max_pieces = 0;
    size_t total_pieces = 0;
    size_t total_runs = 0;
    size_t pieces_per_run;
    size_t doc;
    size_t index;
    int status = 0;

    if (count < 1 || threads < 2) {
        return -1;
    }
    pieces_per_run = (total_bytes / 4) / ((size_t)threads * 2);
    if (pieces_per_run < 64) {
        pieces_per_run = 64;
    } else if (pieces_per_run > 1024) {
        pieces_per_run = 1024;
    }

    piece_offsets = (size_t *)calloc(count, sizeof(*piece_offsets));
    piece_counts = (size_t *)calloc(count, sizeof(*piece_counts));
    if (piece_offsets == NULL || piece_counts == NULL) {
        status = -1;
        goto done;
    }
    for (doc = 0; doc < count; doc++) {
        piece_offsets[doc] = max_pieces;
        max_pieces += lengths[doc] + 2;
    }
    if (max_pieces == 0) {
        status = -1;
        goto done;
    }
    pieces = (tc_segment *)calloc(max_pieces, sizeof(*pieces));
    if (pieces == NULL) {
        status = -1;
        goto done;
    }

    {
        _Atomic int split_status;
        tc_batch_split_context split;
        atomic_init(&split_status, 0);
        split.encoder = encoder;
        split.texts = texts;
        split.lengths = lengths;
        split.pieces = pieces;
        split.piece_offsets = piece_offsets;
        split.piece_counts = piece_counts;
        split.status = &split_status;
        (void)tc_parallel_for(count, threads, tc_split_worker, &split,
                              &split_status);
        if (atomic_load_explicit(&split_status, memory_order_relaxed)) {
            status = -1;
            goto done;
        }
    }
    for (doc = 0; doc < count; doc++) {
        total_pieces += piece_counts[doc];
    }
    if (total_pieces == 0) {
        status = -1;
        goto done;
    }

    for (doc = 0; doc < count; doc++) {
        total_runs += (piece_counts[doc] + pieces_per_run - 1) / pieces_per_run;
    }
    if (total_runs == 0) {
        status = -1;
        goto done;
    }

    tasks = (tc_run_task *)calloc(total_runs, sizeof(*tasks));
    buffers = (tc_buffer *)calloc(total_runs, sizeof(*buffers));
    if (tasks == NULL || buffers == NULL) {
        status = -1;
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
            tasks[index].doc = doc;
            tasks[index].first_piece = first;
            tasks[index].last_piece = last;
            tasks[index].buffer = &buffers[index];
            buffers[index].ids = out->ids + out->offsets[doc] + pieces[offset + first].start;
            buffers[index].capacity = capacity;
            buffers[index].length = 0;
            index++;
            first = last;
        }
    }

    {
        _Atomic int run_status;
        tc_batch_error error = {0};
        tc_run_context context;
        atomic_init(&run_status, 0);
        context.encoder = encoder;
        context.texts = texts;
        context.lengths = lengths;
        context.pieces = pieces;
        context.piece_offsets = piece_offsets;
        context.tasks = tasks;
        context.status = &run_status;
        context.error = &error;
        (void)tc_parallel_for(total_runs, threads, tc_run_worker, &context,
                              &run_status);
        status = tc_batch_result(&run_status, &error);
        if (status != 0) {
            goto done;
        }
    }

    /*
     * Each document's slice is already sized to its byte length, so the runs
     * can be compacted in place without allocating a second arena.
     */
    index = 0;
    for (doc = 0; doc < count; doc++) {
        tc_buffer output;
        size_t first = 0;
        output.ids = out->ids + out->offsets[doc];
        output.length = 0;
        output.capacity = lengths[doc];
        while (first < piece_counts[doc]) {
            tc_buffer *run = &buffers[index++];
            if (run->length > output.capacity - output.length) {
                status = -1;
                goto done;
            }
            memmove(output.ids + output.length, run->ids,
                    run->length * sizeof(uint32_t));
            output.length += run->length;
            first += pieces_per_run;
        }
        out->counts[doc] = output.length;
    }
    tc_batch_compact(out);

done:
    free(pieces);
    free(piece_offsets);
    free(piece_counts);
    free(tasks);
    free(buffers);
    return status;
}

static int tc_auto_threads(size_t count, size_t total_bytes) {
    size_t average;
    int optimal;

    if (count < 2 || (count < 8 && total_bytes < 65536)) {
        return 1;
    }
    average = total_bytes / count;
    optimal = tc_default_threads();
    if (average >= 32768 && !(average >= 65536 && count <= 8) && optimal > 4) {
        /* Keep several large documents per worker unless splitting into runs. */
        optimal = 4;
    }
    return optimal;
}

void tc_batch_free(tc_batch *batch) {
    if (batch == NULL) {
        return;
    }
    free(batch->ids);
    free(batch->offsets);
    free(batch->counts);
    batch->ids = NULL;
    batch->offsets = NULL;
    batch->counts = NULL;
    batch->count = 0;
}

int tc_encode_batch(const tc_encoder *encoder, const uint8_t *const *texts,
                    const size_t *lengths, size_t count, int threads,
                    tc_batch *out) {
    tc_buffer *buffers = NULL;
    size_t total_bytes = 0;
    size_t index;
    int status = 0;

    if (out == NULL) {
        return -1;
    }
    out->ids = NULL;
    out->offsets = NULL;
    out->counts = NULL;
    out->count = 0;
    if (encoder == NULL || (count && (texts == NULL || lengths == NULL))) {
        return -1;
    }
    if (count == 0) {
        out->offsets = (size_t *)calloc(1, sizeof(*out->offsets));
        return out->offsets == NULL ? -1 : 0;
    }
    if (count >= SIZE_MAX / sizeof(size_t) || count > SIZE_MAX / sizeof(*buffers)) {
        return -1;
    }
    for (index = 0; index < count; index++) {
        /* Leave room for the +2 the piece splitter adds per document. */
        if (lengths[index] > (size_t)-3 || lengths[index] > (size_t)-1 - total_bytes) {
            return -1;
        }
        total_bytes += lengths[index];
    }
    if (total_bytes > SIZE_MAX / sizeof(uint32_t)) {
        return -1;
    }

    out->ids =
        (uint32_t *)malloc((total_bytes ? total_bytes : 1) * sizeof(uint32_t));
    out->offsets = (size_t *)calloc(count + 1, sizeof(size_t));
    out->counts = (size_t *)calloc(count, sizeof(size_t));
    if (out->ids == NULL || out->offsets == NULL || out->counts == NULL) {
        tc_batch_free(out);
        return -1;
    }
    for (index = 0; index < count; index++) {
        out->offsets[index + 1] = out->offsets[index] + lengths[index];
    }
    out->count = count;

    if (threads <= 0) {
        threads = tc_auto_threads(count, total_bytes);
    }

    /*
     * Few large documents cannot fill the pool by document alone.  The
     * piece-run split uses the full fan-out, so test it before clamping the
     * worker count to the item count.
     */
    if (threads >= 2 && count <= 8 && (size_t)threads > count &&
        total_bytes / count >= 65536 && total_bytes <= (1u << 20)) {
        status = tc_encode_batch_segmented(encoder, texts, lengths, count,
                                           total_bytes, threads, out);
        if (status == 0) {
            return 0;
        }
        if (status != -1) {
            tc_batch_free(out);
            return status;
        }
        /* Fall back to the per-document path on an internal failure. */
        for (index = 0; index <= count; index++) {
            out->offsets[index] = 0;
        }
        for (index = 0; index < count; index++) {
            out->counts[index] = 0;
            out->offsets[index + 1] = out->offsets[index] + lengths[index];
        }
    }
    if (threads > (int)count) {
        threads = (int)count;
    }

    buffers = (tc_buffer *)calloc(count, sizeof(*buffers));
    if (buffers == NULL) {
        tc_batch_free(out);
        return -1;
    }
    for (index = 0; index < count; index++) {
        buffers[index].ids = out->ids + out->offsets[index];
        buffers[index].length = 0;
        buffers[index].capacity = lengths[index];
    }

    {
        _Atomic int batch_status;
        tc_batch_error error = {0};
        tc_batch_context context;
        atomic_init(&batch_status, 0);
        context.encoder = encoder;
        context.texts = texts;
        context.lengths = lengths;
        context.buffers = buffers;
        context.status = &batch_status;
        context.error = &error;
        (void)tc_parallel_for(count, threads, tc_batch_worker, &context,
                              &batch_status);
        status = tc_batch_result(&batch_status, &error);
    }
    if (status == 0) {
        for (index = 0; index < count; index++) {
            out->counts[index] = buffers[index].length;
        }
        tc_batch_compact(out);
    }
    free(buffers);
    if (status != 0) {
        tc_batch_free(out);
    }
    return status;
}
