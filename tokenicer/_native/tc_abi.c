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
#include "tc_bpe.h"
#include "tc_encoder.h"
#include "tc_parallel.h"
#include "tc_sentencepiece.h"

static tokenicer_encoder *tc_abi_create_exact(const char *pattern,
                                        size_t pattern_length,
                                        const uint8_t *blob,
                                        size_t blob_length,
                                        const uint32_t *offsets, uint32_t count,
                                        const uint32_t *ranks,
                                        const uint32_t *token_ids, uint32_t ranked_count,
                                        char *errbuf, size_t errcap) {
    const char *problem = NULL;
    if (pattern == NULL) {
        problem = "missing pre-tokenizer pattern";
    } else if (count == 0) {
        problem = "empty vocabulary";
    } else if (ranked_count > count) {
        problem = "ranked vocabulary exceeds total vocabulary";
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
        token_ids, ranked_count, errbuf, errcap);
}

static tokenicer_encoder *tc_abi_create(const char *pattern, size_t pattern_length,
                                        const uint8_t *blob, size_t blob_length,
                                        const uint32_t *offsets, uint32_t count,
                                        const uint32_t *ranks,
                                        const uint32_t *token_ids, char *errbuf,
                                        size_t errcap) {
    return tc_abi_create_exact(pattern, pattern_length, blob, blob_length,
                               offsets, count, ranks, token_ids, count,
                               errbuf, errcap);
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

    if (length == 0 || length > capacity / 2 ||
        capacity - length < minimum_saving) {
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

static int tc_abi_decode_filtered(const tokenicer_encoder *encoder,
                                  const uint32_t *ids, size_t count,
                                  const uint8_t *skip_bits, size_t skip_bytes,
                                  uint8_t *buffer, size_t capacity,
                                  size_t *out_len) {
    return tc_encoder_decode_filtered((const tc_encoder *)encoder, ids, count,
                                      skip_bits, skip_bytes, buffer, capacity,
                                      out_len);
}

static int tc_abi_decode_wordpiece(const tokenicer_encoder *encoder,
                                   const uint32_t *ids, size_t count,
                                   uint32_t first_offset,
                                   const uint8_t *skip_bits, size_t skip_bytes,
                                   uint8_t *buffer, size_t capacity,
                                   size_t *out_len) {
    return tc_encoder_decode_wordpiece((const tc_encoder *)encoder, ids, count,
                                       first_offset, skip_bits, skip_bytes,
                                       buffer, capacity, out_len);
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

/* ------------------------------------------------------------------------ */
/* ABI v3: SentencePiece                                                    */
/* ------------------------------------------------------------------------ */

struct tokenicer_sentencepiece {
    tc_sp_model *model;
    tc_sp_normalizer *normalizer;
    tc_sp_normalizer *denormalizer;
};

static void tc_abi_sp_destroy(tokenicer_sentencepiece *processor) {
    if (processor == NULL) {
        return;
    }
    tc_sp_model_free(processor->model);
    tc_sp_normalizer_free(processor->normalizer);
    tc_sp_normalizer_free(processor->denormalizer);
    free(processor);
}

static unsigned tc_abi_sp_normalizer_flags(uint32_t flags, int suffix) {
    unsigned result = 0;
    if (flags & TOKENICER_SP_ADD_DUMMY_PREFIX) {
        result |= TC_SP_ADD_DUMMY_PREFIX;
    }
    if (flags & TOKENICER_SP_REMOVE_EXTRA_WHITESPACES) {
        result |= TC_SP_REMOVE_EXTRA_WHITESPACES;
    }
    if (flags & TOKENICER_SP_ESCAPE_WHITESPACES) {
        result |= TC_SP_ESCAPE_WHITESPACES;
    }
    if (suffix) {
        result |= TC_SP_TREAT_WHITESPACE_AS_SUFFIX;
    }
    return result;
}

static tokenicer_sentencepiece *tc_abi_sp_create(
    const tokenicer_sentencepiece_spec *spec, char *errbuf, size_t errcap) {
    tokenicer_sentencepiece *processor;
    uint32_t *user_offsets = NULL;
    uint8_t *user_blob = NULL;
    uint32_t user_count = 0;
    size_t user_length = 0;
    unsigned model_flags = 0;
    uint32_t i;

    if (spec == NULL || spec->struct_size < sizeof(*spec)) {
        if (errbuf != NULL && errcap != 0) {
            snprintf(errbuf, errcap, "missing or truncated SentencePiece spec");
        }
        return NULL;
    }
    if (spec->model_type != TOKENICER_SP_UNIGRAM &&
        spec->model_type != TOKENICER_SP_BPE && spec->model_type != TOKENICER_SP_CHAR) {
        if (errbuf != NULL && errcap != 0) {
            snprintf(errbuf, errcap, "unsupported SentencePiece model type %d",
                     (int)spec->model_type);
        }
        return NULL;
    }
    if (spec->piece_count == 0 || spec->piece_offsets == NULL ||
        spec->piece_types == NULL || spec->piece_scores == NULL ||
        (spec->pieces_length && spec->pieces == NULL) ||
        spec->piece_offsets[spec->piece_count] != spec->pieces_length ||
        spec->piece_offsets[0] != 0) {
        if (errbuf != NULL && errcap != 0) {
            snprintf(errbuf, errcap, "invalid SentencePiece vocabulary");
        }
        return NULL;
    }
    for (i = 0; i < spec->piece_count; i++) {
        uint32_t span;
        if (spec->piece_offsets[i + 1] < spec->piece_offsets[i]) {
            if (errbuf != NULL && errcap != 0) {
                snprintf(errbuf, errcap, "piece offsets are not ordered");
            }
            return NULL;
        }
        span = spec->piece_offsets[i + 1] - spec->piece_offsets[i];
        if (spec->piece_types[i] == TC_SP_USER_DEFINED) {
            user_count++;
            /* Monotonic offsets keep this sum within pieces_length. */
            user_length += span;
        }
    }
    processor = (tokenicer_sentencepiece *)calloc(1, sizeof(*processor));
    if (processor == NULL) {
        goto no_memory;
    }
    if (spec->flags & TOKENICER_SP_BYTE_FALLBACK) {
        model_flags |= TC_SP_BYTE_FALLBACK;
    }
    if (spec->normalizer_flags & TOKENICER_SP_ADD_DUMMY_PREFIX) {
        model_flags |= TC_SP_DECODE_ADD_DUMMY_PREFIX;
    }
    if (spec->normalizer_flags & TOKENICER_SP_REMOVE_EXTRA_WHITESPACES) {
        model_flags |= TC_SP_DECODE_REMOVE_EXTRA_WHITESPACES;
    }
    processor->model = tc_sp_model_create(
        spec->pieces, spec->pieces_length, spec->piece_offsets,
        spec->piece_count, spec->piece_types, spec->piece_scores,
        (int)spec->model_type, spec->unk_id, model_flags, spec->unk_surface,
        spec->unk_surface_length, errbuf, errcap);
    if (processor->model == NULL) {
        tc_abi_sp_destroy(processor);
        return NULL;
    }
    /* The normalizer protects the USER_DEFINED pieces, in vocabulary order. */
    user_offsets = (uint32_t *)malloc(((size_t)user_count + 1) * sizeof(uint32_t));
    user_blob = (uint8_t *)malloc(user_length ? user_length : 1);
    if (user_offsets == NULL || user_blob == NULL) {
        goto no_memory;
    }
    user_offsets[0] = 0;
    user_length = 0;
    user_count = 0;
    for (i = 0; i < spec->piece_count; i++) {
        uint32_t length = spec->piece_offsets[i + 1] - spec->piece_offsets[i];
        if (spec->piece_types[i] != TC_SP_USER_DEFINED) {
            continue;
        }
        memcpy(user_blob + user_length, spec->pieces + spec->piece_offsets[i],
               length);
        user_length += length;
        user_offsets[++user_count] = (uint32_t)user_length;
    }
    processor->normalizer = tc_sp_normalizer_create(
        spec->charsmap, spec->charsmap_length, user_blob, user_length,
        user_offsets, user_count,
        tc_abi_sp_normalizer_flags(
            spec->normalizer_flags,
            (spec->flags & TOKENICER_SP_TREAT_WHITESPACE_AS_SUFFIX) != 0),
        errbuf, errcap);
    free(user_offsets);
    free(user_blob);
    user_offsets = NULL;
    user_blob = NULL;
    if (processor->normalizer == NULL) {
        tc_abi_sp_destroy(processor);
        return NULL;
    }
    if (spec->denormalizer_charsmap_length != 0) {
        /* The trainer's suffix flag applies only to the encoder side. */
        processor->denormalizer = tc_sp_normalizer_create(
            spec->denormalizer_charsmap, spec->denormalizer_charsmap_length,
            NULL, 0, NULL, 0,
            tc_abi_sp_normalizer_flags(spec->denormalizer_flags, 0), errbuf,
            errcap);
        if (processor->denormalizer == NULL) {
            tc_abi_sp_destroy(processor);
            return NULL;
        }
    }
    return processor;

no_memory:
    if (errbuf != NULL && errcap != 0) {
        snprintf(errbuf, errcap, "out of memory");
    }
    free(user_offsets);
    free(user_blob);
    tc_abi_sp_destroy(processor);
    return NULL;
}

static int tc_abi_sp_status(int result) {
    switch (result) {
    case TC_SP_OK:
        return 0;
    case TC_SP_UNREPRESENTABLE:
    case TC_SP_INVALID_ID:
    case TC_SP_UNSUPPORTED:
        return -2;
    case TC_SP_INDEX:
        return -4;
    default:
        return -1;
    }
}

/* Copy ``bytes`` into a caller buffer with the decode capacity protocol. */
static int tc_abi_sp_copy_out(const tc_sp_bytes *bytes, uint8_t *buffer,
                              size_t capacity, size_t *out_len) {
    *out_len = bytes->length;
    if (bytes->length > capacity) {
        return -3;
    }
    if (bytes->length != 0) {
        memcpy(buffer, bytes->data, bytes->length);
    }
    return 0;
}

static int tc_abi_sp_normalize(const tokenicer_sentencepiece *processor,
                               const uint8_t *text, size_t length,
                               uint8_t *buffer, size_t capacity,
                               size_t *out_len) {
    tc_sp_bytes normalized = {NULL, 0, 0};
    int result;

    if (processor == NULL || out_len == NULL || (length != 0 && text == NULL) ||
        (capacity != 0 && buffer == NULL)) {
        return -1;
    }
    result = tc_sp_normalize(processor->normalizer, text, length, &normalized);
    if (result == TC_SP_OK) {
        result = tc_abi_sp_copy_out(&normalized, buffer, capacity, out_len);
    } else {
        result = tc_abi_sp_status(result);
    }
    tc_sp_bytes_free(&normalized);
    return result;
}

static int tc_abi_valid_buffer(const tokenicer_buffer *out) {
    return out != NULL && out->length <= out->capacity &&
           (out->capacity == 0 || out->ids != NULL) &&
           out->capacity <= SIZE_MAX / sizeof(*out->ids);
}

/* Append ``count`` values to ``out``; on failure ``out`` is unchanged. */
static int tc_abi_append_ids(tokenicer_buffer *out, const uint32_t *values,
                             size_t count) {
    if (count > SIZE_MAX - out->length) {
        return -1;
    }
    if (out->length + count > out->capacity) {
        tc_buffer grown = {out->ids, out->length, out->capacity};
        if (tc_buffer_reserve(&grown, out->length + count) != 0) {
            return -1;
        }
        out->ids = grown.ids;
        out->capacity = grown.capacity;
    }
    if (count != 0) {
        memcpy(out->ids + out->length, values, count * sizeof(*values));
    }
    out->length += count;
    return 0;
}

static int tc_abi_sp_encode(const tokenicer_sentencepiece *processor,
                            const uint8_t *text, size_t length,
                            tokenicer_buffer *out) {
    tc_sp_bytes normalized = {NULL, 0, 0};
    tc_sp_ids ids = {NULL, 0, 0};
    uint32_t *values = NULL;
    size_t i;
    int result;

    if (processor == NULL || !tc_abi_valid_buffer(out) ||
        (length != 0 && text == NULL)) {
        return -1;
    }
    result = tc_sp_normalize(processor->normalizer, text, length, &normalized);
    if (result == TC_SP_OK) {
        result = tc_sp_encode_ids(processor->model, normalized.data,
                                  normalized.length, &ids);
    }
    tc_sp_bytes_free(&normalized);
    if (result != TC_SP_OK) {
        tc_sp_ids_free(&ids);
        return tc_abi_sp_status(result);
    }
    for (i = 0; i < ids.length; i++) {
        if (ids.ids[i] < 0) {
            tc_sp_ids_free(&ids);
            return -2;
        }
    }
    /* int32 ids are non-negative here; reuse the storage as uint32. */
    values = (uint32_t *)(void *)ids.ids;
    result = tc_abi_append_ids(out, values, ids.length);
    tc_sp_ids_free(&ids);
    return result;
}

static int tc_abi_sp_segment(const tokenicer_sentencepiece *processor,
                             const uint8_t *normalized, size_t length,
                             tokenicer_buffer *ids, tokenicer_buffer *ends) {
    tc_sp_spans spans = {NULL, 0, 0};
    uint32_t *values = NULL;
    size_t i;
    size_t ids_length;
    int result;

    if (processor == NULL || !tc_abi_valid_buffer(ids) ||
        !tc_abi_valid_buffer(ends) || ids == ends ||
        (length != 0 && normalized == NULL) || length > UINT32_MAX) {
        return -1;
    }
    result = tc_sp_segment(processor->model, normalized, length, &spans);
    if (result != TC_SP_OK) {
        tc_sp_spans_free(&spans);
        return tc_abi_sp_status(result);
    }
    if (spans.length != 0) {
        values = (uint32_t *)malloc(spans.length * sizeof(uint32_t));
        if (values == NULL) {
            tc_sp_spans_free(&spans);
            return -1;
        }
    }
    for (i = 0; i < spans.length; i++) {
        if (spans.items[i].id < 0) {
            free(values);
            tc_sp_spans_free(&spans);
            return -2;
        }
        values[i] = (uint32_t)spans.items[i].id;
    }
    ids_length = ids->length;
    result = tc_abi_append_ids(ids, values, spans.length);
    if (result == 0) {
        for (i = 0; i < spans.length; i++) {
            values[i] = (uint32_t)spans.items[i].end;
        }
        result = tc_abi_append_ids(ends, values, spans.length);
        if (result != 0) {
            /* Roll back the ids so both buffers stay parallel. */
            ids->length = ids_length;
        }
    }
    free(values);
    tc_sp_spans_free(&spans);
    return result;
}

static int tc_abi_sp_decode(const tokenicer_sentencepiece *processor,
                            const uint32_t *ids, size_t count, uint8_t *buffer,
                            size_t capacity, size_t *out_len) {
    tc_sp_bytes decoded = {NULL, 0, 0};
    tc_sp_bytes normalized = {NULL, 0, 0};
    tc_sp_bytes replaced = {NULL, 0, 0};
    int64_t *wide = NULL;
    size_t i;
    int result;

    if (processor == NULL || out_len == NULL || (count != 0 && ids == NULL) ||
        (capacity != 0 && buffer == NULL) ||
        count > SIZE_MAX / sizeof(int64_t)) {
        return -1;
    }
    wide = (int64_t *)malloc((count ? count : 1) * sizeof(int64_t));
    if (wide == NULL) {
        return -1;
    }
    for (i = 0; i < count; i++) {
        wide[i] = (int64_t)ids[i];
    }
    result = tc_sp_decode(processor->model, wide, count, &decoded);
    free(wide);
    if (result == TC_SP_OK && processor->denormalizer != NULL) {
        /* denormalizer.normalize(text).decode("utf-8", "replace") */
        result = tc_sp_normalize(processor->denormalizer, decoded.data,
                                 decoded.length, &normalized);
        if (result == TC_SP_OK) {
            result = tc_sp_utf8_replace(normalized.data, normalized.length,
                                        &replaced);
        }
    }
    if (result == TC_SP_OK) {
        result = tc_abi_sp_copy_out(
            processor->denormalizer != NULL ? &replaced : &decoded, buffer,
            capacity, out_len);
    } else {
        result = tc_abi_sp_status(result);
    }
    tc_sp_bytes_free(&decoded);
    tc_sp_bytes_free(&normalized);
    tc_sp_bytes_free(&replaced);
    return result;
}

static int tc_abi_encode_wordpiece(const tokenicer_encoder *encoder,
                                   const uint8_t *text, size_t length,
                                   const uint8_t *prefix, size_t prefix_length,
                                   size_t max_chars, uint32_t unknown,
                                   uint32_t *output, size_t capacity, size_t *out_len) {
    return tc_encode_wordpiece((const tc_encoder *)encoder, text, length,
                               prefix, prefix_length, max_chars, unknown,
                               output, capacity, out_len);
}

static tokenicer_saved_unigram *tc_abi_saved_unigram_create(
    const uint8_t *blob, size_t blob_length, const uint32_t *offsets,
    uint32_t count, const double *scores, int32_t unk_id,
    const int32_t *byte_ids) {
    return (tokenicer_saved_unigram *)tc_sp_saved_unigram_create(
        blob, blob_length, offsets, count, scores, unk_id, byte_ids);
}

static void tc_abi_saved_unigram_destroy(tokenicer_saved_unigram *model) {
    tc_sp_model_free((tc_sp_model *)model);
}

static int tc_abi_encode_saved_unigram(const tokenicer_saved_unigram *model,
                                      const uint8_t *piece, size_t length,
                                      int delimiter, tokenicer_buffer *out) {
    if (model == NULL || (length && piece == NULL) || delimiter > 127 ||
        !tc_abi_valid_buffer(out)) {
        return -1;
    }
    tc_sp_ids ids = {NULL, 0, 0};
    int status = delimiter < 0
        ? tc_sp_encode_ids((const tc_sp_model *)model, piece, length, &ids)
        : tc_sp_saved_unigram_encode_merged_next(
            (const tc_sp_model *)model, piece, length, (uint8_t)delimiter, &ids);
    int result = status == TC_SP_OK
        ? tc_abi_append_ids(out, (const uint32_t *)ids.ids, ids.length)
        : status == TC_SP_INDEX ? -2 : -1;
    tc_sp_ids_free(&ids);
    return result;
}

static int tc_abi_saved_unigram_encode(const tokenicer_saved_unigram *model,
                                      const uint8_t *piece, size_t length,
                                      tokenicer_buffer *out) {
    return tc_abi_encode_saved_unigram(model, piece, length, -1, out);
}

static int tc_abi_saved_unigram_encode_merged_next(
        const tokenicer_saved_unigram *model, const uint8_t *text, size_t length,
        uint8_t delimiter, tokenicer_buffer *out) {
    return tc_abi_encode_saved_unigram(model, text, length, delimiter, out);
}

static int tc_abi_saved_unigram_encode_aligned(
        const tokenicer_saved_unigram *model, const uint8_t *text, size_t length,
        tokenicer_alignment *out) {
    if (out == NULL) {
        return -1;
    }
    *out = (tokenicer_alignment){0};
    if (model == NULL || (length && text == NULL)) {
        return -1;
    }
    tc_sp_spans spans = {0};
    int status = tc_sp_saved_unigram_align(
        (const tc_sp_model *)model, text, length, &spans);
    if (status != TC_SP_OK) {
        return status == TC_SP_INDEX ? -2 : -1;
    }
    if (spans.length != 0) {
        if (spans.length > SIZE_MAX / sizeof(*out->tokens) ||
            (out->tokens = malloc(spans.length * sizeof(*out->tokens))) == NULL) {
            tc_sp_spans_free(&spans);
            return -1;
        }
        for (size_t i = 0; i < spans.length; i++) {
            const tc_sp_span *item = &spans.items[i];
            out->tokens[i] = (tokenicer_aligned_token){
                item->start, item->end, 0, (uint32_t)item->id};
        }
        out->count = spans.length;
    }
    tc_sp_spans_free(&spans);
    return 0;
}

static int tc_abi_encode_aligned(const tokenicer_encoder *encoder,
                                 const uint8_t *text, size_t length,
                                 tokenicer_alignment *out) {
    return tc_encode_aligned((const tc_encoder *)encoder, text, length, out);
}

static int tc_abi_encode_aligned_chars(const tokenicer_encoder *encoder,
                                       const uint8_t *text, size_t length,
                                       tokenicer_alignment *out) {
    return tc_encode_aligned_chars((const tc_encoder *)encoder, text, length, out);
}

static tokenicer_encoder *tc_abi_create_guarded(
        const char *pattern, size_t pattern_length,
        const uint8_t *blob, size_t blob_length,
        const uint32_t *offsets, uint32_t count, const uint32_t *ranks,
        const uint32_t *token_ids, uint32_t ranked_count,
        const char *alternate, size_t alternate_length,
        const uint8_t *guard_bits, size_t guard_bytes, char *errbuf, size_t errcap) {
    tokenicer_encoder *encoder = tc_abi_create_exact(
        pattern, pattern_length, blob, blob_length, offsets, count, ranks,
        token_ids, ranked_count, errbuf, errcap);
    if (encoder != NULL && tc_encoder_add_regex_guard(
            (tc_encoder *)encoder, alternate, alternate_length, guard_bits,
            guard_bytes, errbuf, errcap) != 0) {
        tc_abi_destroy(encoder);
        return NULL;
    }
    return encoder;
}

static int tc_abi_validate_bpe_splits(const tokenicer_encoder *encoder,
                                      const uint8_t *splits, size_t count) {
    return tc_encoder_validate_bpe_splits((const tc_encoder *)encoder,
                                          splits, count);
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
    tc_abi_sp_create,
    tc_abi_sp_destroy,
    tc_abi_sp_normalize,
    tc_abi_sp_encode,
    tc_abi_sp_segment,
    tc_abi_sp_decode,
    tc_abi_encode_wordpiece,
    tc_abi_saved_unigram_create,
    tc_abi_saved_unigram_destroy,
    tc_abi_saved_unigram_encode,
    tc_pair_bpe_create,
    tc_pair_bpe_destroy,
    tc_pair_bpe_segment,
    tc_pair_bpe_encode,
    tc_abi_create_exact,
    tc_abi_encode_aligned,
    tc_alignment_free,
    tc_abi_encode_aligned_chars,
    tc_abi_decode_filtered,
    tc_abi_create_guarded,
    tc_abi_saved_unigram_encode_merged_next,
    tc_abi_validate_bpe_splits,
    tc_abi_saved_unigram_encode_aligned,
    tc_abi_decode_wordpiece,
};

const TokenicerApi *tc_abi_table(void) {
    return &tc_abi;
}
