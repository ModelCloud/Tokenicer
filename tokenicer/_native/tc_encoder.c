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
    tc_regex *alternate_regex;
    uint8_t *unicode_guard;
    tc_unicode_classifier *classifier;
    tc_bpe *bpe;
    uint64_t *dec_inline; /* short byte spellings or tagged blob spans */
    uint64_t *dec64;      /* (offset << 32) | length for longer entries */
    uint32_t max_id;
    const uint8_t *dec_blob;
    uint64_t id;
    int fast_digits; /* 0 = PCRE2 only, else \p{N}{1,fast_digits} */
    int has_exact_only;
};

static _Atomic uint64_t tc_encoder_counter = 1;

/*
 * Recognize exact fast-split patterns with either raw PCRE2 whitespace or
 * the Unicode White_Space property used by the released tokenizers.
 */
static int tc_fast_pattern_digits(const char *pattern, size_t length,
                                  int *unicode_white_space, int *include_marks) {
#if defined(TC_DISABLE_FAST)
    (void)pattern;
    (void)length;
    (void)unicode_white_space;
    (void)include_marks;
    return 0;
#else
#define TC_FAST_SPLIT_PATTERN(numbers, ws, non_ws, run, marks) \
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?" run "|" numbers \
    "| ?[^" ws "\\p{L}" marks "\\p{N}]+[\\r\\n]*|" ws "*[\\r\\n]+|" \
    ws "+(?!" non_ws ")|" ws "+"
    static const struct {
        const char *pattern;
        int max_digits;
        int unicode_white_space;
        int include_marks;
    } supported[] = {
        {TC_FAST_SPLIT_PATTERN("\\p{N}", "\\s", "\\S", "\\p{L}+", ""), 1, 0, 0},
        {TC_FAST_SPLIT_PATTERN("\\p{N}{1,3}", "\\s", "\\S", "\\p{L}+", ""), 3, 0, 0},
        {TC_FAST_SPLIT_PATTERN("\\p{N}", "\\p{White_Space}", "\\P{White_Space}",
                               "\\p{L}+", ""), 1, 1, 0},
        {TC_FAST_SPLIT_PATTERN("\\p{N}{1,3}", "\\p{White_Space}", "\\P{White_Space}",
                               "\\p{L}+", ""), 3, 1, 0},
        {TC_FAST_SPLIT_PATTERN("\\p{N}", "\\p{White_Space}", "\\P{White_Space}",
                               "[\\p{L}\\p{M}]+", "\\p{M}"), 1, 1, 1},
    };
#undef TC_FAST_SPLIT_PATTERN
    for (size_t i = 0; i < sizeof(supported) / sizeof(supported[0]); i++) {
        if (length == strlen(supported[i].pattern) &&
            memcmp(pattern, supported[i].pattern, length) == 0) {
            *unicode_white_space = supported[i].unicode_white_space;
            *include_marks = supported[i].include_marks;
            return supported[i].max_digits;
        }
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
                              const uint32_t *token_ids, uint32_t ranked_count,
                              char *errbuf, size_t errcap) {
    tc_encoder *encoder;
    int unicode_white_space = 0;
    int include_marks = 0;

    encoder = (tc_encoder *)calloc(1, sizeof(*encoder));
    if (encoder == NULL) {
        goto no_memory;
    }
    encoder->id = atomic_fetch_add_explicit(&tc_encoder_counter, 1,
                                            memory_order_relaxed);
    encoder->regex =
        tc_regex_create(pattern, pattern_length, errbuf, errcap);
    if (encoder->regex == NULL) {
        free(encoder);
        return NULL;
    }
    encoder->has_exact_only = ranked_count < count;
    encoder->fast_digits = tc_fast_pattern_digits(
        pattern, pattern_length, &unicode_white_space, &include_marks);
    encoder->bpe =
        tc_bpe_create(blob, blob_length, offsets, count, ranks, token_ids,
                      ranked_count);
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
        if (max_span <= TC_DECODE_EXTERNAL_MAX_LENGTH) {
            encoder->dec_inline =
                (uint64_t *)malloc(id_count * sizeof(uint64_t));
            if (encoder->dec_inline == NULL) {
                goto no_memory;
            }
            memset(encoder->dec_inline, 0xff, id_count * sizeof(uint64_t));
            for (uint32_t i = 0; i < count; i++) {
                if (encoder->dec_inline[token_ids[i]] != UINT64_MAX) {
                    goto duplicate_token_id;
                }
                uint32_t offset = offsets[i];
                uint32_t span = offsets[i + 1] - offset;
                uint64_t entry = ((uint64_t)TC_DECODE_EXTERNAL_TAG << 56) |
                                 ((uint64_t)span << 32) | offset;
                if (span < 8 || (span == 8 && blob[offset + 7] >= 8 &&
                                blob[offset + 7] < TC_DECODE_EXTERNAL_TAG)) {
                    entry = span < 8 ? (uint64_t)span << 56 : 0;
                    for (uint32_t byte = 0; byte < span; byte++) {
                        entry |= (uint64_t)blob[offset + byte] << (8u * byte);
                    }
                }
                encoder->dec_inline[token_ids[i]] = entry;
            }
        } else {
            encoder->dec64 =
                (uint64_t *)malloc(id_count * sizeof(uint64_t));
            if (encoder->dec64 == NULL) {
                goto no_memory;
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
        encoder->classifier = tc_unicode_create(unicode_white_space, include_marks);
        if (encoder->classifier == NULL) {
            encoder->fast_digits = 0;
        }
    }
    return encoder;

no_memory:
    if (errbuf && errcap) {
        snprintf(errbuf, errcap, "out of memory");
    }
    tc_encoder_free(encoder);
    return NULL;

duplicate_token_id:
    if (errbuf && errcap) {
        snprintf(errbuf, errcap, "duplicate token id");
    }
    tc_encoder_free(encoder);
    return NULL;
}

int tc_encoder_add_regex_guard(tc_encoder *encoder, const char *pattern,
                               size_t length, const uint8_t *bits,
                               size_t byte_count, char *error, size_t errcap) {
    static const uint8_t ascii_bits[16] = {0};
    if (encoder == NULL || encoder->alternate_regex != NULL ||
        pattern == NULL || bits == NULL ||
        byte_count != TOKENICER_UNICODE_GUARD_BYTES ||
        memcmp(bits, ascii_bits, sizeof(ascii_bits)) != 0) {
        if (error != NULL && errcap != 0) {
            snprintf(error, errcap, "invalid Unicode regex guard");
        }
        return -1;
    }
    tc_regex *regex = tc_regex_create(pattern, length, error, errcap);
    if (regex == NULL) {
        return -1;
    }
    uint8_t *copy = (uint8_t *)malloc(byte_count);
    if (copy == NULL) {
        tc_regex_free(regex);
        if (error != NULL && errcap != 0) {
            snprintf(error, errcap, "unable to allocate Unicode regex guard");
        }
        return -1;
    }
    memcpy(copy, bits, byte_count);
    encoder->alternate_regex = regex;
    encoder->unicode_guard = copy;
    return 0;
}

static tc_regex *tc_encoder_select_regex(const tc_encoder *encoder,
                                         const uint8_t *text, size_t length) {
    const uint8_t *bits = encoder->unicode_guard;
    if (bits == NULL) {
        return encoder->regex;
    }
    size_t index = 0;
    while (index < length) {
        if (text[index] < 0x80) {
            if (length - index >= sizeof(uint64_t)) {
                uint64_t chunk;
                memcpy(&chunk, text + index, sizeof(chunk));
                if ((chunk & UINT64_C(0x8080808080808080)) == 0) {
                    index += sizeof(chunk);
                    continue;
                }
            }
            index++;
            continue;
        }
        uint32_t point;
        size_t next;
        if (tc_unicode_read_utf8(text, length, index, &point, &next) != 0) {
            /* The selected matcher reports the invalid UTF-8 as usual. */
            return encoder->regex;
        }
        if (bits[point >> 3] & (1u << (point & 7u))) {
            return encoder->alternate_regex;
        }
        index = next;
    }
    return encoder->regex;
}

void tc_encoder_free(tc_encoder *encoder) {
    if (encoder == NULL) {
        return;
    }
    tc_unicode_free(encoder->classifier);
    tc_bpe_free(encoder->bpe);
    free(encoder->dec_inline);
    free(encoder->dec64);
    tc_regex_free(encoder->regex);
    tc_regex_free(encoder->alternate_regex);
    free(encoder->unicode_guard);
    free(encoder);
}

uint32_t tc_encoder_max_id(const tc_encoder *encoder) {
    return encoder == NULL ? 0 : encoder->max_id;
}

int tc_encoder_validate_bpe_splits(const tc_encoder *encoder,
                                   const uint8_t *splits, size_t count) {
    return tc_bpe_validate_splits(encoder == NULL ? NULL : encoder->bpe,
                                  splits, count);
}

uint64_t tc_encoder_identity(const tc_encoder *encoder) {
    return encoder == NULL ? 0 : encoder->id;
}

const uint64_t *tc_encoder_inline_decode_table(const tc_encoder *encoder,
                                               uint32_t *max_id,
                                               const uint8_t **blob) {
    *max_id = encoder->max_id;
    *blob = encoder->dec_blob;
    return encoder->dec_inline;
}

/*
 * Cold path: sum the byte length of ids[index..count) so a caller that
 * outgrew its buffer can grow exactly once instead of doubling.  It only runs
 * when ``tc_encoder_decode_into`` reports -3.
 */
static int tc_decode_remaining(const tc_encoder *encoder, const uint32_t *ids,
                               size_t count, size_t index, size_t *total,
                               uint32_t *unknown_id, const uint8_t *skip_bits,
                               size_t skip_bytes) {
    size_t sum = 0;

    for (; index < count; index++) {
        uint32_t token_id = ids[index];
        size_t length;
        if (tc_skip_decode_id(token_id, skip_bits, skip_bytes)) {
            continue;
        }
        if (token_id > encoder->max_id) {
            if (unknown_id != NULL) {
                *unknown_id = token_id;
            }
            return -2;
        }
        if (encoder->dec_inline != NULL) {
            uint64_t entry = encoder->dec_inline[token_id];
            if (entry == UINT64_MAX) {
                if (unknown_id != NULL) {
                    *unknown_id = token_id;
                }
                return -2;
            }
            length = tc_decode_inline_size(entry);
        } else {
            uint64_t entry = encoder->dec64[token_id];
            if (entry == UINT64_MAX) {
                if (unknown_id != NULL) {
                    *unknown_id = token_id;
                }
                return -2;
            }
            length = (uint32_t)entry;
        }
        if (length > SIZE_MAX - sum) {
            return -1;
        }
        sum += length;
    }
    *total = sum;
    return 0;
}

static inline int tc_decode_into(const tc_encoder *encoder, const uint32_t *ids,
                                 size_t count, uint8_t *buffer, size_t capacity,
                                 size_t *out_len, uint32_t *unknown_id,
                                 const uint8_t *skip_bits, size_t skip_bytes) {
    size_t index;
    size_t position = 0;

    if (encoder == NULL || out_len == NULL || (count && ids == NULL) ||
        (capacity && buffer == NULL) || (skip_bytes && skip_bits == NULL)) {
        return -1;
    }
    *out_len = 0;
    uint8_t empty;
    if (buffer == NULL) {
        buffer = &empty;
    }
    if (encoder->dec_inline != NULL) {
        for (index = 0; index < count; index++) {
            uint32_t token_id = ids[index];
            uint64_t entry;
            if (tc_skip_decode_id(token_id, skip_bits, skip_bytes)) {
                continue;
            }
            if (token_id > encoder->max_id) {
                goto unknown;
            }
            entry = encoder->dec_inline[token_id];
            int size = tc_decode_inline_entry(entry, encoder->dec_blob,
                                              buffer + position,
                                              capacity - position);
            if (size == -2) {
                goto unknown;
            }
            if (size == -3) {
                size_t rest;
                size_t length = tc_decode_inline_size(entry);
                int result = tc_decode_remaining(encoder, ids, count, index + 1, &rest,
                                                 unknown_id, skip_bits, skip_bytes);
                if (result != 0) {
                    return result;
                }
                /* Exact total so the caller can grow once, not twice. */
                if (length > SIZE_MAX - position || rest > SIZE_MAX - position - length) {
                    return -1;
                }
                *out_len = position + length + rest;
                return -3;
            }
            if (size < 0) {
                return size;
            }
            position += (size_t)size;
        }
    } else {
        for (index = 0; index < count; index++) {
            uint32_t token_id = ids[index];
            uint64_t entry;
            uint32_t offset;
            uint32_t length;
            if (tc_skip_decode_id(token_id, skip_bits, skip_bytes)) {
                continue;
            }
            if (token_id > encoder->max_id) {
                goto unknown;
            }
            entry = encoder->dec64[token_id];
            if (entry == UINT64_MAX) {
                goto unknown;
            }
            offset = (uint32_t)(entry >> 32);
            length = (uint32_t)entry;
            if (length <= 8 && capacity - position >= 8) {
                uint64_t word;
                memcpy(&word, encoder->dec_blob + offset, sizeof(word));
                memcpy(buffer + position, &word, sizeof(word));
                position += length;
                continue;
            }
            if (length > capacity - position) {
                size_t rest;
                int result = tc_decode_remaining(encoder, ids, count, index + 1, &rest,
                                                 unknown_id, skip_bits, skip_bytes);
                if (result != 0) {
                    return result;
                }
                /* Exact total so the caller can grow once, not twice. */
                if (length > SIZE_MAX - position || rest > SIZE_MAX - position - length) {
                    return -1;
                }
                *out_len = position + length + rest;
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

int tc_encoder_decode_into(const tc_encoder *encoder, const uint32_t *ids,
                           size_t count, uint8_t *buffer, size_t capacity,
                           size_t *out_len, uint32_t *unknown_id) {
    return tc_decode_into(encoder, ids, count, buffer, capacity, out_len,
                          unknown_id, NULL, 0);
}

int tc_encoder_decode_filtered(const tc_encoder *encoder, const uint32_t *ids,
                               size_t count, const uint8_t *skip_bits,
                               size_t skip_bytes, uint8_t *buffer,
                               size_t capacity, size_t *out_len) {
    return tc_decode_into(encoder, ids, count, buffer, capacity, out_len,
                          NULL, skip_bits, skip_bytes);
}

int tc_encoder_decode_wordpiece(const tc_encoder *encoder, const uint32_t *ids,
                                size_t count, uint32_t first_offset,
                                const uint8_t *skip_bits, size_t skip_bytes,
                                uint8_t *buffer, size_t capacity,
                                size_t *out_len) {
    size_t index;
    size_t position = 0;
    size_t total = 0;
    int fits = 1;
    int first = 1;

    if (encoder == NULL || out_len == NULL ||
        (count != 0 && ids == NULL) ||
        (capacity != 0 && buffer == NULL) ||
        (skip_bytes != 0 && skip_bits == NULL) ||
        first_offset == 0) {
        return -1;
    }
    if (encoder->dec_inline != NULL) {
        for (index = 0; index < count; index++) {
            uint32_t token_id = ids[index];
            uint64_t target_id;
            uint64_t entry;
            size_t size;

            if (tc_skip_decode_id(token_id, skip_bits, skip_bytes) ||
                token_id >= first_offset) {
                continue;
            }
            target_id = (uint64_t)token_id +
                        (first ? (uint64_t)first_offset : 0);
            if (target_id > encoder->max_id) {
                continue;
            }
            entry = encoder->dec_inline[target_id];
            if (entry == UINT64_MAX) {
                continue;
            }
            size = tc_decode_inline_size(entry);
            if (size > SIZE_MAX - total) {
                return -1;
            }
            if (fits) {
                if (size <= capacity - position) {
                    int written = tc_decode_inline_entry(
                        entry, encoder->dec_blob, buffer + position,
                        capacity - position);
                    if (written < 0) {
                        return -1;
                    }
                    position += (size_t)written;
                } else {
                    fits = 0;
                }
            }
            total += size;
            first = 0;
        }
    } else {
        for (index = 0; index < count; index++) {
            uint32_t token_id = ids[index];
            uint64_t target_id;
            uint64_t entry;
            uint32_t offset;
            uint32_t size;

            if (tc_skip_decode_id(token_id, skip_bits, skip_bytes) ||
                token_id >= first_offset) {
                continue;
            }
            target_id = (uint64_t)token_id +
                        (first ? (uint64_t)first_offset : 0);
            if (target_id > encoder->max_id) {
                continue;
            }
            entry = encoder->dec64[target_id];
            if (entry == UINT64_MAX) {
                continue;
            }
            offset = (uint32_t)(entry >> 32);
            size = (uint32_t)entry;
            if (size > SIZE_MAX - total) {
                return -1;
            }
            if (fits) {
                if (size <= capacity - position) {
                    if (size != 0) {
                        memcpy(buffer + position, encoder->dec_blob + offset,
                               size);
                    }
                    position += size;
                } else {
                    fits = 0;
                }
            }
            total += size;
            first = 0;
        }
    }
    *out_len = total;
    return fits ? 0 : -3;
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
     * Byte-level BPE averages under three bytes per token, so start there and
     * grow to the exact length reported by ``tc_encoder_decode_into``.
     */
    if (count > (SIZE_MAX - 16) / TC_DECODE_BYTES_PER_TOKEN) {
        return -1;
    }
    capacity = count * TC_DECODE_BYTES_PER_TOKEN + 16;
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
        /* ``length`` is the exact total on -3, so one grow suffices. */
        if (length <= capacity || length == SIZE_MAX) {
            free(buffer);
            return -1;
        }
        {
            uint8_t *grown = (uint8_t *)realloc(buffer, length);
            if (grown == NULL) {
                free(buffer);
                return -1;
            }
            buffer = grown;
            capacity = length;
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

/* A whole-piece vocabulary hit needs one output slot and no merge space. */
static int tc_append_exact_token(const tc_encoder *encoder, const uint8_t *piece,
                                 size_t length, tc_buffer *out) {
    uint32_t id;
    if (!tc_bpe_lookup_id(encoder->bpe, piece, length, &id)) {
        return 0;
    }
    if (tc_buffer_reserve(out, out->length + 1) != 0) {
        return -1;
    }
    out->ids[out->length++] = id;
    return 1;
}

typedef struct {
    const tc_encoder *encoder;
    const uint8_t *text;
    tc_buffer *out;
    tc_cache *cache;
    size_t cache_hint;
    int cache_checked;
    int grow_output;
    int error;
} tc_encode_context;

/*
 * The pre-tokenizer is a UTF pattern.  Reject a subject that is not valid
 * UTF-8 before it reaches PCRE2, whose JIT entry point assumes validity, and
 * record the offending bytes for the Python KeyError.  Returns 0 or -2.
 */
static int tc_reject_invalid_utf8(const uint8_t *text, size_t length) {
    size_t bad = tc_utf8_invalid_index(text, length);
    size_t span;

    if (bad == SIZE_MAX) {
        return 0;
    }
    span = length - bad;
    if (span > 4) {
        span = 4;
    }
    tc_bpe_set_missing(text + bad, span);
    return -2;
}

int tc_encode_wordpiece(const tc_encoder *encoder, const uint8_t *text,
                        size_t length, const uint8_t *prefix, size_t prefix_length,
                        size_t max_chars, uint32_t unknown, uint32_t *output,
                        size_t capacity, size_t *out_len) {
    uint8_t local_key[512];
    uint8_t *key = local_key;
    size_t chars = 0;
    size_t written = 0;
    int result = 0;

    if (encoder == NULL || out_len == NULL || (capacity != 0 && output == NULL) ||
        (length != 0 && text == NULL) || (prefix_length != 0 && prefix == NULL)) {
        return -1;
    }
    *out_len = 0;
    if (length == 0) {
        return 0;
    }
    if (tc_utf8_invalid_index(text, length) != SIZE_MAX ||
        prefix_length > SIZE_MAX - length) {
        return -1;
    }
    for (size_t i = 0; i < length; i++) {
        if ((text[i] & 0xc0) != 0x80 && ++chars > max_chars) {
            goto unknown_word;
        }
    }
    uint32_t id;
    if (tc_bpe_lookup_id(encoder->bpe, text, length, &id)) {
        if (capacity == 0) {
            return -3;
        }
        output[0] = id;
        *out_len = 1;
        return 0;
    }

    size_t max_key = tc_bpe_max_span(encoder->bpe);
    for (size_t start = 0; start < length;) {
        size_t extra = start != 0 ? prefix_length : 0;
        if (extra >= max_key) {
            goto unknown_word;
        }
        size_t max_piece = max_key - extra;
        size_t end = max_piece < length - start ? start + max_piece : length;
        while (end < length && end > start && (text[end] & 0xc0) == 0x80) {
            end--;
        }
        const uint8_t *piece = text + start;
        if (extra != 0 && end > start) {
            size_t key_length = extra + end - start;
            if (key == local_key && key_length > sizeof(local_key)) {
                key = malloc(max_key < prefix_length + length ? max_key : prefix_length + length);
                if (key == NULL) {
                    return -1;
                }
            }
            memcpy(key, prefix, extra);
            memcpy(key + extra, piece, end - start);
            piece = key;
        }
        while (end > start) {
            if (tc_bpe_lookup_id(encoder->bpe, piece, extra + end - start, &id)) {
                break;
            }
            do {
                end--;
            } while (end > start && (text[end] & 0xc0) == 0x80);
        }
        if (end == start) {
            goto unknown_word;
        }
        if (written < capacity) {
            output[written] = id;
        }
        written++;
        start = end;
    }
    if (written > capacity) {
        result = -3;
    } else {
        *out_len = written;
    }
    goto done;

unknown_word:
    if (unknown == UINT32_MAX) {
        result = -2;
    } else if (capacity == 0) {
        result = -3;
    } else {
        output[0] = unknown;
        *out_len = 1;
    }
done:
    if (key != local_key) {
        free(key);
    }
    return result;
}

/*
 * PyPcre ABI v3 validates the subject on the first match, so a consumer that
 * feeds it arbitrary bytes gets -1 instead of a JIT read past the subject.
 * Older tables do not, and the caller must pre-validate.
 */
static int tc_regex_validates_utf8(void) {
    return tc_regex_abi_version() >= 3;
}

static inline int tc_encode_piece(void *raw, size_t start, size_t end) {
    tc_encode_context *context = (tc_encode_context *)raw;
    tc_cache *cache = NULL;
    size_t piece_length;
    size_t produced = 0;

    if (end <= start) {
        return 0;
    }
    piece_length = end - start;
    if (context->grow_output &&
        piece_length > context->out->capacity - context->out->length) {
        if (piece_length > 2) {
            int exact = tc_append_exact_token(context->encoder,
                                              context->text + start,
                                              piece_length, context->out);
            if (exact != 0) {
                context->error = exact < 0 ? exact : 0;
                return exact < 0;
            }
        }
        if (tc_buffer_reserve(context->out, context->out->length + piece_length) != 0) {
            context->error = -1;
            return 1;
        }
    }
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
    if (piece_length <= TC_CACHE_MAX_KEY) {
        if (!context->cache_checked) {
            context->cache = tc_cache_acquire_for_text(context->encoder->id,
                                                       context->cache_hint);
            context->cache_checked = 1;
        }
        cache = context->cache;
    }
    /* The fixed path has subject-sized storage. The staged path grew above. */
    if (tc_cache_get_on(cache, context->text + start, piece_length,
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
    tc_cache_put_on(cache, context->text + start, piece_length,
                    context->out->ids + context->out->length, produced);
    context->out->length += produced;
    return 0;
}

static int tc_append_exact_only(const tc_encoder *encoder, const uint8_t *piece,
                                size_t length, tc_buffer *out) {
    uint32_t id;
    if (!tc_bpe_lookup_exact_only_id(encoder->bpe, piece, length, &id)) {
        return 0;
    }
    if (tc_buffer_reserve(out, out->length + 1) != 0) {
        return -1;
    }
    out->ids[out->length++] = id;
    return 1;
}

static int tc_encode_exact_piece(void *raw, size_t start, size_t end) {
    tc_encode_context *context = raw;
    if (end > start) {
        int exact = tc_append_exact_only(context->encoder, context->text + start,
                                         end - start, context->out);
        if (exact != 0) {
            context->error = exact < 0 ? exact : 0;
            return exact < 0;
        }
    }
    return tc_encode_piece(raw, start, end);
}

static int tc_encode_ordinary_impl(const tc_encoder *encoder, const uint8_t *text,
                                   size_t length, tc_buffer *out, int grow_output) {
    tc_encode_context context = {0};
    int result;

    if (encoder == NULL || out == NULL || (length && text == NULL) ||
        length > SIZE_MAX - out->length) {
        return -1;
    }
    if (length == 0) {
        return 0;
    }
    context.encoder = encoder;
    context.text = text;
    context.out = out;
    context.cache_hint = length;
    context.grow_output = grow_output;
    if (!grow_output && tc_buffer_reserve(out, out->length + length) != 0) {
        return -1;
    }
    tc_regex *regex = tc_encoder_select_regex(encoder, text, length);
    if (encoder->fast_digits > 0 && regex == encoder->regex) {
        size_t saved = out->length;
        if (encoder->has_exact_only) {
            result = tc_scan_for_each(encoder->classifier, text, length,
                                      encoder->fast_digits,
                                      tc_encode_exact_piece, &context);
        } else {
            result = tc_scan_for_each(encoder->classifier, text, length,
                                      encoder->fast_digits,
                                      tc_encode_piece, &context);
        }
        if (result == 0) {
            return context.error;
        }
        /*
         * The scanner could not finish. Restart with the original regex, but
         * only for valid UTF-8: PCRE2's JIT match does not validate a subject
         * and reads out of bounds on a truncated sequence.
         */
        out->length = saved;
        context.error = 0;
        /* The scanner fails only on invalid UTF-8; confirm before the regex. */
        result = tc_reject_invalid_utf8(text, length);
        if (result != 0) {
            return result;
        }
    } else if (!tc_regex_validates_utf8()) {
        result = tc_reject_invalid_utf8(text, length);
        if (result != 0) {
            return result;
        }
    }
    tc_regex_match_fn encode = encoder->has_exact_only
                                   ? tc_encode_exact_piece : tc_encode_piece;
    result = tc_regex_for_each(regex, text, length, encode, &context);
    if (result != 0 && tc_regex_validates_utf8()) {
        /* Map an invalid subject to -2 instead of a generic match failure. */
        int invalid = tc_reject_invalid_utf8(text, length);
        if (invalid != 0) {
            return invalid;
        }
    }
    if (result != 0) {
        return result;
    }
    return context.error;
}

int tc_encode_ordinary(const tc_encoder *encoder, const uint8_t *text,
                       size_t length, tc_buffer *out) {
    return tc_encode_ordinary_impl(encoder, text, length, out, 0);
}

int tc_encode_ordinary_growing(const tc_encoder *encoder, const uint8_t *text,
                               size_t length, tc_buffer *out) {
    return tc_encode_ordinary_impl(encoder, text, length, out, 1);
}

typedef struct {
    tc_encode_context encode;
    tokenicer_alignment alignment;
    size_t capacity;
    size_t piece_index;
    size_t length;
} tc_alignment_context;

static int tc_record_aligned_piece(void *raw, size_t start, size_t end) {
    tc_alignment_context *context = raw;
    tc_encode_context *encode = &context->encode;
    const tc_encoder *encoder = encode->encoder;
    tc_buffer *ids = encode->out;
    if (end <= start) {
        return 0;
    }
    if (end > context->length) {
        encode->error = -1;
        return 1;
    }
    ids->length = 0;
    if (encoder->has_exact_only
            ? tc_encode_exact_piece(encode, start, end)
            : tc_encode_piece(encode, start, end)) {
        return 1;
    }

    const size_t maximum = SIZE_MAX / sizeof(*context->alignment.tokens);
    if (ids->length > maximum - context->alignment.count) {
        encode->error = -1;
        return 1;
    }
    size_t required = context->alignment.count + ids->length;
    if (required > context->capacity) {
        size_t capacity = context->capacity <= maximum / 2
                              ? context->capacity * 2 : maximum;
        if (capacity < 16) {
            capacity = 16;
        }
        if (capacity < required) {
            capacity = required;
        }
        tokenicer_aligned_token *tokens =
            realloc(context->alignment.tokens, capacity * sizeof(*tokens));
        if (tokens == NULL) {
            encode->error = -1;
            return 1;
        }
        context->alignment.tokens = tokens;
        context->capacity = capacity;
    }
    for (size_t index = 0; index < ids->length; index++) {
        uint32_t id = ids->ids[index];
        if (id > encoder->max_id) {
            encode->error = -1;
            return 1;
        }
        uint64_t entry = encoder->dec_inline != NULL
                             ? encoder->dec_inline[id] : encoder->dec64[id];
        if (entry == UINT64_MAX) {
            encode->error = -1;
            return 1;
        }
        size_t width = encoder->dec_inline != NULL
                           ? tc_decode_inline_size(entry) : (uint32_t)entry;
        if (width == 0 || width > end - start) {
            encode->error = -1;
            return 1;
        }
        context->alignment.tokens[context->alignment.count++] =
            (tokenicer_aligned_token){start, start + width, context->piece_index, id};
        start += width;
    }
    if (start != end) {
        encode->error = -1;
        return 1;
    }
    context->piece_index++;
    return 0;
}

int tc_encode_aligned(const tc_encoder *encoder, const uint8_t *text,
                       size_t length, tokenicer_alignment *out) {
    if (out == NULL) {
        return -1;
    }
    *out = (tokenicer_alignment){0};
    if (encoder == NULL || (length != 0 && text == NULL)) {
        return -1;
    }
    if (length == 0) {
        return 0;
    }
    if (tc_reject_invalid_utf8(text, length) != 0) {
        return -2;
    }
    tc_buffer scratch = {0};
    tc_alignment_context context = {
        .encode = {.encoder = encoder, .text = text, .out = &scratch,
                   .cache_hint = length, .grow_output = 1},
        .length = length,
    };
    /* Use the same regex stages as ordinary encode. The fast scanner is an
     * optional acceleration for those stages, so offsets stay independent of
     * the host's scanner eligibility. */
    tc_regex *regex = tc_encoder_select_regex(encoder, text, length);
    int result = tc_regex_for_each(regex, text, length,
                                   tc_record_aligned_piece, &context);
    tc_buffer_free(&scratch);
    if (result != 0 || context.encode.error != 0) {
        tc_alignment_free(&context.alignment);
        return context.encode.error != 0 ? context.encode.error : -1;
    }
    *out = context.alignment;
    return 0;
}

static size_t tc_alignment_scalar_at(const uint8_t *text, size_t length,
                                     size_t byte, size_t *cursor,
                                     size_t *scalar) {
    /* Keep the cursor at the first byte of the current scalar. Adjacent tokens
     * can share that scalar when BPE splits its UTF-8 representation. */
    while (*cursor > byte) {
        /* A reset-start inside a regex subroutine can overlap the preceding
         * match. Rewind to the scalar covering that earlier byte. */
        do {
            (*cursor)--;
        } while ((text[*cursor] & 0xc0u) == 0x80u);
        (*scalar)--;
    }
    while (*cursor < byte) {
        size_t next = *cursor + 1;
        while (next < length && (text[next] & 0xc0u) == 0x80u) {
            next++;
        }
        if (next > byte) {
            break;
        }
        *cursor = next;
        (*scalar)++;
    }
    return *scalar;
}

static void tc_alignment_project_scalars(const uint8_t *text, size_t length,
                                         tokenicer_alignment *alignment) {
    size_t cursor = 0;
    size_t scalar = 0;
    for (size_t index = 0; index < alignment->count; index++) {
        tokenicer_aligned_token *token = &alignment->tokens[index];
        token->start = tc_alignment_scalar_at(text, length, token->start,
                                              &cursor, &scalar);
        token->end = 1 + tc_alignment_scalar_at(text, length, token->end - 1,
                                               &cursor, &scalar);
    }
}

int tc_encode_aligned_chars(const tc_encoder *encoder, const uint8_t *text,
                             size_t length, tokenicer_alignment *out) {
    int result = tc_encode_aligned(encoder, text, length, out);
    if (result == 0) {
        tc_alignment_project_scalars(text, length, out);
    }
    return result;
}

void tc_alignment_free(tokenicer_alignment *out) {
    if (out != NULL) {
        free(out->tokens);
        *out = (tokenicer_alignment){0};
    }
}

int tc_encode_single_piece(const tc_encoder *encoder, const uint8_t *piece,
                           size_t length, tc_buffer *out) {
    size_t produced = 0;
    tc_cache *cache;

    if (encoder == NULL || out == NULL || (length && piece == NULL) ||
        length > SIZE_MAX - out->length) {
        return -1;
    }
    if (length == 0) {
        return 0;
    }
    if (encoder->has_exact_only) {
        int exact = tc_append_exact_only(encoder, piece, length, out);
        if (exact != 0) {
            return exact < 0 ? exact : 0;
        }
    }
    if (length > TC_CACHE_MAX_KEY && length > out->capacity - out->length) {
        int exact = tc_append_exact_token(encoder, piece, length, out);
        if (exact != 0) {
            return exact < 0 ? exact : 0;
        }
    }
    if (length <= 2 && out->ids != NULL &&
        tc_bpe_encode_trivial(encoder->bpe, piece, length,
                              out->ids + out->length,
                              out->capacity - out->length, &produced)) {
        out->length += produced;
        return 0;
    }
    if (tc_buffer_reserve(out, out->length + length) != 0) {
        return -1;
    }
    cache = length <= TC_CACHE_MAX_KEY ? tc_cache_acquire(encoder->id) : NULL;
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
    _Atomic size_t index;
    atomic_flag lock;
    int result;
    size_t length;
    uint8_t missing[TC_MAX_MISSING_SPAN];
} tc_batch_error;

static int tc_batch_should_run(const tc_batch_error *error, size_t index) {
    return index < atomic_load_explicit(&error->index, memory_order_relaxed);
}

static void tc_batch_record_error(tc_batch_error *error, size_t index, int result) {
    /* Serialize only failures. Earlier items may still replace this error
     * even if a later item completed first. */
    while (atomic_flag_test_and_set_explicit(&error->lock, memory_order_acquire)) {
    }
    if (tc_batch_should_run(error, index)) {
        error->result = result;
        if (result == -2) {
            const uint8_t *missing = tc_bpe_last_missing(&error->length);
            memcpy(error->missing, missing, error->length);
        }
        atomic_store_explicit(&error->index, index, memory_order_relaxed);
    }
    atomic_flag_clear_explicit(&error->lock, memory_order_release);
}

static int tc_batch_result(const tc_batch_error *error) {
    /* The worker pool has joined the job before reading its winner's bytes. */
    if (error->result == -2) {
        tc_bpe_set_missing(error->missing, error->length);
    }
    return error->result;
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
    tc_batch *out;
    tc_batch_error *error;
} tc_batch_context;

static void tc_batch_worker(void *raw, size_t index) {
    tc_batch_context *context = (tc_batch_context *)raw;
    size_t length = context->lengths[index];
    int result;

    if (length == 0 || !tc_batch_should_run(context->error, index)) {
        return;
    }
    tc_buffer buffer = {context->out->ids + context->out->offsets[index],
                        0, length};
    result = tc_encode_ordinary(context->encoder, context->texts[index],
                                length, &buffer);
    if (result != 0) {
        tc_batch_record_error(context->error, index, result);
        return;
    }
    context->out->counts[index] = buffer.length;
}

typedef struct {
    size_t doc;
    size_t start;
    size_t end;
    size_t written;
} tc_run;

#define TC_SEGMENTED_MAX_DOCUMENTS 8

typedef struct {
    const tc_encoder *encoder;
    const uint8_t *const *texts;
    const size_t *lengths;
    tc_batch *out;
    tc_run *runs;
    size_t documents[TC_SEGMENTED_MAX_DOCUMENTS];
    size_t run_offsets[TC_SEGMENTED_MAX_DOCUMENTS + 1];
    size_t pieces_per_run;
    size_t bytes_per_run;
    _Atomic int status;
    tc_batch_error error;
} tc_segmented_batch;

typedef struct {
    tc_run *runs;
    uint32_t *steps;
    size_t doc;
    size_t length;
    size_t pieces_per_run;
    size_t bytes_per_run;
    size_t max_runs;
    size_t pieces;
    size_t bytes;
    size_t count;
    size_t previous_end;
    int invalid;
} tc_run_plan;

#define TC_RUN_GAP (UINT32_C(1) << 31)

/*
 * The batch arena has one ID slot per input byte. Record each piece's length
 * in its first slot and a skip length at the beginning of any unmatched gap.
 * The same slots can be reused for IDs once the corresponding piece is read.
 */
static int tc_record_piece(void *raw, size_t start, size_t end) {
    tc_run_plan *plan = (tc_run_plan *)raw;
    tc_run *run;
    size_t length;

    if (start >= end) {
        return 0;
    }
    length = end - start;
    if (start < plan->previous_end || end > plan->length || length >= TC_RUN_GAP) {
        plan->invalid = 1;
        return 1;
    }
    if (plan->pieces == 0) {
        if (plan->count == plan->max_runs) {
            plan->invalid = 1;
            return 1;
        }
        run = &plan->runs[plan->count++];
        run->doc = plan->doc;
        run->start = start;
    } else {
        size_t gap = start - plan->previous_end;
        if (gap >= TC_RUN_GAP) {
            plan->invalid = 1;
            return 1;
        }
        if (gap != 0) {
            plan->steps[plan->previous_end] = TC_RUN_GAP | (uint32_t)gap;
        }
        run = &plan->runs[plan->count - 1];
    }
    plan->steps[start] = (uint32_t)length;
    run->end = end;
    plan->previous_end = end;
    plan->bytes += length;
    if (++plan->pieces == plan->pieces_per_run || plan->bytes >= plan->bytes_per_run) {
        plan->pieces = 0;
        plan->bytes = 0;
    }

    return 0;
}

static void tc_plan_document(void *raw, size_t slot) {
    tc_segmented_batch *context = (tc_segmented_batch *)raw;
    size_t doc = context->documents[slot];
    tc_run_plan plan = {0};
    int result = -1;

    if (atomic_load_explicit(&context->status, memory_order_relaxed)) {
        return;
    }
    plan.runs = context->runs + context->run_offsets[slot];
    plan.steps = context->out->ids + context->out->offsets[doc];
    plan.doc = doc;
    plan.length = context->lengths[doc];
    plan.pieces_per_run = context->pieces_per_run;
    plan.bytes_per_run = context->bytes_per_run;
    plan.max_runs = context->run_offsets[slot + 1] - context->run_offsets[slot];

    tc_regex *regex = tc_encoder_select_regex(context->encoder, context->texts[doc],
                                               plan.length);
    if (context->encoder->fast_digits > 0 && regex == context->encoder->regex) {
        result = tc_fast_for_each(context->encoder->classifier,
                                  context->texts[doc], plan.length,
                                  context->encoder->fast_digits,
                                  tc_record_piece, &plan);
        if (result != 0) {
            plan.pieces = 0;
            plan.bytes = 0;
            plan.count = 0;
            plan.previous_end = 0;
            plan.invalid = 0;
        }
    }
    if (result != 0) {
        /*
         * Never hand a non-UTF-8 subject to a JIT pre-tokenizer that does not
         * validate. The per-document retry reports -2 for the bad subject.
         */
        if (!tc_regex_validates_utf8() &&
            tc_reject_invalid_utf8(context->texts[doc], plan.length) != 0) {
            atomic_store_explicit(&context->status, -1, memory_order_relaxed);
            return;
        }
        result = tc_regex_for_each(regex, context->texts[doc],
                                   plan.length, tc_record_piece, &plan);
    }
    if (result != 0 || plan.invalid) {
        atomic_store_explicit(&context->status, -1, memory_order_relaxed);
        return;
    }
    context->out->counts[doc] = plan.count;
}

static inline void tc_run_worker_impl(void *raw, size_t index, int use_exact) {
    tc_segmented_batch *context = (tc_segmented_batch *)raw;
    tc_run *run = &context->runs[index];
    size_t offset = context->out->offsets[run->doc];
    const uint32_t *steps = context->out->ids + offset;
    tc_buffer buffer = {context->out->ids + offset + run->start,
                        0, run->end - run->start};
    tc_encode_context encode = {
        .encoder = context->encoder,
        .text = context->texts[run->doc],
        .out = &buffer,
        .cache_hint = run->end - run->start,
    };
    size_t position = run->start;

    if (!tc_batch_should_run(&context->error, index)) {
        return;
    }
    while (position < run->end) {
        uint32_t step = steps[position];
        size_t length = step & ~TC_RUN_GAP;
        if (length == 0 || length > run->end - position) {
            tc_batch_record_error(&context->error, index, -1);
            return;
        }
        if (step & TC_RUN_GAP) {
            position += length;
            continue;
        }
        /* At most one ID is emitted per input byte, so this write cannot
         * extend past the current piece into an unread plan entry. */
        int result = use_exact ? tc_encode_exact_piece(&encode, position, position + length)
                               : tc_encode_piece(&encode, position, position + length);
        if (result != 0) {
            tc_batch_record_error(&context->error, index, encode.error);
            return;
        }
        position += length;
    }
    run->written = buffer.length;
}

static void tc_run_worker(void *raw, size_t index) {
    tc_run_worker_impl(raw, index, 0);
}

static void tc_exact_run_worker(void *raw, size_t index) {
    tc_run_worker_impl(raw, index, 1);
}

/*
 * Scan each document once and record runs at exact match boundaries. Workers
 * write to disjoint input-sized slices of the existing output arena. Compact
 * those slices after every worker finishes to publish the flat batch layout.
 */
static int tc_encode_batch_segmented(const tc_encoder *encoder,
                                     const uint8_t *const *texts,
                                     const size_t *lengths, size_t count,
                                     size_t total_bytes, int threads,
                                     tc_batch *out) {
    tc_segmented_batch context = {.error = {.lock = ATOMIC_FLAG_INIT}};
    size_t planned = 0;
    size_t total_runs = 0;
    size_t write = 0;
    size_t doc;
    size_t index;
    int status = -1;

    context.encoder = encoder;
    context.texts = texts;
    context.lengths = lengths;
    context.out = out;
    context.bytes_per_run = total_bytes / ((size_t)threads * 2);
    context.pieces_per_run = context.bytes_per_run / 4;
    if (context.pieces_per_run < 64) {
        context.pieces_per_run = 64;
    } else if (context.pieces_per_run > 1024) {
        context.pieces_per_run = 1024;
    }
    if (context.bytes_per_run < 4096) {
        context.bytes_per_run = 4096;
    }
    atomic_init(&context.status, 0);

    /* The caller limits segmentation to TC_SEGMENTED_MAX_DOCUMENTS
     * nonempty rows, so the planning index stays bounded even in sparse batches. */
    for (doc = 0; doc < count; doc++) {
        if (lengths[doc] != 0) {
            context.documents[planned] = doc;
            /* Each finished run has reached the piece or byte target. */
            context.run_offsets[planned + 1] = context.run_offsets[planned] +
                lengths[doc] / context.pieces_per_run +
                lengths[doc] / context.bytes_per_run + 1;
            planned++;
        }
    }
    context.runs = (tc_run *)calloc(context.run_offsets[planned], sizeof(tc_run));
    if (context.runs == NULL) {
        goto done;
    }

    (void)tc_parallel_for(planned, (int)planned, tc_plan_document, &context,
                          &context.status);
    if (atomic_load_explicit(&context.status, memory_order_relaxed) != 0) {
        goto done;
    }
    for (size_t slot = 0; slot < planned; slot++) {
        size_t number = out->counts[context.documents[slot]];
        if (number != 0 && total_runs != context.run_offsets[slot]) {
            memmove(context.runs + total_runs,
                    context.runs + context.run_offsets[slot],
                    number * sizeof(*context.runs));
        }
        total_runs += number;
    }

    atomic_init(&context.error.index, total_runs);
    (void)tc_parallel_for(total_runs, threads,
                          encoder->has_exact_only ? tc_exact_run_worker : tc_run_worker,
                          &context,
                          &context.status);
    status = tc_batch_result(&context.error);
    if (status != 0) {
        goto done;
    }

    index = 0;
    for (doc = 0; doc < count; doc++) {
        size_t source_offset = out->offsets[doc];
        size_t first = write;
        size_t end = index + out->counts[doc];

        for (; index < end; index++) {
            const tc_run *run = &context.runs[index];
            size_t source = source_offset + run->start;
            if (run->written != 0 && source != write) {
                memmove(out->ids + write, out->ids + source,
                        run->written * sizeof(*out->ids));
            }
            write += run->written;
        }
        out->offsets[doc] = first;
        out->counts[doc] = write - first;
    }
    out->offsets[count] = write;

done:
    free(context.runs);
    return status;
}

/* Once workers have joined, the result no longer needs the byte-sized arena.
 * Leave small or nearly full allocations alone and preserve a valid result
 * even if the allocator cannot shrink it. */
static void tc_batch_shrink_ids(tc_batch *out, size_t reserved) {
    const size_t minimum_saving = (64u * 1024u) / sizeof(*out->ids);
    size_t used = out->offsets[out->count];
    uint32_t *packed;

    if (used > reserved / 2 || reserved - used < minimum_saving) {
        return;
    }
    packed = realloc(out->ids, (used == 0 ? 1 : used) * sizeof(*out->ids));
    if (packed != NULL) {
        out->ids = packed;
    }
}

static int tc_auto_threads(size_t count, size_t total_bytes) {
    const size_t minimum_bytes = count == 1 ? (512u << 10) : (64u << 10);
    size_t average;
    int optimal;

    if (count < 8 && total_bytes < minimum_bytes) {
        return 1;
    }
    average = total_bytes / count;
    optimal = tc_default_threads();
    if (average >= 32768 &&
        !(average >= 65536 && count <= TC_SEGMENTED_MAX_DOCUMENTS) && optimal > 4) {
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

static int tc_encode_batch_impl(const tc_encoder *encoder,
                                const uint8_t *const *texts, const size_t *lengths,
                                size_t count, int threads, tc_batch *out,
                                int compact_output) {
    size_t total_bytes = 0;
    size_t nonempty = 0;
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
    if (count >= SIZE_MAX / sizeof(size_t)) {
        return -1;
    }
    for (index = 0; index < count; index++) {
        if (lengths[index] > SIZE_MAX / sizeof(*out->ids) - total_bytes ||
            (lengths[index] != 0 && texts[index] == NULL)) {
            return -1;
        }
        total_bytes += lengths[index];
        nonempty += lengths[index] != 0;
    }

    out->ids =
        (uint32_t *)malloc((total_bytes ? total_bytes : 1) * sizeof(uint32_t));
    out->offsets = (size_t *)calloc(count + 1, sizeof(size_t));
    out->counts = (size_t *)calloc(count, sizeof(size_t));
    if (out->ids == NULL || out->offsets == NULL || out->counts == NULL) {
        tc_batch_free(out);
        return -1;
    }
    out->count = count;
    if (nonempty == 0) {
        return 0;
    }
    for (index = 0; index < count; index++) {
        out->offsets[index + 1] = out->offsets[index] + lengths[index];
    }

    if (threads <= 0) {
        threads = tc_auto_threads(nonempty, total_bytes);
    }

    /*
     * Empty rows have no matching work. Limit document planning by useful
     * rows and leave the requested fan-out available for piece runs.
     */
    if (threads >= 2 && nonempty <= TC_SEGMENTED_MAX_DOCUMENTS &&
        (size_t)threads > nonempty &&
        total_bytes / nonempty >= 65536) {
        status = tc_encode_batch_segmented(encoder, texts, lengths, count,
                                           total_bytes, threads, out);
        if (status == 0) {
            if (compact_output) {
                tc_batch_shrink_ids(out, total_bytes);
            }
            return 0;
        }
        if (status != -1) {
            tc_batch_free(out);
            return status;
        }
        /* Discard the unpublished run counts before the per-document retry. */
        memset(out->counts, 0, count * sizeof(*out->counts));
    }
    if ((size_t)threads > nonempty) {
        threads = (int)nonempty;
    }

    {
        _Atomic int batch_status;
        tc_batch_error error = {.lock = ATOMIC_FLAG_INIT};
        tc_batch_context context;
        atomic_init(&batch_status, 0);
        atomic_init(&error.index, count);
        context.encoder = encoder;
        context.texts = texts;
        context.lengths = lengths;
        context.out = out;
        context.error = &error;
        (void)tc_parallel_for(count, threads, tc_batch_worker, &context,
                              &batch_status);
        status = tc_batch_result(&error);
    }
    if (status != 0) {
        tc_batch_free(out);
    } else if (compact_output) {
        tc_batch_compact(out);
        tc_batch_shrink_ids(out, total_bytes);
    }
    return status;
}

int tc_encode_batch(const tc_encoder *encoder, const uint8_t *const *texts,
                    const size_t *lengths, size_t count, int threads,
                    tc_batch *out) {
    return tc_encode_batch_impl(encoder, texts, lengths, count, threads, out, 1);
}

int tc_encode_batch_rows(const tc_encoder *encoder, const uint8_t *const *texts,
                         const size_t *lengths, size_t count, int threads,
                         tc_batch *out) {
    return tc_encode_batch_impl(encoder, texts, lengths, count, threads, out, 0);
}
