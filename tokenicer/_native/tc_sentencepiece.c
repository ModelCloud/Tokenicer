/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * SentencePiece normalizer, BPE and unigram segmentation, and decoding.
 *
 * The reference is ``tokenicer/engines/_kernels.py``.  Comments name the
 * Python statement a block mirrors where the correspondence is not obvious.
 * Every table index that comes from model data is bounds-checked: a crafted
 * ``tokenizer.model`` returns an error code, never reads out of bounds.
 */

#include "tc_sentencepiece.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TC_SP_METASPACE_0 0xE2u
#define TC_SP_METASPACE_1 0x96u
#define TC_SP_METASPACE_2 0x81u
/* Python's resegment() gives up past this recursion depth. */
#define TC_SP_RESEGMENT_DEPTH 100
/* SentencePiece unigram: unknown pieces score min_score - 10. */
#define TC_SP_UNK_PENALTY 10.0
/* Viterbi rebases scores whose magnitude exceeds this bound. */
#define TC_SP_RENORMALIZE 100000.0f
/* Unigram trie nodes with at least this many children get a jump row. */
#define TC_SP_JUMP_CHILDREN 12u
/* Viterbi state for short inputs lives on the stack. */
#define TC_SP_STACK_VITERBI 256u

static const uint8_t tc_sp_space[3] = {TC_SP_METASPACE_0, TC_SP_METASPACE_1,
                                       TC_SP_METASPACE_2};

static void tc_sp_error(char *errbuf, size_t errcap, const char *message) {
    if (errbuf != NULL && errcap != 0) {
        snprintf(errbuf, errcap, "%s", message);
    }
}

/* ------------------------------------------------------------------------ */
/* Growable buffers                                                         */
/* ------------------------------------------------------------------------ */

void tc_sp_bytes_free(tc_sp_bytes *bytes) {
    if (bytes == NULL) {
        return;
    }
    free(bytes->data);
    bytes->data = NULL;
    bytes->length = 0;
    bytes->capacity = 0;
}

static int tc_sp_bytes_reserve(tc_sp_bytes *bytes, size_t extra) {
    size_t needed;
    size_t capacity;
    uint8_t *data;

    if (extra > SIZE_MAX - bytes->length) {
        return TC_SP_NO_MEMORY;
    }
    needed = bytes->length + extra;
    if (needed <= bytes->capacity) {
        return TC_SP_OK;
    }
    capacity = bytes->capacity ? bytes->capacity : 64;
    while (capacity < needed) {
        if (capacity > SIZE_MAX / 2) {
            capacity = needed;
            break;
        }
        capacity *= 2;
    }
    data = (uint8_t *)realloc(bytes->data, capacity);
    if (data == NULL) {
        return TC_SP_NO_MEMORY;
    }
    bytes->data = data;
    bytes->capacity = capacity;
    return TC_SP_OK;
}

static int tc_sp_bytes_append(tc_sp_bytes *bytes, const uint8_t *data,
                              size_t length) {
    if (length == 0) {
        return TC_SP_OK;
    }
    if (tc_sp_bytes_reserve(bytes, length) != TC_SP_OK) {
        return TC_SP_NO_MEMORY;
    }
    memcpy(bytes->data + bytes->length, data, length);
    bytes->length += length;
    return TC_SP_OK;
}

void tc_sp_spans_free(tc_sp_spans *spans) {
    if (spans == NULL) {
        return;
    }
    free(spans->items);
    spans->items = NULL;
    spans->length = 0;
    spans->capacity = 0;
}

static int tc_sp_spans_push(tc_sp_spans *spans, size_t start, size_t end,
                            int32_t id) {
    if (spans->length == spans->capacity) {
        size_t capacity = spans->capacity ? spans->capacity * 2 : 32;
        tc_sp_span *items;
        if (capacity < spans->capacity ||
            capacity > SIZE_MAX / sizeof(*items)) {
            return TC_SP_NO_MEMORY;
        }
        items = (tc_sp_span *)realloc(spans->items, capacity * sizeof(*items));
        if (items == NULL) {
            return TC_SP_NO_MEMORY;
        }
        spans->items = items;
        spans->capacity = capacity;
    }
    spans->items[spans->length].start = start;
    spans->items[spans->length].end = end;
    spans->items[spans->length].id = id;
    spans->length++;
    return TC_SP_OK;
}

void tc_sp_ids_free(tc_sp_ids *ids) {
    if (ids == NULL) {
        return;
    }
    free(ids->ids);
    ids->ids = NULL;
    ids->length = 0;
    ids->capacity = 0;
}

static int tc_sp_ids_reserve(tc_sp_ids *ids, size_t extra) {
    size_t needed;
    size_t capacity;
    int32_t *data;

    if (extra > SIZE_MAX - ids->length) {
        return TC_SP_NO_MEMORY;
    }
    needed = ids->length + extra;
    if (needed <= ids->capacity) {
        return TC_SP_OK;
    }
    capacity = ids->capacity ? ids->capacity : 32;
    while (capacity < needed) {
        if (capacity > SIZE_MAX / 2) {
            capacity = needed;
            break;
        }
        capacity *= 2;
    }
    if (capacity > SIZE_MAX / sizeof(*data)) {
        return TC_SP_NO_MEMORY;
    }
    data = (int32_t *)realloc(ids->ids, capacity * sizeof(*data));
    if (data == NULL) {
        return TC_SP_NO_MEMORY;
    }
    ids->ids = data;
    ids->capacity = capacity;
    return TC_SP_OK;
}

static int tc_sp_ids_push(tc_sp_ids *ids, int32_t id) {
    if (ids->length == ids->capacity &&
        tc_sp_ids_reserve(ids, 1) != TC_SP_OK) {
        return TC_SP_NO_MEMORY;
    }
    ids->ids[ids->length++] = id;
    return TC_SP_OK;
}

/* ------------------------------------------------------------------------ */
/* UTF-8                                                                    */
/* ------------------------------------------------------------------------ */

/* _utf8_width: width of a scalar, or zero for malformed or truncated UTF-8. */
static size_t tc_sp_utf8_width(const uint8_t *data, size_t pos, size_t end) {
    uint8_t first = data[pos];
    uint8_t second;

    if (first < 0x80) {
        return 1;
    }
    if (first < 0xC2 || first > 0xF4 || end - pos < 2) {
        return 0;
    }
    second = data[pos + 1];
    if (second < 0x80 || second > 0xBF) {
        return 0;
    }
    if (first < 0xE0) {
        return 2;
    }
    if (end - pos < 3 || data[pos + 2] < 0x80 || data[pos + 2] > 0xBF) {
        return 0;
    }
    if (first < 0xF0) {
        if ((first == 0xE0 && second < 0xA0) ||
            (first == 0xED && second >= 0xA0)) {
            return 0;
        }
        return 3;
    }
    if (end - pos < 4 || data[pos + 3] < 0x80 || data[pos + 3] > 0xBF) {
        return 0;
    }
    if ((first == 0xF0 && second < 0x90) || (first == 0xF4 && second >= 0x90)) {
        return 0;
    }
    return 4;
}

static const uint8_t tc_sp_replacement[3] = {0xEF, 0xBF, 0xBD};

/* _utf8_decode_replace: one U+FFFD per byte that starts no valid scalar. */
static int tc_sp_append_bytes_replace(tc_sp_bytes *out, const uint8_t *data,
                                      size_t length) {
    size_t index = 0;
    while (index < length) {
        size_t width = tc_sp_utf8_width(data, index, length);
        int result;
        if (width) {
            size_t run = index + width;
            /* Copy a whole valid run at once. */
            while (run < length) {
                size_t next = tc_sp_utf8_width(data, run, length);
                if (!next) {
                    break;
                }
                run += next;
            }
            result = tc_sp_bytes_append(out, data + index, run - index);
            index = run;
        } else {
            result = tc_sp_bytes_append(out, tc_sp_replacement, 3);
            index++;
        }
        if (result != TC_SP_OK) {
            return result;
        }
    }
    return TC_SP_OK;
}

/*
 * CPython's "replace" handler substitutes one U+FFFD for each maximal
 * subpart of an ill-formed sequence (Unicode 3.9, U+FFFD substitution).
 */
int tc_sp_utf8_replace(const uint8_t *data, size_t length, tc_sp_bytes *out) {
    size_t index = 0;
    while (index < length) {
        uint8_t first = data[index];
        size_t need;
        uint8_t low = 0x80;
        uint8_t high = 0xBF;
        size_t taken;
        int result;

        if (first < 0x80) {
            size_t run = index + 1;
            while (run < length && data[run] < 0x80) {
                run++;
            }
            result = tc_sp_bytes_append(out, data + index, run - index);
            index = run;
            if (result != TC_SP_OK) {
                return result;
            }
            continue;
        }
        if (first >= 0xC2 && first <= 0xDF) {
            need = 1;
        } else if (first >= 0xE0 && first <= 0xEF) {
            need = 2;
            if (first == 0xE0) {
                low = 0xA0;
            } else if (first == 0xED) {
                high = 0x9F;
            }
        } else if (first >= 0xF0 && first <= 0xF4) {
            need = 3;
            if (first == 0xF0) {
                low = 0x90;
            } else if (first == 0xF4) {
                high = 0x8F;
            }
        } else {
            result = tc_sp_bytes_append(out, tc_sp_replacement, 3);
            index++;
            if (result != TC_SP_OK) {
                return result;
            }
            continue;
        }
        taken = 1;
        while (taken <= need && index + taken < length) {
            uint8_t byte = data[index + taken];
            if (taken == 1 ? (byte < low || byte > high)
                           : (byte < 0x80 || byte > 0xBF)) {
                break;
            }
            taken++;
        }
        if (taken == need + 1) {
            result = tc_sp_bytes_append(out, data + index, taken);
        } else {
            result = tc_sp_bytes_append(out, tc_sp_replacement, 3);
        }
        index += taken;
        if (result != TC_SP_OK) {
            return result;
        }
    }
    return TC_SP_OK;
}

/* ------------------------------------------------------------------------ */
/* Hashing                                                                  */
/* ------------------------------------------------------------------------ */

static uint64_t tc_sp_hash(const uint8_t *key, size_t length) {
    uint64_t value = 1469598103934665603ull;
    size_t i;
    for (i = 0; i < length; i++) {
        value = (value ^ key[i]) * 1099511628211ull;
    }
    return value ^ (value >> 29);
}

static int tc_sp_capacity(size_t entries, size_t *capacity) {
    size_t size = 16;
    while (size < entries * 2) {
        if (size > SIZE_MAX / 4) {
            return TC_SP_NO_MEMORY;
        }
        size *= 2;
    }
    *capacity = size;
    return TC_SP_OK;
}

/* ------------------------------------------------------------------------ */
/* Normalizer                                                               */
/* ------------------------------------------------------------------------ */

struct tc_sp_normalizer {
    uint32_t *units;
    size_t unit_count;
    uint8_t *normalized;
    size_t normalized_length;
    /* precompiled_charsmap is non-empty, even if its trie has no units. */
    int has_charsmap;
    uint32_t root;
    unsigned flags;
    int simple_whitespace;
    /* User-defined symbols, longest first, grouped by their first byte. */
    uint8_t *user_blob;
    uint32_t *user_start;
    uint32_t *user_length;
    uint32_t user_count;
    uint32_t by_first[257];
};

static inline uint32_t tc_sp_unit_offset(uint32_t unit) {
    return (unit >> 10) << ((unit & (1u << 9)) >> 6);
}

void tc_sp_normalizer_free(tc_sp_normalizer *normalizer) {
    if (normalizer == NULL) {
        return;
    }
    free(normalizer->units);
    free(normalizer->normalized);
    free(normalizer->user_blob);
    free(normalizer->user_start);
    free(normalizer->user_length);
    free(normalizer);
}

typedef struct {
    uint32_t start;
    uint32_t length;
    uint32_t index;
} tc_sp_symbol_sort;

/* First byte ascending, then length descending, then vocabulary order. */
static int tc_sp_symbol_compare(const void *left_ptr, const void *right_ptr,
                                const uint8_t *blob) {
    const tc_sp_symbol_sort *left = (const tc_sp_symbol_sort *)left_ptr;
    const tc_sp_symbol_sort *right = (const tc_sp_symbol_sort *)right_ptr;
    uint8_t a = blob[left->start];
    uint8_t b = blob[right->start];
    if (a != b) {
        return a < b ? -1 : 1;
    }
    if (left->length != right->length) {
        return left->length > right->length ? -1 : 1;
    }
    if (left->index != right->index) {
        return left->index < right->index ? -1 : 1;
    }
    return 0;
}

/* Insertion sort keeps this free of a global qsort context. */
static void tc_sp_sort_symbols(tc_sp_symbol_sort *items, uint32_t count,
                               const uint8_t *blob) {
    uint32_t i;
    if (count < 2) {
        return;
    }
    /* Merge sort with a scratch buffer would need an allocation; symbol
     * lists are short, but guard against a quadratic worst case anyway. */
    if (count > 64) {
        tc_sp_symbol_sort *scratch =
            (tc_sp_symbol_sort *)malloc((size_t)count * sizeof(*scratch));
        if (scratch != NULL) {
            uint32_t width;
            tc_sp_symbol_sort *from = items;
            tc_sp_symbol_sort *to = scratch;
            for (width = 1; width < count; width *= 2) {
                uint32_t low;
                for (low = 0; low < count; low += 2 * width) {
                    uint32_t mid = low + width < count ? low + width : count;
                    uint32_t high =
                        low + 2 * width < count ? low + 2 * width : count;
                    uint32_t a = low;
                    uint32_t b = mid;
                    uint32_t k = low;
                    while (a < mid && b < high) {
                        if (tc_sp_symbol_compare(&from[b], &from[a], blob) <
                            0) {
                            to[k++] = from[b++];
                        } else {
                            to[k++] = from[a++];
                        }
                    }
                    while (a < mid) {
                        to[k++] = from[a++];
                    }
                    while (b < high) {
                        to[k++] = from[b++];
                    }
                }
                {
                    tc_sp_symbol_sort *swap = from;
                    from = to;
                    to = swap;
                }
                if (width > UINT32_MAX / 2) {
                    break;
                }
            }
            if (from != items) {
                memcpy(items, from, (size_t)count * sizeof(*items));
            }
            free(scratch);
            return;
        }
    }
    for (i = 1; i < count; i++) {
        tc_sp_symbol_sort item = items[i];
        uint32_t j = i;
        while (j > 0 && tc_sp_symbol_compare(&item, &items[j - 1], blob) < 0) {
            items[j] = items[j - 1];
            j--;
        }
        items[j] = item;
    }
}

/*
 * Copy symbols into a blob ordered by first byte, longest first.  Shared by
 * the normalizer (user-defined prefix matcher) and the BPE splitter.
 */
static int tc_sp_build_symbols(const uint8_t *blob, const uint32_t *starts,
                               const uint32_t *lengths, uint32_t count,
                               uint8_t **out_blob, uint32_t **out_start,
                               uint32_t **out_length, uint32_t by_first[257]) {
    tc_sp_symbol_sort *items = NULL;
    size_t total = 0;
    uint32_t i;
    uint8_t *copy = NULL;
    uint32_t *start = NULL;
    uint32_t *length = NULL;

    memset(by_first, 0, 257 * sizeof(uint32_t));
    *out_blob = NULL;
    *out_start = NULL;
    *out_length = NULL;
    if (count == 0) {
        return TC_SP_OK;
    }
    items = (tc_sp_symbol_sort *)malloc((size_t)count * sizeof(*items));
    start = (uint32_t *)malloc((size_t)count * sizeof(*start));
    length = (uint32_t *)malloc((size_t)count * sizeof(*length));
    for (i = 0; i < count; i++) {
        total += lengths[i];
    }
    copy = (uint8_t *)malloc(total ? total : 1);
    if (items == NULL || start == NULL || length == NULL || copy == NULL ||
        total > UINT32_MAX) {
        free(items);
        free(start);
        free(length);
        free(copy);
        return TC_SP_NO_MEMORY;
    }
    for (i = 0; i < count; i++) {
        items[i].start = starts[i];
        items[i].length = lengths[i];
        items[i].index = i;
    }
    tc_sp_sort_symbols(items, count, blob);
    total = 0;
    for (i = 0; i < count; i++) {
        memcpy(copy + total, blob + items[i].start, items[i].length);
        start[i] = (uint32_t)total;
        length[i] = items[i].length;
        total += items[i].length;
        by_first[blob[items[i].start] + 1]++;
    }
    for (i = 0; i < 256; i++) {
        by_first[i + 1] += by_first[i];
    }
    free(items);
    *out_blob = copy;
    *out_start = start;
    *out_length = length;
    return TC_SP_OK;
}

tc_sp_normalizer *tc_sp_normalizer_create(const uint8_t *charsmap,
                                          size_t charsmap_length,
                                          const uint8_t *user_blob,
                                          size_t user_blob_length,
                                          const uint32_t *user_offsets,
                                          uint32_t user_count, unsigned flags,
                                          char *errbuf, size_t errcap) {
    tc_sp_normalizer *normalizer;
    uint32_t i;

    if ((charsmap_length && charsmap == NULL) ||
        (user_count && (user_offsets == NULL ||
                        (user_blob_length && user_blob == NULL)))) {
        tc_sp_error(errbuf, errcap, "missing normalizer buffers");
        return NULL;
    }
    if (charsmap_length != 0 && charsmap_length < 4) {
        tc_sp_error(errbuf, errcap, "truncated precompiled charsmap");
        return NULL;
    }
    if (user_count) {
        if (user_offsets[0] != 0 || user_offsets[user_count] > user_blob_length) {
            tc_sp_error(errbuf, errcap, "invalid user-defined symbol offsets");
            return NULL;
        }
        for (i = 0; i < user_count; i++) {
            if (user_offsets[i + 1] <= user_offsets[i]) {
                tc_sp_error(errbuf, errcap,
                            "user-defined symbols must be non-empty and ordered");
                return NULL;
            }
        }
    }
    normalizer = (tc_sp_normalizer *)calloc(1, sizeof(*normalizer));
    if (normalizer == NULL) {
        tc_sp_error(errbuf, errcap, "out of memory");
        return NULL;
    }
    normalizer->flags = flags;
    if (charsmap_length) {
        /* struct.unpack("<I", blob[:4]); a short trie keeps whole units. */
        size_t size = (size_t)charsmap[0] | ((size_t)charsmap[1] << 8) |
                      ((size_t)charsmap[2] << 16) | ((size_t)charsmap[3] << 24);
        size_t available = charsmap_length - 4;
        size_t trie_bytes = size < available ? size : available;
        normalizer->has_charsmap = 1;
        normalizer->unit_count = trie_bytes / 4;
        normalizer->units = (uint32_t *)malloc(
            (normalizer->unit_count ? normalizer->unit_count : 1) *
            sizeof(uint32_t));
        if (normalizer->units == NULL) {
            goto no_memory;
        }
        for (i = 0; i < normalizer->unit_count; i++) {
            const uint8_t *unit = charsmap + 4 + (size_t)i * 4;
            normalizer->units[i] = (uint32_t)unit[0] |
                                   ((uint32_t)unit[1] << 8) |
                                   ((uint32_t)unit[2] << 16) |
                                   ((uint32_t)unit[3] << 24);
        }
        if (size < available) {
            normalizer->normalized_length = available - size;
            normalizer->normalized =
                (uint8_t *)malloc(normalizer->normalized_length);
            if (normalizer->normalized == NULL) {
                goto no_memory;
            }
            memcpy(normalizer->normalized, charsmap + 4 + size,
                   normalizer->normalized_length);
        }
        if (normalizer->unit_count) {
            normalizer->root = tc_sp_unit_offset(normalizer->units[0]);
        }
    }
    if (user_count) {
        uint32_t *starts = (uint32_t *)malloc((size_t)user_count * sizeof(*starts));
        uint32_t *lengths =
            (uint32_t *)malloc((size_t)user_count * sizeof(*lengths));
        int result;
        if (starts == NULL || lengths == NULL) {
            free(starts);
            free(lengths);
            goto no_memory;
        }
        for (i = 0; i < user_count; i++) {
            starts[i] = user_offsets[i];
            lengths[i] = user_offsets[i + 1] - user_offsets[i];
        }
        result = tc_sp_build_symbols(user_blob, starts, lengths, user_count,
                                     &normalizer->user_blob,
                                     &normalizer->user_start,
                                     &normalizer->user_length,
                                     normalizer->by_first);
        free(starts);
        free(lengths);
        if (result != TC_SP_OK) {
            goto no_memory;
        }
        normalizer->user_count = user_count;
    }
    normalizer->simple_whitespace =
        !normalizer->has_charsmap && normalizer->user_count == 0 &&
        !(flags & TC_SP_REMOVE_EXTRA_WHITESPACES);
    return normalizer;

no_memory:
    tc_sp_error(errbuf, errcap, "out of memory");
    tc_sp_normalizer_free(normalizer);
    return NULL;
}

/* A user-defined symbol starting at pos, or 0. */
static size_t tc_sp_user_match(const uint8_t *symbols, const uint32_t *start,
                               const uint32_t *length,
                               const uint32_t by_first[257],
                               const uint8_t *data, size_t pos, size_t end,
                               const uint8_t **match) {
    uint32_t i;
    uint8_t first = data[pos];
    for (i = by_first[first]; i < by_first[first + 1]; i++) {
        if (length[i] <= end - pos &&
            memcmp(symbols + start[i], data + pos, length[i]) == 0) {
            *match = symbols + start[i];
            return length[i];
        }
    }
    return 0;
}

typedef struct {
    const uint8_t *data;
    size_t length;
    size_t consumed;
} tc_sp_replacement_t;

/* _Normalizer._prefix */
static int tc_sp_prefix(const tc_sp_normalizer *normalizer,
                        const uint8_t *data, size_t pos, size_t end,
                        tc_sp_replacement_t *out) {
    const uint8_t *match;
    size_t matched;
    size_t best_length = 0;
    uint32_t best_value = 0;
    size_t width;

    if (normalizer->user_count) {
        matched = tc_sp_user_match(normalizer->user_blob,
                                   normalizer->user_start,
                                   normalizer->user_length,
                                   normalizer->by_first, data, pos, end,
                                   &match);
        if (matched) {
            out->data = match;
            out->length = matched;
            out->consumed = matched;
            return TC_SP_OK;
        }
    }
    if (normalizer->has_charsmap) {
        /* _Darts.common_prefix_search; the longest match wins. */
        const uint32_t *units = normalizer->units;
        size_t count = normalizer->unit_count;
        uint64_t node;
        size_t index;
        if (count == 0) {
            return TC_SP_INDEX;
        }
        node = tc_sp_unit_offset(units[0]);
        for (index = pos; index < end; index++) {
            uint32_t unit;
            uint8_t byte = data[index];
            node ^= byte;
            if (node >= count) {
                return TC_SP_INDEX;
            }
            unit = units[node];
            if ((unit & 0x800000FFu) != byte) {
                break;
            }
            node ^= tc_sp_unit_offset(unit);
            if ((unit >> 8) & 1u) {
                if (node >= count) {
                    return TC_SP_INDEX;
                }
                if (best_length == 0 || index + 1 - pos > best_length) {
                    best_length = index + 1 - pos;
                    best_value = units[node] & 0x7FFFFFFFu;
                }
            }
        }
    }
    if (best_length == 0 || best_length > end - pos ||
        best_value >= normalizer->normalized_length) {
        width = tc_sp_utf8_width(data, pos, end);
        if (!width) {
            out->data = tc_sp_replacement;
            out->length = 3;
            out->consumed = 1;
            return TC_SP_OK;
        }
        out->data = data + pos;
        out->length = width;
        out->consumed = width;
        return TC_SP_OK;
    }
    out->data = normalizer->normalized + best_value;
    {
        /* normalized[value:normalized.find(b"\0", value)] */
        const uint8_t *nul = (const uint8_t *)memchr(
            out->data, 0, normalizer->normalized_length - best_value);
        out->length = nul != NULL
            ? (size_t)(nul - out->data)
            : normalizer->normalized_length - best_value - 1;
    }
    out->consumed = best_length;
    return TC_SP_OK;
}

/* Append ``source`` with every ASCII space replaced by ``space``. */
static int tc_sp_append_escaped(tc_sp_bytes *out, const uint8_t *source,
                                size_t length, const uint8_t *space,
                                size_t space_length) {
    size_t i = 0;
    while (i < length) {
        const uint8_t *hit;
        size_t run;
        int result;
        if (space_length == 1) {
            return tc_sp_bytes_append(out, source, length);
        }
        hit = (const uint8_t *)memchr(source + i, ' ', length - i);
        run = hit ? (size_t)(hit - (source + i)) : length - i;
        result = tc_sp_bytes_append(out, source + i, run);
        if (result != TC_SP_OK) {
            return result;
        }
        i += run;
        if (hit == NULL) {
            break;
        }
        result = tc_sp_bytes_append(out, space, space_length);
        if (result != TC_SP_OK) {
            return result;
        }
        i++;
    }
    return TC_SP_OK;
}

static inline size_t tc_sp_lead_width(uint8_t byte) {
    return byte < 0x80 ? 1 : (byte < 0xE0 ? 2 : (byte < 0xF0 ? 3 : 4));
}

/* _Normalizer.normalize */
int tc_sp_normalize(const tc_sp_normalizer *normalizer, const uint8_t *data,
                    size_t end, tc_sp_bytes *out) {
    unsigned flags = normalizer->flags;
    const int escape = (flags & TC_SP_ESCAPE_WHITESPACES) != 0;
    const int add_dummy = (flags & TC_SP_ADD_DUMMY_PREFIX) != 0;
    const int suffix = (flags & TC_SP_TREAT_WHITESPACE_AS_SUFFIX) != 0;
    const int remove_extra = (flags & TC_SP_REMOVE_EXTRA_WHITESPACES) != 0;
    const uint8_t *space = escape ? tc_sp_space : (const uint8_t *)" ";
    const size_t space_length = escape ? 3 : 1;
    const uint32_t *units = normalizer->units;
    const size_t unit_count = normalizer->unit_count;
    const int has_trie = unit_count > 0;
    const int has_symbols = normalizer->user_count > 0;
    size_t pos = 0;
    size_t run;
    int is_prev_space;
    int result;

    out->length = 0;
    if (end == 0) {
        return TC_SP_OK;
    }
    if (normalizer->simple_whitespace) {
        if (add_dummy && !suffix) {
            result = tc_sp_bytes_append(out, space, space_length);
            if (result != TC_SP_OK) {
                return result;
            }
        }
        result = escape ? tc_sp_append_escaped(out, data, end, space, 3)
                        : tc_sp_bytes_append(out, data, end);
        if (result == TC_SP_OK && add_dummy && suffix) {
            result = tc_sp_bytes_append(out, space, space_length);
        }
        return result;
    }
    if (remove_extra) {
        while (pos < end) {
            tc_sp_replacement_t replacement;
            result = tc_sp_prefix(normalizer, data, pos, end, &replacement);
            if (result != TC_SP_OK) {
                return result;
            }
            if (replacement.length != 1 || replacement.data[0] != ' ') {
                break;
            }
            pos += replacement.consumed;
        }
    }
    if (pos >= end) {
        return TC_SP_OK;
    }
    /* Most output is a copy of the input. */
    result = tc_sp_bytes_reserve(out, end + 3);
    if (result != TC_SP_OK) {
        return result;
    }
    if (!suffix && add_dummy) {
        tc_sp_bytes_append(out, space, space_length);
    }
    is_prev_space = remove_extra;
    run = pos;
    while (pos < end) {
        uint8_t byte = data[pos];
        int protected_symbol =
            has_symbols && normalizer->by_first[byte] != normalizer->by_first[byte + 1];
        size_t match_end = pos;
        uint32_t value = 0;
        tc_sp_replacement_t replacement;

        if (has_trie && !protected_symbol) {
            uint64_t node = normalizer->root;
            size_t probe = pos;
            while (probe < end) {
                uint32_t unit;
                node ^= data[probe];
                if (node >= unit_count) {
                    return TC_SP_INDEX;
                }
                unit = units[node];
                if ((unit & 0x800000FFu) != data[probe]) {
                    break;
                }
                node ^= tc_sp_unit_offset(unit);
                probe++;
                if (unit & 0x100u) {
                    if (node >= unit_count) {
                        return TC_SP_INDEX;
                    }
                    value = units[node] & 0x7FFFFFFFu;
                    match_end = probe;
                }
            }
        }
        if (!protected_symbol && match_end == pos && byte != 0x20) {
            pos += tc_sp_lead_width(byte);
            continue;
        }
        if (pos > run) {
            result = tc_sp_bytes_append(out, data + run, pos - run);
            if (result != TC_SP_OK) {
                return result;
            }
            is_prev_space = 0;
        }
        if (!protected_symbol && match_end == pos) {
            if (!is_prev_space) {
                result = tc_sp_bytes_append(out, space, space_length);
                if (result != TC_SP_OK) {
                    return result;
                }
            }
            is_prev_space = remove_extra;
            pos++;
            run = pos;
            continue;
        }
        if (protected_symbol || value >= normalizer->normalized_length) {
            result = tc_sp_prefix(normalizer, data, pos, end, &replacement);
            if (result != TC_SP_OK) {
                return result;
            }
        } else {
            const uint8_t *nul = (const uint8_t *)memchr(
                normalizer->normalized + value, 0,
                normalizer->normalized_length - value);
            replacement.data = normalizer->normalized + value;
            replacement.length = nul != NULL
                ? (size_t)(nul - replacement.data)
                : normalizer->normalized_length - value - 1;
            replacement.consumed = match_end - pos;
        }
        if (is_prev_space) {
            while (replacement.length && replacement.data[0] == ' ') {
                replacement.data++;
                replacement.length--;
            }
        }
        result = tc_sp_append_escaped(out, replacement.data, replacement.length,
                                      space, space_length);
        if (result != TC_SP_OK) {
            return result;
        }
        if (replacement.length) {
            is_prev_space = replacement.data[replacement.length - 1] == ' ';
        }
        pos += replacement.consumed;
        run = pos;
        if (!remove_extra) {
            is_prev_space = 0;
        }
    }
    if (run < end) {
        result = tc_sp_bytes_append(out, data + run, end - run);
        if (result != TC_SP_OK) {
            return result;
        }
    }
    if (remove_extra) {
        while (out->length >= space_length &&
               memcmp(out->data + out->length - space_length, space,
                      space_length) == 0) {
            out->length -= space_length;
        }
    }
    if (suffix && add_dummy) {
        return tc_sp_bytes_append(out, space, space_length);
    }
    return TC_SP_OK;
}

/* ------------------------------------------------------------------------ */
/* Model                                                                    */
/* ------------------------------------------------------------------------ */

typedef struct {
    uint32_t *first;     /* node_count + 1 child ranges */
    uint8_t *labels;     /* label of each node */
    int32_t *terminals;  /* piece id ending at each node, or -1 */
    int32_t *jump_base;  /* row in jumps, or -1 */
    int32_t *jumps;      /* 256 children per wide node */
    int32_t roots[256];
    uint32_t node_count;
    double *scores;
    double unk_score;
} tc_sp_unigram;

struct tc_sp_model {
    uint32_t count;
    uint8_t *blob;
    uint32_t *offsets;
    uint8_t *types;
    float *raw_scores;
    int model_type;
    int32_t unk_id;
    unsigned flags;
    int32_t byte_ids[256];

    /* Decode tables. */
    uint8_t *decoded;         /* pieces with U+2581 replaced by a space */
    uint32_t *decoded_offsets;
    int16_t *byte_value;      /* -1 when the name has no plain hex value */
    uint8_t *metaspace_start; /* the piece starts with U+2581 */
    uint8_t *unk_surface;
    size_t unk_surface_length;

    /* BPE: piece_bytes_to_id and the merge order. */
    int32_t *slots;
    size_t mask;
    double *priority;   /* -score, valid when mergeable[id] */
    uint8_t *mergeable;
    uint8_t *symbols;   /* user-defined pieces, longest first */
    uint32_t *symbol_start;
    uint32_t *symbol_length;
    uint32_t symbol_count;
    uint32_t symbol_by_first[257];
    int has_unused;
    int chunked;

    tc_sp_unigram unigram;
};

int32_t tc_sp_model_unk_id(const tc_sp_model *model) { return model->unk_id; }
uint32_t tc_sp_model_count(const tc_sp_model *model) { return model->count; }
int tc_sp_model_type(const tc_sp_model *model) { return model->model_type; }

void tc_sp_model_free(tc_sp_model *model) {
    if (model == NULL) {
        return;
    }
    free(model->blob);
    free(model->offsets);
    free(model->types);
    free(model->raw_scores);
    free(model->decoded);
    free(model->decoded_offsets);
    free(model->byte_value);
    free(model->metaspace_start);
    free(model->unk_surface);
    free(model->slots);
    free(model->priority);
    free(model->mergeable);
    free(model->symbols);
    free(model->symbol_start);
    free(model->symbol_length);
    free(model->unigram.first);
    free(model->unigram.labels);
    free(model->unigram.terminals);
    free(model->unigram.jump_base);
    free(model->unigram.jumps);
    free(model->unigram.scores);
    free(model);
}

static inline const uint8_t *tc_sp_piece(const tc_sp_model *model,
                                         uint32_t id, size_t *length) {
    *length = model->offsets[id + 1] - model->offsets[id];
    return model->blob + model->offsets[id];
}

static int32_t tc_sp_lookup(const tc_sp_model *model, const uint8_t *key,
                            size_t length) {
    size_t slot = (size_t)tc_sp_hash(key, length) & model->mask;
    for (;;) {
        int32_t id = model->slots[slot];
        size_t piece_length;
        const uint8_t *piece;
        if (id < 0) {
            return -1;
        }
        piece = tc_sp_piece(model, (uint32_t)id, &piece_length);
        if (piece_length == length && memcmp(piece, key, length) == 0) {
            return id;
        }
        slot = (slot + 1) & model->mask;
    }
}

static int tc_sp_hex(uint8_t c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return c - 'a' + 10;
    }
    if (c >= 'A' && c <= 'F') {
        return c - 'A' + 10;
    }
    return -1;
}

/*
 * int(piece[3:5], 16) for the plain forms: three ASCII characters followed by
 * one or two ASCII hex digits.  Anything else (signs, spaces, non-ASCII
 * digits) is left to the Python reference, which also raises its errors.
 */
static int16_t tc_sp_byte_name_value(const uint8_t *piece, size_t length) {
    size_t i;
    int high;
    int low;
    for (i = 0; i < length && i < 5; i++) {
        if (piece[i] >= 0x80) {
            return -1;
        }
    }
    if (length == 4) {
        low = tc_sp_hex(piece[3]);
        return (int16_t)(low >= 0 ? low : -1);
    }
    if (length < 5) {
        return -1;
    }
    high = tc_sp_hex(piece[3]);
    low = tc_sp_hex(piece[4]);
    if (high < 0 || low < 0) {
        return -1;
    }
    return (int16_t)(high * 16 + low);
}

static int tc_sp_starts_with_space(const uint8_t *piece, size_t length) {
    return length >= 3 && piece[0] == TC_SP_METASPACE_0 &&
           piece[1] == TC_SP_METASPACE_1 && piece[2] == TC_SP_METASPACE_2;
}

static int tc_sp_find_space(const uint8_t *data, size_t start, size_t size,
                            size_t *found) {
    while (size >= 3 && start <= size - 3) {
        const uint8_t *hit = (const uint8_t *)memchr(
            data + start, TC_SP_METASPACE_0, size - start - 2);
        if (hit == NULL) {
            return 0;
        }
        if (hit[1] == TC_SP_METASPACE_1 && hit[2] == TC_SP_METASPACE_2) {
            *found = (size_t)(hit - data);
            return 1;
        }
        start = (size_t)(hit - data) + 1;
    }
    return 0;
}

static int tc_sp_build_decode(tc_sp_model *model) {
    uint32_t count = model->count;
    size_t total = 0;
    uint32_t i;

    model->decoded = (uint8_t *)malloc(model->offsets[count] ? model->offsets[count] : 1);
    model->decoded_offsets =
        (uint32_t *)malloc(((size_t)count + 1) * sizeof(uint32_t));
    model->byte_value = (int16_t *)malloc((size_t)count * sizeof(int16_t));
    model->metaspace_start = (uint8_t *)malloc(count);
    if (model->decoded == NULL || model->decoded_offsets == NULL ||
        model->byte_value == NULL || model->metaspace_start == NULL) {
        return TC_SP_NO_MEMORY;
    }
    for (i = 0; i < count; i++) {
        size_t length;
        const uint8_t *piece = tc_sp_piece(model, i, &length);
        size_t j = 0;
        model->decoded_offsets[i] = (uint32_t)total;
        model->metaspace_start[i] = (uint8_t)tc_sp_starts_with_space(piece, length);
        /* piece.replace("▁", " ") */
        while (j < length) {
            if (j + 3 <= length && piece[j] == TC_SP_METASPACE_0 &&
                piece[j + 1] == TC_SP_METASPACE_1 &&
                piece[j + 2] == TC_SP_METASPACE_2) {
                model->decoded[total++] = ' ';
                j += 3;
            } else {
                model->decoded[total++] = piece[j++];
            }
        }
        model->byte_value[i] = model->types[i] == TC_SP_BYTE
                                   ? tc_sp_byte_name_value(piece, length)
                                   : -1;
    }
    model->decoded_offsets[count] = (uint32_t)total;
    /* byte_values: the canonical <0xXX> piece is authoritative. */
    for (i = 0; i < 256; i++) {
        int32_t id = model->byte_ids[i];
        if (id >= 0) {
            model->byte_value[id] = (int16_t)i;
        }
    }
    return TC_SP_OK;
}

static int tc_sp_eligible(uint8_t type) {
    return type == TC_SP_NORMAL || type == TC_SP_USER_DEFINED ||
           type == TC_SP_UNUSED;
}

static int tc_sp_build_piece_index(tc_sp_model *model) {
    uint32_t count = model->count;
    size_t capacity;
    uint32_t i;
    uint32_t symbol_count = 0;
    uint32_t *starts;
    uint32_t *lengths;
    int result;
    const int byte_fallback = (model->flags & TC_SP_BYTE_FALLBACK) != 0;
    const int bpe = model->model_type == TC_SP_MODEL_BPE;
    int crosses_space = 0;

    if (tc_sp_capacity(count, &capacity) != TC_SP_OK ||
        capacity > SIZE_MAX / sizeof(int32_t)) {
        return TC_SP_NO_MEMORY;
    }
    model->slots = (int32_t *)malloc(capacity * sizeof(int32_t));
    if (model->slots == NULL) {
        return TC_SP_NO_MEMORY;
    }
    memset(model->slots, 0xFF, capacity * sizeof(int32_t));
    model->mask = capacity - 1;
    /* piece_bytes_to_id: later pieces replace earlier equal spellings. */
    for (i = 0; i < count; i++) {
        size_t length;
        const uint8_t *piece = tc_sp_piece(model, i, &length);
        size_t slot;
        uint8_t type = model->types[i];
        if (bpe && !tc_sp_eligible(type)) {
            continue;
        }
        if (length == 1 && piece[0] == 0 && (bpe ? byte_fallback : type == TC_SP_UNUSED)) {
            continue;
        }
        slot = (size_t)tc_sp_hash(piece, length) & model->mask;
        for (;;) {
            int32_t existing = model->slots[slot];
            size_t existing_length;
            const uint8_t *existing_piece;
            if (existing < 0) {
                model->slots[slot] = (int32_t)i;
                break;
            }
            existing_piece = tc_sp_piece(model, (uint32_t)existing, &existing_length);
            if (existing_length == length &&
                memcmp(existing_piece, piece, length) == 0) {
                model->slots[slot] = (int32_t)i;
                break;
            }
            slot = (slot + 1) & model->mask;
        }
    }
    if (bpe) {
        model->priority = (double *)malloc((size_t)count * sizeof(double));
        model->mergeable = (uint8_t *)calloc(count, 1);
        if (model->priority == NULL || model->mergeable == NULL) {
            return TC_SP_NO_MEMORY;
        }
        /* merge_priorities: every canonical id except the unknown id. */
        for (i = 0; i < count; i++) {
            model->priority[i] = -(double)model->raw_scores[i];
        }
        for (i = 0; i <= model->mask; i++) {
            int32_t id = model->slots[i];
            if (id >= 0 && id != model->unk_id) {
                model->mergeable[id] = 1;
            }
        }
    }
    for (i = 0; i < count; i++) {
        uint8_t type = model->types[i];
        size_t length;
        const uint8_t *piece = tc_sp_piece(model, i, &length);
        if (type == TC_SP_UNUSED) {
            model->has_unused = 1;
        }
        if (type == TC_SP_USER_DEFINED) {
            symbol_count++;
        }
        if (bpe && !crosses_space &&
            (type == TC_SP_NORMAL || type == TC_SP_USER_DEFINED)) {
            /* "▁" in piece.lstrip("▁") */
            size_t skip = 0;
            size_t found;
            while (skip + 3 <= length &&
                   tc_sp_starts_with_space(piece + skip, length - skip)) {
                skip += 3;
            }
            if (tc_sp_find_space(piece + skip, 0, length - skip, &found)) {
                crosses_space = 1;
            }
        }
    }
    model->chunked = bpe && !crosses_space && !model->has_unused;
    if (symbol_count == 0) {
        return TC_SP_OK;
    }
    starts = (uint32_t *)malloc((size_t)symbol_count * sizeof(*starts));
    lengths = (uint32_t *)malloc((size_t)symbol_count * sizeof(*lengths));
    if (starts == NULL || lengths == NULL) {
        free(starts);
        free(lengths);
        return TC_SP_NO_MEMORY;
    }
    symbol_count = 0;
    for (i = 0; i < count; i++) {
        if (model->types[i] == TC_SP_USER_DEFINED) {
            uint32_t length = model->offsets[i + 1] - model->offsets[i];
            if (length == 0) {
                /* piece[0] fails in Python; an empty symbol never matches. */
                continue;
            }
            starts[symbol_count] = model->offsets[i];
            lengths[symbol_count] = length;
            symbol_count++;
        }
    }
    result = tc_sp_build_symbols(model->blob, starts, lengths, symbol_count,
                                 &model->symbols, &model->symbol_start,
                                 &model->symbol_length,
                                 model->symbol_by_first);
    free(starts);
    free(lengths);
    if (result == TC_SP_OK) {
        model->symbol_count = symbol_count;
    }
    return result;
}

/* Hash of (parent node, label) -> child node used while building the trie. */
typedef struct {
    uint64_t *keys;
    uint32_t *values;
    size_t mask;
} tc_sp_edge_map;

static size_t tc_sp_edge_slot(const tc_sp_edge_map *map, uint64_t key) {
    size_t slot = (size_t)((key * 0x9E3779B97F4A7C15ull) >> 17) & map->mask;
    while (map->keys[slot] != UINT64_MAX && map->keys[slot] != key) {
        slot = (slot + 1) & map->mask;
    }
    return slot;
}

static int tc_sp_edge_resize(tc_sp_edge_map *map, size_t capacity) {
    tc_sp_edge_map grown;
    if (capacity > SIZE_MAX / sizeof(*grown.keys)) {
        return TC_SP_NO_MEMORY;
    }
    grown.keys = malloc(capacity * sizeof(*grown.keys));
    grown.values = malloc(capacity * sizeof(*grown.values));
    if (grown.keys == NULL || grown.values == NULL) {
        free(grown.keys);
        free(grown.values);
        return TC_SP_NO_MEMORY;
    }
    grown.mask = capacity - 1;
    memset(grown.keys, 0xFF, capacity * sizeof(*grown.keys));
    if (map->keys != NULL) {
        for (size_t i = 0; i <= map->mask; i++) {
            uint64_t key = map->keys[i];
            if (key != UINT64_MAX) {
                size_t slot = tc_sp_edge_slot(&grown, key);
                grown.keys[slot] = key;
                grown.values[slot] = map->values[i];
            }
        }
        free(map->keys);
        free(map->values);
    }
    *map = grown;
    return TC_SP_OK;
}

static int tc_sp_build_unigram(tc_sp_model *model) {
    tc_sp_unigram *trie = &model->unigram;
    uint32_t count = model->count;
    size_t total = 1;
    size_t capacity;
    tc_sp_edge_map edges = {NULL, NULL, 0};
    uint32_t *parent = NULL;
    uint8_t *label = NULL;
    int32_t *terminal = NULL;
    uint32_t *child_count = NULL;
    uint32_t *child_start = NULL;
    uint32_t *children = NULL;
    uint32_t *by_label = NULL;
    uint32_t *order = NULL;
    uint32_t nodes = 1;
    uint32_t i;
    size_t wide = 0;
    int result = TC_SP_NO_MEMORY;
    for (i = 0; i < count; i++) {
        if (model->types == NULL || tc_sp_eligible(model->types[i])) {
            size_t length = model->offsets[i + 1] - model->offsets[i];
            if (length > UINT32_MAX / 2 - total) {
                return TC_SP_NO_MEMORY;
            }
            total += length;
        }
    }
    /* Shared prefixes can keep the edge count well below the sum of piece lengths. */
    size_t estimate = count <= total / 4 ? (size_t)count * 4 : total;
    if (total >= SIZE_MAX / sizeof(uint32_t) ||
        tc_sp_capacity(estimate, &capacity) != TC_SP_OK ||
        tc_sp_edge_resize(&edges, capacity) != TC_SP_OK) {
        return TC_SP_NO_MEMORY;
    }
    parent = (uint32_t *)malloc(total * sizeof(uint32_t));
    label = (uint8_t *)malloc(total);
    terminal = (int32_t *)malloc(total * sizeof(int32_t));
    if (parent == NULL || label == NULL || terminal == NULL) {
        goto done;
    }
    parent[0] = 0;
    label[0] = 0;
    terminal[0] = -1;
    /* node[None] = index: a later piece replaces an equal spelling. */
    for (i = 0; i < count; i++) {
        size_t length;
        const uint8_t *piece;
        uint32_t node = 0;
        size_t j;
        if (model->types != NULL && !tc_sp_eligible(model->types[i])) {
            continue;
        }
        piece = tc_sp_piece(model, i, &length);
        for (j = 0; j < length; j++) {
            uint64_t key = ((uint64_t)node << 8) | piece[j];
            size_t slot = tc_sp_edge_slot(&edges, key);
            if (edges.keys[slot] == UINT64_MAX) {
                if ((size_t)nodes > capacity / 2) {
                    if (capacity > SIZE_MAX / 2 ||
                        tc_sp_edge_resize(&edges, capacity * 2) != TC_SP_OK) {
                        goto done;
                    }
                    capacity *= 2;
                    slot = tc_sp_edge_slot(&edges, key);
                }
                edges.keys[slot] = key;
                edges.values[slot] = nodes;
                parent[nodes] = node;
                label[nodes] = piece[j];
                terminal[nodes] = -1;
                nodes++;
            }
            node = edges.values[slot];
        }
        terminal[node] = (int32_t)i;
    }
    free(edges.keys);
    free(edges.values);
    edges.keys = NULL;
    edges.values = NULL;

    /* Order children by (parent, label) with two counting passes. */
    child_count = (uint32_t *)calloc((size_t)nodes + 1, sizeof(uint32_t));
    child_start = (uint32_t *)malloc(((size_t)nodes + 1) * sizeof(uint32_t));
    by_label = (uint32_t *)malloc((size_t)nodes * sizeof(uint32_t));
    children = (uint32_t *)malloc((size_t)nodes * sizeof(uint32_t));
    order = (uint32_t *)malloc((size_t)nodes * sizeof(uint32_t));
    if (child_count == NULL || child_start == NULL || by_label == NULL ||
        children == NULL || order == NULL) {
        goto done;
    }
    {
        uint32_t label_start[257];
        memset(label_start, 0, sizeof(label_start));
        for (i = 1; i < nodes; i++) {
            label_start[label[i] + 1]++;
        }
        for (i = 0; i < 256; i++) {
            label_start[i + 1] += label_start[i];
        }
        for (i = 1; i < nodes; i++) {
            by_label[label_start[label[i]]++] = i;
        }
    }
    for (i = 1; i < nodes; i++) {
        child_count[parent[i] + 1]++;
    }
    for (i = 0; i < nodes; i++) {
        child_count[i + 1] += child_count[i];
    }
    memcpy(child_start, child_count, ((size_t)nodes + 1) * sizeof(uint32_t));
    for (i = 0; i + 1 < nodes; i++) {
        uint32_t node = by_label[i];
        children[child_start[parent[node]]++] = node;
    }
    free(parent);
    free(by_label);
    free(child_start);
    parent = NULL;
    by_label = NULL;
    child_start = NULL;
    /* Breadth-first numbering keeps every node's children contiguous. */
    trie->node_count = nodes;
    trie->first = (uint32_t *)malloc(((size_t)nodes + 1) * sizeof(uint32_t));
    trie->labels = (uint8_t *)malloc(nodes);
    trie->terminals = (int32_t *)malloc((size_t)nodes * sizeof(int32_t));
    trie->jump_base = (int32_t *)malloc((size_t)nodes * sizeof(int32_t));
    if (trie->first == NULL || trie->labels == NULL ||
        trie->terminals == NULL || trie->jump_base == NULL) {
        goto done;
    }
    {
        uint32_t head = 0;
        uint32_t tail = 1;
        order[0] = 0;
        while (head < tail) {
            uint32_t old = order[head];
            uint32_t c;
            trie->first[head] = tail;
            for (c = child_count[old]; c < child_count[old + 1]; c++) {
                order[tail++] = children[c];
            }
            head++;
        }
        trie->first[nodes] = nodes;
    }
    free(child_count);
    free(children);
    child_count = NULL;
    children = NULL;
    for (i = 0; i < nodes; i++) {
        uint32_t old = order[i];
        int32_t id = terminal[old];
        trie->labels[i] = label[old];
        trie->terminals[i] =
            id >= 0 && (model->types == NULL || model->types[id] != TC_SP_UNUSED) ? id : -1;
        trie->jump_base[i] = -1;
        if (i != 0 && trie->first[i + 1] - trie->first[i] >= TC_SP_JUMP_CHILDREN) {
            wide++;
        }
    }
    for (i = 0; i < 256; i++) {
        trie->roots[i] = -1;
    }
    for (i = trie->first[0]; i < trie->first[1]; i++) {
        trie->roots[trie->labels[i]] = (int32_t)i;
    }
    if (wide > (size_t)INT32_MAX / 256) {
        goto done;
    }
    trie->jumps = (int32_t *)malloc((wide ? wide : 1) * 256 * sizeof(int32_t));
    if (trie->jumps == NULL) {
        goto done;
    }
    wide = 0;
    for (i = 1; i < nodes; i++) {
        uint32_t c;
        if (trie->first[i + 1] - trie->first[i] < TC_SP_JUMP_CHILDREN) {
            continue;
        }
        trie->jump_base[i] = (int32_t)(wide * 256);
        for (c = 0; c < 256; c++) {
            trie->jumps[wide * 256 + c] = -1;
        }
        for (c = trie->first[i]; c < trie->first[i + 1]; c++) {
            trie->jumps[wide * 256 + trie->labels[c]] = (int32_t)c;
        }
        wide++;
    }
    result = TC_SP_OK;

done:
    free(edges.keys);
    free(edges.values);
    free(parent);
    free(label);
    free(terminal);
    free(child_count);
    free(child_start);
    free(children);
    free(by_label);
    free(order);
    return result;
}

static int tc_sp_sentencepiece_unigram(tc_sp_model *model) {
    tc_sp_unigram *trie = &model->unigram;
    double min_score = 0.0;
    int have_min = 0;

    trie->scores = malloc((size_t)model->count * sizeof(*trie->scores));
    if (trie->scores == NULL) {
        return TC_SP_NO_MEMORY;
    }
    for (uint32_t i = 0; i < model->count; i++) {
        size_t length = model->offsets[i + 1] - model->offsets[i];
        if (model->types[i] == TC_SP_USER_DEFINED) {
            trie->scores[i] = (float)(0.1 * ((double)length - 1.0));
        } else {
            trie->scores[i] = model->raw_scores[i];
        }
        if (model->types[i] == TC_SP_NORMAL &&
            (!have_min || model->raw_scores[i] < min_score)) {
            min_score = model->raw_scores[i];
            have_min = 1;
        }
    }
    trie->unk_score = (float)(min_score - TC_SP_UNK_PENALTY);
    return tc_sp_build_unigram(model);
}

tc_sp_model *tc_sp_saved_unigram_create(const uint8_t *blob, size_t blob_length,
                                       const uint32_t *offsets, uint32_t count,
                                       const double *scores, int32_t unk_id,
                                       const int32_t *byte_ids) {
    tc_sp_model *model;

    if (!count || count >= INT32_MAX || offsets == NULL || scores == NULL ||
        (blob_length && blob == NULL) || offsets[0] != 0 ||
        offsets[count] != blob_length || unk_id < -1 || unk_id >= (int32_t)count ||
        (size_t)count >= SIZE_MAX / sizeof(double)) {
        return NULL;
    }
    for (uint32_t i = 0; i < count; i++) {
        if (offsets[i + 1] < offsets[i]) {
            return NULL;
        }
    }
    for (uint32_t i = 0; i < count; i++) {
        size_t position = offsets[i];
        size_t end = offsets[i + 1];
        while (position < end) {
            size_t width = tc_sp_utf8_width(blob, position, end);
            if (width == 0) {
                return NULL;
            }
            position += width;
        }
    }
    model = calloc(1, sizeof(*model));
    if (model == NULL) {
        return NULL;
    }
    model->count = count;
    model->model_type = TC_SP_MODEL_SAVED_UNIGRAM;
    model->unk_id = unk_id;
    model->blob = malloc(blob_length ? blob_length : 1);
    model->offsets = malloc(((size_t)count + 1) * sizeof(*model->offsets));
    model->unigram.scores = malloc((size_t)count * sizeof(*scores));
    if (model->blob == NULL || model->offsets == NULL || model->unigram.scores == NULL) {
        goto fail;
    }
    if (blob_length) {
        memcpy(model->blob, blob, blob_length);
    }
    memcpy(model->offsets, offsets, ((size_t)count + 1) * sizeof(*offsets));
    memcpy(model->unigram.scores, scores, (size_t)count * sizeof(*scores));
    double min_score = model->unigram.scores[0];
    for (uint32_t i = 0; i < count; i++) {
        double score = model->unigram.scores[i];
        if (!isfinite(score)) {
            goto fail;
        }
        if (score < min_score) {
            min_score = score;
        }
    }
    model->unigram.unk_score = min_score - TC_SP_UNK_PENALTY;
    for (size_t byte = 0; byte < 256; byte++) {
        int32_t id = -1;
        if (byte_ids != NULL) {
            memcpy(&id, (const uint8_t *)byte_ids + byte * sizeof(id), sizeof(id));
        }
        if (id < -1 || id >= (int32_t)count) {
            goto fail;
        }
        model->byte_ids[byte] = id;
    }
    if (tc_sp_build_unigram(model) == TC_SP_OK) {
        return model;
    }
fail:
    tc_sp_model_free(model);
    return NULL;
}

tc_sp_model *tc_sp_model_create(const uint8_t *blob, size_t blob_length,
                                const uint32_t *offsets, uint32_t count,
                                const uint8_t *types, const float *scores,
                                int model_type, int32_t trainer_unk_id,
                                unsigned flags, const uint8_t *unk_surface,
                                size_t unk_surface_length, char *errbuf,
                                size_t errcap) {
    tc_sp_model *model;
    uint32_t i;
    int result;

    if (count == 0) {
        tc_sp_error(errbuf, errcap, "SentencePiece model has no pieces.");
        return NULL;
    }
    if (offsets == NULL || types == NULL || scores == NULL ||
        (blob_length && blob == NULL) ||
        (unk_surface_length && unk_surface == NULL)) {
        tc_sp_error(errbuf, errcap, "missing vocabulary buffers");
        return NULL;
    }
    if (count >= (uint32_t)INT32_MAX) {
        tc_sp_error(errbuf, errcap, "vocabulary is too large");
        return NULL;
    }
    if (model_type != TC_SP_MODEL_NONE && model_type != TC_SP_MODEL_UNIGRAM &&
        model_type != TC_SP_MODEL_BPE && model_type != TC_SP_MODEL_CHAR) {
        tc_sp_error(errbuf, errcap, "unsupported SentencePiece model type");
        return NULL;
    }
    if (offsets[0] != 0 || offsets[count] != blob_length) {
        tc_sp_error(errbuf, errcap, "piece offsets do not cover the blob");
        return NULL;
    }
    for (i = 0; i < count; i++) {
        if (offsets[i + 1] < offsets[i]) {
            tc_sp_error(errbuf, errcap, "piece offsets are not ordered");
            return NULL;
        }
        if (types[i] < TC_SP_NORMAL || types[i] > TC_SP_BYTE) {
            tc_sp_error(errbuf, errcap, "invalid SentencePiece piece type");
            return NULL;
        }
    }
    model = (tc_sp_model *)calloc(1, sizeof(*model));
    if (model == NULL) {
        tc_sp_error(errbuf, errcap, "out of memory");
        return NULL;
    }
    model->count = count;
    model->model_type = model_type;
    model->flags = flags;
    model->blob = (uint8_t *)malloc(blob_length ? blob_length : 1);
    model->offsets = (uint32_t *)malloc(((size_t)count + 1) * sizeof(uint32_t));
    model->types = (uint8_t *)malloc(count);
    model->raw_scores = (float *)malloc((size_t)count * sizeof(float));
    model->unk_surface = (uint8_t *)malloc(unk_surface_length ? unk_surface_length : 1);
    if (model->blob == NULL || model->offsets == NULL || model->types == NULL ||
        model->raw_scores == NULL || model->unk_surface == NULL) {
        goto no_memory;
    }
    if (blob_length) {
        memcpy(model->blob, blob, blob_length);
    }
    memcpy(model->offsets, offsets, ((size_t)count + 1) * sizeof(uint32_t));
    memcpy(model->types, types, count);
    memcpy(model->raw_scores, scores, (size_t)count * sizeof(float));
    if (unk_surface_length) {
        memcpy(model->unk_surface, unk_surface, unk_surface_length);
    }
    model->unk_surface_length = unk_surface_length;

    /* _Vocab: the last UNKNOWN piece, else the trainer's unk_id. */
    model->unk_id = -1;
    for (i = 0; i < count; i++) {
        if (types[i] == TC_SP_UNKNOWN) {
            model->unk_id = (int32_t)i;
        }
    }
    if (model->unk_id < 0) {
        model->unk_id = trainer_unk_id;
    }
    /* byte_ids: piece_to_id is last-wins over every piece type. */
    for (i = 0; i < 256; i++) {
        model->byte_ids[i] = -1;
    }
    for (i = 0; i < count; i++) {
        size_t length;
        const uint8_t *piece = tc_sp_piece(model, i, &length);
        int high;
        int low;
        if (length != 6 || piece[0] != '<' || piece[1] != '0' ||
            piece[2] != 'x' || piece[5] != '>') {
            continue;
        }
        high = tc_sp_hex(piece[3]);
        low = tc_sp_hex(piece[4]);
        /* f"<0x{value:02X}>" spells digits in upper case. */
        if (high < 0 || low < 0 || (piece[3] >= 'a' && piece[3] <= 'f') ||
            (piece[4] >= 'a' && piece[4] <= 'f')) {
            continue;
        }
        model->byte_ids[high * 16 + low] = (int32_t)i;
    }
    if (flags & TC_SP_BYTE_FALLBACK) {
        for (i = 0; i < 256; i++) {
            int32_t id = model->byte_ids[i];
            if (id < 0 || types[id] != TC_SP_BYTE) {
                tc_sp_error(errbuf, errcap,
                            "incomplete SentencePiece byte fallback vocabulary");
                tc_sp_model_free(model);
                return NULL;
            }
        }
    }
    result = tc_sp_build_decode(model);
    if (result == TC_SP_OK && (model_type == TC_SP_MODEL_BPE || model_type == TC_SP_MODEL_CHAR)) {
        result = tc_sp_build_piece_index(model);
    } else if (result == TC_SP_OK && model_type == TC_SP_MODEL_UNIGRAM) {
        result = tc_sp_sentencepiece_unigram(model);
    }
    if (result != TC_SP_OK) {
        goto no_memory;
    }
    return model;

no_memory:
    tc_sp_error(errbuf, errcap, "out of memory");
    tc_sp_model_free(model);
    return NULL;
}

/* ------------------------------------------------------------------------ */
/* BPE                                                                      */
/* ------------------------------------------------------------------------ */

/*
 * One heap entry: (priority, left, right, size) in Python.  ``piece`` is the
 * merged piece id; Python compares two equal-key priorities as identical
 * objects, which matters only for NaN scores.
 */
typedef struct {
    double priority;
    int32_t piece;
    uint32_t left;
    uint32_t right;
    uint32_t size;
} tc_sp_merge;

/* Python tuple ordering: first unequal element decides. */
static inline int tc_sp_merge_less(const tc_sp_merge *a, const tc_sp_merge *b) {
    if (!(a->piece == b->piece || a->priority == b->priority)) {
        return a->priority < b->priority;
    }
    if (a->left != b->left) {
        return a->left < b->left;
    }
    if (a->right != b->right) {
        return a->right < b->right;
    }
    return a->size < b->size;
}

typedef struct {
    tc_sp_merge *items;
    size_t length;
    size_t capacity;
} tc_sp_heap;

/* CPython's _heapq siftdown. */
static void tc_sp_heap_siftdown(tc_sp_merge *heap, size_t start, size_t pos) {
    tc_sp_merge item = heap[pos];
    while (pos > start) {
        size_t parent = (pos - 1) >> 1;
        if (!tc_sp_merge_less(&item, &heap[parent])) {
            break;
        }
        heap[pos] = heap[parent];
        pos = parent;
    }
    heap[pos] = item;
}

static int tc_sp_heap_push(tc_sp_heap *heap, const tc_sp_merge *item) {
    if (heap->length == heap->capacity) {
        size_t capacity = heap->capacity ? heap->capacity * 2 : 64;
        tc_sp_merge *items;
        if (capacity < heap->capacity || capacity > SIZE_MAX / sizeof(*items)) {
            return TC_SP_NO_MEMORY;
        }
        items = (tc_sp_merge *)realloc(heap->items, capacity * sizeof(*items));
        if (items == NULL) {
            return TC_SP_NO_MEMORY;
        }
        heap->items = items;
        heap->capacity = capacity;
    }
    heap->items[heap->length++] = *item;
    tc_sp_heap_siftdown(heap->items, 0, heap->length - 1);
    return TC_SP_OK;
}

/* CPython's _heapq heappop / siftup. */
static tc_sp_merge tc_sp_heap_pop(tc_sp_heap *heap) {
    tc_sp_merge *items = heap->items;
    tc_sp_merge last = items[--heap->length];
    tc_sp_merge top;
    size_t end = heap->length;
    size_t pos = 0;
    size_t limit;
    if (end == 0) {
        return last;
    }
    top = items[0];
    items[0] = last;
    limit = end >> 1;
    while (pos < limit) {
        size_t child = 2 * pos + 1;
        if (child + 1 < end && !tc_sp_merge_less(&items[child], &items[child + 1])) {
            child++;
        }
        {
            tc_sp_merge swap = items[child];
            items[child] = items[pos];
            items[pos] = swap;
        }
        pos = child;
    }
    tc_sp_heap_siftdown(items, 0, pos);
    return top;
}

typedef struct {
    size_t *start;
    size_t *end;
    int32_t *prev;
    int32_t *next;
    uint8_t *alive;
    uint8_t *frozen;
    size_t capacity;
    tc_sp_heap heap;
    /* rev_merge: merged bytes -> left part length (last write wins). */
    size_t *rev_start;
    size_t *rev_length;
    size_t *rev_left;
    size_t rev_mask;
    size_t rev_count;
    /* Explicit resegment() stack. */
    size_t *stack;
    size_t stack_capacity;
} tc_sp_bpe_state;

static void tc_sp_bpe_state_free(tc_sp_bpe_state *state) {
    free(state->start);
    free(state->end);
    free(state->prev);
    free(state->next);
    free(state->alive);
    free(state->frozen);
    free(state->heap.items);
    free(state->rev_start);
    free(state->rev_length);
    free(state->rev_left);
    free(state->stack);
    memset(state, 0, sizeof(*state));
}

static int tc_sp_bpe_reserve(tc_sp_bpe_state *state, size_t count) {
    if (count <= state->capacity) {
        return TC_SP_OK;
    }
    if (count > (size_t)INT32_MAX) {
        return TC_SP_NO_MEMORY;
    }
    free(state->start);
    free(state->end);
    free(state->prev);
    free(state->next);
    free(state->alive);
    free(state->frozen);
    state->start = (size_t *)malloc(count * sizeof(size_t));
    state->end = (size_t *)malloc(count * sizeof(size_t));
    state->prev = (int32_t *)malloc(count * sizeof(int32_t));
    state->next = (int32_t *)malloc(count * sizeof(int32_t));
    state->alive = (uint8_t *)malloc(count);
    state->frozen = (uint8_t *)malloc(count);
    if (state->start == NULL || state->end == NULL || state->prev == NULL ||
        state->next == NULL || state->alive == NULL || state->frozen == NULL) {
        state->capacity = 0;
        return TC_SP_NO_MEMORY;
    }
    state->capacity = count;
    return TC_SP_OK;
}

/* add(left, right) in _BPEEncoder._segment */
static int tc_sp_bpe_add(const tc_sp_model *model, tc_sp_bpe_state *state,
                         const uint8_t *data, int32_t left, int32_t right) {
    size_t start;
    size_t end;
    int32_t id;
    tc_sp_merge merge;
    if (left < 0 || right < 0 || !state->alive[left] || !state->alive[right] ||
        state->frozen[left] || state->frozen[right]) {
        return TC_SP_OK;
    }
    start = state->start[left];
    end = state->end[right];
    id = tc_sp_lookup(model, data + start, end - start);
    if (id < 0 || !model->mergeable[id]) {
        return TC_SP_OK;
    }
    merge.priority = model->priority[id];
    merge.piece = id;
    merge.left = (uint32_t)left;
    merge.right = (uint32_t)right;
    merge.size = (uint32_t)(end - start);
    return tc_sp_heap_push(&state->heap, &merge);
}

static int tc_sp_rev_put(tc_sp_bpe_state *state, const uint8_t *data,
                         size_t start, size_t length, size_t left) {
    size_t slot;
    if (state->rev_count * 2 >= state->rev_mask + 1) {
        /* Grow and rehash. */
        size_t capacity = (state->rev_mask + 1) * 2;
        size_t *starts;
        size_t *lengths;
        size_t *lefts;
        size_t i;
        if (capacity > SIZE_MAX / sizeof(size_t)) {
            return TC_SP_NO_MEMORY;
        }
        starts = (size_t *)malloc(capacity * sizeof(size_t));
        lengths = (size_t *)malloc(capacity * sizeof(size_t));
        lefts = (size_t *)malloc(capacity * sizeof(size_t));
        if (starts == NULL || lengths == NULL || lefts == NULL) {
            free(starts);
            free(lengths);
            free(lefts);
            return TC_SP_NO_MEMORY;
        }
        for (i = 0; i < capacity; i++) {
            lengths[i] = 0;
        }
        for (i = 0; state->rev_length != NULL && i <= state->rev_mask; i++) {
            size_t to;
            if (state->rev_length[i] == 0) {
                continue;
            }
            to = (size_t)tc_sp_hash(data + state->rev_start[i],
                                    state->rev_length[i]) &
                 (capacity - 1);
            while (lengths[to] != 0) {
                to = (to + 1) & (capacity - 1);
            }
            starts[to] = state->rev_start[i];
            lengths[to] = state->rev_length[i];
            lefts[to] = state->rev_left[i];
        }
        free(state->rev_start);
        free(state->rev_length);
        free(state->rev_left);
        state->rev_start = starts;
        state->rev_length = lengths;
        state->rev_left = lefts;
        state->rev_mask = capacity - 1;
    }
    slot = (size_t)tc_sp_hash(data + start, length) & state->rev_mask;
    while (state->rev_length[slot] != 0) {
        if (state->rev_length[slot] == length &&
            memcmp(data + state->rev_start[slot], data + start, length) == 0) {
            state->rev_start[slot] = start;
            state->rev_left[slot] = left;
            return TC_SP_OK;
        }
        slot = (slot + 1) & state->rev_mask;
    }
    state->rev_start[slot] = start;
    state->rev_length[slot] = length;
    state->rev_left[slot] = left;
    state->rev_count++;
    return TC_SP_OK;
}

static int tc_sp_rev_get(const tc_sp_bpe_state *state, const uint8_t *data,
                         size_t start, size_t length, size_t *left) {
    size_t slot;
    if (state->rev_count == 0) {
        return 0;
    }
    slot = (size_t)tc_sp_hash(data + start, length) & state->rev_mask;
    while (state->rev_length[slot] != 0) {
        if (state->rev_length[slot] == length &&
            memcmp(data + state->rev_start[slot], data + start, length) == 0) {
            *left = state->rev_left[slot];
            return 1;
        }
        slot = (slot + 1) & state->rev_mask;
    }
    return 0;
}

/* resegment(piece) with an explicit (start, end, depth) stack. */
static int tc_sp_resegment(const tc_sp_model *model, tc_sp_bpe_state *state,
                           const uint8_t *data, size_t start, size_t end,
                           tc_sp_spans *out) {
    size_t top = 0;
    if (state->stack_capacity < 3 * (TC_SP_RESEGMENT_DEPTH + 2)) {
        size_t *stack = (size_t *)realloc(
            state->stack, 3 * (TC_SP_RESEGMENT_DEPTH + 2) * sizeof(size_t));
        if (stack == NULL) {
            return TC_SP_NO_MEMORY;
        }
        state->stack = stack;
        state->stack_capacity = 3 * (TC_SP_RESEGMENT_DEPTH + 2);
    }
    state->stack[0] = start;
    state->stack[1] = end;
    state->stack[2] = 0;
    top = 1;
    while (top) {
        size_t piece_start;
        size_t piece_end;
        size_t depth;
        int32_t id;
        size_t left;
        int result;
        top--;
        piece_start = state->stack[3 * top];
        piece_end = state->stack[3 * top + 1];
        depth = state->stack[3 * top + 2];
        id = tc_sp_lookup(model, data + piece_start, piece_end - piece_start);
        if (depth > TC_SP_RESEGMENT_DEPTH || id < 0 || id == model->unk_id) {
            result = tc_sp_spans_push(out, piece_start, piece_end, model->unk_id);
        } else if (model->types[id] != TC_SP_UNUSED) {
            result = tc_sp_spans_push(out, piece_start, piece_end, id);
        } else if (!tc_sp_rev_get(state, data, piece_start,
                                  piece_end - piece_start, &left)) {
            result = tc_sp_spans_push(out, piece_start, piece_end, model->unk_id);
        } else {
            /* Push the right part first so the left part is emitted first.
             * Depth never exceeds 101, so 102 frames always suffice. */
            if ((top + 2) * 3 > state->stack_capacity) {
                return TC_SP_INDEX;
            }
            state->stack[3 * top] = piece_start + left;
            state->stack[3 * top + 1] = piece_end;
            state->stack[3 * top + 2] = depth + 1;
            top++;
            state->stack[3 * top] = piece_start;
            state->stack[3 * top + 1] = piece_start + left;
            state->stack[3 * top + 2] = depth + 1;
            top++;
            continue;
        }
        if (result != TC_SP_OK) {
            return result;
        }
    }
    return TC_SP_OK;
}

/* _BPEEncoder._segment over data[begin:finish] */
static int tc_sp_bpe_segment(const tc_sp_model *model, tc_sp_bpe_state *state,
                             const uint8_t *data, size_t begin, size_t finish,
                             tc_sp_spans *out) {
    size_t count = 0;
    size_t pos = begin;
    size_t i;
    int result;

    if (begin == finish) {
        return TC_SP_OK;
    }
    /* At most one symbol per byte. */
    result = tc_sp_bpe_reserve(state, finish - begin);
    if (result != TC_SP_OK) {
        return result;
    }
    /* _split */
    while (pos < finish) {
        const uint8_t *match;
        size_t length = 0;
        int frozen = 0;
        if (model->symbol_count) {
            length = tc_sp_user_match(model->symbols, model->symbol_start,
                                      model->symbol_length,
                                      model->symbol_by_first, data, pos,
                                      finish, &match);
            frozen = length != 0;
        }
        if (!length) {
            length = tc_sp_utf8_width(data, pos, finish);
            if (!length) {
                length = 1;
            }
        }
        state->start[count] = pos;
        state->end[count] = pos + length;
        state->prev[count] = (int32_t)count - 1;
        state->next[count] = (int32_t)count + 1;
        state->alive[count] = 1;
        state->frozen[count] = (uint8_t)frozen;
        count++;
        pos += length;
    }
    state->next[count - 1] = -1;
    state->heap.length = 0;
    state->rev_count = 0;
    if (state->rev_length != NULL) {
        memset(state->rev_length, 0, (state->rev_mask + 1) * sizeof(size_t));
    }
    for (i = 0; i + 1 < count; i++) {
        result = tc_sp_bpe_add(model, state, data, (int32_t)i, (int32_t)i + 1);
        if (result != TC_SP_OK) {
            return result;
        }
    }
    while (state->heap.length) {
        tc_sp_merge merge = tc_sp_heap_pop(&state->heap);
        int32_t left = (int32_t)merge.left;
        int32_t right = (int32_t)merge.right;
        int32_t after;
        if (!state->alive[left] || !state->alive[right] ||
            state->frozen[left] || state->frozen[right]) {
            continue;
        }
        if ((state->end[left] - state->start[left]) +
                    (state->end[right] - state->start[right]) !=
                merge.size ||
            state->next[left] != right) {
            continue;
        }
        if (model->has_unused && model->types[merge.piece] == TC_SP_UNUSED) {
            if (state->rev_length == NULL) {
                state->rev_mask = 15;
                state->rev_start = (size_t *)malloc(16 * sizeof(size_t));
                state->rev_length = (size_t *)calloc(16, sizeof(size_t));
                state->rev_left = (size_t *)malloc(16 * sizeof(size_t));
                if (state->rev_start == NULL || state->rev_length == NULL ||
                    state->rev_left == NULL) {
                    return TC_SP_NO_MEMORY;
                }
            }
            result = tc_sp_rev_put(state, data, state->start[left], merge.size,
                                   state->end[left] - state->start[left]);
            if (result != TC_SP_OK) {
                return result;
            }
        }
        state->end[left] = state->end[right];
        state->alive[right] = 0;
        after = state->next[right];
        state->next[left] = after;
        if (after >= 0) {
            state->prev[after] = left;
        }
        result = tc_sp_bpe_add(model, state, data, state->prev[left], left);
        if (result == TC_SP_OK) {
            result = tc_sp_bpe_add(model, state, data, left, state->next[left]);
        }
        if (result != TC_SP_OK) {
            return result;
        }
    }
    if (state->rev_count == 0) {
        int32_t index = 0;
        while (index >= 0) {
            size_t start = state->start[index];
            size_t end = state->end[index];
            int32_t id = tc_sp_lookup(model, data + start, end - start);
            if (id < 0) {
                id = model->unk_id;
                if (model->has_unused) {
                    /* types[piece_id] with Python's negative indexing. */
                    int64_t slot = id < 0 ? (int64_t)id + model->count : id;
                    if (slot < 0 || slot >= (int64_t)model->count) {
                        return TC_SP_INDEX;
                    }
                }
            } else if (model->has_unused && model->types[id] == TC_SP_UNUSED) {
                id = model->unk_id;
            }
            result = tc_sp_spans_push(out, start, end, id);
            if (result != TC_SP_OK) {
                return result;
            }
            index = state->next[index];
        }
        return TC_SP_OK;
    }
    {
        int32_t index = 0;
        while (index >= 0) {
            if (state->alive[index]) {
                result = tc_sp_resegment(model, state, data, state->start[index],
                                         state->end[index], out);
                if (result != TC_SP_OK) {
                    return result;
                }
            }
            index = state->next[index];
        }
    }
    return TC_SP_OK;
}

/* _BPEEncoder.encode: split before each metaspace run when that is safe. */
static int tc_sp_bpe_encode(const tc_sp_model *model, const uint8_t *data,
                            size_t size, tc_sp_spans *out) {
    tc_sp_bpe_state state;
    size_t start = 0;
    size_t pos;
    int found;
    int result = TC_SP_OK;

    memset(&state, 0, sizeof(state));
    if (!model->chunked) {
        result = tc_sp_bpe_segment(model, &state, data, 0, size, out);
        tc_sp_bpe_state_free(&state);
        return result;
    }
    found = tc_sp_find_space(data, 0, size, &pos);
    while (found) {
        if (pos > start) {
            result = tc_sp_bpe_segment(model, &state, data, start, pos, out);
            if (result != TC_SP_OK) {
                break;
            }
        }
        start = pos;
        /* Llama can merge consecutive metaspace characters into one piece. */
        pos += 3;
        while (pos + 2 < size && data[pos] == TC_SP_METASPACE_0 &&
               data[pos + 1] == TC_SP_METASPACE_1 &&
               data[pos + 2] == TC_SP_METASPACE_2) {
            pos += 3;
        }
        found = tc_sp_find_space(data, pos, size, &pos);
    }
    if (result == TC_SP_OK && start < size) {
        result = tc_sp_bpe_segment(model, &state, data, start, size, out);
    }
    tc_sp_bpe_state_free(&state);
    return result;
}

/* ------------------------------------------------------------------------ */
/* Unigram                                                                  */
/* ------------------------------------------------------------------------ */

/* _UnigramEncoder.encode */
static int32_t tc_sp_unigram_step(const tc_sp_unigram *trie, int32_t node,
                                  uint8_t byte) {
    if (node < 0) {
        return trie->roots[byte];
    }
    int32_t base = trie->jump_base[node];
    if (base >= 0) {
        return trie->jumps[base + byte];
    }
    uint32_t child = trie->first[node];
    uint32_t stop = trie->first[node + 1];
    while (child < stop && trie->labels[child] < byte) {
        child++;
    }
    return child == stop || trie->labels[child] != byte ? -1 : (int32_t)child;
}

static int tc_sp_unigram_encode(const tc_sp_model *model, const uint8_t *data,
                                size_t size, tc_sp_spans *out) {
    const tc_sp_unigram *trie = &model->unigram;
    const int saved = model->model_type == TC_SP_MODEL_SAVED_UNIGRAM;
    double score_stack[TC_SP_STACK_VITERBI + 1];
    int64_t start_stack[TC_SP_STACK_VITERBI + 1];
    int32_t id_stack[TC_SP_STACK_VITERBI + 1];
    double *best_score = score_stack;
    int64_t *best_start = start_stack;
    int32_t *best_id = id_stack;
    const double unk_score = trie->unk_score;
    const int32_t unk_id = model->unk_id;
    size_t starts_at = 0;
    size_t frontier = 0;
    size_t pos;
    size_t emitted;
    size_t ends_at;
    int result = TC_SP_OK;

    if (size == 0) {
        return TC_SP_OK;
    }
    if (size > TC_SP_STACK_VITERBI) {
        if (size >= SIZE_MAX / sizeof(int64_t)) {
            return TC_SP_NO_MEMORY;
        }
        best_score = malloc((size + 1) * sizeof(*best_score));
        best_start = (int64_t *)malloc((size + 1) * sizeof(int64_t));
        best_id = (int32_t *)malloc((size + 1) * sizeof(int32_t));
        if (best_score == NULL || best_start == NULL || best_id == NULL) {
            result = TC_SP_NO_MEMORY;
            goto done;
        }
    }
    for (pos = 0; pos <= size; pos++) {
        best_start[pos] = -1;
        best_score[pos] = 0.0f;
        best_id[pos] = -1;
    }
    while (starts_at < size) {
        double score_here = best_score[starts_at];
        size_t char_length;
        size_t key_pos = starts_at;
        int has_single_node = 0;
        int32_t node = -1;
        if (!saved && fabs(score_here) > TC_SP_RENORMALIZE) {
            for (pos = starts_at; pos <= frontier; pos++) {
                if (best_start[pos] >= 0) {
                    best_score[pos] = (float)(best_score[pos] - score_here);
                }
            }
            score_here = 0.0f;
        }
        char_length = tc_sp_utf8_width(data, starts_at, size);
        if (!char_length) {
            if (saved) {
                result = TC_SP_INDEX;
                goto done;
            }
            char_length = 1;
        }
        while (key_pos < size) {
            uint8_t target = data[key_pos];
            int32_t piece_id;
            node = tc_sp_unigram_step(trie, node, target);
            if (node < 0) {
                break;
            }
            piece_id = trie->terminals[node];
            key_pos++;
            if (piece_id >= 0) {
                double candidate = trie->scores[piece_id] + score_here;
                if (!saved) {
                    candidate = (float)candidate;
                }
                if (key_pos > frontier) {
                    frontier = key_pos;
                }
                if (best_start[key_pos] == -1 || candidate > best_score[key_pos]) {
                    best_score[key_pos] = candidate;
                    best_start[key_pos] = (int64_t)starts_at;
                    best_id[key_pos] = piece_id;
                }
                if (key_pos - starts_at == char_length) {
                    has_single_node = 1;
                }
            }
        }
        if (!has_single_node) {
            size_t end = starts_at + char_length;
            double candidate = unk_score + score_here;
            if (!saved) {
                candidate = (float)candidate;
            }
            if (end > frontier) {
                frontier = end;
            }
            if (best_start[end] == -1 || candidate > best_score[end]) {
                if (saved && unk_id < 0) {
                    result = TC_SP_INDEX;
                    goto done;
                }
                best_score[end] = candidate;
                best_start[end] = (int64_t)starts_at;
                best_id[end] = unk_id;
            }
        }
        starts_at += char_length;
    }
    /* Backtrack, then reverse the appended spans in place. */
    emitted = out->length;
    ends_at = size;
    while (ends_at > 0) {
        int64_t start = best_start[ends_at];
        if (start < 0 || (size_t)start >= ends_at) {
            /* Every character boundary has a best path. */
            result = TC_SP_INDEX;
            goto done;
        }
        result = tc_sp_spans_push(out, (size_t)start, ends_at, best_id[ends_at]);
        if (result != TC_SP_OK) {
            goto done;
        }
        ends_at = (size_t)start;
    }
    {
        size_t low = emitted;
        size_t high = out->length;
        while (high > low + 1) {
            tc_sp_span swap = out->items[low];
            out->items[low] = out->items[high - 1];
            out->items[high - 1] = swap;
            low++;
            high--;
        }
    }

done:
    if (best_score != score_stack) {
        free(best_score);
        free(best_start);
        free(best_id);
    }
    return result;
}

/* ------------------------------------------------------------------------ */
/* Public entry points                                                      */
/* ------------------------------------------------------------------------ */

static int tc_sp_char_encode(const tc_sp_model *model, const uint8_t *data,
                             size_t length, tc_sp_spans *out) {
    size_t pos = 0;
    while (pos < length) {
        const uint8_t *match;
        size_t width = 0;
        if (model->symbol_count) {
            width = tc_sp_user_match(model->symbols, model->symbol_start,
                                     model->symbol_length, model->symbol_by_first,
                                     data, pos, length, &match);
        }
        if (width == 0) {
            width = tc_sp_utf8_width(data, pos, length);
            if (width == 0) {
                width = 1;
            }
        }
        int32_t id = tc_sp_lookup(model, data + pos, width);
        int result = tc_sp_spans_push(out, pos, pos + width, id < 0 ? model->unk_id : id);
        if (result != TC_SP_OK) {
            return result;
        }
        pos += width;
    }
    return TC_SP_OK;
}

int tc_sp_segment(const tc_sp_model *model, const uint8_t *data,
                  size_t length, tc_sp_spans *out) {
    out->length = 0;
    if (length == 0) {
        return TC_SP_OK;
    }
    if (model->model_type == TC_SP_MODEL_BPE) {
        return tc_sp_bpe_encode(model, data, length, out);
    }
    if (model->model_type == TC_SP_MODEL_CHAR) {
        return tc_sp_char_encode(model, data, length, out);
    }
    if (model->model_type == TC_SP_MODEL_UNIGRAM ||
        model->model_type == TC_SP_MODEL_SAVED_UNIGRAM) {
        return tc_sp_unigram_encode(model, data, length, out);
    }
    return TC_SP_INDEX;
}

/* Resolve one whole unknown run. A negative result expands to byte tokens. */
static int32_t tc_sp_saved_unigram_unknown(const tc_sp_model *model,
                                            const uint8_t *data,
                                            const tc_sp_spans *spans, size_t *i,
                                            size_t start, size_t *end) {
    while (*i < spans->length && spans->items[*i].id == model->unk_id) {
        *end = spans->items[(*i)++].end;
    }
    int32_t node = -1;
    for (size_t offset = start; offset < *end; offset++) {
        node = tc_sp_unigram_step(&model->unigram, node, data[offset]);
        if (node < 0) {
            break;
        }
    }
    if (node >= 0 && model->unigram.terminals[node] >= 0) {
        return model->unigram.terminals[node];
    }
    for (size_t offset = start; offset < *end; offset++) {
        if (model->byte_ids[data[offset]] < 0) {
            return model->unk_id;
        }
    }
    return -1;
}

static int tc_sp_saved_unigram_ids(const tc_sp_model *model, const uint8_t *data,
                                    const tc_sp_spans *spans, tc_sp_ids *out) {
    size_t i = 0;
    while (i < spans->length) {
        const tc_sp_span *span = &spans->items[i++];
        int32_t id = span->id;
        if (id == model->unk_id) {
            const size_t start = span->start;
            size_t end = span->end;
            id = tc_sp_saved_unigram_unknown(model, data, spans, &i, start, &end);
            if (id < 0) {
                if (tc_sp_ids_reserve(out, end - start) != TC_SP_OK) {
                    return TC_SP_NO_MEMORY;
                }
                for (size_t offset = start; offset < end; offset++) {
                    out->ids[out->length++] = model->byte_ids[data[offset]];
                }
                continue;
            }
        }
        if (tc_sp_ids_push(out, id) != TC_SP_OK) {
            return TC_SP_NO_MEMORY;
        }
    }
    return TC_SP_OK;
}

int tc_sp_saved_unigram_align(const tc_sp_model *model, const uint8_t *data,
                              size_t length, tc_sp_spans *out) {
    tc_sp_spans spans = {0};
    int result = tc_sp_unigram_encode(model, data, length, &spans);
    size_t char_end = 0;
    size_t i = 0;
    while (result == TC_SP_OK && i < spans.length) {
        const tc_sp_span *span = &spans.items[i++];
        const size_t start = span->start;
        size_t end = span->end;
        int32_t id = span->id;
        if (id == model->unk_id) {
            id = tc_sp_saved_unigram_unknown(model, data, &spans, &i, start, &end);
        }
        size_t char_start = char_end;
        for (size_t offset = start; offset < end; offset++) {
            char_end += (data[offset] & 0xc0u) != 0x80u;
        }
        if (id >= 0) {
            result = tc_sp_spans_push(out, char_start, char_end, id);
        } else {
            /* Every byte-fallback ID keeps the whole unknown run's range. */
            for (size_t offset = start; result == TC_SP_OK && offset < end; offset++) {
                result = tc_sp_spans_push(out, char_start, char_end,
                                          model->byte_ids[data[offset]]);
            }
        }
    }
    tc_sp_spans_free(&spans);
    if (result != TC_SP_OK) {
        tc_sp_spans_free(out);
    }
    return result;
}

int tc_sp_saved_unigram_encode_merged_next(const tc_sp_model *model,
                                          const uint8_t *data, size_t length,
                                          uint8_t delimiter, tc_sp_ids *out) {
    typedef struct {
        size_t start;
        size_t length;
        size_t ids_start;
        size_t ids_count;
    } piece_cache_entry;
    enum { cache_size = 64 };
    piece_cache_entry cache[cache_size] = {{0}};
    tc_sp_spans spans = {NULL, 0, 0};
    const size_t original_length = out->length;
    int result = TC_SP_OK;

    for (size_t start = 0; start < length;) {
        /* A delimiter starts the next piece. Adjacent delimiters therefore
         * produce individual one-byte pieces before the last delimiter. */
        const uint8_t *next = memchr(data + start + 1, delimiter, length - start - 1);
        const size_t end = next == NULL ? length : (size_t)(next - data);
        const size_t piece_length = end - start;
        const size_t ids_start = out->length;
        piece_cache_entry *entry = NULL;
        /* Cache offsets into this call's input and output for short repeated
         * pieces. Output indices stay valid if its data has to grow. */
        if (piece_length <= 256) {
            const uint64_t hash = tc_sp_hash(data + start, piece_length);
            entry = &cache[(size_t)hash & (cache_size - 1)];
            if (entry->length == piece_length &&
                memcmp(data + entry->start, data + start, piece_length) == 0) {
                const size_t count = entry->ids_count;
                result = tc_sp_ids_reserve(out, count);
                if (result != TC_SP_OK) {
                    break;
                }
                memcpy(out->ids + out->length, out->ids + entry->ids_start,
                       count * sizeof(*out->ids));
                out->length += count;
                start = end;
                continue;
            }
        }
        spans.length = 0;
        result = tc_sp_unigram_encode(model, data + start, piece_length, &spans);
        if (result == TC_SP_OK) {
            result = tc_sp_saved_unigram_ids(model, data + start, &spans, out);
        }
        if (result != TC_SP_OK) {
            break;
        }
        if (entry != NULL && out->length > ids_start) {
            *entry = (piece_cache_entry){
                start, piece_length, ids_start, out->length - ids_start};
        }
        start = end;
    }
    if (result != TC_SP_OK) {
        out->length = original_length;
    }
    tc_sp_spans_free(&spans);
    return result;
}

/* _Vocab.encode_ids over the segmented pieces. */
int tc_sp_encode_ids(const tc_sp_model *model, const uint8_t *data,
                     size_t length, tc_sp_ids *out) {
    tc_sp_spans spans = {NULL, 0, 0};
    const int32_t unk_id = model->unk_id;
    const int byte_fallback = (model->flags & TC_SP_BYTE_FALLBACK) != 0;
    int previous_unknown = 0;
    size_t i;
    int result = tc_sp_segment(model, data, length, &spans);
    if (result != TC_SP_OK) {
        tc_sp_spans_free(&spans);
        return result;
    }
    if (model->model_type == TC_SP_MODEL_SAVED_UNIGRAM) {
        result = tc_sp_saved_unigram_ids(model, data, &spans, out);
        tc_sp_spans_free(&spans);
        return result;
    }
    result = tc_sp_ids_reserve(out, spans.length);
    for (i = 0; result == TC_SP_OK && i < spans.length; i++) {
        const tc_sp_span *span = &spans.items[i];
        if (span->id != unk_id) {
            result = tc_sp_ids_push(out, span->id);
        } else if (byte_fallback) {
            size_t j;
            result = tc_sp_ids_reserve(out, span->end - span->start);
            for (j = span->start; result == TC_SP_OK && j < span->end; j++) {
                out->ids[out->length++] = model->byte_ids[data[j]];
            }
        } else if (!previous_unknown) {
            result = tc_sp_ids_push(out, unk_id);
        }
        previous_unknown = span->id == unk_id;
    }
    tc_sp_spans_free(&spans);
    return result;
}

/* _Vocab.decode_ids(ids, None, None) */
int tc_sp_decode(const tc_sp_model *model, const int64_t *ids, size_t size,
                 tc_sp_bytes *out) {
    const int strip_bos = (model->flags & (TC_SP_DECODE_ADD_DUMMY_PREFIX |
                                           TC_SP_DECODE_REMOVE_EXTRA_WHITESPACES)) != 0;
    const int remove_extra =
        (model->flags & TC_SP_DECODE_REMOVE_EXTRA_WHITESPACES) != 0;
    const int64_t vocab_size = (int64_t)model->count;
    int is_bos_ws = 1;
    size_t index = 0;
    int result = TC_SP_OK;
    /* A BYTE run is at least one piece, but initialize so the append below
     * never reads an indeterminate pointer even if that ever changes. */
    uint8_t byte_stack[256] = {0};

    out->length = 0;
    /* Python raises at the first id it cannot index; check them all up front
     * so a failure never leaves partial output. */
    for (index = 0; index < size; index++) {
        if (ids[index] < 0 || ids[index] >= vocab_size) {
            return TC_SP_INVALID_ID;
        }
    }
    index = 0;
    while (index < size) {
        uint32_t id = (uint32_t)ids[index];
        uint8_t type = model->types[id];
        if (type == TC_SP_BYTE) {
            size_t end = index;
            size_t used = 0;
            uint8_t *bytes = byte_stack;
            size_t capacity = sizeof(byte_stack);
            while (end < size && model->types[ids[end]] == TC_SP_BYTE) {
                int16_t value = model->byte_value[ids[end]];
                if (value < 0) {
                    if (bytes != byte_stack) {
                        free(bytes);
                    }
                    return TC_SP_UNSUPPORTED;
                }
                if (used == capacity) {
                    uint8_t *grown;
                    capacity *= 2;
                    if (bytes == byte_stack) {
                        grown = (uint8_t *)malloc(capacity);
                        if (grown != NULL) {
                            memcpy(grown, byte_stack, used);
                        }
                    } else {
                        grown = (uint8_t *)realloc(bytes, capacity);
                    }
                    if (grown == NULL) {
                        if (bytes != byte_stack) {
                            free(bytes);
                        }
                        return TC_SP_NO_MEMORY;
                    }
                    bytes = grown;
                }
                bytes[used++] = (uint8_t)value;
                end++;
            }
            result = tc_sp_append_bytes_replace(out, bytes, used);
            if (bytes != byte_stack) {
                free(bytes);
            }
            if (result != TC_SP_OK) {
                return result;
            }
            is_bos_ws = 0;
            index = end;
            continue;
        }
        index++;
        if (type == TC_SP_CONTROL) {
            continue;
        }
        if (type == TC_SP_UNKNOWN) {
            size_t length;
            const uint8_t *piece = tc_sp_piece(model, id, &length);
            const uint8_t *surface = piece;
            size_t surface_length = length;
            if ((int32_t)id == model->unk_id) {
                surface = model->unk_surface;
                surface_length = model->unk_surface_length;
            }
            result = tc_sp_bytes_append(out, surface, surface_length);
            if (result != TC_SP_OK) {
                return result;
            }
            if (is_bos_ws &&
                (surface_length ||
                 (strip_bos && !remove_extra && model->metaspace_start[id]))) {
                is_bos_ws = 0;
            }
            continue;
        }
        {
            const uint8_t *surface = model->decoded + model->decoded_offsets[id];
            size_t surface_length =
                model->decoded_offsets[id + 1] - model->decoded_offsets[id];
            if (is_bos_ws && strip_bos && model->metaspace_start[id]) {
                surface++;
                surface_length--;
            }
            result = tc_sp_bytes_append(out, surface, surface_length);
            if (result != TC_SP_OK) {
                return result;
            }
            is_bos_ws = is_bos_ws && remove_extra && surface_length == 0;
        }
    }
    return TC_SP_OK;
}
