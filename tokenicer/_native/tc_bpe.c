/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Byte-pair-merge encoder.
 *
 * The vocabulary is an immutable open-addressed table of byte spans.  A piece
 * is merged with a binary min-heap over adjacent spans, the same merge order
 * the reference BPE encoders use, without any Python object access.
 */

#include "tc_bpe.h"
#include "tc_encoder.h"
#include "tc_regex.h"
#include "tc_unicode.h"

#include <stdlib.h>
#include <string.h>

#define TC_SLOT_EMPTY 0u
#define TC_NO_NODE (-1)
#define TC_NO_RANK 0xffffffffu
#define TC_NO_INDEX 0xffffffffu

#if defined(_MSC_VER)
#define TC_THREAD_LOCAL __declspec(thread)
#else
#define TC_THREAD_LOCAL _Thread_local
#endif

static TC_THREAD_LOCAL uint8_t tc_missing_span[TC_MAX_MISSING_SPAN];
static TC_THREAD_LOCAL size_t tc_missing_length;

void tc_bpe_set_missing(const uint8_t *data, size_t length) {
    if (length > sizeof(tc_missing_span)) {
        length = sizeof(tc_missing_span);
    }
    memcpy(tc_missing_span, data, length);
    tc_missing_length = length;
}

const uint8_t *tc_bpe_last_missing(size_t *length) {
    if (length != NULL) {
        *length = tc_missing_length;
    }
    return tc_missing_span;
}

struct tc_bpe {
    uint32_t *slots;   /* ranked index + 1, zero means empty */
    uint32_t *offsets; /* count + 1 */
    uint8_t *blob;
    uint32_t *ranks;
    uint32_t *token_ids;
    uint32_t single[256];
    uint32_t pair[65536];
    uint32_t count;
    uint32_t ranked_count;
    uint32_t mask;
    size_t blob_len;
    uint32_t max_span;
    uint32_t *exact_slots; /* exact-only index + 1 */
    uint32_t exact_mask;
    uint32_t exact_max_span;
};

static uint64_t tc_hash(const uint8_t *data, size_t length) {
    uint64_t hash = 0xcbf29ce484222325ull;
    while (length >= 8) {
        uint64_t word;
        memcpy(&word, data, sizeof(word));
        hash ^= word;
        hash *= 0x100000001b3ull;
        hash ^= hash >> 29;
        data += 8;
        length -= 8;
    }
    if (length) {
        uint64_t word = 0;
        memcpy(&word, data, length);
        hash ^= word;
        /* Mix short keys with shared prefixes into the low table index bits. */
        hash *= 0x9e3779b185ebca87ull;
        hash ^= hash >> 32;
    }
    return hash;
}

static int tc_span_equal(const tc_bpe *table, uint32_t index,
                         const uint8_t *key, size_t length) {
    uint32_t begin = table->offsets[index];
    uint32_t end = table->offsets[index + 1];
    return (size_t)(end - begin) == length &&
           memcmp(table->blob + begin, key, length) == 0;
}

tc_bpe *tc_bpe_create(const uint8_t *blob, size_t blob_len,
                      const uint32_t *offsets, uint32_t count,
                      const uint32_t *ranks, const uint32_t *token_ids,
                      uint32_t ranked_count) {
    tc_bpe *table;
    uint32_t capacity, exact_capacity = 0;
    uint32_t i;

    if (count == 0 || ranked_count > count || offsets == NULL || ranks == NULL || token_ids == NULL) {
        return NULL;
    }
    if (blob_len && blob == NULL) {
        return NULL;
    }
    if (offsets[0] != 0 || offsets[count] != blob_len) {
        return NULL;
    }
    if (blob_len > (size_t)-1 - 8) {
        return NULL;
    }
    for (i = 0; i < count; i++) {
        if (offsets[i] > offsets[i + 1]) {
            return NULL;
        }
    }
    /* Keep 2u * count and count + 1 from overflowing. */
    if (count > 0x3fffffffu) {
        return NULL;
    }

    capacity = 16;
    while (capacity < 2u * ranked_count) {
        if (capacity > 0x40000000u) {
            return NULL;
        }
        capacity <<= 1;
    }

    if (ranked_count < count) {
        exact_capacity = 16;
        while (exact_capacity < 2u * (count - ranked_count)) {
            exact_capacity <<= 1;
        }
    }

    table = (tc_bpe *)calloc(1, sizeof(*table));
    if (table == NULL) {
        return NULL;
    }
    table->count = count;
    table->ranked_count = ranked_count;
    table->mask = capacity - 1;
    table->blob_len = blob_len;
    table->slots = (uint32_t *)calloc(capacity, sizeof(uint32_t));
    if (exact_capacity) {
        table->exact_slots = (uint32_t *)calloc(exact_capacity, sizeof(uint32_t));
        table->exact_mask = exact_capacity - 1;
    }
    table->offsets = (uint32_t *)malloc((size_t)(count + 1) * sizeof(uint32_t));
    table->ranks = (uint32_t *)malloc((size_t)count * sizeof(uint32_t));
    table->token_ids = (uint32_t *)malloc((size_t)count * sizeof(uint32_t));
    /*
     * Eight bytes of zero padding let the decoder read a fixed 64-bit word
     * for the common one- to eight-byte token without a length-dependent copy.
     */
    table->blob = (uint8_t *)calloc(blob_len + 8, 1);
    if (table->slots == NULL || (exact_capacity && table->exact_slots == NULL) ||
        table->offsets == NULL ||
        table->ranks == NULL || table->token_ids == NULL ||
        table->blob == NULL) {
        tc_bpe_free(table);
        return NULL;
    }
    memcpy(table->offsets, offsets, (size_t)(count + 1) * sizeof(uint32_t));
    memcpy(table->ranks, ranks, (size_t)count * sizeof(uint32_t));
    memcpy(table->token_ids, token_ids, (size_t)count * sizeof(uint32_t));
    if (blob_len) {
        memcpy(table->blob, blob, blob_len);
    }
    memset(table->single, 0xff, sizeof(table->single));
    memset(table->pair, 0xff, sizeof(table->pair));

    for (i = 0; i < count; i++) {
        uint32_t begin = table->offsets[i];
        uint32_t end = table->offsets[i + 1];
        uint32_t span = end - begin;
        const uint8_t *key = table->blob + begin;
        int ranked = i < ranked_count;
        uint32_t *slots = ranked ? table->slots : table->exact_slots;
        uint32_t mask = ranked ? table->mask : table->exact_mask;
        uint32_t slot = (uint32_t)tc_hash(key, span) & mask;
        uint32_t previous;

        while ((previous = slots[slot]) != TC_SLOT_EMPTY &&
               !tc_span_equal(table, previous - 1, key, span)) {
            slot = (slot + 1) & mask;
        }
        if (previous != TC_SLOT_EMPTY) {
            uint32_t index = previous - 1;
            if (ranked && ranks[index] != ranks[i]
                    ? ranks[index] < ranks[i] : token_ids[index] <= token_ids[i]) {
                continue;
            }
        }
        slots[slot] = i + 1;
        if (!ranked) {
            if (span > table->exact_max_span) {
                table->exact_max_span = span;
            }
            continue;
        }
        if (span > table->max_span) {
            table->max_span = span;
        }
        if (span == 1) {
            table->single[table->blob[begin]] = i;
        } else if (span == 2) {
            uint32_t key = ((uint32_t)table->blob[begin] << 8) |
                           table->blob[begin + 1];
            table->pair[key] = i;
        }
    }
    return table;
}

void tc_bpe_free(tc_bpe *table) {
    if (table == NULL) {
        return;
    }
    free(table->slots);
    free(table->exact_slots);
    free(table->offsets);
    free(table->ranks);
    free(table->token_ids);
    free(table->blob);
    free(table);
}

size_t tc_bpe_max_span(const tc_bpe *table) {
    return table->max_span > table->exact_max_span
               ? table->max_span : table->exact_max_span;
}

const uint8_t *tc_bpe_blob(const tc_bpe *table) {
    return table == NULL ? NULL : table->blob;
}

static int tc_bpe_find(const tc_bpe *table, const uint8_t *key, size_t length,
                       uint32_t *index_out) {
    uint64_t hash;
    uint32_t slot;

    if (table == NULL || key == NULL || index_out == NULL ||
        length > table->max_span) {
        return 0;
    }
    hash = tc_hash(key, length);
    slot = (uint32_t)hash & table->mask;
    for (;;) {
        uint32_t stored = table->slots[slot];
        if (stored == TC_SLOT_EMPTY) {
            return 0;
        }
        if (tc_span_equal(table, stored - 1, key, length)) {
            *index_out = stored - 1;
            return 1;
        }
        slot = (slot + 1) & table->mask;
    }
}

static inline int tc_bpe_find_exact_only(const tc_bpe *table, const uint8_t *key,
                                        size_t length, uint32_t *index_out) {
    if (table->exact_slots == NULL || length > table->exact_max_span) {
        return 0;
    }
    uint32_t slot = (uint32_t)tc_hash(key, length) & table->exact_mask;
    for (;;) {
        uint32_t stored = table->exact_slots[slot];
        if (stored == TC_SLOT_EMPTY) {
            return 0;
        }
        if (tc_span_equal(table, stored - 1, key, length)) {
            *index_out = stored - 1;
            return 1;
        }
        slot = (slot + 1) & table->exact_mask;
    }
}

int tc_bpe_lookup(const tc_bpe *table, const uint8_t *key, size_t length,
                  uint32_t *rank_out) {
    uint32_t index;

    if (!tc_bpe_find(table, key, length, &index)) {
        return 0;
    }
    *rank_out = table->ranks[index];
    return 1;
}

static inline int tc_rank_span(const tc_bpe *table, const uint8_t *key,
                               size_t length, uint32_t *index_out) {
    uint32_t index;

    if (length == 1) {
        index = table->single[key[0]];
        if (index == TC_NO_INDEX) {
            return 0;
        }
        *index_out = index;
        return 1;
    }
    if (length == 2) {
        index = table->pair[((uint32_t)key[0] << 8) | key[1]];
        if (index == TC_NO_INDEX) {
            return 0;
        }
        *index_out = index;
        return 1;
    }
    return tc_bpe_find(table, key, length, index_out);
}

static int tc_bpe_matches_split(const tc_bpe *table, const uint8_t *piece,
                                size_t length, uint8_t split) {
    uint16_t offsets[257];
    uint32_t index;
    size_t count = length;

    if (!tc_rank_span(table, piece, split, &index) ||
        !tc_rank_span(table, piece + split, length - split, &index)) {
        return 0;
    }
    for (size_t i = 0; i <= length; i++) {
        offsets[i] = (uint16_t)i;
    }
    while (count > 2) {
        uint64_t best_rank = (uint64_t)UINT32_MAX + 1;
        size_t best = 0;
        for (size_t i = 0; i + 1 < count; i++) {
            if (tc_rank_span(table, piece + offsets[i],
                             offsets[i + 2] - offsets[i], &index) &&
                table->ranks[index] < best_rank) {
                best_rank = table->ranks[index];
                best = i;
            }
        }
        /* Merges only join spans. A lost split can never be restored. */
        if (best_rank > UINT32_MAX ||
            (offsets[best] < split && offsets[best + 2] > split)) {
            return 0;
        }
        count--;
        memmove(offsets + best + 1, offsets + best + 2,
                (count - best) * sizeof(*offsets));
    }
    return offsets[1] == split;
}

int tc_bpe_validate_splits(const tc_bpe *table, const uint8_t *splits,
                           size_t count) {
    if (table == NULL || count != table->ranked_count ||
        (count != 0 && splits == NULL)) {
        return -1;
    }
    for (size_t i = 0; i < count; i++) {
        uint32_t begin = table->offsets[i];
        uint32_t length = table->offsets[i + 1] - begin;
        uint8_t split = splits[i];
        if (length == 1 && split == 0) {
            continue;
        }
        if (length > 256 || split == 0 || split >= length) {
            return -1;
        }
        if (!tc_bpe_matches_split(table, table->blob + begin, length, split)) {
            return 0;
        }
    }
    return 1;
}

int tc_bpe_lookup_id(const tc_bpe *table, const uint8_t *key, size_t length,
                     uint32_t *id) {
    uint32_t index;
    if (length == 0 || length > 0x3fffffffu ||
        !tc_rank_span(table, key, length, &index)) {
        return 0;
    }
    *id = table->token_ids[index];
    return 1;
}

int tc_bpe_lookup_exact_only_id(const tc_bpe *table, const uint8_t *key,
                               size_t length, uint32_t *id) {
    uint32_t index, ranked;
    if (length == 0 ||
        !tc_bpe_find_exact_only(table, key, length, &index) ||
        tc_rank_span(table, key, length, &ranked)) {
        return 0;
    }
    *id = table->token_ids[index];
    return 1;
}

/*
 * Short pieces dominate real text.  A direct minimum scan avoids the heap and
 * its version bookkeeping; at these lengths it is both simpler and faster.
 */
static int tc_bpe_encode_short(const tc_bpe *table, const uint8_t *piece,
                               size_t length, uint32_t *out,
                               size_t *out_len) {
    uint32_t starts[16];
    uint32_t ends[16];
    size_t count = length;
    size_t i;

    if (length > 16) {
        return -1;
    }
    for (i = 0; i < length; i++) {
        starts[i] = (uint32_t)i;
        ends[i] = (uint32_t)(i + 1);
    }
    for (;;) {
        uint64_t best = (uint64_t)UINT32_MAX + 1;
        size_t best_index = (size_t)-1;
        for (i = 0; i + 1 < count; i++) {
            uint32_t index;
            if (tc_rank_span(table, piece + starts[i],
                             (size_t)(ends[i + 1] - starts[i]), &index) &&
                table->ranks[index] < best) {
                best = table->ranks[index];
                best_index = i;
            }
        }
        if (best_index == (size_t)-1) {
            break;
        }
        ends[best_index] = ends[best_index + 1];
        if (best_index + 2 < count) {
            memmove(&starts[best_index + 1], &starts[best_index + 2],
                    (count - best_index - 2) * sizeof(uint32_t));
            memmove(&ends[best_index + 1], &ends[best_index + 2],
                    (count - best_index - 2) * sizeof(uint32_t));
        }
        count--;
    }
    for (i = 0; i < count; i++) {
        uint32_t index;
        if (!tc_rank_span(table, piece + starts[i],
                          (size_t)(ends[i] - starts[i]), &index)) {
            tc_bpe_set_missing(piece + starts[i], (size_t)(ends[i] - starts[i]));
            return -2;
        }
        out[i] = table->token_ids[index];
    }
    *out_len = count;
    return 0;
}

typedef struct {
    int32_t prev;
    int32_t next;
    uint32_t start;
    uint32_t end;
    uint32_t version;
    uint32_t index;
    uint32_t pair_rank;
} tc_node;

typedef struct {
    uint32_t rank;
    int32_t node;
    uint32_t version;
} tc_heap_entry;

typedef struct {
    tc_heap_entry *items;
    size_t size;
    size_t capacity;
} tc_heap;

static void tc_heap_push(tc_heap *heap, uint32_t rank, int32_t node,
                         uint32_t version) {
    size_t index;
    tc_heap_entry entry;

    if (heap->size >= heap->capacity) {
        return; /* Caller sized the heap for the worst case. */
    }
    entry.rank = rank;
    entry.node = node;
    entry.version = version;
    index = heap->size++;
    while (index > 0) {
        size_t parent = (index - 1) / 2;
        tc_heap_entry *slot = &heap->items[parent];
        if (slot->rank < entry.rank ||
            (slot->rank == entry.rank && slot->node <= entry.node)) {
            break;
        }
        heap->items[index] = *slot;
        index = parent;
    }
    heap->items[index] = entry;
}

static tc_heap_entry tc_heap_pop(tc_heap *heap) {
    tc_heap_entry top = heap->items[0];
    tc_heap_entry last = heap->items[--heap->size];
    size_t index = 0;

    while (index * 2 + 1 < heap->size) {
        size_t child = index * 2 + 1;
        if (child + 1 < heap->size) {
            tc_heap_entry *left = &heap->items[child];
            tc_heap_entry *right = &heap->items[child + 1];
            if (right->rank < left->rank ||
                (right->rank == left->rank && right->node < left->node)) {
                child++;
            }
        }
        if (heap->items[child].rank > last.rank ||
            (heap->items[child].rank == last.rank &&
             heap->items[child].node >= last.node)) {
            break;
        }
        heap->items[index] = heap->items[child];
        index = child;
    }
    if (heap->size) {
        heap->items[index] = last;
    }
    return top;
}

int tc_bpe_encode(const tc_bpe *table, const uint8_t *piece, size_t length,
                  uint32_t *out, size_t out_cap, size_t *out_len) {
    tc_node stack_nodes[64];
    tc_heap_entry stack_entries[3 * 64 + 8];
    tc_node *nodes = stack_nodes;
    tc_heap_entry *entries = stack_entries;
    tc_heap heap;
    size_t i;
    size_t written;
    size_t first_pair = 0;
    uint32_t exact;
    int allocated = 0;

    if (table == NULL || out_len == NULL || (length && piece == NULL)) {
        return -1;
    }
    *out_len = 0;
    if (length == 0) {
        return 0;
    }
    if (length > 0x3fffffffu || out_cap < length || out == NULL) {
        return -1;
    }
    if (length > (SIZE_MAX / sizeof(tc_heap_entry) - 8) / 3) {
        return -1;
    }
    if (length == 1) {
        uint32_t index;
        if (!tc_rank_span(table, piece, 1, &index)) {
            tc_bpe_set_missing(piece, 1);
            return -2;
        }
        out[0] = table->token_ids[index];
        *out_len = 1;
        return 0;
    }
    /* In rank-based BPE, a vocabulary hit for the entire piece wins. */
    if (length > 2 && tc_bpe_find(table, piece, length, &exact)) {
        out[0] = table->token_ids[exact];
        *out_len = 1;
        return 0;
    }
    if (length <= 4) {
        return tc_bpe_encode_short(table, piece, length, out, out_len);
    }
    if (length > 64) {
        /* No merge can start if none of the adjacent byte pairs is ranked. */
        while (first_pair + 1 < length &&
               table->pair[((uint32_t)piece[first_pair] << 8) |
                           piece[first_pair + 1]] == TC_NO_INDEX) {
            first_pair++;
        }
        if (first_pair + 1 == length) {
            for (i = 0; i < length; i++) {
                uint32_t index = table->single[piece[i]];
                if (index == TC_NO_INDEX) {
                    tc_bpe_set_missing(piece + i, 1);
                    return -2;
                }
                out[i] = table->token_ids[index];
            }
            *out_len = length;
            return 0;
        }

        nodes = (tc_node *)malloc(length * sizeof(tc_node));
        entries =
            (tc_heap_entry *)malloc((3 * length + 8) * sizeof(tc_heap_entry));
        if (nodes == NULL || entries == NULL) {
            free(nodes);
            free(entries);
            return -1;
        }
        allocated = 1;
    }

    for (i = 0; i < length; i++) {
        uint32_t index = TC_NO_INDEX;
        nodes[i].prev = (i == 0) ? TC_NO_NODE : (int32_t)(i - 1);
        nodes[i].next = (i + 1 == length) ? TC_NO_NODE : (int32_t)(i + 1);
        nodes[i].start = (uint32_t)i;
        nodes[i].end = (uint32_t)(i + 1);
        nodes[i].version = 0;
        nodes[i].pair_rank = TC_NO_RANK;
        (void)tc_rank_span(table, piece + i, 1, &index);
        nodes[i].index = index;
    }

    heap.items = entries;
    heap.size = 0;
    heap.capacity = 3 * length + 8;
    for (i = first_pair; i + 1 < length; i++) {
        uint32_t index;
        if (tc_rank_span(table, piece + i, 2, &index)) {
            uint32_t rank = table->ranks[index];
            nodes[i].pair_rank = rank;
            tc_heap_push(&heap, rank, (int32_t)i, 0);
        }
    }

    while (heap.size) {
        tc_heap_entry entry = tc_heap_pop(&heap);
        tc_node *left;
        int32_t right_index;
        tc_node *right;
        uint32_t pair_index;

        if (entry.node < 0 || (size_t)entry.node >= length) {
            continue;
        }
        left = &nodes[entry.node];
        if (left->version != entry.version || left->next == TC_NO_NODE ||
            left->pair_rank != entry.rank) {
            continue;
        }
        right_index = left->next;
        right = &nodes[right_index];
        if (!tc_rank_span(table, piece + left->start,
                          (size_t)(right->end - left->start), &pair_index) ||
            table->ranks[pair_index] != entry.rank) {
            continue;
        }

        left->end = right->end;
        left->next = right->next;
        if (left->next != TC_NO_NODE) {
            nodes[left->next].prev = entry.node;
        }
        right->next = TC_NO_NODE;
        right->prev = TC_NO_NODE;
        left->version++;
        left->index = pair_index;
        left->pair_rank = TC_NO_RANK;

        if (left->prev != TC_NO_NODE) {
            tc_node *prev = &nodes[left->prev];
            uint32_t index;
            if (tc_rank_span(table, piece + prev->start,
                             (size_t)(left->end - prev->start), &index)) {
                uint32_t rank = table->ranks[index];
                prev->pair_rank = rank;
                tc_heap_push(&heap, rank, left->prev, prev->version);
            }
        }
        if (left->next != TC_NO_NODE) {
            tc_node *next = &nodes[left->next];
            uint32_t index;
            if (tc_rank_span(table, piece + left->start,
                             (size_t)(next->end - left->start), &index)) {
                uint32_t rank = table->ranks[index];
                left->pair_rank = rank;
                tc_heap_push(&heap, rank, entry.node, left->version);
            }
        }
    }

    written = 0;
    {
        int32_t cursor = 0;
        while (cursor != TC_NO_NODE) {
            tc_node *node = &nodes[cursor];
            if (node->index == TC_NO_INDEX) {
                tc_bpe_set_missing(piece + node->start,
                               (size_t)(node->end - node->start));
                if (allocated) {
                    free(nodes);
                    free(entries);
                }
                return -2;
            }
            out[written++] = table->token_ids[node->index];
            cursor = node->next;
        }
    }
    if (allocated) {
        free(nodes);
        free(entries);
    }
    *out_len = written;
    return 0;
}

int tc_bpe_encode_trivial(const tc_bpe *table, const uint8_t *piece,
                          size_t length, uint32_t *out, size_t out_cap,
                          size_t *out_len) {
    uint32_t index;

    if (table == NULL || out == NULL || out_len == NULL || piece == NULL) {
        return 0;
    }
    if (length == 1) {
        if (out_cap < 1) {
            return 0;
        }
        index = table->single[piece[0]];
        if (index == TC_NO_INDEX) {
            return 0;
        }
        out[0] = table->token_ids[index];
        *out_len = 1;
        return 1;
    }
    if (length == 2) {
        if (out_cap < 2) {
            return 0;
        }
        index = table->pair[((uint32_t)piece[0] << 8) | piece[1]];
        if (index != TC_NO_INDEX) {
            out[0] = table->token_ids[index];
            *out_len = 1;
            return 1;
        }
        index = table->single[piece[0]];
        if (index == TC_NO_INDEX) {
            return 0;
        }
        out[0] = table->token_ids[index];
        index = table->single[piece[1]];
        if (index == TC_NO_INDEX) {
            return 0;
        }
        out[1] = table->token_ids[index];
        *out_len = 2;
        return 1;
    }
    return 0;
}

struct tokenicer_pair_bpe {
    uint32_t *merges;
    uint32_t *slots;
    size_t mask;
    tc_regex *regex;
    uint32_t ascii[128][2];
    uint32_t *character_symbols;
    uint32_t character_count;
    uint32_t *output_ids;
};

static size_t tc_pair_slot(const tokenicer_pair_bpe *table, uint32_t left,
                           uint32_t right) {
    uint64_t key = ((uint64_t)left << 32) | right;
    size_t slot;
    key ^= key >> 33;
    key *= UINT64_C(0xff51afd7ed558ccd);
    key ^= key >> 33;
    key *= UINT64_C(0xc4ceb9fe1a85ec53);
    key ^= key >> 33;
    slot = (size_t)key & table->mask;
    while (table->slots[slot]) {
        const uint32_t *pair = &table->merges[3 * (size_t)(table->slots[slot] - 1)];
        if (pair[0] == left && pair[1] == right) {
            break;
        }
        slot = (slot + 1) & table->mask;
    }
    return slot;
}

void tc_pair_bpe_destroy(tokenicer_pair_bpe *table) {
    if (table != NULL) {
        free(table->merges);
        free(table->slots);
        tc_regex_free(table->regex);
        free(table->character_symbols);
        free(table->output_ids);
        free(table);
    }
}

static int tc_pair_bpe_text_init(tokenicer_pair_bpe *table,
                                 const tokenicer_pair_bpe_text_spec *spec) {
    uint32_t i;
    uint32_t previous = 0;
    if (spec->struct_size < sizeof(*spec) || spec->pattern == NULL ||
        spec->symbol_count == 0 || spec->output_ids == NULL ||
        (spec->character_count && spec->character_symbols == NULL) ||
        spec->character_count > 0x110000 ||
        (size_t)spec->symbol_count > SIZE_MAX / (2 * sizeof(uint32_t))) {
        return -1;
    }
    for (i = 0; i < spec->character_count; i++) {
        const uint32_t *entry = &spec->character_symbols[3 * (size_t)i];
        if ((i && entry[0] <= previous) || entry[0] > 0x10ffff ||
            (entry[0] >= 0xd800 && entry[0] <= 0xdfff) ||
            entry[1] >= spec->symbol_count || entry[2] >= spec->symbol_count) {
            return -1;
        }
        if (entry[0] < 128) {
            table->ascii[entry[0]][0] = entry[1];
            table->ascii[entry[0]][1] = entry[2];
        }
        previous = entry[0];
    }
    table->character_count = spec->character_count;
    if (spec->character_count) {
        size_t size = 3 * (size_t)spec->character_count * sizeof(uint32_t);
        table->character_symbols = malloc(size);
        if (table->character_symbols == NULL) {
            return -1;
        }
        memcpy(table->character_symbols, spec->character_symbols, size);
    }
    {
        size_t size = 2 * (size_t)spec->symbol_count * sizeof(uint32_t);
        table->output_ids = malloc(size);
        if (table->output_ids == NULL) {
            return -1;
        }
        memcpy(table->output_ids, spec->output_ids, size);
    }
    table->regex = tc_regex_create(spec->pattern, spec->pattern_length, NULL, 0);
    return table->regex == NULL ? -1 : 0;
}

tokenicer_pair_bpe *tc_pair_bpe_create(
    const uint32_t *merges, uint32_t count,
    const tokenicer_pair_bpe_text_spec *text_spec) {
    tokenicer_pair_bpe *table;
    size_t capacity = 1;
    uint32_t rank;

    if (count && (merges == NULL || (size_t)count > SIZE_MAX / (3 * sizeof(uint32_t)))) {
        return NULL;
    }
    while (capacity / 2 < count) {
        capacity *= 2;
    }
    table = calloc(1, sizeof(*table));
    if (table == NULL) {
        return NULL;
    }
    table->slots = calloc(capacity, sizeof(*table->slots));
    table->mask = capacity - 1;
    if (count) {
        table->merges = malloc(3 * (size_t)count * sizeof(*table->merges));
    }
    if (table->slots == NULL || (count && table->merges == NULL)) {
        tc_pair_bpe_destroy(table);
        return NULL;
    }
    if (count) {
        memcpy(table->merges, merges, 3 * (size_t)count * sizeof(*merges));
    }
    for (rank = 0; rank < count; rank++) {
        const uint32_t *pair = &table->merges[3 * (size_t)rank];
        size_t slot = tc_pair_slot(table, pair[0], pair[1]);
        if (table->slots[slot] != 0 ||
            (text_spec != NULL && (text_spec->struct_size < sizeof(*text_spec) ||
             pair[0] >= text_spec->symbol_count || pair[1] >= text_spec->symbol_count ||
             pair[2] >= text_spec->symbol_count))) {
            tc_pair_bpe_destroy(table);
            return NULL;
        }
        table->slots[slot] = rank + 1;
    }
    if (text_spec != NULL && tc_pair_bpe_text_init(table, text_spec) != 0) {
        tc_pair_bpe_destroy(table);
        return NULL;
    }
    return table;
}

static void tc_pair_schedule(const tokenicer_pair_bpe *table, tc_heap *heap,
                             tc_node *nodes, int32_t index) {
    tc_node *left;
    size_t slot;
    if (index == TC_NO_NODE) {
        return;
    }
    left = &nodes[index];
    if (left->next == TC_NO_NODE) {
        return;
    }
    slot = tc_pair_slot(table, left->index, nodes[left->next].index);
    if (table->slots[slot] != 0) {
        tc_heap_push(heap, table->slots[slot] - 1, index, left->version);
    }
}

int tc_pair_bpe_segment(const tokenicer_pair_bpe *table, uint32_t *symbols,
                        size_t count, size_t *out_count) {
    tc_node stack_nodes[64];
    int32_t stack_changed[64];
    tc_heap_entry stack_entries[3 * 64];
    tc_node *nodes = stack_nodes;
    int32_t *changed = stack_changed;
    tc_heap_entry *entries = stack_entries;
    tc_heap heap;
    size_t i;
    size_t written = 0;
    int32_t cursor;

    if (table == NULL || out_count == NULL || (count && symbols == NULL) ||
        count > INT32_MAX || count > SIZE_MAX / (3 * sizeof(*entries)) ||
        count > SIZE_MAX / sizeof(*nodes)) {
        return -1;
    }
    if (count < 2 || table->merges == NULL) {
        *out_count = count;
        return 0;
    }
    if (count > 64) {
        nodes = malloc(count * sizeof(*nodes));
        changed = malloc(count * sizeof(*changed));
        entries = malloc(3 * count * sizeof(*entries));
        if (nodes == NULL || changed == NULL || entries == NULL) {
            free(nodes);
            free(changed);
            free(entries);
            return -1;
        }
    }
    for (i = 0; i < count; i++) {
        nodes[i].prev = i ? (int32_t)(i - 1) : TC_NO_NODE;
        nodes[i].next = i + 1 < count ? (int32_t)(i + 1) : TC_NO_NODE;
        nodes[i].index = symbols[i];
        nodes[i].version = 0;
    }
    heap = (tc_heap){entries, 0, 3 * count};
    for (i = 0; i + 1 < count; i++) {
        tc_pair_schedule(table, &heap, nodes, (int32_t)i);
    }
    while (heap.size) {
        const uint32_t rank = heap.items[0].rank;
        const uint32_t *pair = &table->merges[3 * (size_t)rank];
        size_t changed_count = 0;
        /*
         * Merge every existing occurrence of this pair left-to-right before
         * scheduling any new pairs, even if a new pair has a better rank.
         */
        do {
            tc_heap_entry entry = tc_heap_pop(&heap);
            tc_node *left = &nodes[entry.node];
            tc_node *right;
            if (entry.version != left->version || left->next == TC_NO_NODE ||
                left->index != pair[0] || nodes[left->next].index != pair[1]) {
                continue;
            }
            right = &nodes[left->next];
            left->index = pair[2];
            left->version++;
            right->version++;
            left->next = right->next;
            if (left->next != TC_NO_NODE) {
                nodes[left->next].prev = entry.node;
            }
            right->next = TC_NO_NODE;
            if (left->prev != TC_NO_NODE) {
                nodes[left->prev].version++;
            }
            changed[changed_count++] = entry.node;
        } while (heap.size && heap.items[0].rank == rank);
        for (i = 0; i < changed_count; i++) {
            cursor = changed[i];
            if (i == 0 || nodes[changed[i - 1]].next != cursor) {
                tc_pair_schedule(table, &heap, nodes, nodes[cursor].prev);
            }
            tc_pair_schedule(table, &heap, nodes, cursor);
        }
    }
    for (cursor = 0; cursor != TC_NO_NODE; cursor = nodes[cursor].next) {
        symbols[written++] = nodes[cursor].index;
    }
    if (nodes != stack_nodes) {
        free(nodes);
        free(changed);
        free(entries);
    }
    *out_count = written;
    return 0;
}

static uint32_t tc_pair_character(const tokenicer_pair_bpe *table,
                                 uint32_t scalar, int final) {
    uint32_t left = 0;
    uint32_t right = table->character_count;
    if (scalar < 128) {
        return table->ascii[scalar][final];
    }
    while (left < right) {
        uint32_t center = left + (right - left) / 2;
        const uint32_t *entry = table->character_symbols + (size_t)center * 3;
        if (entry[0] == scalar) {
            return entry[1 + final];
        }
        if (entry[0] < scalar) {
            left = center + 1;
        } else {
            right = center;
        }
    }
    return 0;
}

typedef struct {
    const tokenicer_pair_bpe *table;
    const uint8_t *text;
    tc_buffer pending;
    int status;
} tc_pair_encode_context;

static int tc_pair_encode_match(void *opaque, size_t start, size_t end) {
    tc_pair_encode_context *context = opaque;
    const tokenicer_pair_bpe *table = context->table;
    tc_buffer *pending = &context->pending;
    size_t bound = end - start;
    size_t count = 0;
    size_t pos = start;
    size_t i;
    uint32_t *symbols;

    if (bound > SIZE_MAX - pending->length ||
        tc_buffer_reserve(pending, pending->length + bound) != 0) {
        return context->status = -1;
    }
    symbols = pending->ids + pending->length;
    while (pos < end) {
        uint32_t scalar;
        size_t next;
        if (tc_unicode_read_utf8(context->text, end, pos, &scalar, &next) != 0) {
            return context->status = -2;
        }
        symbols[count++] = tc_pair_character(table, scalar, next == end);
        pos = next;
    }
    if (tc_pair_bpe_segment(table, symbols, count, &count) != 0) {
        return context->status = -1;
    }
    for (i = 0; i < count; i++) {
        symbols[i] = table->output_ids[2 * (size_t)symbols[i] + (i + 1 == count)];
    }
    pending->length += count;
    return 0;
}

int tc_pair_bpe_encode(const tokenicer_pair_bpe *table, const uint8_t *text,
                       size_t length, tokenicer_buffer *out) {
    int status;
    tc_pair_encode_context context = {table, text, {0}, 0};
    tc_buffer destination;

    if (table == NULL || table->regex == NULL || out == NULL ||
        (length && text == NULL) || out->length > out->capacity ||
        (out->capacity != 0 && out->ids == NULL) ||
        out->capacity > SIZE_MAX / sizeof(*out->ids) ||
        length > SIZE_MAX - out->length) {
        return -1;
    }
    if (length == 0) {
        return 0;
    }
    if (tc_regex_abi_version() < 3 && tc_utf8_invalid_index(text, length) != SIZE_MAX) {
        return -2;
    }
    status = tc_regex_for_each(table->regex, text, length, tc_pair_encode_match,
                               &context);
    if (status != 0 || context.status != 0) {
        tc_buffer_free(&context.pending);
        if (context.status != 0) {
            return context.status;
        }
        return tc_utf8_invalid_index(text, length) != SIZE_MAX ? -2 : -1;
    }
    if (out->length == 0 && out->capacity == 0 && out->ids == NULL) {
        out->ids = context.pending.ids;
        out->length = context.pending.length;
        out->capacity = context.pending.capacity;
        return 0;
    }
    destination = (tc_buffer){out->ids, out->length, out->capacity};
    status = tc_buffer_reserve(&destination, out->length + context.pending.length);
    if (status == 0 && context.pending.length) {
        memcpy(destination.ids + out->length, context.pending.ids,
               context.pending.length * sizeof(*out->ids));
        out->ids = destination.ids;
        out->capacity = destination.capacity;
        out->length += context.pending.length;
    }
    tc_buffer_free(&context.pending);
    return status;
}
