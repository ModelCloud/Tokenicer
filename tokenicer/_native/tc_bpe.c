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
    uint32_t *slots;   /* index + 1, zero means empty */
    uint32_t *offsets; /* count + 1 */
    uint8_t *blob;
    uint32_t *ranks;
    uint32_t *token_ids;
    uint32_t single[256];
    uint32_t pair[65536];
    uint32_t count;
    uint32_t mask;
    size_t blob_len;
    uint32_t max_span;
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
        hash *= 0x100000001b3ull;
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
                      const uint32_t *ranks, const uint32_t *token_ids) {
    tc_bpe *table;
    uint32_t capacity;
    uint32_t i;

    if (count == 0 || offsets == NULL || ranks == NULL || token_ids == NULL) {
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
    while (capacity < 2u * count) {
        if (capacity > 0x40000000u) {
            return NULL;
        }
        capacity <<= 1;
    }

    table = (tc_bpe *)calloc(1, sizeof(*table));
    if (table == NULL) {
        return NULL;
    }
    table->count = count;
    table->mask = capacity - 1;
    table->blob_len = blob_len;
    table->slots = (uint32_t *)calloc(capacity, sizeof(uint32_t));
    table->offsets = (uint32_t *)malloc((size_t)(count + 1) * sizeof(uint32_t));
    table->ranks = (uint32_t *)malloc((size_t)count * sizeof(uint32_t));
    table->token_ids = (uint32_t *)malloc((size_t)count * sizeof(uint32_t));
    /*
     * Eight bytes of zero padding let the decoder read a fixed 64-bit word
     * for the common one- to eight-byte token without a length-dependent copy.
     */
    table->blob = (uint8_t *)calloc(blob_len + 8, 1);
    if (table->slots == NULL || table->offsets == NULL ||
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
        uint32_t slot = (uint32_t)tc_hash(key, span) & table->mask;
        uint32_t previous;

        while ((previous = table->slots[slot]) != TC_SLOT_EMPTY &&
               !tc_span_equal(table, previous - 1, key, span)) {
            slot = (slot + 1) & table->mask;
        }
        if (previous != TC_SLOT_EMPTY) {
            uint32_t index = previous - 1;
            if (ranks[index] < ranks[i] ||
                (ranks[index] == ranks[i] && token_ids[index] <= token_ids[i])) {
                continue;
            }
        }
        table->slots[slot] = i + 1;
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
    free(table->offsets);
    free(table->ranks);
    free(table->token_ids);
    free(table->blob);
    free(table);
}

size_t tc_bpe_max_span(const tc_bpe *table) {
    return table->max_span;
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
