/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Thread-local, bounded piece cache for the BPE encoder.
 *
 * The cache starts small so a process with many short-lived request threads
 * does not pay megabytes per thread.  A thread that sees a large document
 * grows its own cache for that encoder. Sustained smaller inputs can return
 * it to a lower tier. A switch to another encoder sizes the cache for the
 * incoming document.
 */

#include "tc_cache.h"

#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
#else
#include <pthread.h>
#endif

#define TC_CACHE_MAX_IDS 255u

/*
 * Tier 0 is the per-request default; tiers 1/2 serve large documents.  A
 * small tier 0 keeps the per-thread footprint low when a server runs many
 * short-lived request threads, while still holding a whole small document.
 */
#define TC_CACHE_TIER0_SLOTS 4096u
#define TC_CACHE_TIER1_SLOTS 16384u
#define TC_CACHE_TIER2_SLOTS 65536u
#define TC_CACHE_TIER3_SLOTS 131072u
#define TC_CACHE_SHRINK_AFTER 64u

/* Pieces up to this length keep their key inline in the entry. */
#define TC_CACHE_INLINE_KEY 8u

typedef struct {
    uint64_t key;      /* packed bytes (<=8) or FNV hash (>8) */
    uint32_t ids_offset; /* inline token ID when ids_length is one */
    uint16_t ids_length;
    uint8_t key_length;
    uint8_t generation;
} tc_cache_entry;

struct tc_cache {
    uint64_t owner;
    tc_cache_entry *entries;
    uint32_t *key_offsets; /* indexed by slot and stored after the entries */
    uint8_t *keys;
    uint32_t *ids;
    uint32_t slots;
    uint32_t key_bytes;
    uint32_t id_bytes;
    uint32_t key_used;
    uint32_t id_used;
    uint32_t count;
    uint32_t growth_limit;
    uint32_t grown_slots;
    uint32_t smaller_max_slots;
    uint16_t smaller_acquires;
    uint8_t generation;
};

#if defined(_WIN32)
static DWORD tc_cache_index = FLS_OUT_OF_INDEXES;
static INIT_ONCE tc_cache_once = INIT_ONCE_STATIC_INIT;
#else
static pthread_key_t tc_cache_key;
static pthread_once_t tc_cache_once = PTHREAD_ONCE_INIT;
static int tc_cache_key_status = -1;
#endif

/* The key length is compared separately. For 4–8 bytes the first and last
 * words cover the key even when the words overlap. Both loads stay in bounds. */
static inline uint64_t tc_pack_key(const uint8_t *data, size_t length) {
    if (length >= 4) {
        uint32_t first;
        uint32_t last;
        memcpy(&first, data, sizeof(first));
        memcpy(&last, data + length - sizeof(last), sizeof(last));
        return ((uint64_t)last << 32) | first;
    }
    if (length >= 2) {
        uint16_t first;
        memcpy(&first, data, sizeof(first));
        return ((uint64_t)data[length - 1] << 16) | first;
    }
    return data[0];
}

static uint64_t tc_cache_hash(const uint8_t *data, size_t length) {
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
        hash ^= tc_pack_key(data, length);
        hash *= 0x100000001b3ull;
        hash ^= hash >> 32;
    }
    return hash;
}

static inline uint32_t tc_cache_slot(uint64_t key, uint8_t length,
                                     uint32_t mask) {
    uint64_t mixed = key ^ ((uint64_t)length * 0x9e3779b97f4a7c15ull);
    mixed *= 0xff51afd7ed558ccdull;
    mixed ^= mixed >> 33;
    return (uint32_t)mixed & mask;
}

static inline void tc_cache_copy(uint32_t *out, const uint32_t *source,
                                 uint16_t count) {
    if (count == 2) {
        out[0] = source[0];
        out[1] = source[1];
    } else {
        memcpy(out, source, (size_t)count * sizeof(uint32_t));
    }
}

static void tc_cache_reset(tc_cache *cache, uint64_t owner) {
    /* A slot is occupied only in the current generation. Clear once before
     * reusing a generation so old offsets cannot refer to new arena data. */
    if (++cache->generation == 0) {
        memset(cache->entries, 0, (size_t)cache->slots * sizeof(tc_cache_entry));
        cache->generation = 1;
    }
    cache->key_used = 0;
    cache->id_used = 0;
    cache->count = 0;
    cache->owner = owner;
}

static void tc_cache_destroy(tc_cache *cache) {
    if (cache == NULL) {
        return;
    }
    free(cache->entries);
    free(cache->keys);
    free(cache->ids);
    free(cache);
}

#if defined(_WIN32)
static void WINAPI tc_cache_thread_exit(void *value) {
    tc_cache_destroy((tc_cache *)value);
}

static BOOL CALLBACK tc_cache_key_init(PINIT_ONCE once, PVOID parameter,
                                       PVOID *context) {
    (void)once;
    (void)parameter;
    (void)context;
    tc_cache_index = FlsAlloc(tc_cache_thread_exit);
    return TRUE;
}
#else
static void tc_cache_thread_exit(void *value) {
    tc_cache_destroy((tc_cache *)value);
}

static void tc_cache_key_init(void) {
    tc_cache_key_status = pthread_key_create(&tc_cache_key, tc_cache_thread_exit);
}
#endif

static tc_cache *tc_cache_thread_get(void) {
#if defined(_WIN32)
    if (!InitOnceExecuteOnce(&tc_cache_once, tc_cache_key_init, NULL, NULL) ||
        tc_cache_index == FLS_OUT_OF_INDEXES) {
        return NULL;
    }
    return (tc_cache *)FlsGetValue(tc_cache_index);
#else
    (void)pthread_once(&tc_cache_once, tc_cache_key_init);
    if (tc_cache_key_status != 0) {
        return NULL;
    }
    return (tc_cache *)pthread_getspecific(tc_cache_key);
#endif
}

static int tc_cache_thread_set(tc_cache *cache) {
#if defined(_WIN32)
    return tc_cache_index != FLS_OUT_OF_INDEXES &&
           FlsSetValue(tc_cache_index, cache);
#else
    return tc_cache_key_status == 0 &&
           pthread_setspecific(tc_cache_key, cache) == 0;
#endif
}

/* Preserving offsets is safe on growth because both backing arenas grow. */
static int tc_cache_resize(tc_cache *cache, uint32_t slots, int keep_entries) {
    tc_cache_entry *entries;
    uint32_t *key_offsets;
    uint8_t *keys;
    uint32_t *ids;
    uint32_t key_bytes = slots * 8u;
    uint32_t id_bytes = slots * 8u;

    /* Keep long-key offsets out of the probed entries. Allocate the two
     * arrays together so they stay tied to the same cache lifetime. */
    entries = (tc_cache_entry *)calloc(slots, sizeof(*entries) + sizeof(*key_offsets));
    keys = (uint8_t *)malloc(key_bytes);
    ids = (uint32_t *)malloc(id_bytes);
    if (entries == NULL || keys == NULL || ids == NULL) {
        free(entries);
        free(keys);
        free(ids);
        return -1;
    }
    key_offsets = (uint32_t *)(entries + slots);
    if (keep_entries) {
        uint32_t mask = slots - 1;
        memcpy(keys, cache->keys, cache->key_used);
        memcpy(ids, cache->ids, (size_t)cache->id_used * sizeof(*ids));
        for (uint32_t i = 0; i < cache->slots; i++) {
            tc_cache_entry entry = cache->entries[i];
            uint32_t slot;
            if (entry.generation != cache->generation) {
                continue;
            }
            slot = tc_cache_slot(entry.key, entry.key_length, mask);
            while (entries[slot].generation != 0) {
                slot = (slot + 1) & mask;
            }
            entry.generation = 1;
            entries[slot] = entry;
            if (entry.key_length > TC_CACHE_INLINE_KEY) {
                key_offsets[slot] = cache->key_offsets[i];
            }
        }
    } else {
        cache->key_used = 0;
        cache->id_used = 0;
        cache->count = 0;
        cache->grown_slots = 0;
    }
    free(cache->entries);
    free(cache->keys);
    free(cache->ids);
    cache->entries = entries;
    cache->key_offsets = key_offsets;
    cache->keys = keys;
    cache->ids = ids;
    cache->slots = slots;
    cache->key_bytes = key_bytes;
    cache->id_bytes = id_bytes;
    cache->generation = 1;
    return 0;
}

static int tc_cache_allocate(tc_cache *cache, uint32_t slots) {
    return tc_cache_resize(cache, slots, 0);
}

static tc_cache *tc_cache_acquire_tier(uint64_t owner, uint32_t wanted,
                                      uint32_t growth_limit) {
    tc_cache *cache = tc_cache_thread_get();

    if (cache == NULL) {
        cache = (tc_cache *)calloc(1, sizeof(*cache));
        if (cache == NULL) {
            return NULL;
        }
        if (tc_cache_allocate(cache, wanted) != 0 &&
            (wanted == TC_CACHE_TIER0_SLOTS ||
             tc_cache_allocate(cache, TC_CACHE_TIER0_SLOTS) != 0)) {
            free(cache);
            return NULL;
        }
        cache->owner = owner;
        cache->growth_limit = growth_limit;
        if (!tc_cache_thread_set(cache)) {
            tc_cache_destroy(cache);
            return NULL;
        }
        return cache;
    }
    cache->growth_limit = growth_limit;
    if (cache->owner != owner) {
        cache->smaller_acquires = 0;
        cache->smaller_max_slots = 0;
        cache->grown_slots = 0;
        if (cache->slots != wanted && tc_cache_allocate(cache, wanted) == 0) {
            cache->owner = owner;
        } else {
            tc_cache_reset(cache, owner);
        }
        return cache;
    }
    /* Keep a tier earned under pressure while rows of that size still arrive. */
    uint32_t retained = cache->grown_slots < growth_limit
                            ? cache->grown_slots : growth_limit;
    if (wanted < retained) {
        wanted = retained;
    }
    if (wanted < cache->slots) {
        if (cache->smaller_max_slots < wanted) {
            cache->smaller_max_slots = wanted;
        }
        if (++cache->smaller_acquires < TC_CACHE_SHRINK_AFTER) {
            return cache;
        }
        wanted = cache->smaller_max_slots;
    }
    /* Grow immediately. Shrink only after a full window of smaller inputs,
     * and keep the current tier if a replacement allocation fails. */
    cache->smaller_acquires = 0;
    cache->smaller_max_slots = 0;
    if (cache->slots != wanted) {
        uint32_t grown_slots = cache->grown_slots;
        if (tc_cache_allocate(cache, wanted) == 0) {
            cache->grown_slots = grown_slots < wanted ? grown_slots : wanted;
        }
    }
    return cache;
}

tc_cache *tc_cache_acquire(uint64_t owner) {
    return tc_cache_acquire_tier(owner, TC_CACHE_TIER0_SLOTS, TC_CACHE_TIER0_SLOTS);
}

tc_cache *tc_cache_acquire_for_text(uint64_t owner, size_t text_length) {
    /* Repeated rows can have a larger working set than any individual row.
     * Permit growth on saturation, but size the limit from the current row
     * so many workers serving tiny requests retain the initial footprint. */
    if (text_length >= (512u << 10)) {
        return tc_cache_acquire_tier(owner, TC_CACHE_TIER3_SLOTS,
                                     TC_CACHE_TIER3_SLOTS);
    }
    if (text_length >= (128u << 10)) {
        return tc_cache_acquire_tier(owner, TC_CACHE_TIER2_SLOTS,
                                     TC_CACHE_TIER3_SLOTS);
    }
    if (text_length >= (32u << 10)) {
        return tc_cache_acquire_tier(owner, TC_CACHE_TIER1_SLOTS,
                                     TC_CACHE_TIER2_SLOTS);
    }
    if (text_length >= (16u << 10)) {
        return tc_cache_acquire_tier(owner, TC_CACHE_TIER0_SLOTS,
                                     TC_CACHE_TIER2_SLOTS);
    }
    if (text_length >= (8u << 10)) {
        return tc_cache_acquire_tier(owner, TC_CACHE_TIER0_SLOTS,
                                     TC_CACHE_TIER1_SLOTS * 2);
    }
    if (text_length >= (1u << 10)) {
        return tc_cache_acquire_tier(owner, TC_CACHE_TIER0_SLOTS,
                                     TC_CACHE_TIER0_SLOTS * 2);
    }
    return tc_cache_acquire(owner);
}

int tc_cache_get_on(tc_cache *cache, const uint8_t *key, size_t length,
                    uint32_t *out, size_t capacity, size_t *out_len) {
    uint64_t packed;
    uint32_t slot;

    if (cache == NULL || key == NULL || out == NULL || out_len == NULL ||
        length == 0 || length > TC_CACHE_MAX_KEY) {
        return 0;
    }
    if (length <= TC_CACHE_INLINE_KEY) {
        packed = tc_pack_key(key, length);
        slot = tc_cache_slot(packed, (uint8_t)length, cache->slots - 1);
        for (uint32_t probe = 0; probe < cache->slots; probe++) {
            tc_cache_entry *entry = &cache->entries[slot];
            if (entry->generation != cache->generation) {
                return 0;
            }
            if (entry->key == packed && entry->key_length == length) {
                if (entry->ids_length > capacity) {
                    return 0;
                }
                if (entry->ids_length == 1) {
                    *out = entry->ids_offset;
                } else {
                    tc_cache_copy(out, cache->ids + entry->ids_offset,
                                  entry->ids_length);
                }
                *out_len = entry->ids_length;
                return 1;
            }
            slot = (slot + 1) & (cache->slots - 1);
        }
        return 0;
    }
    packed = tc_cache_hash(key, length);
    slot = tc_cache_slot(packed, (uint8_t)length, cache->slots - 1);
    for (uint32_t probe = 0; probe < cache->slots; probe++) {
        tc_cache_entry *entry = &cache->entries[slot];
        if (entry->generation != cache->generation) {
            return 0;
        }
        if (entry->key == packed && entry->key_length == length &&
            memcmp(cache->keys + cache->key_offsets[slot], key, length) == 0) {
            if (entry->ids_length > capacity) {
                return 0;
            }
            if (entry->ids_length == 1) {
                *out = entry->ids_offset;
            } else {
                tc_cache_copy(out, cache->ids + entry->ids_offset,
                              entry->ids_length);
            }
            *out_len = entry->ids_length;
            return 1;
        }
        slot = (slot + 1) & (cache->slots - 1);
    }
    return 0;
}

void tc_cache_put_on(tc_cache *cache, const uint8_t *key, size_t length,
                     const uint32_t *ids, size_t count) {
    uint64_t packed;
    uint32_t slot;
    int long_key;

    if (cache == NULL || key == NULL || ids == NULL || length == 0 ||
        length > TC_CACHE_MAX_KEY || count == 0 || count > TC_CACHE_MAX_IDS) {
        return;
    }
    long_key = length > TC_CACHE_INLINE_KEY;
    packed = long_key ? tc_cache_hash(key, length) : tc_pack_key(key, length);
    if (cache->count * 4 >= cache->slots * 3 ||
        (long_key && cache->key_used + length > cache->key_bytes) ||
        (count > 1 && cache->id_used + count > cache->id_bytes / sizeof(uint32_t))) {
        if (cache->slots < cache->growth_limit &&
            tc_cache_resize(cache, cache->slots * 2, 1) == 0) {
            cache->grown_slots = cache->slots;
            cache->smaller_acquires = 0;
            cache->smaller_max_slots = 0;
        } else {
            tc_cache_reset(cache, cache->owner);
        }
    }
    slot = tc_cache_slot(packed, (uint8_t)length, cache->slots - 1);
    for (uint32_t probe = 0; probe < cache->slots; probe++) {
        tc_cache_entry *entry = &cache->entries[slot];
        if (entry->generation != cache->generation) {
            entry->key = packed;
            entry->key_length = (uint8_t)length;
            entry->generation = cache->generation;
            entry->ids_length = (uint16_t)count;
            if (long_key) {
                cache->key_offsets[slot] = cache->key_used;
                memcpy(cache->keys + cache->key_used, key, length);
                cache->key_used += (uint32_t)length;
            }
            if (count == 1) {
                entry->ids_offset = ids[0];
            } else {
                entry->ids_offset = cache->id_used;
                memcpy(cache->ids + cache->id_used, ids, count * sizeof(uint32_t));
                cache->id_used += (uint32_t)count;
            }
            cache->count++;
            return;
        }
        if (entry->key == packed && entry->key_length == length &&
            (!long_key ||
             memcmp(cache->keys + cache->key_offsets[slot], key, length) == 0)) {
            return;
        }
        slot = (slot + 1) & (cache->slots - 1);
    }
}

int tc_cache_get(uint64_t owner, const uint8_t *key, size_t length,
                 uint32_t *out, size_t capacity, size_t *out_len) {
    return tc_cache_get_on(tc_cache_acquire(owner), key, length, out, capacity,
                           out_len);
}

void tc_cache_put(uint64_t owner, const uint8_t *key, size_t length,
                  const uint32_t *ids, size_t count) {
    tc_cache_put_on(tc_cache_acquire(owner), key, length, ids, count);
}
