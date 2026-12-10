/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tc_cache.h"

#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
#else
#include <pthread.h>
#endif

#define TC_CACHE_SLOTS 131072u
#define TC_CACHE_KEY_BYTES (2u * 1024u * 1024u)
#define TC_CACHE_ID_BYTES (2u * 1024u * 1024u)
#define TC_CACHE_MAX_KEY 255u
#define TC_CACHE_MAX_IDS 255u

typedef struct {
    uint64_t hash;
    uint32_t key_offset;
    uint32_t key_length;
    uint32_t ids_offset;
    uint32_t ids_length;
} tc_cache_entry;

typedef struct {
    uint64_t owner;
    tc_cache_entry *entries;
    uint8_t *keys;
    uint32_t *ids;
    uint32_t key_used;
    uint32_t id_used;
    uint32_t count;
} tc_cache;

#if defined(_WIN32)
static DWORD tc_cache_index = FLS_OUT_OF_INDEXES;
#else
static pthread_key_t tc_cache_key;
static pthread_once_t tc_cache_once = PTHREAD_ONCE_INIT;
#endif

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
        uint64_t word = 0;
        memcpy(&word, data, length);
        hash ^= word;
        hash *= 0x100000001b3ull;
        hash ^= hash >> 32;
    }
    return hash;
}

static void tc_cache_reset(tc_cache *cache, uint64_t owner) {
    memset(cache->entries, 0, TC_CACHE_SLOTS * sizeof(tc_cache_entry));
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
#else
static void tc_cache_thread_exit(void *value) {
    tc_cache_destroy((tc_cache *)value);
}

static void tc_cache_key_init(void) {
    (void)pthread_key_create(&tc_cache_key, tc_cache_thread_exit);
}
#endif

static tc_cache *tc_cache_thread_get(void) {
#if defined(_WIN32)
    if (tc_cache_index == FLS_OUT_OF_INDEXES) {
        tc_cache_index = FlsAlloc(tc_cache_thread_exit);
        if (tc_cache_index == FLS_OUT_OF_INDEXES) {
            return NULL;
        }
    }
    return (tc_cache *)FlsGetValue(tc_cache_index);
#else
    (void)pthread_once(&tc_cache_once, tc_cache_key_init);
    return (tc_cache *)pthread_getspecific(tc_cache_key);
#endif
}

static void tc_cache_thread_set(tc_cache *cache) {
#if defined(_WIN32)
    (void)FlsSetValue(tc_cache_index, cache);
#else
    (void)pthread_setspecific(tc_cache_key, cache);
#endif
}

static tc_cache *tc_cache_acquire(uint64_t owner) {
    tc_cache *cache = tc_cache_thread_get();

    if (cache == NULL) {
        cache = (tc_cache *)calloc(1, sizeof(*cache));
        if (cache == NULL) {
            return NULL;
        }
        cache->entries =
            (tc_cache_entry *)calloc(TC_CACHE_SLOTS, sizeof(tc_cache_entry));
        cache->keys = (uint8_t *)malloc(TC_CACHE_KEY_BYTES);
        cache->ids = (uint32_t *)malloc(TC_CACHE_ID_BYTES);
        if (cache->entries == NULL || cache->keys == NULL ||
            cache->ids == NULL) {
            free(cache->entries);
            free(cache->keys);
            free(cache->ids);
            free(cache);
            return NULL;
        }
        cache->owner = owner;
        tc_cache_thread_set(cache);
        return cache;
    }
    if (cache->owner != owner) {
        tc_cache_reset(cache, owner);
    }
    return cache;
}

int tc_cache_get(uint64_t owner, const uint8_t *key, size_t length,
                 uint32_t *out, size_t capacity, size_t *out_len) {
    tc_cache *cache;
    uint64_t hash;
    uint32_t slot;

    if (key == NULL || out == NULL || out_len == NULL || length == 0 ||
        length > TC_CACHE_MAX_KEY) {
        return 0;
    }
    cache = tc_cache_acquire(owner);
    if (cache == NULL) {
        return 0;
    }
    hash = tc_cache_hash(key, length);
    slot = (uint32_t)hash & (TC_CACHE_SLOTS - 1);
    for (uint32_t probe = 0; probe < TC_CACHE_SLOTS; probe++) {
        tc_cache_entry *entry = &cache->entries[slot];
        if (entry->key_length == 0) {
            return 0;
        }
        if (entry->hash == hash && entry->key_length == length &&
            memcmp(cache->keys + entry->key_offset, key, length) == 0) {
            if (entry->ids_length > capacity) {
                return 0;
            }
            memcpy(out, cache->ids + entry->ids_offset,
                   (size_t)entry->ids_length * sizeof(uint32_t));
            *out_len = entry->ids_length;
            return 1;
        }
        slot = (slot + 1) & (TC_CACHE_SLOTS - 1);
    }
    return 0;
}

void tc_cache_put(uint64_t owner, const uint8_t *key, size_t length,
                  const uint32_t *ids, size_t count) {
    tc_cache *cache;
    uint64_t hash;
    uint32_t slot;

    if (key == NULL || ids == NULL || length == 0 ||
        length > TC_CACHE_MAX_KEY || count == 0 || count > TC_CACHE_MAX_IDS) {
        return;
    }
    cache = tc_cache_acquire(owner);
    if (cache == NULL) {
        return;
    }
    hash = tc_cache_hash(key, length);
    slot = (uint32_t)hash & (TC_CACHE_SLOTS - 1);
    if (cache->count * 4 >= TC_CACHE_SLOTS * 3 ||
        cache->key_used + length > TC_CACHE_KEY_BYTES ||
        cache->id_used + count > TC_CACHE_ID_BYTES) {
        tc_cache_reset(cache, owner);
    }
    for (uint32_t probe = 0; probe < TC_CACHE_SLOTS; probe++) {
        tc_cache_entry *entry = &cache->entries[slot];
        if (entry->key_length == 0) {
            entry->hash = hash;
            entry->key_offset = cache->key_used;
            entry->key_length = (uint32_t)length;
            entry->ids_offset = cache->id_used;
            entry->ids_length = (uint32_t)count;
            memcpy(cache->keys + cache->key_used, key, length);
            memcpy(cache->ids + cache->id_used, ids,
                   count * sizeof(uint32_t));
            cache->key_used += (uint32_t)length;
            cache->id_used += (uint32_t)count;
            cache->count++;
            return;
        }
        if (entry->hash == hash && entry->key_length == length &&
            memcmp(cache->keys + entry->key_offset, key, length) == 0) {
            return;
        }
        slot = (slot + 1) & (TC_CACHE_SLOTS - 1);
    }
}
