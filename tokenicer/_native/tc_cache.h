/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Thread-local, bounded piece cache for the BPE encoder.
 *
 * Each thread keeps its own table, so a parallel batch never contends on a
 * shared lock.  Entries are keyed by the encoder's unique id so a recycled
 * address can never serve another vocabulary's tokens.
 */

#ifndef TOKENICER_TC_CACHE_H
#define TOKENICER_TC_CACHE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Opaque per-thread cache handle.  Acquire it once per encode call instead of
 * paying a thread-local lookup for every piece.
 */
typedef struct tc_cache tc_cache;

/* Current thread's cache, created on first use.  NULL only on OOM. */
tc_cache *tc_cache_acquire(uint64_t owner);

/* Acquire the tier appropriate to the document and encoder. */
tc_cache *tc_cache_acquire_for_text(uint64_t owner, size_t text_length);

/* 1 on hit (ids copied to out), 0 on miss. */
int tc_cache_get_on(tc_cache *cache, const uint8_t *key, size_t length,
                    uint32_t *out, size_t capacity, size_t *out_len);

void tc_cache_put_on(tc_cache *cache, const uint8_t *key, size_t length,
                     const uint32_t *ids, size_t count);

/* 1 on hit (ids copied to out), 0 on miss. */
int tc_cache_get(uint64_t owner, const uint8_t *key, size_t length,
                 uint32_t *out, size_t capacity, size_t *out_len);

void tc_cache_put(uint64_t owner, const uint8_t *key, size_t length,
                  const uint32_t *ids, size_t count);

/*
 * Grow this thread's cache when the next document is large enough that the
 * default tier would thrash.  Cheap to call once per document.
 */
void tc_cache_hint(uint64_t owner, size_t text_length);

#ifdef __cplusplus
}
#endif

#endif /* TOKENICER_TC_CACHE_H */
