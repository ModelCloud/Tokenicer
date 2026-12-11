/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#include <stdatomic.h>
#include <stdint.h>
#include <windows.h>

#include "tc_cache.h"
#include "tc_parallel.h"

static _Atomic int active, peak, failed;
static _Atomic int visits[64];

static void visit(void *context, size_t index) {
    int current = atomic_fetch_add(&active, 1) + 1;
    int previous = atomic_load(&peak);
    uint8_t key[] = {'a', 'b', 'c'};
    uint32_t expected = 42;
    uint32_t id = 0;
    size_t length = 0;
    tc_cache *cache = tc_cache_acquire(1);

    (void)context;
    while (current > previous &&
           !atomic_compare_exchange_weak(&peak, &previous, current)) {
    }
    if (cache == NULL) {
        atomic_store(&failed, 1);
    } else {
        tc_cache_put_on(cache, key, sizeof(key), &expected, 1);
        if (!tc_cache_get_on(cache, key, sizeof(key), &id, 1, &length) ||
            length != 1 || id != expected || tc_cache_acquire(1) != cache) {
            atomic_store(&failed, 1);
        }
    }
    Sleep(5);
    atomic_fetch_add(&visits[index], 1);
    atomic_fetch_sub(&active, 1);
}

static int run(int threads) {
    size_t index;

    atomic_store(&peak, 0);
    for (index = 0; index < 64; index++) {
        atomic_store(&visits[index], 0);
    }
    if (tc_parallel_for(64, threads, visit, NULL, &failed) != 0 ||
        atomic_load(&failed) || atomic_load(&active)) {
        return 1;
    }
    for (index = 0; index < 64; index++) {
        if (atomic_load(&visits[index]) != 1) {
            return 2;
        }
    }
    int concurrent = atomic_load(&peak);
    if (concurrent > threads || (threads > 1 && concurrent < 2)) {
        return 3;
    }
    return 0;
}

int main(void) {
    return run(8) || run(2) || run(1);
}
