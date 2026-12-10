/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef TOKENICER_TC_PARALLEL_H
#define TOKENICER_TC_PARALLEL_H

#include <stdatomic.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*tc_parallel_fn)(void *context, size_t index);

/*
 * Run `fn(context, i)` for every i in [0, count).
 *
 * `threads` <= 1 runs inline.  `failed` is a caller-owned flag; workers stop
 * claiming new items once it becomes non-zero.  Returns 0 when every item ran
 * on a worker, -1 when the caller had to finish items inline after a thread
 * creation failure.
 */
int tc_parallel_for(size_t count, int threads, tc_parallel_fn fn, void *context,
                    _Atomic int *failed);

/* Number of CPUs usable for tokenization, or 1 when unknown. */
int tc_cpu_count(void);

/* Number of physical cores touched by the process' CPU affinity mask. */
int tc_physical_core_count(void);

/*
 * Optimal worker count for batch work when the caller did not choose one.
 * Uses physical cores (not SMT siblings) and caps the fan-out so extra
 * workers do not oversubscribe the host.
 */
int tc_default_threads(void);

#ifdef __cplusplus
}
#endif

#endif /* TOKENICER_TC_PARALLEL_H */
