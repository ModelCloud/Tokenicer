/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai
 * SPDX-License-Identifier: Apache-2.0
 *
 * Small, dependency-free fan-out helper.  OpenMP is used when the build
 * enables it; otherwise POSIX threads provide the same dynamic work claiming.
 */

#define _GNU_SOURCE

#include "tc_parallel.h"

#include <stdatomic.h>
#include <stdlib.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if !defined(_WIN32)
#include <pthread.h>
#include <unistd.h>
#endif

#if defined(_WIN32)
#include <windows.h>
#endif

int tc_cpu_count(void) {
#if defined(_WIN32)
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    return info.dwNumberOfProcessors > 0 ? (int)info.dwNumberOfProcessors : 1;
#else
    long value = sysconf(_SC_NPROCESSORS_ONLN);
    return value > 0 ? (int)value : 1;
#endif
}

#if defined(_OPENMP)

int tc_parallel_for(size_t count, int threads, tc_parallel_fn fn, void *context,
                    _Atomic int *failed) {
    size_t index;

    if (threads <= 1 || count < 2) {
        for (index = 0; index < count; index++) {
            fn(context, index);
        }
        return 0;
    }
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (index = 0; index < count; index++) {
        int stop;
        stop = atomic_load_explicit(failed, memory_order_relaxed);
        if (!stop) {
            fn(context, index);
        }
    }
    return 0;
}

#elif !defined(_WIN32)

typedef struct {
    tc_parallel_fn fn;
    void *context;
    size_t count;
    atomic_size_t next;
    _Atomic int *failed;
} tc_job;

static void *tc_worker(void *argument) {
    tc_job *job = (tc_job *)argument;
    for (;;) {
        size_t index;
        if (atomic_load_explicit(job->failed, memory_order_relaxed)) {
            break;
        }
        index = atomic_fetch_add_explicit(&job->next, 1, memory_order_relaxed);
        if (index >= job->count) {
            break;
        }
        job->fn(job->context, index);
    }
    return NULL;
}

int tc_parallel_for(size_t count, int threads, tc_parallel_fn fn, void *context,
                    _Atomic int *failed) {
    tc_job job;
    pthread_t *workers = NULL;
    int created = 0;
    int index;
    int status = 0;

    if (threads <= 1 || count < 2) {
        for (size_t i = 0; i < count; i++) {
            fn(context, i);
        }
        return 0;
    }
    if (threads > (int)count) {
        threads = (int)count;
    }
    job.fn = fn;
    job.context = context;
    job.count = count;
    job.failed = failed;
    atomic_init(&job.next, 0);

    if (threads > 1) {
        workers = (pthread_t *)calloc((size_t)(threads - 1), sizeof(pthread_t));
    }
    if (workers != NULL) {
        for (index = 0; index < threads - 1; index++) {
            if (pthread_create(&workers[index], NULL, tc_worker, &job) != 0) {
                status = -1;
                break;
            }
            created++;
        }
    }
    tc_worker(&job);
    for (index = 0; index < created; index++) {
        pthread_join(workers[index], NULL);
    }
    if (status != 0) {
        /* A thread failed to start; finish whatever was not claimed. */
        for (;;) {
            size_t remaining =
                atomic_fetch_add_explicit(&job.next, 1, memory_order_relaxed);
            if (remaining >= count) {
                break;
            }
            fn(context, remaining);
        }
    }
    free(workers);
    return status;
}

#else

int tc_parallel_for(size_t count, int threads, tc_parallel_fn fn, void *context,
                    _Atomic int *failed) {
    size_t index;
    (void)threads;
    (void)failed;
    for (index = 0; index < count; index++) {
        fn(context, index);
    }
    return 0;
}

#endif
