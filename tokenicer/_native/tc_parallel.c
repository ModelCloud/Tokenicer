/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Small, dependency-free fan-out helper. The persistent POSIX pool and
 * the Windows system thread pool share work with the calling thread.
 */

#define _GNU_SOURCE

#include "tc_parallel.h"

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>

#if defined(__linux__)
#include <sched.h>
#endif

#if !defined(_WIN32)
#include <pthread.h>
#include <unistd.h>
#endif

#if defined(_WIN32)
#include <windows.h>
#endif

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

/*
 * Beyond this point the regex + merge work per item is smaller than the
 * wake-up and cache traffic of another worker, so extra threads slow the
 * batch down.  The value is a speed choice, not a resource limit.
 */
#define TC_DEFAULT_THREAD_CAP 8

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

#if defined(__linux__)

static int tc_int_compare(const void *left, const void *right) {
    int a = *(const int *)left;
    int b = *(const int *)right;
    return (a > b) - (a < b);
}

/*
 * SMT siblings share one topology entry.  The first id in
 * thread_siblings_list is therefore a stable key for the physical core.
 */
static int tc_linux_core_key(int cpu) {
    char path[256];
    char line[128];
    FILE *file;
    char *end;
    long value;

    if (snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list",
                 cpu) < 0) {
        return cpu;
    }
    file = fopen(path, "r");
    if (file == NULL) {
        return cpu;
    }
    if (fgets(line, sizeof(line), file) == NULL) {
        fclose(file);
        return cpu;
    }
    fclose(file);
    value = strtol(line, &end, 10);
    if (end == line || value < 0 || value > (1 << 20)) {
        return cpu;
    }
    return (int)value;
}

static int tc_linux_physical_cores(void) {
    int configured = (int)sysconf(_SC_NPROCESSORS_CONF);
    int logical = tc_cpu_count();
    int *keys;
    int count = 0;
    int unique = 0;
    int index;

    if (logical < 1) {
        logical = 1;
    }
    if (configured < logical) {
        configured = logical;
    }
    keys = (int *)malloc((size_t)configured * sizeof(*keys));
    if (keys == NULL) {
        return logical;
    }

    {
        size_t set_size = CPU_ALLOC_SIZE(configured);
        cpu_set_t *set = CPU_ALLOC(configured);
        int affinity_ok = 0;

        if (set != NULL && sched_getaffinity(0, set_size, set) == 0) {
            affinity_ok = 1;
            for (index = 0; index < configured; index++) {
                if (CPU_ISSET_S(index, set_size, set)) {
                    keys[count++] = tc_linux_core_key(index);
                }
            }
        }
        if (set != NULL) {
            CPU_FREE(set);
        }
        if (!affinity_ok) {
            for (index = 0; index < logical; index++) {
                keys[count++] = tc_linux_core_key(index);
            }
        }
    }

    if (count > 0) {
        qsort(keys, (size_t)count, sizeof(*keys), tc_int_compare);
        unique = 1;
        for (index = 1; index < count; index++) {
            if (keys[index] != keys[index - 1]) {
                unique++;
            }
        }
    }
    free(keys);
    return unique > 0 ? unique : 1;
}

#endif /* __linux__ */

#if defined(_WIN32)

static int tc_windows_physical_cores(void) {
    DWORD length = 0;
    PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX info;
    DWORD offset = 0;
    int count = 0;

    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &length)) {
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || length == 0) {
            return tc_cpu_count();
        }
    }
    info = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)malloc(length);
    if (info == NULL) {
        return tc_cpu_count();
    }
    if (GetLogicalProcessorInformationEx(RelationProcessorCore, info, &length)) {
        while (offset < length) {
            PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX entry =
                (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)((char *)info + offset);
            if (entry->Relationship == RelationProcessorCore) {
                count++;
            }
            if (entry->Size == 0) {
                break;
            }
            offset += entry->Size;
        }
    }
    free(info);
    return count > 0 ? count : tc_cpu_count();
}

#endif /* _WIN32 */

#if defined(__APPLE__)

static int tc_apple_physical_cores(void) {
    int value = 0;
    size_t size = sizeof(value);

    if (sysctlbyname("hw.physicalcpu", &value, &size, NULL, 0) == 0 && value > 0) {
        return value;
    }
    return tc_cpu_count();
}

#endif /* __APPLE__ */

int tc_physical_core_count(void) {
#if defined(_WIN32)
    return tc_windows_physical_cores();
#elif defined(__APPLE__)
    return tc_apple_physical_cores();
#elif defined(__linux__)
    return tc_linux_physical_cores();
#else
    return tc_cpu_count();
#endif
}

int tc_default_threads(void) {
    static _Atomic int cached = 0;
    int value = atomic_load_explicit(&cached, memory_order_acquire);
    int physical;
    int logical;

    if (value > 0) {
        return value;
    }
    physical = tc_physical_core_count();
    logical = tc_cpu_count();
    if (logical < 1) {
        logical = 1;
    }
    if (physical < 1) {
        physical = 1;
    }
    if (physical > logical) {
        physical = logical;
    }
    if (physical > TC_DEFAULT_THREAD_CAP) {
        physical = TC_DEFAULT_THREAD_CAP;
    }
    atomic_store_explicit(&cached, physical, memory_order_release);
    return physical;
}

#if !defined(_WIN32)

/*
 * Persistent worker pool.  Threads are created once (lazily, and only up to
 * the largest fan-out any caller has asked for) and then reused.  A batch
 * never spawns threads on its own.
 *
 * Each call registers a stack-owned job.  Workers and the calling thread
 * claim index ranges with an atomic counter, so the mutex is only needed to
 * publish work and completion. `remaining` counts unfinished items. Under
 * the pool mutex, `in_flight` records how many pool workers
 * hold the job, both to limit participation and to pin its lifetime.
 */
typedef struct tc_job {
    struct tc_job *next;
    tc_parallel_fn fn;
    void *context;
    size_t count;
    size_t chunk;
    atomic_size_t next_index;
    atomic_size_t remaining;
    size_t in_flight;
    size_t worker_limit;
    _Atomic int *failed;
} tc_job;

static pthread_mutex_t tc_pool_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t tc_pool_work = PTHREAD_COND_INITIALIZER;
static pthread_cond_t tc_pool_done = PTHREAD_COND_INITIALIZER;
static tc_job *tc_jobs = NULL;
static int tc_pool_workers = 0;
static pthread_once_t tc_pool_once = PTHREAD_ONCE_INIT;

/*
 * A forked child inherits the mutex state but none of the workers.  Reset the
 * pool so the child can create its own workers instead of deadlocking on a
 * lock held by a thread that no longer exists.
 */
static void tc_pool_after_fork(void) {
    tc_jobs = NULL;
    tc_pool_workers = 0;
    pthread_mutex_init(&tc_pool_mutex, NULL);
    pthread_cond_init(&tc_pool_work, NULL);
    pthread_cond_init(&tc_pool_done, NULL);
}

static void tc_pool_init(void) {
    (void)pthread_atfork(NULL, NULL, tc_pool_after_fork);
}

static void *tc_pool_worker(void *argument);

/* Called with tc_pool_mutex held. */
static int tc_pool_ensure(int wanted) {
    while (tc_pool_workers < wanted) {
        pthread_t thread;
        if (pthread_create(&thread, NULL, tc_pool_worker, NULL) != 0) {
            break;
        }
        pthread_detach(thread);
        tc_pool_workers++;
    }
    return tc_pool_workers;
}

static void *tc_pool_worker(void *argument) {
    (void)argument;
    pthread_mutex_lock(&tc_pool_mutex);
    for (;;) {
        tc_job *job;
        tc_job *chosen = NULL;
        tc_parallel_fn fn;
        void *context;
        _Atomic int *failed;
        size_t chunk;

        for (job = tc_jobs; job != NULL; job = job->next) {
            if (job->in_flight < job->worker_limit &&
                atomic_load_explicit(&job->next_index, memory_order_relaxed) <
                    job->count) {
                chosen = job;
                break;
            }
        }
        if (chosen == NULL) {
            pthread_cond_wait(&tc_pool_work, &tc_pool_mutex);
            continue;
        }
        chosen->in_flight++;
        fn = chosen->fn;
        context = chosen->context;
        failed = chosen->failed;
        chunk = chosen->chunk;
        pthread_mutex_unlock(&tc_pool_mutex);

        for (;;) {
            size_t start = atomic_fetch_add_explicit(
                &chosen->next_index, chunk, memory_order_relaxed);
            size_t end;
            size_t index;
            size_t done;

            if (start >= chosen->count) {
                break;
            }
            end = start + chunk;
            if (end > chosen->count) {
                end = chosen->count;
            }
            for (index = start; index < end; index++) {
                if (!atomic_load_explicit(failed, memory_order_relaxed)) {
                    fn(context, index);
                }
            }
            done = end - start;
            if (atomic_fetch_sub_explicit(&chosen->remaining, done,
                                          memory_order_acq_rel) == done) {
                pthread_mutex_lock(&tc_pool_mutex);
                pthread_cond_broadcast(&tc_pool_done);
                pthread_mutex_unlock(&tc_pool_mutex);
            }
        }

        pthread_mutex_lock(&tc_pool_mutex);
        if (--chosen->in_flight == 0 &&
            atomic_load_explicit(&chosen->remaining, memory_order_acquire) == 0) {
            pthread_cond_broadcast(&tc_pool_done);
        }
        /* Keep the mutex for the next selection / cond_wait. */
    }
    return NULL;
}

int tc_parallel_for(size_t count, int threads, tc_parallel_fn fn, void *context,
                    _Atomic int *failed) {
    tc_job job;
    tc_job **link;
    size_t chunk;
    size_t index;
    int wanted;
    int status = 0;

    if (threads <= 1 || count < 2) {
        for (index = 0; index < count; index++) {
            fn(context, index);
        }
        return 0;
    }
    if (threads > (int)count) {
        threads = (int)count;
    }
    wanted = threads - 1;

    job.next = NULL;
    job.fn = fn;
    job.context = context;
    job.count = count;
    chunk = count / ((size_t)threads * 8);
    if (chunk < 1) {
        chunk = 1;
    } else if (chunk > 16) {
        chunk = 16;
    }
    job.chunk = chunk;
    atomic_init(&job.next_index, 0);
    atomic_init(&job.remaining, count);
    job.in_flight = 0;
    /* Reserve one participant for the calling thread. */
    job.worker_limit = (size_t)wanted;
    job.failed = failed;

    (void)pthread_once(&tc_pool_once, tc_pool_init);
    pthread_mutex_lock(&tc_pool_mutex);
    if (tc_pool_ensure(wanted) < wanted) {
        status = -1;
    }
    job.next = tc_jobs;
    tc_jobs = &job;
    pthread_cond_broadcast(&tc_pool_work);
    pthread_mutex_unlock(&tc_pool_mutex);

    /* The caller is a worker too, so small batches never pay for wake-ups. */
    for (;;) {
        size_t start = atomic_fetch_add_explicit(&job.next_index, job.chunk,
                                                 memory_order_relaxed);
        size_t end;
        size_t done;

        if (start >= job.count) {
            break;
        }
        end = start + job.chunk;
        if (end > job.count) {
            end = job.count;
        }
        for (index = start; index < end; index++) {
            int stop = atomic_load_explicit(failed, memory_order_relaxed);
            if (!stop) {
                fn(context, index);
            }
        }
        done = end - start;
        if (atomic_fetch_sub_explicit(&job.remaining, done,
                                      memory_order_acq_rel) == done) {
            pthread_mutex_lock(&tc_pool_mutex);
            pthread_cond_broadcast(&tc_pool_done);
            pthread_mutex_unlock(&tc_pool_mutex);
        }
    }

    pthread_mutex_lock(&tc_pool_mutex);
    while (atomic_load_explicit(&job.remaining, memory_order_acquire) != 0 ||
           job.in_flight != 0) {
        pthread_cond_wait(&tc_pool_done, &tc_pool_mutex);
    }
    link = &tc_jobs;
    while (*link != NULL && *link != &job) {
        link = &(*link)->next;
    }
    if (*link == &job) {
        *link = job.next;
    }
    pthread_cond_broadcast(&tc_pool_work);
    pthread_mutex_unlock(&tc_pool_mutex);
    return status;
}

#else

typedef struct {
    size_t count;
    _Atomic size_t next_index;
    _Atomic int *failed;
    tc_parallel_fn fn;
    void *context;
} tc_windows_job;

static void tc_windows_run(tc_windows_job *job) {
    while (!atomic_load_explicit(job->failed, memory_order_relaxed)) {
        size_t index = atomic_fetch_add_explicit(
            &job->next_index, 1, memory_order_relaxed);
        if (index >= job->count) {
            break;
        }
        job->fn(job->context, index);
    }
}

static void CALLBACK tc_windows_worker(PTP_CALLBACK_INSTANCE instance,
                                      PVOID context, PTP_WORK work) {
    (void)instance;
    (void)work;
    tc_windows_run((tc_windows_job *)context);
}

int tc_parallel_for(size_t count, int threads, tc_parallel_fn fn, void *context,
                    _Atomic int *failed) {
    tc_windows_job job;
    PTP_WORK work = NULL;
    int index;

    job.count = count;
    job.failed = failed;
    job.fn = fn;
    job.context = context;
    atomic_init(&job.next_index, 0);
    if (threads > 1 && count > 1) {
        if ((size_t)threads > count) {
            threads = (int)count;
        }
        work = CreateThreadpoolWork(tc_windows_worker, &job, NULL);
        if (work != NULL) {
            for (index = 1; index < threads; index++) {
                SubmitThreadpoolWork(work);
            }
        }
    }

    tc_windows_run(&job);
    if (work != NULL) {
        /* The caller has drained the queue. Cancel work that has not started
         * and join active callbacks before their stack-owned job goes away. */
        WaitForThreadpoolWorkCallbacks(work, TRUE);
        CloseThreadpoolWork(work);
    }
    return 0;
}

#endif
