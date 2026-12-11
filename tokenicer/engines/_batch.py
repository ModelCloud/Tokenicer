# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Ordered chunks for CPU-bound tokenization on free-threaded CPython."""

import sys
from concurrent.futures import ThreadPoolExecutor

from .config import default_threads


def map_batch(fn, items, threads, *, auto_parallel, worker_default=default_threads):
    size = len(items)
    if size < 2 or threads == 1:
        return [fn(item) for item in items]
    automatic = threads is None or threads <= 0
    if automatic:
        if (
            not auto_parallel
            or not hasattr(sys, "_is_gil_enabled")
            or sys._is_gil_enabled()
        ):
            return [fn(item) for item in items]
        # Amortize pool startup. Units are characters for encode and IDs for decode.
        if size < 16 or sum(map(len, items)) < 65536:
            return [fn(item) for item in items]
    if automatic:
        workers = min(size, worker_default())
    else:
        workers = min(size, threads)
    if workers == 1:
        return [fn(item) for item in items]
    chunk_size = max(1, (size + workers * 4 - 1) // (workers * 4))

    def run(start):
        return [fn(items[i]) for i in range(start, min(start + chunk_size, size))]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [
            item
            for chunk in pool.map(run, range(0, size, chunk_size))
            for item in chunk
        ]
