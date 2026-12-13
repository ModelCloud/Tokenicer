# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure decode memory and throughput against token count.

Usage:
    python benchmarks/decode_memory.py /path/to/qwen.tiktoken

Each request size runs in its own process so the reported peak and retained
heap describe that call alone.  Peak is sampled with glibc ``mallinfo2`` while
the decode runs; retained is the scratch that stays allocated for the next call.
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
import threading
import time

from tokenicer.engines.tiktoken import Encoding, load_tiktoken_bpe
from tokenicer.local_asset import _QWEN_PRETOKENIZE


class _MallInfo2(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_size_t)
        for name in (
            "arena", "ordblks", "smblks", "hblks", "hblkhd",
            "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost",
        )
    ]


def _heap_reader():
    libc = ctypes.CDLL("libc.so.6")
    libc.mallinfo2.restype = _MallInfo2

    def heap() -> int:
        info = libc.mallinfo2()
        return info.uordblks + info.hblkhd

    return heap


def _measure(encoding: Encoding, ids: list[int], heap) -> tuple[float, int, int, int]:
    before = heap()
    peak = [before]
    stop = [False]

    def sampler():
        while not stop[0]:
            peak[0] = max(peak[0], heap())

    thread = threading.Thread(target=sampler, daemon=True)
    thread.start()
    started = time.perf_counter()
    output = encoding.decode_bytes(ids)
    elapsed = time.perf_counter() - started
    stop[0] = True
    thread.join()
    retained = heap() - before
    return elapsed, len(output), peak[0] - before, retained


_SIZES = (1_000, 100_000, 1_000_000, 4_000_000)


def _one(path: str, count: int) -> int:
    ranks = load_tiktoken_bpe(path)
    encoding = Encoding(
        "decode-memory", pat_str=_QWEN_PRETOKENIZE, mergeable_ranks=ranks,
        special_tokens={},
    )
    if encoding._native_encoder is None:
        print("native engine unavailable")
        return 1
    # Warm the encoder without touching the decode scratch, so the measured
    # retained heap is the scratch this call actually needs.
    encoding.decode_single_token_bytes(0)
    heap = _heap_reader()
    # One repeating id keeps the comparison about buffers, not vocabulary size.
    ids = [0] * count
    elapsed, size, peak, retained = _measure(encoding, ids, heap)
    gib = size / (1 << 30)
    print(f"{count:10d} {size:10d} {elapsed * 1e3:8.2f} {gib / elapsed:7.2f} "
          f"{peak / (1 << 20):9.2f} {retained / (1 << 20):13.2f} "
          f"{retained / count:8.2f}", flush=True)
    return 0


def main(argv: list[str]) -> int:
    if len(argv) == 4 and argv[1] == "--size":
        return _one(argv[3], int(argv[2]))
    if len(argv) != 2:
        print(__doc__)
        return 2
    print(f"{'tokens':>10s} {'bytes':>10s} {'ms':>8s} {'GB/s':>7s} "
          f"{'peak MiB':>9s} {'retained MiB':>13s} {'B/token':>8s}", flush=True)
    for count in _SIZES:
        subprocess.run(
            [sys.executable, __file__, "--size", str(count), argv[1]],
            check=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
