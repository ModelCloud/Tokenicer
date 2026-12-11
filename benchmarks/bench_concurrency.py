# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Sweep concurrent batch encode/decode requests from 1 to 1024.

Each request encodes a fixed 64 KiB batch (16 x 4 KiB documents).  The
script reports wall throughput and per-request latency for Tokenicer,
tiktoken, and the Rust tokenizers 1.0rc batch path.

Usage:
    python benchmarks/bench_concurrency.py /path/to/checkpoint
"""

from __future__ import annotations

import gzip
import json
import statistics
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tokenicer.engines.tiktoken import Encoding
from tokenicer.lean import load


def corpus_documents() -> list[str]:
    path = Path(__file__).with_name("corpus") / "texts.jsonl.gz"
    parts: list[str] = []
    with gzip.open(path, "rt") as stream:
        for line in stream:
            item = json.loads(line)
            text = item.get("text") or item.get("content") or ""
            if text:
                parts.append(text)
    return parts


def document_at(documents: list[str], index: int, size: int) -> str:
    parts: list[str] = []
    total = 0
    cursor = index
    while total < size:
        piece = documents[cursor % len(documents)]
        parts.append(piece)
        total += len(piece) + 1
        cursor += 1
    return unicodedata.normalize(
        "NFC", "\n".join(parts)[:size].replace("<|endoftext|>", " ")
    )


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(len(ordered) * fraction))
    return ordered[index]


def run_level(
    function, concurrency: int, requests: int, repeats: int = 3
) -> tuple[float, list[float]]:
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(lambda _: function(), range(concurrency)))
        best_wall = float("inf")
        best_latencies: list[float] = []

        def task(_):
            start = time.perf_counter()
            function()
            return (time.perf_counter() - start) * 1000.0

        for _ in range(repeats):
            start = time.perf_counter()
            latencies = list(pool.map(task, range(requests)))
            wall = time.perf_counter() - start
            if wall < best_wall:
                best_wall = wall
                best_latencies = latencies
    return best_wall, best_latencies


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    checkpoint = Path(argv[1])
    documents = corpus_documents()
    texts = [document_at(documents, index, 4 * 1024) for index in range(16)]
    total_bytes = sum(len(text.encode("utf-8")) for text in texts)

    from tokenizers import Tokenizer

    lean = load(checkpoint)
    ours = getattr(lean, "_backend", None)
    if not isinstance(ours, Encoding):
        print("This benchmark requires a checkpoint using Tokenicer's tiktoken-compatible BPE engine.")
        return 2
    hf = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    hf_engine = hf.compile() if hasattr(hf, "compile") else hf

    def tokenicer_encode():
        return ours.encode_ordinary_batch(texts, threads=1)

    def hf_encode():
        return [hf_engine.encode(text, add_special_tokens=False).ids for text in texts]

    ids = tokenicer_encode()

    def tokenicer_decode():
        return ours.decode_batch(ids, threads=1)

    def hf_decode():
        return [hf_engine.decode(row, skip_special_tokens=False) for row in ids]

    tokenicer_output_bytes = sum(len(text.encode("utf-8")) for text in tokenicer_decode())
    hf_output_bytes = sum(len(text.encode("utf-8")) for text in hf_decode())

    concurrency_levels = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
    engines = (
        ("encode", "tokenicer", tokenicer_encode, total_bytes),
        ("encode", "hf-rust", hf_encode, total_bytes),
        ("decode", "tokenicer", tokenicer_decode, tokenicer_output_bytes),
        ("decode", "hf-rust", hf_decode, hf_output_bytes),
    )

    print(f"batch: 16 x up to 4K characters = {total_bytes} UTF-8 input bytes")
    print(
        f"{'op':7s} {'engine':10s} {'conc':>5s} {'reqs':>6s} "
        f"{'wall ms':>9s} {'MB/s':>8s} {'req/s':>9s} {'p50 ms':>8s} {'p99 ms':>8s}"
    )
    for op, name, function, byte_count in engines:
        for concurrency in concurrency_levels:
            requests = max(64, concurrency * 2)
            wall, latencies = run_level(function, concurrency, requests)
            print(
                f"{op:7s} {name:10s} {concurrency:5d} {requests:6d} "
                f"{wall * 1000:9.2f} {requests * byte_count / wall / 1e6:8.2f} "
                f"{requests / wall:9.2f} {statistics.median(latencies):8.2f} "
                f"{percentile(latencies, 0.99):8.2f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
