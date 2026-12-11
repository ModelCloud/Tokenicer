# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare the native Tokenicer engine with tiktoken on the local corpus.

Usage:
    python benchmarks/native_engine.py /path/to/qwen.tiktoken
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

from tokenicer.engines.tiktoken import Encoding, load_tiktoken_bpe
from tokenicer.local_asset import _QWEN_PRETOKENIZE


def corpus() -> list[str]:
    path = Path(__file__).with_name("corpus") / "texts.jsonl.gz"
    texts: list[str] = []
    with gzip.open(path, "rt") as stream:
        for line in stream:
            item = json.loads(line)
            text = item.get("text") or item.get("content") or ""
            if text:
                texts.append(text)
    return texts


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    ranks = load_tiktoken_bpe(argv[1])
    texts = corpus()
    blob = "\n".join(texts)
    blob_bytes = len(blob.encode("utf-8"))
    batch_bytes = sum(len(text.encode("utf-8")) for text in texts)
    ours = Encoding(
        "bench", pat_str=_QWEN_PRETOKENIZE, mergeable_ranks=ranks, special_tokens={}
    )
    print(f"native engine: {ours._native_encoder is not None}")
    print(f"documents: {len(texts)}  characters: {len(blob)}")

    reference = None
    try:
        import tiktoken

        reference = tiktoken.Encoding(
            "bench", pat_str=_QWEN_PRETOKENIZE, mergeable_ranks=ranks, special_tokens={}
        )
        assert ours.encode_ordinary(blob) == reference.encode_ordinary(blob)
    except ImportError:
        pass

    for name, function in (
        ("native", ours.encode_ordinary),
        ("tiktoken", reference.encode_ordinary if reference else None),
    ):
        if function is None:
            continue
        function(blob)
        start = time.perf_counter()
        for _ in range(5):
            count = len(function(blob))
        elapsed = (time.perf_counter() - start) / 5
        print(
            f"{name:9s} {elapsed * 1000:8.2f} ms  {blob_bytes / elapsed / 1e6:7.2f} MB/s  {count} tokens"
        )

    if ours._native_encoder is not None:
        from tokenicer.engines import EngineConfig
        from tokenicer.engines._jit import native

        backend = native(EngineConfig())
        print(
            f"cpu {backend.cpu_count()}  physical {backend.physical_cores()}  "
            f"default threads {backend.default_threads()}"
        )
    for threads in (0, 1, 2, 4, 8, 16, 32):
        ours.encode_ordinary_batch(texts, threads=threads)
        start = time.perf_counter()
        for _ in range(3):
            ours.encode_ordinary_batch(texts, threads=threads)
        elapsed = (time.perf_counter() - start) / 3
        print(
            f"batch {threads:2d}  {elapsed * 1000:8.2f} ms  {batch_bytes / elapsed / 1e6:7.2f} MB/s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
