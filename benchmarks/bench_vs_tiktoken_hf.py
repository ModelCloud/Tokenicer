# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Benchmark Tokenicer's native engine against tiktoken and HF tokenizers.

All three engines use the same checkpoint vocabulary and pre-tokenizer.

Usage:
    python benchmarks/bench_vs_tiktoken_hf.py /path/to/checkpoint
"""

from __future__ import annotations

import gzip
import json
import sys
import time
import unicodedata
from pathlib import Path

from tokenicer.lean import load


def corpus_text() -> str:
    path = Path(__file__).with_name("corpus") / "texts.jsonl.gz"
    parts: list[str] = []
    with gzip.open(path, "rt") as stream:
        for line in stream:
            item = json.loads(line)
            text = item.get("text") or item.get("content") or ""
            if text:
                parts.append(text)
    return "\n".join(parts)


def fit(text: str, size: int) -> str:
    if len(text) >= size:
        return text[:size]
    return (text * (size // max(1, len(text)) + 1))[:size]


def time_call(function, *, repeat: int, number: int) -> float:
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        for _ in range(number):
            function()
        samples.append((time.perf_counter() - start) / number)
    return min(samples)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    checkpoint = Path(argv[1])
    lean = load(checkpoint)
    ours = lean._backend
    print(f"native engine active: {getattr(ours, '_native_encoder', None) is not None}")

    import tiktoken
    from tokenizers import Tokenizer

    id_by_priority = {priority: ours._token_ids[token] for token, priority in ours._mergeable_ranks.items()}
    priority_by_id = {token_id: priority for priority, token_id in id_by_priority.items()}
    reference = tiktoken.Encoding(
        "bench",
        pat_str=ours._pat_str,
        mergeable_ranks=ours._mergeable_ranks,
        special_tokens={},
    )

    def reference_encode(value):
        return [id_by_priority[priority] for priority in reference.encode_ordinary(value)]

    def reference_decode(value):
        return reference.decode([priority_by_id[token_id] for token_id in value])

    hf = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    # tokenizers 1.0rc exposes encode/decode on a compiled view; 0.x exposes
    # them directly on Tokenizer.
    hf_engine = hf.compile() if hasattr(hf, "compile") else hf
    text = corpus_text()

    encode_cases = {
        "small (32 B)": 32,
        "medium (4 KiB)": 4096,
        "128K chars": 128 * 1024,
        "512K chars": 512 * 1024,
        "1M chars": 1 << 20,
    }
    print("\nENCODE")
    print(f"{'case':16s} {'engine':12s} {'ms':>10s} {'MB/s':>10s} {'Mtokens/s':>12s}")
    for label, size in encode_cases.items():
        sample = fit(text, size).replace("<|endoftext|>", " ")
        normalized = unicodedata.normalize("NFC", sample)
        expected = ours.encode_ordinary(normalized)
        assert reference_encode(normalized) == expected
        assert hf_engine.encode(normalized, add_special_tokens=False).ids == expected
        number = 1 if size > 100_000 else (10 if size > 1000 else 200)
        for name, function in (
            ("tokenicer", lambda: ours.encode_ordinary(normalized)),
            ("tiktoken", lambda: reference_encode(unicodedata.normalize("NFC", sample))),
            ("hf-rust", lambda: hf_engine.encode(normalized, add_special_tokens=False).ids),
        ):
            function()
            elapsed = time_call(function, repeat=5, number=number)
            print(
                f"{label:16s} {name:12s} {elapsed * 1000:10.4f} "
                f"{size / elapsed / 1e6:10.2f} {len(expected) / elapsed / 1e6:12.2f}"
            )

    tokens = ours.encode_ordinary(unicodedata.normalize("NFC", fit(text, 4 << 20).replace("<|endoftext|>", " ")))
    decode_cases = {
        "small (8 tok)": 8,
        "medium (1K tok)": 1024,
        "128K tok": 128 * 1024,
        "512K tok": 512 * 1024,
        "1M tok": 1 << 20,
    }
    print("\nDECODE")
    print(f"{'case':16s} {'engine':12s} {'ms':>10s} {'MB/s':>10s} {'Mtokens/s':>12s}")
    for label, count in decode_cases.items():
        sample = tokens[:count]
        expected = ours.decode(sample)
        assert reference_decode(sample) == expected
        assert hf_engine.decode(sample, skip_special_tokens=False) == expected
        number = 1 if count > 10_000 else (10 if count > 100 else 500)
        output_bytes = len(expected.encode())
        for name, function in (
            ("tokenicer", lambda: ours.decode(sample)),
            ("tiktoken", lambda: reference_decode(sample)),
            ("hf-rust", lambda: hf_engine.decode(sample, skip_special_tokens=False)),
        ):
            function()
            elapsed = time_call(function, repeat=5, number=number)
            print(
                f"{label:16s} {name:12s} {elapsed * 1000:10.4f} "
                f"{output_bytes / elapsed / 1e6:10.2f} {count / elapsed / 1e6:12.2f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
