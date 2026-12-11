# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Benchmark Tokenicer's native engine against tiktoken and HF tokenizers.

All three engines use the same checkpoint vocabulary and pre-tokenizer.

Usage:
    python benchmarks/bench_vs_tiktoken_hf.py /path/to/checkpoint
"""

from __future__ import annotations

import gzip
import json
import os
import sys
import time
import unicodedata
from pathlib import Path

from tokenicer.engines.tiktoken import Encoding
from tokenicer.lean import load

# Match Tokenicer's default fan-out so the batched comparison is like-for-like.
# Set RAYON_NUM_THREADS explicitly to measure a different HF batch width.
os.environ.setdefault("RAYON_NUM_THREADS", "8")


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


def corpus_text() -> str:
    return "\n".join(corpus_documents())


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
    ours = getattr(lean, "_backend", None)
    if not isinstance(ours, Encoding):
        print("This benchmark requires a checkpoint using Tokenicer's tiktoken-compatible BPE engine.")
        return 2
    print(f"native engine active: {getattr(ours, '_native_encoder', None) is not None}")

    import tiktoken
    from tokenizers import Tokenizer

    id_by_priority = {
        priority: ours._token_ids[token]
        for token, priority in ours._mergeable_ranks.items()
    }
    priority_by_id = {
        token_id: priority for priority, token_id in id_by_priority.items()
    }
    reference = tiktoken.Encoding(
        "bench",
        pat_str=ours._pat_str,
        mergeable_ranks=ours._mergeable_ranks,
        special_tokens={},
    )

    def reference_encode(value):
        return [
            id_by_priority[priority] for priority in reference.encode_ordinary(value)
        ]

    def reference_decode(value):
        return reference.decode([priority_by_id[token_id] for token_id in value])

    def reference_encode_batch(values):
        rows = reference.encode_ordinary_batch(values, num_threads=8)
        return [[id_by_priority[priority] for priority in row] for row in rows]

    def reference_encode_batch_serial(values):
        rows = reference.encode_ordinary_batch(values, num_threads=1)
        return [[id_by_priority[priority] for priority in row] for row in rows]

    def reference_decode_batch(values):
        priorities = [[priority_by_id[token_id] for token_id in row] for row in values]
        return reference.decode_batch(priorities, num_threads=8)

    def reference_decode_batch_serial(values):
        priorities = [[priority_by_id[token_id] for token_id in row] for row in values]
        return reference.decode_batch(priorities, num_threads=1)

    hf = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    # tokenizers 1.0rc exposes encode/decode on a compiled view; 0.x exposes
    # them directly on Tokenizer.
    hf_engine = hf.compile() if hasattr(hf, "compile") else hf
    text = corpus_text()

    encode_cases = {
        "small (32 chars)": 32,
        "medium (4K chars)": 4096,
        "128K chars": 128 * 1024,
        "512K chars": 512 * 1024,
        "1M chars": 1 << 20,
    }
    print("\nENCODE")
    print(f"{'case':16s} {'engine':12s} {'ms':>10s} {'MB/s':>10s} {'Mtokens/s':>12s}")
    for label, size in encode_cases.items():
        sample = fit(text, size).replace("<|endoftext|>", " ")
        normalized = unicodedata.normalize("NFC", sample)
        input_bytes = len(normalized.encode("utf-8"))
        expected = ours.encode_ordinary(normalized)
        assert reference_encode(normalized) == expected
        assert hf_engine.encode(normalized, add_special_tokens=False).ids == expected
        number = 1 if size > 100_000 else (10 if size > 1000 else 200)
        for name, function in (
            ("tokenicer", lambda: ours.encode_ordinary(normalized)),
            ("tiktoken", lambda: reference_encode(normalized)),
            (
                "hf-rust",
                lambda: hf_engine.encode(normalized, add_special_tokens=False).ids,
            ),
        ):
            function()
            elapsed = time_call(function, repeat=5, number=number)
            print(
                f"{label:16s} {name:12s} {elapsed * 1000:10.4f} "
                f"{input_bytes / elapsed / 1e6:10.2f} {len(expected) / elapsed / 1e6:12.2f}"
            )

    tokens = ours.encode_ordinary(
        unicodedata.normalize("NFC", fit(text, 4 << 20).replace("<|endoftext|>", " "))
    )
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

    documents = corpus_documents()
    batch_cases = (
        ("256 x 4K chars", 256, 4 * 1024),
        ("64 x 16K chars", 64, 16 * 1024),
        ("16 x 64K chars", 16, 64 * 1024),
        ("4 x 256K chars", 4, 256 * 1024),
        ("1 x 1M chars", 1, 1 << 20),
    )

    def document_at(index: int, size: int) -> str:
        """Build a diverse document of `size` chars from consecutive corpus rows."""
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

    def batch_texts(count: int, size: int) -> list[str]:
        return [document_at(index, size) for index in range(count)]

    print("\nBATCH ENCODE")
    print(f"{'case':16s} {'engine':12s} {'ms':>10s} {'MB/s':>10s} {'Mtokens/s':>12s}")
    for label, count, size in batch_cases:
        texts = batch_texts(count, size)
        expected = [ours.encode_ordinary(value) for value in texts]
        assert reference_encode_batch(texts) == expected
        assert reference_encode_batch_serial(texts) == expected
        assert [
            row.ids for row in hf_engine.encode_batch(texts, add_special_tokens=False)
        ] == expected
        input_bytes = sum(len(value.encode("utf-8")) for value in texts)
        total_tokens = sum(len(row) for row in expected)
        for name, function in (
            ("tokenicer", lambda: ours.encode_ordinary_batch(texts)),
            (
                "tokenicer-1t",
                lambda: ours.encode_ordinary_batch(texts, threads=1),
            ),
            ("tiktoken", lambda: reference_encode_batch(texts)),
            ("tiktoken-1t", lambda: reference_encode_batch_serial(texts)),
            (
                "hf-rust",
                lambda: [
                    row.ids
                    for row in hf_engine.encode_batch(texts, add_special_tokens=False)
                ],
            ),
        ):
            function()
            elapsed = time_call(function, repeat=5, number=1)
            print(
                f"{label:16s} {name:12s} {elapsed * 1000:10.4f} "
                f"{input_bytes / elapsed / 1e6:10.2f} "
                f"{total_tokens / elapsed / 1e6:12.2f}"
            )

    print("\nBATCH DECODE")
    print(f"{'case':16s} {'engine':12s} {'ms':>10s} {'MB/s':>10s} {'Mtokens/s':>12s}")
    for label, count, size in batch_cases:
        texts = batch_texts(count, size)
        ids = [ours.encode_ordinary(value) for value in texts]
        expected = [ours.decode(row) for row in ids]
        assert reference_decode_batch(ids) == expected
        assert reference_decode_batch_serial(ids) == expected
        if hasattr(hf_engine, "decode_batch"):
            assert hf_engine.decode_batch(ids, skip_special_tokens=False) == expected
        else:
            assert [
                hf_engine.decode(row, skip_special_tokens=False) for row in ids
            ] == expected
        total_bytes = sum(len(value.encode()) for value in expected)
        total_tokens = sum(len(row) for row in ids)
        for name, function in (
            ("tokenicer", lambda: ours.decode_batch(ids)),
            ("tokenicer-1t", lambda: ours.decode_batch(ids, threads=1)),
            ("tiktoken", lambda: reference_decode_batch(ids)),
            ("tiktoken-1t", lambda: reference_decode_batch_serial(ids)),
            (
                "hf-rust",
                lambda: [
                    hf_engine.decode(row, skip_special_tokens=False) for row in ids
                ],
            ),
        ):
            function()
            elapsed = time_call(function, repeat=5, number=1)
            print(
                f"{label:16s} {name:12s} {elapsed * 1000:10.4f} "
                f"{total_bytes / elapsed / 1e6:10.2f} "
                f"{total_tokens / elapsed / 1e6:12.2f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
