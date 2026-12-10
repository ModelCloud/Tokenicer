# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare Tokenicer's Python and compiled engines on the bundled corpus."""

import argparse
import gzip
import hashlib
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

from datashoal import load

from tokenicer import engines
from tokenicer.engines._jit import kernels

CORPUS = Path(__file__).parent / "corpus" / "texts.jsonl.gz"
CORPUS_SHA = "512c42430cade7d5a9a6d009ba84389f5c21183118c485cbcde2774dc1e4a8e4"
MODELS = {
    "t5": (
        "google-t5/t5-small",
        "df1b051c49625cf57a3d0d8d3863ed4d13564fe4",
        "spiece.model",
        "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86",
    ),
    "llama": (
        "hf-internal-testing/llama-tokenizer",
        "d02ad6cb9dd2c2296a6332199fa2fdca5938fef0",
        "tokenizer.model",
        "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347",
    ),
    "qwen": (
        "Qwen/Qwen-7B",
        "ef3c5c9c57b252f3149c1408daf4d649ec8b6c85",
        "qwen.tiktoken",
        "b2b1b8dfb5cc5f024bafc373121c6aba3f66f9a5a0269e243470a1de16a33186",
    ),
}
QWEN_PATTERN = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"


def model_path(name, directory):
    repo, revision, filename, digest = MODELS[name]
    if directory:
        path = directory / filename
    else:
        path = load(repo, type="model", file=filename, revision=revision, download=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected vocabulary checksum for {path}")
    return str(path)


def codec(name, path, mode, *, batch=False):
    engine_config = engines.EngineConfig(jit=mode == "jit")
    if mode == "jit" and kernels(engine_config).__name__.endswith("._kernels"):
        raise RuntimeError("JIT fell back to Python")
    if name == "qwen":
        enc = engines.Encoding(
            "qwen",
            pat_str=QWEN_PATTERN,
            mergeable_ranks=engines.load_tiktoken_bpe(path),
            special_tokens={"<|endoftext|>": 151643},
            engine_config=engine_config,
        )
        if batch:
            return partial(enc.encode_batch, allowed_special="all"), enc.decode_batch
        return partial(enc.encode, allowed_special="all"), enc.decode
    sp = engines.SentencePieceProcessor(model_file=path, engine_config=engine_config)
    return sp.encode, sp.decode


def corpus_rows():
    with gzip.open(CORPUS, "rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != CORPUS_SHA:
        raise ValueError("Corpus checksum mismatch")
    return [(row["language"], row["text"]) for row in load(CORPUS, type="dataset")]


def compare_codec(model, mode, rows, codec_pair, ids, decoded):
    encode, decode = codec_pair
    for i, ((language, text), expected_ids, expected_text) in enumerate(zip(rows, ids, decoded, strict=True)):
        actual_ids = encode(text)
        actual_text = decode(expected_ids)
        if actual_ids != expected_ids or actual_text != expected_text:
            raise AssertionError(
                f"{model}/{mode} case {i} ({language}) {text!r}\n"
                f"ids {actual_ids!r} expected {expected_ids!r}\n"
                f"decode {actual_text!r} expected {expected_text!r}"
            )


def timed(fn, inputs, repeats):
    times = []
    for _ in range(repeats):
        start = perf_counter()
        for value in inputs:
            fn(value)
        times.append(perf_counter() - start)
    return median(times)


def bench_first_pass(model, path, mode, texts, count, repeats):
    load_times = []
    encode_times = []
    for _ in range(repeats):
        start = perf_counter()
        encode, decode = codec(model, path, mode)
        load_times.append(perf_counter() - start)
        encode_times.append(timed(encode, texts, 1))
        del encode, decode
    print(
        f"{model} {mode} load: {median(load_times) * 1000:.1f} ms; "
        f"first encode: {count / median(encode_times):,.0f} tokens/s",
        flush=True,
    )


def bench_threads(model, path, texts, repeats):
    encode, decode = codec(model, path, "jit", batch=True)
    ids = encode(texts, threads=1)
    decoded = decode(ids, threads=1)
    for label, fn, inputs, expected in (
        ("encode", encode, texts, ids),
        ("decode", decode, ids, decoded),
    ):
        for workers in (1, 2, 4, 8, 0):
            run = partial(fn, threads=workers)
            if run(inputs) != expected:
                raise AssertionError(
                    f"{model} {label} with {workers} workers differed from serial"
                )
            seconds = timed(run, [inputs], repeats)
            setting = "auto" if workers == 0 else str(workers)
            print(
                f"{model} {label} workers={setting}: {seconds * 1000:.2f} ms/batch",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["accuracy", "bench", "threads"])
    parser.add_argument("--model", choices=MODELS, action="append")
    parser.add_argument(
        "--model-dir",
        type=Path,
        help="Offline directory containing the three vocabulary files",
    )
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    rows = corpus_rows()
    texts = [text for _, text in rows]
    size = sum(len(text.encode()) for text in texts)
    for model in args.model or MODELS:
        path = model_path(model, args.model_dir)
        if args.action == "threads":
            bench_threads(model, path, texts, args.repeats)
            continue
        reference = codec(model, path, "python")
        ids = [reference[0](text) for text in texts]
        decoded = [reference[1](tokens) for tokens in ids]
        count = sum(map(len, ids))
        modes = ("python", "jit") if args.action == "bench" else ("jit",)
        for mode in modes:
            codecs = reference if mode == "python" else codec(model, path, mode)
            compare_codec(model, mode, rows, codecs, ids, decoded)
            encode, decode = codecs
            if args.action == "bench":
                bench_first_pass(model, path, mode, texts, count, args.repeats)
                for label, fn, inputs in (
                    ("encode", encode, texts),
                    ("decode", decode, ids),
                ):
                    seconds = timed(fn, inputs, args.repeats)
                    print(
                        f"{model} {mode} {label}: {count / seconds:,.0f} tokens/s "
                        f"{size / seconds / 1e6:.2f} source MB/s",
                        flush=True,
                    )
            else:
                print(
                    f"{model} {mode}: {len(rows)} cases passed ({count:,} tokens)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
