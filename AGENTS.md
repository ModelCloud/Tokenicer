<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
SPDX-License-Identifier: Apache-2.0 -->

# Tokenicer agent guide

Tokenicer encodes and decodes checkpoint files for LLM training and inference.
Its JIT C engine runs without the GIL and supports tiktoken-compatible byte-level
BPE, WordPiece and SentencePiece BPE/unigram.

| Where | What |
| --- | --- |
| `tokenicer/lean.py` | `load()`, the single loader; normalizers, pre-tokenizers, post-processors |
| `tokenicer/engines/` | Python engines: `tiktoken.Encoding`, `sentencepiece`, `wordpiece`, config, JIT build |
| `tokenicer/_native/` | Native C engine: BPE table, piece cache, parallel pool, encoder, CPython binding |
| `tokenicer/include/tokenicer_abi.h` | Published C ABI (`TOKENICER_ABI_VERSION`) |
| `tests/` | Unit, accuracy, fuzz, ABI, and import-isolation tests |
| `benchmarks/` | Benchmark scripts and the chart renderers |
| `docs/` | Mechanism reference: `native-engine.md`, `c-abi.md`, `lean-loading.md`, `tokenizer-engines.md` |

## Workflow

1. Reproduce the exact failure before editing. For accuracy, capture reference
   IDs from the release with `tokenizers` or `sentencepiece`.
2. Read [the contracts skill](.agents/skills/tokenicer-contracts/SKILL.md)
   before native, ABI, public signature, threading, cache, crash, regex,
   model family or accuracy work. Apply every relevant section.
3. First demonstrate the intended regression failure using release IDs for
   accuracy or ASan/fuzz for memory. Fix the owning engine or loader.
   Preserve Python and serialized fallbacks.
4. Run [validation](.agents/skills/tokenicer-contracts/references/validation.md)
   including affected tests, Ruff checks and native ASan where applicable.
   Report every skip.
5. Update `CHANGELOG.md` and matching docs. Mark public Python API and C ABI
   changes as breaking.

## Eight mandatory contracts

See [enforcement and rationale](docs/contracts.md). Reject violations even for speed.

1. Expose every low-level capability to C/C++. Extend the ABI table, bump
   `TOKENICER_ABI_VERSION` and test in `tests/test_abi.py`.
2. Support GIL=0 throughout. Declare `Py_MOD_GIL_NOT_USED`, synchronize shared
   mutations, key thread-local state by encoder ID and test each new entry concurrently.
3. Validate pointers, initialization and table sizes before use. Give allocations
   one owner and free on all paths. Malformed `tokenizer.json` must never crash.
4. Keep buffers per call or tied to their reusing object/thread with thread
   destructors. Prevent leaks and concurrency-driven memory growth.
5. Preserve IDs. Fall back to PCRE2 through PyPcre whenever fast splitting is unproven.
6. Match published encode and decode exactly on the model's text distribution.
7. Only proven post-training release bugs justify normalization. Require
   checkpoint-specific opt-in, tests and documentation.
8. Read `tokenizer.json`, `tokenizer.model`, `vocab.txt` and `tokenizer_config.json`
   directly. Never import `transformers` or `tokenizers` at runtime. Route
   unsupported lean stages through the serialized graph.

## Runtime and packaging

- **JIT only.** No compiled extension in a wheel or at install time. Source
  wheels only; the native module builds on first use into
  `~/.cache/tokenicer/native/<digest>`.
- **PyPcre is the only regular-expression engine.** Use `pypcre` (`import pcre`)
  in Python and PyPcre's ABI in native code. This applies to runtime code,
  tests, and repository tools. Do not use Python's `re`, the `regex` package,
  direct PCRE2 bindings, or any other regex engine. Upstream missing
  capabilities to PyPcre.
- **One loading API.** `tokenicer.load()` is the only entry point. No
  `from_pretrained`, no `load_serialized` export, no per-model loader in the
  public surface.
- **No behavior selected by environment variables.** Thread counts, JIT, and
  engine choice come from `RuntimeConfig`/`EngineConfig` arguments.
- **Small footprint.** Per-thread caches start small and grow only for large
  documents. Do not multiply memory by request concurrency.
- **Chat templates render in-house.** `tokenicer/chat_template.py` implements
  the Jinja2 subset the model families use. Jinja2 is an optional fallback for
  templates outside that subset, never a required dependency.
