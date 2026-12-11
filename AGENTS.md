<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
SPDX-License-Identifier: Apache-2.0 -->

# Tokenicer agent guide

This file governs the whole repository. It is the map: **what** Tokenicer is,
**where** things live, **when** to do each step of a change, and **why** the
hard rules exist. The **how** lives in the skills under `.agents/skills/`.
Read every skill the [skill map](#skill-map) routes your task to before
editing.

## What this repository is

Tokenicer is a standalone tokenizer for LLM training and inference. It reads a
checkpoint's own tokenizer files and encodes/decodes through its own engines:
byte-level BPE (tiktoken-compatible), WordPiece, and SentencePiece BPE/unigram.
The hot path is a native C engine built at first use (JIT), running with the
GIL released.

| Where | What |
| --- | --- |
| `tokenicer/lean.py` | `load()`, the single loader; normalizers, pre-tokenizers, post-processors |
| `tokenicer/engines/` | Python engines: `tiktoken.Encoding`, `sentencepiece`, `wordpiece`, config, JIT build |
| `tokenicer/_native/` | Native C engine: BPE table, piece cache, parallel pool, encoder, CPython binding |
| `tokenicer/include/tokenicer_abi.h` | Published C ABI (`TOKENICER_ABI_VERSION`) |
| `tests/` | Unit, accuracy, fuzz, ABI, and import-isolation tests |
| `benchmarks/` | Benchmark scripts and the chart renderers |
| `docs/` | Mechanism reference: `native-engine.md`, `c-abi.md`, `lean-loading.md`, `tokenizer-engines.md` |
| `.agents/skills/` | Task workflows; each `SKILL.md` starts with an at-a-glance summary |

## When: the life of a change

1. **Reproduce first.** Run the exact failing command before editing. For an
   accuracy bug, get the reference ids from the model's own release files
   (`tokenizers` / `sentencepiece`), not from memory.
2. **Route.** Pick the skills from the [skill map](#skill-map) and read them.
3. **Write the regression first.** It must fail on the broken code for the
   intended reason. Accuracy regressions compare ids against the release
   reference; memory bugs need an ASan or fuzz case.
4. **Fix at the owner.** Fix the engine or loader that is wrong, not the caller.
   Keep the Python fallback and the serialized fallback working.
5. **Validate honestly.** Run the affected tests, the ASan build for native
   changes, and `ruff check`/`ruff format --check`. Report every skip.
6. **Document.** Update `CHANGELOG.md` and the matching `docs/` page. A change
   to the public Python API or the C ABI is a breaking change and must say so.

## Why: the Tokenicer contracts

These eight contracts override convenience. Each has been broken before at real
cost, so a change that violates one is rejected even if it is faster.
`docs/contracts.md` is the long form; this is the rule you must be able to
state in review.

1. **Every low-level capability is reachable from C/C++.** If the engine can do
   it, the C ABI exposes it (or a new ABI version does). A Python-only fast path
   that a C consumer cannot call is incomplete. Add the table entry, bump
   `TOKENICER_ABI_VERSION`, and extend `tests/test_abi.py`.
2. **Every path is GIL=0 thread-safe.** No global mutable state without
   synchronization; per-thread state lives in a thread-local keyed by the
   encoder id. The module declares `Py_MOD_GIL_NOT_USED`. Every new entry point
   gets a concurrent test.
3. **No use-before-init, no use-after-free.** Every pointer is validated before
   dereference, every allocation is owned by one function and freed on every
   path, and every table is sized from validated input. A crafted
   `tokenizer.json` must not crash the process.
4. **Do not retain memory longer than necessary.** Caches and buffers are
   either per-call or explicitly bound to the object/thread that reuses them.
   A thread-local cache must have a destructor. Never leak to make a benchmark
   look better.
5. **Accuracy first, then speed.** A faster path that changes ids is a bug. The
   fast pre-tokenizer falls back to PCRE2 whenever it cannot prove parity.
6. **100% accurate with respect to the model release.** Encode and decode must
   match the checkpoint's published tokenizer for its own text distribution.
   Verify against the release files; do not "improve" a model's tokenization.
7. **Per-model normalization is allowed only for genuine release bugs.** When a
   model's post-training tokenizer is provably broken, a documented,
   model-scoped normalization is allowed. It must be opt-in by checkpoint
   identity, tested, and explained in the docs. It is never a silent global
   change.
8. **Consume Hugging Face files, never its API.** Tokenicer reads
   `tokenizer.json`, `tokenizer.model`, `vocab.txt`, and `tokenizer_config.json`
   directly. `lean.py` must not import `transformers` or `tokenizers`; the
   serialized fallback in `local_asset.py` is the only place a framework
   runtime may appear, and it is not part of the public lean API.

## Invariants that override convenience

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

## Skill map

| Task | Skill |
| --- | --- |
| Any change to the native engine, the C ABI, or a public Python signature | `$tokenicer-contracts` |
| Native memory, threading, or a crash report | `$tokenicer-contracts` (memory and GIL sections) |
| A new model family or an accuracy mismatch | `$tokenicer-contracts` (accuracy section) |
| Any regular-expression change | `$tokenicer-contracts` (PyPcre section) |

## Validation commands

```bash
# unit, accuracy, fuzz, ABI
PYTHONPATH=. python -m pytest tests -q --ignore=tests/test_loop_models.py

# native memory safety
PYINC=$(python -c "import sysconfig;print(sysconfig.get_paths()['include'])")
PYPCRINC=$(python -c "import pcre,os;print(os.path.join(os.path.dirname(pcre.__file__),'include'))")
cc -O1 -g -fPIC -shared -std=c11 -fsanitize=address \
  -I"$PYINC" -Itokenicer/_native -Itokenicer/include -I"$PYPCRINC" \
  tokenicer/_native/*.c -o /tmp/asan/_toknicer.so -pthread
LD_PRELOAD=$(cc -print-file-name=libasan.so) ASAN_OPTIONS=detect_leaks=0 \
  TOKENICER_NATIVE_MODULE=/tmp/asan/_toknicer.so \
  python -m pytest tests/test_native_engine.py tests/test_fuzz_native.py -q

# style
python -m ruff check tokenicer tests benchmarks
python -m ruff format --check tokenicer tests benchmarks
```
