<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
SPDX-License-Identifier: Apache-2.0 -->

# Tokenicer contracts

These are the rules a change must satisfy. They are stated as contracts because
each one has been violated before at real cost: a crafted `tokenizer.json`
crashed the process, a merge rank was returned where a token id belonged, and a
"faster" path changed ids for a model family. Accuracy and safety come first;
speed is the reward for getting them right, never the reason to bend them.

`AGENTS.md` holds the short form. This page holds the long form, the reason for
each contract, and where it is enforced.

## 1. Every low-level capability is reachable from C/C++

**Contract.** If the engine can do it, a C/C++ consumer can do it through
`tokenicer/include/tokenicer_abi.h`. A capability that exists only on the
Python path is incomplete.

**Why.** The C ABI exists so another CPython extension can run the engine
without building Python lists or holding the GIL. A Python-only fast path
forces those consumers back onto the slow path, which defeats the reason the
ABI exists.

**How to satisfy it.**

- Add the function pointer to `TokenicerApi`, bump `TOKENICER_ABI_VERSION`, and
  document the semantics in the header comment (return codes, ownership,
  whether the caller or the library frees memory).
- Keep the table append-only within a version. A new field goes at the end and
  the version changes; never reorder existing fields.
- Validate every argument at the ABI boundary: a `NULL` encoder, a `NULL`
  output, a zero vocabulary, or an out-of-range count returns an error code,
  never a dereference.
- Extend `tests/test_abi.py`. It compiles a real probe extension against the
  installed header, so it catches both a missing symbol and a signature drift.

**Enforced by.** `tests/test_abi.py`, `tokenicer/_native/tc_abi.c`,
`tokenicer/include/tokenicer_abi.h`, `docs/c-abi.md`.

## 2. Every path is GIL=0 thread-safe

**Contract.** Every public entry point is safe to call concurrently on a
free-threaded build (`PYTHON_GIL=0`), with or without the GIL held.

**Why.** Serving and training run many requests at once. A single global
mutable buffer, a lazily initialized table without synchronization, or a
`static` cursor turns a throughput win into torn output or a crash.

**How to satisfy it.**

- An encoder is immutable after creation and may be shared by any number of
  threads. Anything mutable is per-thread, keyed by the encoder id, and freed
  by a thread-exit destructor.
- One-time initialization uses `pthread_once` / `atomic_flag` / `calloc` +
  atomic publish. Never a bare `if (!ready) build();`.
- The module declares `Py_MOD_GIL_NOT_USED` on 3.13+. Keep it that way.
- Release the GIL for the whole native call and never touch a Python object
  while it is released.
- Every new entry point gets a concurrent test: several threads, the same
  encoder, results equal to the serial path.

**Enforced by.** `tests/test_native_engine.py::test_native_is_thread_safe`,
`tests/test_fuzz_native.py`, `tokenicer/_native/tokenicer_native.c`
(`Py_MOD_GIL_NOT_USED`), `tokenicer/_native/tc_cache.c`,
`tokenicer/_native/tc_parallel.c`.

## 3. No use-before-init, no use-after-free

**Contract.** Every pointer is validated before it is dereferenced, every
allocation has one owner, and every path frees what it allocated. No input,
including a crafted `tokenizer.json`, may crash the process.

**Why.** The loader parses files from model hubs. A hostile or corrupt
`tokenizer.json` must produce an exception, not a segfault. A vocabulary id of
`UINT32_MAX` once wrapped the decode-table size to zero and then wrote past the
empty allocation; that is exactly the class of bug this contract forbids.

**How to satisfy it.**

- Size tables from validated input. Reject an id that does not fit the table
  (`UINT32_MAX`, or a sparse id far beyond the vocabulary) instead of trusting
  the caller's range.
- Check `malloc`/`realloc` results, and free on every error path. Prefer one
  function that owns the lifetime.
- Guard every copy with the destination capacity. A grow-and-retry loop must
  return a distinct "capacity too small" code, not a partial write.
- Keep the zero-padding rule: a fixed-width read past the end of a blob is
  safe only because the allocation is padded for it. If you change the read,
  change the padding.
- Treat a third-party matcher as unsafe for its documented preconditions. A
  UTF pattern is only valid over UTF-8, so validate the subject before calling
  PyPcre instead of trusting its JIT entry point to check.
- Check one-time thread-local key creation. If `pthread_key_create` fails, do
  not call `pthread_getspecific` on the uninitialized key; report no storage
  and take the slow path.
- Run the ASan build and the fuzz harness for any native change.

**Enforced by.** `tests/fuzz/fuzz_encoder.c`, `tests/test_fuzz_native.py`,
`tests/test_native_engine.py` (oversized-id cases), `tests/test_abi.py`
(invalid UTF-8 subjects), the ASan recipe in `AGENTS.md`.

## 4. Do not retain memory longer than necessary

**Contract.** A buffer or cache is either per-call or explicitly bound to the
object or thread that reuses it. Nothing is retained "just in case".

**Why.** Memory that outlives its use is a leak; memory that is shared across
threads to avoid an allocation is a data race. Both hide behind a benchmark
that looks good on one request.

**How to satisfy it.**

- Reuse is allowed when it is bound to a lifetime: a per-thread scratch buffer
  with a destructor, or an immutable table owned by the encoder object.
- A thread-local piece cache starts small (4k slots) and grows only for large
  documents, so 1024 short-lived request threads do not each hold a megabyte.
- The token-ID cache holds one reference per occupied slot and releases it
  when the encoder is destroyed. Slots are bounded by the vocabulary ID
  range and published atomically.
- If you add a cache, state its bound and its eviction rule in the code.

**Enforced by.** `tokenicer/_native/tc_cache.c` (tiers and destructor),
`tokenicer/_native/tokenicer_native.c` (scratch buffers and owned token IDs),
`tests/test_native_engine.py::test_native_encoder_lifecycle_is_stable`.

## 5. Accuracy first, then speed

**Contract.** A faster path that changes token ids is a bug, not an
optimization.

**Why.** The engine has a hand-written pre-tokenizer that reproduces PCRE2's
alternation order, `\s+(?!\S)` backtracking, and Unicode case folding. It is
fast because it is narrow. The moment it guesses, ids drift.

**How to satisfy it.**

- A fast path applies only to a pattern it was written for, byte for byte.
  Anything else — another model family, invalid UTF-8, an unproven case —
  falls back to PyPcre.
- Parity tests compare the fast path to PCRE2 on the corpus and on randomized
  Unicode documents.
- A performance claim in a PR or changelog is paired with the correctness check
  that covers it.

**Enforced by.** `tests/test_engine_corpus_accuracy.py`,
`tokenicer/_native/tc_scan.h` (fallback on `-1`), `benchmarks/engine_corpus.py`.

## 6. 100% accurate with respect to the model release

**Contract.** For a checkpoint's own text distribution, `encode` and `decode`
match the tokenizer that model was released with.

**Why.** A tokenizer that is "close" silently shifts every downstream score.
The model was trained on those exact ids.

**How to satisfy it.**

- Compare against the release reference (`tokenizers` for `tokenizer.json`,
  `sentencepiece` for a `.model` file), not against a previous Tokenicer run.
- Cover the awkward cases, not just "Hello world": leading and trailing
  whitespace, repeated spaces, newlines, CJK, emoji, punctuation runs,
  contractions, and byte-fallback pieces.
- Do not "fix" a model's tokenization to look nicer. Contract 7 is the only
  exception, and it is scoped.
- A new family ships with a parity test in `tests/test_lean.py` or
  `tests/test_engine_corpus_accuracy.py`.

**Enforced by.** `tests/test_engine_corpus_accuracy.py`, `tests/test_lean.py`,
`benchmarks/engine_corpus.py`.

## 7. Per-model normalization only for genuine release bugs

**Contract.** When a model's post-training tokenizer is provably broken, a
documented, model-scoped normalization is allowed. It is never a silent global
change.

**Why.** Some releases ship a tokenizer that cannot round-trip its own training
text. Users still need to run the model. The fix must not leak into other
models or hide the divergence.

**How to satisfy it.**

- Scope it by checkpoint identity or an explicit opt-in flag, never by a global
  default.
- Document the bug and the normalization in `docs/` and `CHANGELOG.md`, with a
  link to the evidence.
- Test the normalized path and the unnormalized path, so the divergence is
  visible rather than assumed away.
- If the model can be served correctly without it, do not add it.

## 8. Consume Hugging Face files, never its API

**Contract.** Tokenicer reads `tokenizer.json`, `tokenizer.model`,
`vocab.txt`, `spiece.model`, and `tokenizer_config.json` directly. The runtime
never imports `transformers` or `tokenizers`, and the public API never
exposes their object model.

**Why.** Those frameworks are heavy, version-sensitive, and their tokenizer
classes rewrite the graph. Reading the files directly is what makes the lean
loader fast and predictable.

**How to satisfy the surface.**

- `tokenicer/lean.py` imports only the standard library and Tokenicer's own
  engines.
- The internal serialized graph engine handles model types and graph
  features outside the lean fast paths. Use Hugging Face Tokenizers in tests
  and benchmarks to check parity.
- The public surface stays small: `load()`, `encode`/`decode`, the batch call,
  chat rendering, and the config objects. No `from_pretrained`, no
  `PreTrainedTokenizerBase`, no framework object in a signature.
- A test asserts the lean loader leaves `transformers` and `tokenizers` out of
  `sys.modules`.

**Enforced by.**
`tests/test_lean.py::test_lean_loader_does_not_import_transformers_or_tokenizers`,
`tests/test_cache_import_scope.py`, `tests/standalone_native_wheel_smoke.py`.

## Regular expressions

All regular expressions in Tokenicer code, tests, and tools use PyPcre. Python
code imports `pcre`. Native code uses PyPcre's ABI. Python's `re`, direct PCRE2
bindings, and every other regex engine are prohibited. Add missing capabilities
upstream in PyPcre.

## Review checklist

Before opening a pull request, answer each line:

- [ ] Does the change add a capability? Is it on the C ABI (contract 1)?
- [ ] Is every new entry point safe under concurrent GIL=0 calls (contract 2)?
- [ ] Did I validate every pointer and size, and free on every path (contract 3)?
- [ ] Is every retained buffer bound to a lifetime with a destructor (contract 4)?
- [ ] Did the fast path fall back instead of guessing (contract 5)?
- [ ] Did I compare ids against the release reference on the awkward cases (contract 6)?
- [ ] If I normalized, is it model-scoped, documented, and tested both ways (contract 7)?
- [ ] Did the lean path stay free of framework imports (contract 8)?
