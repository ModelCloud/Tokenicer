---
# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
name: tokenicer-contracts
description: Apply Tokenicer contracts to native, ABI, public API, cache, concurrency, crash, regex, model family and accuracy work.
---

# Tokenicer contracts

Before editing, read [the enforcement details](../../../docs/contracts.md)
and [repository rules](../../../AGENTS.md). Apply all relevant sections.
Add missing tests for touched rules in the same change. Past failures include
malformed files crashing, merge ranks returned as IDs and fast paths changing IDs.

## 1. Every low-level capability is reachable from C/C++

- Add the function pointer to `TokenicerApi`, bump `TOKENICER_ABI_VERSION`,
  and document return codes and ownership in the header comment.
- Append fields; never reorder. A new field goes at the end and the version
  changes.
- Validate arguments at the boundary: `NULL` encoder, `NULL` output, zero
  vocabulary, and out-of-range count return an error, never a dereference.
- Extend `tests/test_abi.py`; it compiles a real probe extension against the
  installed header.

## 2. Every path is GIL=0 thread-safe

- An encoder is immutable after creation and shareable across threads.
  Anything mutable is per-thread, keyed by the encoder id, with a thread-exit
  destructor.
- One-time initialization uses `pthread_once`, `atomic_flag`, or
  `calloc` + atomic publish. Never a bare `if (!ready) build();`.
- Release the GIL for the whole native call and touch no Python object while
  it is released.
- Add a concurrent test: several threads, one encoder, results equal to the
  serial path.

## 3. No use-before-init, no use-after-free

- Size tables from validated input. Reject an id that does not fit the table
  (`UINT32_MAX`, or a sparse id far beyond the vocabulary).
- Check every allocation, free on every error path, and keep one owner per
  allocation.
- Guard every copy with the destination capacity; a grow-and-retry loop
  returns a distinct "capacity too small" code, not a partial write.
- A fixed-width read past a blob is safe only because the allocation is
  padded for it. If you change the read, change the padding.
- Run the ASan build and the fuzz harness for any native change.

## 4. Do not retain memory longer than necessary

- Reuse is allowed only when bound to a lifetime: a per-thread scratch buffer
  with a destructor, or an immutable table owned by the encoder.
- The piece cache starts small and grows only for large documents, so many
  short-lived request threads stay small.
- Bound the token-ID cache by the vocabulary ID range and publish its slots
  atomically. Release cached references when the encoder is destroyed.
- If you add a cache, state its bound and eviction rule in the code.

## 5. Accuracy first, then speed

- A fast path applies only to a pattern it was written for, byte for byte.
- Anything unproven — another family, invalid UTF-8, a new case — falls back
  to PyPcre.
- Pair every performance claim with the correctness check that covers it.

## 6. 100% accurate with respect to the model release

- Compare against the release reference (`tokenizers` for `tokenizer.json`,
  `sentencepiece` for a `.model`), not against a previous Tokenicer run.
- Cover leading/trailing and repeated whitespace, newlines, CJK, emoji,
  punctuation runs, contractions, and byte-fallback pieces.
- Do not "fix" a model's tokenization to look nicer. Contract 7 is the only
  exception.

## 7. Per-model normalization only for genuine release bugs

- Scope it by checkpoint identity or an explicit opt-in flag, never a global
  default.
- Document the bug and the normalization in `docs/` and `CHANGELOG.md` with
  the evidence.
- Test the normalized and unnormalized paths so the divergence is visible.
- If the model can be served correctly without it, do not add it.

## 8. Consume Hugging Face files, never its API

- `tokenicer/lean.py` imports only the standard library and Tokenicer's own
  engines.
- The internal serialized graph engine handles stages outside the lean fast
  paths. Runtime code never imports Hugging Face Tokenizers.
- The public surface stays small: `load()`, `encode`/`decode`, the batch call,
  chat rendering, and the config objects. No `from_pretrained`, no
  `PreTrainedTokenizerBase`, no framework object in a signature.

## PyPcre-only regular expressions

Follow the [PyPcre rule](../../../AGENTS.md#runtime-and-packaging).

## Validation

Run the [test and style commands](references/validation.md), including ASan
for native changes. Complete the checklist before merge.

## Review checklist

- [ ] New capability is on the C ABI (contract 1).
- [ ] Every new entry point is safe under concurrent GIL=0 calls (contract 2).
- [ ] Every pointer and size is validated, and every path frees (contract 3).
- [ ] Every retained buffer is bound to a lifetime with a destructor (contract 4).
- [ ] The fast path fell back instead of guessing (contract 5).
- [ ] Ids were compared against the release reference on awkward cases (contract 6).
- [ ] Any normalization is model-scoped, documented, and tested both ways (contract 7).
- [ ] The lean path stayed free of framework imports (contract 8).
