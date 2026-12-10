# Native tokenizer engine

Tokenicer ships a native C engine for byte-level BPE encoding. It is
compiled on first use into the same per-user JIT cache as the Cython kernels;
Tokenicer publishes source wheels only and never compiles an extension during
`pip install`.

The engine is used by the tiktoken-compatible `Encoding` class. It reproduces
the reference token ids exactly (validated against `tiktoken` and the
Tokenicer corpus), releases the GIL for every hot loop, and is safe to call
from any number of threads at once.

PyPcre 0.7.0 or newer is required: that release ships the `pypcre._abi`
capsule and the `pcre/include/pypcre_abi.h` header the engine consumes. If the
JIT build fails for another reason (no compiler, unsupported platform),
Tokenicer falls back to the compiled Cython kernels.

## Design

| Layer | File | Responsibility |
| --- | --- | --- |
| ABI | `pcre/include/pypcre_abi.h` (from PyPcre) | The stable C ABI the engine consumes. Tokenicer never links PCRE2 or compiles its own regex binding. |
| BPE table | `tc_bpe.c` | Immutable open-addressed vocabulary index, direct one- and two-byte rank tables, heap and short-piece mergers. |
| Pre-tokenizer | `tc_regex.c` | Thin wrapper over PyPcre's `compile`/`next_match` ABI. PyPcre owns PCRE2, JIT, and per-thread match state. |
| Cache | `tc_cache.c` | Thread-local bounded piece cache keyed by an encoder id. |
| Fan-out | `tc_parallel.c` | Persistent POSIX worker pool with dynamic work claiming; the calling thread participates. Threads are created lazily once, never per batch. |
| Binding | `tokenicer_native.c` | Immutable `Encoder` type, GIL release, batch API, error mapping. |

### GIL and free-threading

`Encoder` is immutable after construction. `encode_ordinary`,
`encode_single_piece`, and `encode_batch` copy the input pointer while holding
the GIL, then run the entire regex + BPE pipeline with the GIL released. No
Python object is touched inside the released region. The module declares
`Py_MOD_GIL_NOT_USED` on Python 3.13+ so free-threaded builds can call it
concurrently.

The regex layer is PyPcre's C ABI, not a private PCRE2 binding. Tokenicer
imports `pcre`, takes the `pypcre._abi` capsule, and calls the function table.
If the engine needs a new low-level regex operation, the operation is added to
PyPcre and the ABI version is bumped; Tokenicer does not grow a second regex
compiler.

### Memory safety

- Every allocation is checked and owned by one function; every error path
  frees what it allocated.
- The Python type owns exactly one `tc_encoder`; `tp_dealloc` frees it once.
- Batch buffers are zero-initialised and freed after the GIL is reacquired.
- The piece cache is thread-local and keyed by a monotonically increasing
  encoder id, so a recycled address can never serve another vocabulary.
- The thread-local cache is bounded (about 3.5 MB per active thread) and is
  released by a thread-exit destructor; PyPcre releases its per-thread match
  state the same way.
- The test suite runs the engine under AddressSanitizer and under both
  `PYTHON_GIL=1` and `PYTHON_GIL=0`.

### Threads and `RuntimeConfig`

`encode_ordinary_batch`, `encode_batch`, and `decode_batch` accept a `threads`
keyword. Pass `runtime=RuntimeConfig(threads=N)` to an `Encoding`,
`SentencePieceProcessor`, or `tokenicer.load(...)` to set the instance default;
the per-call keyword overrides it. There is no environment-variable switch.

`threads=0` (the default) selects the optimal count: the number of physical
cores touched by the process' CPU affinity mask, capped at 8. SMT siblings are
not counted, because the per-item regex and merge work is smaller than the
cost of a second hyperthread. `threads=1` runs inline. Explicit values are
honored up to the number of items.

The C fan-out uses a process-wide worker pool. A batch registers a job and the
calling thread also claims items, so small batches never pay for wake-ups and
repeated batches never create threads. The pool grows only when a caller asks
for a larger fan-out than it has seen before.

### Performance

Measured on the Tokenicer corpus (12,305 documents, ~1 MB, Qwen vocabulary)
with the Qwen pre-tokenization pattern, one core:

| Engine | Time | Throughput |
| --- | ---: | ---: |
| Tokenicer native | ~11.6 ms | ~90 MB/s |
| `tiktoken` 0.14 | ~147 ms | ~7 MB/s |

`encode_ordinary_batch` fans the same work across cores. On the benchmark host
(32 logical CPUs, 16 physical cores visible, 8 chosen by default), the long-
context and concurrent-request tables below show the scaling. More workers
than physical cores lose time to scheduling and cache traffic, which is why
the default is capped instead of using every logical CPU.

### Fast pre-tokenizer

PCRE2 is excellent at finding one match, but a tokenizer needs one match per
piece: a 64 KiB document is about 14k JIT entries, and the per-entry overhead
dominates. For the two pattern spellings used by the GPT-2/Qwen family and the
Llama-3 family, the engine walks the UTF-8 subject once with a hand-written
scanner that applies the same alternation in the same order:

```
(?i:'s|'t|'re|'ve|'m|'ll|'d)
|[^\r\n\p{L}\p{N}]?\p{L}+
|\p{N}{1,max_digits}
| ?[^\s\p{L}\p{N}]+[\r\n]*
|\s*[\r\n]+
|\s+(?!\S)
|\s+
```

`max_digits` is 1 for Qwen/GPT-2 and 3 for Llama-3. Unicode `\p{L}` and
`\p{N}` come from a compact BMP bitmap plus a binary search for supplementary
planes; the ranges are generated from the Unicode Character Database and
verified against PCRE2 over every code point. The scanner reproduces PCRE2's
backtracking for `\s+(?!\S)` (it leaves the final whitespace character for the
next branch) and its Unicode case folding for `'s` (including U+017F).

Any other pattern, and any subject that is not valid UTF-8, falls back to
PCRE2. The fast path is selected by an exact pattern match, so it cannot
change token ids for a pattern it was not written for. Tests compare the
scanner with PCRE2 on the corpus and on 25k randomized Unicode documents for
both pattern families.

### Shared token-id objects

Building a Python list of token ids is one allocation per token. On CPython
3.12+ the engine publishes one immortal `int` per id and reuses it: an
immortal object's refcount never changes, so any number of threads can share
it without touching a cache line. After warm-up, list construction is a
pointer store instead of an allocation. On older runtimes, or when the
runtime does not export `_Py_SetImmortal`, the engine falls back to ordinary
`PyLong` allocation.

### Adaptive piece cache

The thread-local piece cache starts at 4k slots (~160 KiB per thread) so a
process with hundreds of short-lived request threads does not pay megabytes
per thread. A thread that encodes a document of 128 KiB or more grows its own
cache to 32k or 128k slots; large-document encoding is normally a single
thread, so the extra memory is not multiplied by request concurrency. This
keeps the 1 MiB single-document path at ~9 ms while the 1024-concurrent
small-document path uses the small tier.

Pieces of eight bytes or fewer keep their bytes inline in the cache entry, so
a hit is one key compare and no second read into the key blob. The encoder
acquires the thread cache once per call instead of once per piece, and
one- and two-byte pieces are emitted straight from the direct rank tables
without touching the cache at all.

### Class tables and fused scan

The scanner classifies ASCII bytes and the two-byte UTF-8 range
U+0080..U+07FF from two small tables that stay in L1; only three- and
four-byte sequences reach the 64 KiB BMP bitmap. The scanner itself lives in
`tc_scan.h`, so the encoder instantiates it with its piece handler inlined
and pays no indirect call per piece.

Decode packs each token's byte offset and length into one 32-bit word when
the blob fits 24 bits and every token is shorter than 256 bytes (the common
case), halving the lookup table, and reuses a per-thread output buffer so a
row decode does not allocate. Token ids are read from CPython's compact
integer digit when available, avoiding the general overflow-checked
conversion for every id.

### Long-context benchmark

Qwen1.5 vocabulary and pre-tokenizer, one core, NFC-normalized corpus text.
`tokenizers` is the Rust 1.0.0rc5 release; the tiktoken reference maps the
checkpoint's merge priorities back to its token ids.

| Input | Tokenicer encode | tiktoken encode | HF Rust 1.0rc encode |
| --- | ---: | ---: | ---: |
| 32 B | 0.0004 ms | 0.0032 ms | 0.0010 ms |
| 4 KiB | 0.020 ms | 0.378 ms | 0.046 ms |
| 128K chars | 0.92 ms (142 MB/s) | 14.70 ms | 3.33 ms |
| 512K chars | 4.15 ms (126 MB/s) | 74.23 ms | 14.69 ms |
| 1M chars | 9.25 ms (113 MB/s) | 147.15 ms | 30.34 ms |

| Output | Tokenicer decode | tiktoken decode | HF Rust 1.0rc decode |
| --- | ---: | ---: | ---: |
| 8 tokens | 0.0002 ms | 0.0009 ms | 0.0003 ms |
| 1K tokens | 0.0081 ms (584 MB/s) | 0.0678 ms | 0.0229 ms |
| 128K tokens | 1.64 ms (293 MB/s) | 10.94 ms | 3.81 ms |
| 512K tokens | 6.80 ms (285 MB/s) | 51.37 ms | 16.13 ms |
| 1M tokens | 13.86 ms (279 MB/s) | 107.30 ms | 32.49 ms |

The native decoder is a straight byte-concatenation pass with the GIL
released; it is roughly 2x faster than the Rust 1.0rc decoder at every
long-context size.

### Small, medium, and large

Single core, Qwen1.5 vocabulary, best of N on a shared 32-CPU host. `GB/s` is
decimal (10^9 bytes/s) and counts UTF-8 input bytes for encode and decoded
bytes for decode. "Speedup" is the other engine's time divided by Tokenicer's.

![Encode and decode throughput and speedup](assets/speedup.png)

`x` is the other engine's time divided by Tokenicer's; `%` is the percentage
reduction in wall time (`x - 1`), so `3.58x` is `258%` faster.

Encode:

| Size | Tokenicer ms | Tokenicer GB/s | HF 1.0rc ms | HF GB/s | HF x | HF % | tiktoken ms | tiktoken GB/s | tiktoken x | tiktoken % |
| --- | ---: | ---: | ----: | ---: | ---: | ---: | ----: | ---: | ---: | ---: |
| 32 B | 0.0004 | 0.082 | 0.0010 | 0.032 | 2.50x | 150% | 0.0032 | 0.010 | 8.00x | 700% |
| 4 KiB | 0.0205 | 0.200 | 0.0452 | 0.091 | 2.20x | 120% | 0.3754 | 0.011 | 18.31x | 1731% |
| 128K | 0.9288 | 0.141 | 3.3212 | 0.039 | 3.58x | 258% | 14.7262 | 0.009 | 15.86x | 1486% |
| 512K | 4.1822 | 0.125 | 14.6781 | 0.036 | 3.51x | 251% | 70.8967 | 0.007 | 16.95x | 1595% |
| 1M | 9.3024 | 0.113 | 30.5152 | 0.034 | 3.28x | 228% | 150.1638 | 0.007 | 16.14x | 1514% |

Decode:

| Size | Tokenicer ms | Tokenicer GB/s | HF 1.0rc ms | HF GB/s | HF x | HF % | tiktoken ms | tiktoken GB/s | tiktoken x | tiktoken % |
| --- | ---: | ---: | ----: | ---: | ---: | ---: | ----: | ---: | ---: | ---: |
| 8 tok | 0.0002 | 0.105 | 0.0003 | 0.076 | 1.50x | 50% | 0.0009 | 0.026 | 4.50x | 350% |
| 1K | 0.0081 | 0.583 | 0.0224 | 0.210 | 2.77x | 177% | 0.0684 | 0.069 | 8.44x | 744% |
| 128K | 1.6594 | 0.289 | 3.8750 | 0.124 | 2.34x | 134% | 11.0734 | 0.043 | 6.67x | 567% |
| 512K | 6.9816 | 0.278 | 16.2297 | 0.120 | 2.32x | 132% | 54.6318 | 0.036 | 7.83x | 683% |
| 1M | 14.0532 | 0.275 | 32.3839 | 0.119 | 2.30x | 130% | 108.8475 | 0.036 | 7.75x | 675% |

Encode is 2.2-2.5x faster than HF 1.0rc at small and medium sizes and
3.3-3.6x at long context; against tiktoken it is 8-18x. Decode is 2.3-2.8x
faster than HF 1.0rc and 4.5-8.4x faster than tiktoken.

Reproduce with:

```bash
python benchmarks/bench_vs_tiktoken_hf.py /path/to/checkpoint > bench.txt
python benchmarks/plot_speedup.py bench.txt docs/assets/speedup.png
```

### Why this can beat a general Rust tokenizer

The comparison is deliberately narrow: byte-level BPE, the same vocabulary
and pre-tokenizer, ID-only output, one thread. `tokenizers` 1.0rc is a
general-purpose library. `encode()` builds an `Encoding` with offsets, type
ids, attention and special-token masks, and runs a configurable
normalizer/pre-tokenizer/model/post-processor pipeline. That fixed per-call
work is why its 4 KiB number is dominated by setup rather than by per-byte
cost, and why the relative gap there is the smallest in the table.

At long context the per-byte work dominates, and the specialized path pulls
further ahead:

- PCRE2 JIT through PyPcre instead of the generic regex backend.
- A thread-local piece cache, so repeated BPE pieces skip the merge loop.
- Direct one-/two-byte rank tables and a compact heap merge.
- No per-token object; the C path writes ids into a flat buffer.
- Decode is a precomputed offset/length concatenation, not a decoder
  pipeline.

The encode lead is about 2.3x at 4 KiB and 3.3-3.6x from 128K to 1M. The
decode lead is about 2.3x at long context, larger than encode's relative
margin at small sizes because the reference decoder does more work per token.
Neither result says the Rust library is slow: it is SOTA for its general
feature set, and its batch pipeline amortizes per-document setup well. The
specialized engine is faster for the ID-only workload LLM serving uses.

### Batched encode/decode

Each case is 1 MiB of diverse corpus text split across documents. Tokenicer
and tiktoken use 8 workers (Tokenicer's default); HF `tokenizers` uses its
Rayon pool with `RAYON_NUM_THREADS=8`. HF 1.0rc exposes `encode_batch` but no
`decode_batch`, so its decode column is a Python loop over `decode()`.

Encode (ms):

| Batch | Tokenicer | Tokenicer 1 thread | tiktoken | HF Rust 1.0rc |
| --- | ---: | ---: | ---: | ---: |
| 256 x 4 KiB | **2.01** | 5.37 | 41.8 | 5.73 |
| 64 x 16 KiB | **2.94** | 5.93 | 51.6 | 5.53 |
| 16 x 64 KiB | **3.65** | 6.78 | 55.6 | 7.16 |
| 4 x 256 KiB | **5.57** | 6.67 | 61.6 | 9.74 |
| 1 x 1 MiB | **5.17** | 8.73 | 122.9 | 30.71 |

Decode (ms):

| Batch | Tokenicer | Tokenicer 1 thread | tiktoken | HF Rust 1.0rc |
| --- | ---: | ---: | ---: | ---: |
| 256 x 4 KiB | **2.68** | 3.67 | 20.2 | 10.2 |
| 64 x 16 KiB | **2.92** | 4.03 | 22.0 | 11.8 |
| 16 x 64 KiB | **3.50** | 4.98 | 25.3 | 12.3 |
| 4 x 256 KiB | **3.76** | 3.78 | 30.7 | 8.81 |
| 1 x 1 MiB | **5.20** | 5.17 | 37.9 | 12.2 |

Tokenicer now wins every encode and decode case in this table, including the
many-medium-document batches that the Rust batch pipeline previously led.
For few large documents the engine splits at exact pre-tokenizer piece
boundaries, encodes contiguous piece runs in parallel, and concatenates the
ids in order. The split points are match boundaries, so the token ids are
unchanged.
The fan-out is size-aware: many small documents use the 8-worker default,
medium documents widen to 32 workers, and large documents keep several
documents per worker so each thread-local piece cache stays warm.

### Concurrent requests

Each request encodes a 64 KiB batch (16 x 4 KiB documents) on one thread; the
outer concurrency provides the parallelism. This avoids multiplying internal
thread pools. Throughput in MB/s, best of three runs per level:

| Concurrency | Tokenicer encode | HF Rust encode | Tokenicer decode | HF Rust decode |
| ---: | ---: | ---: | ---: | ---: |
| 1 | **214.0** | 82.8 | **349.0** | 102.5 |
| 8 | **1023.5** | 462.1 | **1613.1** | 388.8 |
| 64 | **1129.4** | 446.8 | **1547.2** | 448.6 |
| 256 | **970.0** | 653.5 | **1314.0** | 1065.1 |
| 1024 | **2148.3** | 991.6 | **2848.9** | 1292.7 |

The shared worker pool handles 1024 concurrent jobs without per-call thread
creation. Encode at one request is about 1.5x the previous engine (146 MB/s)
and 2.6x the Rust `tokenizers` 1.0rc path; decode at one request is about
1.2x the previous engine and 3.4x the Rust decoder. At 1024 concurrent
requests the encode number is bounded by the Python thread-pool dispatch in
the benchmark, not by the engine: a no-op task at that level tops out near
42k requests/s, and the engine reaches ~33k. Decode at 1024 is about 1.2x the
previous engine and 2.2x the Rust decoder. The gains come from the fast
pre-tokenizer, immortal token-id objects, the smaller adaptive piece cache,
the single-pass packed decoder, and the fused scanner below.

These numbers are best-of-N on a shared 32-CPU host, so absolute values move
with background load; the ratios are the stable part.

## Algorithm credits

Tokenicer's engine is an independent implementation. The following work
informed the design.

- **Byte-pair encoding.** Philip Gage, *A New Algorithm for Data Compression*,
  The C Users Journal, 1994. SentencePiece: Taku Kudo and John Richardson,
  *SentencePiece: A simple and language independent subword tokenizer and
  detokenizer for Neural Text Processing*, EMNLP 2018.
  <https://aclanthology.org/D18-2012/>
- **Heap-based BPE inference.** Vilém Zouhar, Clara Meister, Juan Luis
  Gastaldi, Li Du, Tim Vieira, Mrinmaya Sachan, and Ryan Cotterell,
  *A Formal Perspective on Byte-Pair Encoding*, 2023.
  <https://arxiv.org/abs/2306.16837>
- **Linear-time WordPiece and trie failure links.** Xinying Song, Alex
  Salcianu, Yang Song, Dave Dopson, and Denny Zhou, *Fast WordPiece
  Tokenization*, EMNLP 2021. <https://arxiv.org/abs/2012.15524>
- **Regex-free pre-tokenization.** Liu Zai and Iraklis Klampanos, *Peek2:
  Regex-free Byte-level Byte-Pair Encoding Pretokenizer for LLM Inference on
  Edge Devices*, 2026. <https://arxiv.org/abs/2601.05833>
- **Parallel BPE.** Amos You, *BlockBPE: Parallel BPE Tokenization*, 2025.
  <https://arxiv.org/abs/2507.11941>; Venu Gopal Kadamba and Kanishkha
  Jaisankar, *GPUTOK: GPU Accelerated Byte Level BPE Tokenization*, 2026.
  <https://arxiv.org/abs/2603.02597>; Aditya Kovilur, Varun Chandra Shekar,
  and Ariful Azad, *LLBPE: Linked-List Based GPU-Parallel BPE Tokenizer*,
  2026. <https://arxiv.org/abs/2610.04951>
- **Dynamic work scheduling.** Robert D. Blumofe and Charles E. Leiserson,
  *Scheduling Multithreaded Computations by Work Stealing*, Journal of the
  ACM, 1999. <https://doi.org/10.1145/324133.324234>. The pool uses the same
  idea in a simpler form: idle workers claim the next unclaimed batch item
  instead of receiving a fixed partition.
- **Online and incremental tokenization.** Mina Dalirrooyfard and Christopher
  Ye, *Online Tokenization with Optimal Delay in Linear Time*, 2026.
  <https://arxiv.org/abs/2610.19139>; Shenghu Jiang and Ruihao Gong,
  *Incremental BPE Tokenization*, 2026. <https://arxiv.org/abs/2605.30813>;
  Harshit Verma and Rex Ying, *Component-Weighted Centroid Search for Exact
  Incremental BPE*, 2026. <https://arxiv.org/abs/2609.40016>
- **Stateful serving.** Zhenyu Zhang and Zhichao Cao, *TokTier: Exact Stateful
  CPU+GPU Tokenization for Agentic LLM Serving*, 2026.
  <https://arxiv.org/abs/2607.29678>
- **GB/s engineering.** Marcel Roed, *Gigatoken* (SIMD pre-tokenization and
  pretoken caching); the `tuetoken` project (shared chunk table and linear
  merger); Actual Computer's `toks` (hand-written NEON/AVX2 kernels and exact
  Hugging Face parity); Systemcluster's `kitoken` (compact merge-free
  definitions); NLPOptimize's `FlashTokenizer` (C++ BERT tokenizer).

## Roadmap

The current engine is the correctness and concurrency foundation. The
following are the highest-value next steps, each with an independent oracle:

1. Extend the table-driven pre-tokenizer (already exact for the GPT-2/Qwen and
   Llama-3 families) to cl100k and o200k, and add optional SIMD kernels for
   UTF-8 classification, always with PyPcre as the exact fallback.
2. A wider shared cache with clock eviction, plus zero-copy `bytes` and buffer
   inputs to remove the Python `str` conversion.
3. A whole-corpus batch path that splits on document separators and encodes
   large chunks directly from `mmap`.
4. Optional AVX2/NEON kernels for UTF-8 classification and the one-/two-byte
   rank tables.
