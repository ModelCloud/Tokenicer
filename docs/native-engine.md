# Native tokenizer engine

Tokenicer ships a clean-room C engine for byte-level BPE encoding. It is
compiled on first use into the same per-user JIT cache as the Cython kernels;
Tokenicer publishes source wheels only and never compiles an extension during
`pip install`.

The engine is used by the tiktoken-compatible `Encoding` class. It reproduces
the reference token ids exactly (validated against `tiktoken` and the
Tokenicer corpus), releases the GIL for every hot loop, and is safe to call
from any number of threads at once.

PyPcre 0.7.0 or newer enables the native engine: that release ships the
`pypcre._abi` capsule and the `pcre/include/pypcre_abi.h` header the engine
consumes. With an older PyPcre, Tokenicer falls back to the compiled Cython
kernels.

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
keyword. `RuntimeConfig(threads=N)` sets the default for an `Encoding`,
`SentencePieceProcessor`, or `tokenicer.load(...)` instance; the per-call
keyword overrides it. There is no environment-variable switch.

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
| Tokenicer native | ~22 ms | ~44 MB/s |
| `tiktoken` 0.14 | ~79 ms | ~12 MB/s |

`encode_ordinary_batch` fans the same work across cores. On the benchmark host
(32 logical CPUs, 30 physical cores visible, 8 chosen by default) the ~1 MB
corpus scales as follows:

| Workers | Time | Throughput |
| ---: | ---: | ---: |
| 1 | 22.4 ms | 44 MB/s |
| 2 | 18.1 ms | 54 MB/s |
| 4 | 13.9 ms | 71 MB/s |
| 6 | 12.0 ms | 82 MB/s |
| **8 (default)** | **11.6 ms** | **85 MB/s** |
| 12 | 12.7 ms | 77 MB/s |
| 16 | 12.7 ms | 77 MB/s |
| 32 | 13.3 ms | 74 MB/s |

More workers than physical cores lose time to scheduling and cache traffic,
which is why the default is capped instead of using every logical CPU. The
remaining gap to GB/s engines is dominated by the general PCRE2
pre-tokenizer; the roadmap below lists the specialized pre-tokenizers and
wider caches that close it.

### Long-context benchmark

Qwen1.5 vocabulary and pre-tokenizer, one core, NFC-normalized corpus text.
`tokenizers` is the Rust 1.0.0rc5 release; the tiktoken reference maps the
checkpoint's merge priorities back to its token ids.

| Input | Tokenicer encode | tiktoken encode | HF Rust 1.0rc encode |
| --- | ---: | ---: | ---: |
| 32 B | 0.0008 ms | 0.0032 ms | 0.0010 ms |
| 4 KiB | 0.070 ms | 0.394 ms | 0.047 ms |
| 128K chars | 2.56 ms (51 MB/s) | 15.07 ms | 3.41 ms |
| 512K chars | 11.05 ms (47 MB/s) | 73.84 ms | 14.72 ms |
| 1M chars | 23.04 ms (46 MB/s) | 153.13 ms | 30.63 ms |

| Output | Tokenicer decode | tiktoken decode | HF Rust 1.0rc decode |
| --- | ---: | ---: | ---: |
| 8 tokens | 0.0003 ms | 0.0009 ms | 0.0003 ms |
| 1K tokens | 0.0105 ms (451 MB/s) | 0.0667 ms | 0.0229 ms |
| 128K tokens | 1.95 ms (246 MB/s) | 10.92 ms | 4.05 ms |
| 512K tokens | 8.08 ms (240 MB/s) | 53.50 ms | 17.18 ms |
| 1M tokens | 16.68 ms (232 MB/s) | 103.22 ms | 34.14 ms |

The native decoder is a straight byte-concatenation pass with the GIL
released; it is roughly 2x faster than the Rust 1.0rc decoder at every
long-context size.

### Batched encode/decode

Each case is 1 MiB of diverse corpus text split across documents. Tokenicer
and tiktoken use 8 workers (Tokenicer's default); HF `tokenizers` uses its
Rayon pool with `RAYON_NUM_THREADS=8`. HF 1.0rc exposes `encode_batch` but no
`decode_batch`, so its decode column is a Python loop over `decode()`.

Encode (ms):

| Batch | Tokenicer | Tokenicer 1 thread | tiktoken | HF Rust 1.0rc |
| --- | ---: | ---: | ---: | ---: |
| 256 x 4 KiB | 6.6 | 16.0 | 46.2 | **6.2** |
| 64 x 16 KiB | 8.1 | 16.9 | 47.4 | **6.3** |
| 16 x 64 KiB | 9.9 | 17.5 | 63.6 | **9.7** |
| 4 x 256 KiB | **9.1** | 17.1 | 64.7 | 9.7 |
| 1 x 1 MiB | **19.8** | 19.8 | 126.7 | 30.7 |

Decode (ms):

| Batch | Tokenicer | Tokenicer 1 thread | tiktoken | HF Rust 1.0rc |
| --- | ---: | ---: | ---: | ---: |
| 256 x 4 KiB | **4.25** | 4.69 | 23.8 | 11.2 |
| 64 x 16 KiB | **4.13** | 4.87 | 25.3 | 12.3 |
| 16 x 64 KiB | **4.09** | 5.79 | 27.3 | 12.9 |
| 4 x 256 KiB | **4.55** | 4.59 | 26.7 | 9.27 |
| 1 x 1 MiB | **6.20** | 6.19 | 40.4 | 13.0 |

HF's batch path is still faster for many medium documents; Tokenicer wins
when the batch is a few large documents or one long document, and on every
decode case. For few large documents the engine now splits at exact
pre-tokenizer piece boundaries, encodes contiguous piece runs in parallel,
and concatenates the ids in order. The split points are match boundaries, so
the token ids are unchanged. The atomic range-claim pool, one-arena batch
output, streaming PyPcre callback, and piece-run split closed the large-
document gap (4 x 256 KiB: 17.2 ms to 9.1 ms) without changing token ids.
The fan-out is size-aware: many small documents use the 8-worker default,
medium documents widen to 32 workers, and large documents keep several
documents per worker so each thread-local piece cache stays warm.

### Concurrent requests

Each request encodes a 64 KiB batch (16 x 4 KiB documents) on one thread; the
outer concurrency provides the parallelism. This avoids multiplying internal
thread pools. Throughput in MB/s:

| Concurrency | Tokenicer encode | HF Rust encode | Tokenicer decode | HF Rust decode |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 66.6 | **82.0** | **255.5** | 88.0 |
| 8 | 138.9 | **256.8** | **728.1** | 259.4 |
| 64 | 196.6 | **300.1** | **440.8** | 169.0 |
| 256 | 331.9 | **425.6** | **712.9** | 242.8 |
| 1024 | 599.6 | **640.7** | **1691.4** | 344.7 |

The shared worker pool handles 1024 concurrent jobs without per-call thread
creation. Decode scales to ~1.7 GB/s and stays 2-5x ahead of the Rust
decoder. Encode is slightly behind HF at low concurrency and essentially
tied at 1024 requests.

## Algorithm credits

Tokenicer's engine is an independent implementation. The following work
informed the design; no source code was copied.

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

1. A table-driven, SIMD-assisted pre-tokenizer for the GPT-2, cl100k, o200k,
   Qwen, and Llama-3 pattern families, with PyPcre as the exact fallback.
2. A wider shared cache with clock eviction, plus zero-copy `bytes` and buffer
   inputs to remove the Python `str` conversion.
3. A whole-corpus batch path that splits on document separators and encodes
   large chunks directly from `mmap`.
4. Optional AVX2/NEON kernels for UTF-8 classification and the one-/two-byte
   rank tables.
