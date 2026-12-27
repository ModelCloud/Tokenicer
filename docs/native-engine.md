# Native tokenizer engine

Tokenicer ships a native C engine for byte-level BPE encoding and for the
SentencePiece normalizer, BPE and unigram segmenters, and decoder. It is
compiled on first use into a per-user JIT cache with the system C compiler.
Neither Cython nor setuptools is needed at runtime; setuptools is only the
build backend that turns the source distribution into a wheel.
PyPI hosts Tokenicer's source distribution, which installers build into a
pure-Python wheel. Installing the required PyPcre dependency from its source
distribution uses a C compiler and Python development headers. These build
requirements apply even when Tokenicer's own JIT is disabled.

Use CPython 3.14 for free-threaded production installs. TokeNicer's saved
checkpoint engine runs without Hugging Face Tokenizers. The comparison
dependency is installed separately by reference tests and benchmarks.

Source builds honor `SOURCE_DATE_EPOCH` for archive timestamps. The release
workflow sets it to the checked-out commit's timestamp so a rebuild on the
same toolchain can reproduce the source artifact.

To build a source preflight for a commit already pushed to GitHub, run this
from that checkout. The run summary records the source SHA.

```sh
gh workflow run release.yml --ref main -f "source_commit=$(git rev-parse HEAD)" -f upload_pypi=false
```

GitHub Release events build their event commit. Potential PyPI uploads queue
together across refs, and build-only runs proceed independently.
Pull requests that change packaged source or archive inputs run this preflight
without publishing. The installed smoke covers native and JIT-disabled encoding.

The engine is used by the tiktoken-compatible `Encoding` class. It reproduces
the reference token ids exactly (validated against `tiktoken` and the
Tokenicer corpus), releases the GIL for every hot loop, and is safe to call
from any number of threads at once.

PyPcre 0.9.1 or newer is required. It supplies the native matcher and
supports interpreted matching on macOS builds of PCRE2 without JIT. Both
Python `Encoding` and direct C ABI callers use the native streaming matcher,
which validates the UTF-8 subject once per call. If the native extension
cannot build, or `EngineConfig(jit=False)` is set, Tokenicer logs a warning
and runs the pure-Python kernels in `tokenicer/engines/_kernels.py`. Those
kernels are also the reference the native SentencePiece port is tested
against.

The JIT builder runs in an isolated subprocess. Its only Python build
dependency is PyPcre, for `pypcre_abi.h`. The builder resolves it from its
installed location, including pip target directories on the application's
import path, and from the user site when the parent interpreter has it
enabled and on its import path.

The JIT compiler honors `CC` with shell-style quoting and arguments,
such as `CC="cc -pipe"` or `CC="ccache clang"`. The JIT builder resolves
relative `PATH` entries and relative compiler or linker paths from the
caller's working directory. The builder also resolves and track GCC-compatible
header, library, and subtool search paths set by `CPATH`, `C_INCLUDE_PATH`,
`LIBRARY_PATH`, and `COMPILER_PATH`. The cache distinguishes macOS deployment target,
SDK selection, and developer tool directory settings. It also tracks the
selected compiler and linker files so an in-place tool upgrade invalidates
the cached build. For a command such as `ccache clang`, the key tracks the
explicit compiler after the wrapper as well. On Windows, the native C engine uses a GCC-compatible toolchain
and accepts backslashes in `CC` paths. Quote paths containing spaces and use
escaped double quotes for string-valued compiler options. The builder
logs failed compilation diagnostics and continue through the available fallbacks,
even if compiler messages use a different encoding from Python.
For sanitizer testing, `TOKENICER_NATIVE_MODULE` can point to a
prebuilt `_toknicer` extension. If the extension filename is unsupported or
the module fails to load, Tokenicer logs a warning and tries the usual JIT
build. On POSIX, a forked child gets its own JIT initialization lock and
uses the same on-disk cache. It can wait for a parent build to publish the
extension and then load it.
If a cached extension fails to load, the builder attempts one rebuild under the
same cache lock before using the fallback.
After a native initialization failure, changing the compiler settings, search
path, or `TOKENICER_NATIVE_MODULE` allows another attempt in the same process.

On Windows, the native builder links the matching CPython import
library from the base Python installation and includes the compiler runtime.
For free-threaded builds it also selects CPython’s free-threaded header layout.
Debug builds use the corresponding debug import library and headers.

## Design

Long pieces with no ranked adjacent byte pair emit byte token IDs without
allocating a merge heap or linked-list nodes.

Rank-based BPE emits the vocabulary ID of an exact pre-tokenized piece before
considering merges, as tiktoken does. Serialized BPE graphs enter this engine
only when the loader verifies that the flattened ranks preserve their declared
merges. A graph that fails this check uses the serialized implementation.

The Python `Encoding.encode` special-token pass scans UTF-8 byte offsets with
PyPcre and prefers the longest eligible literal at the earliest position.
It passes each intervening ordinary text span to the tokenizer separately.

| Layer | File | Responsibility |
| --- | --- | --- |
| ABI | `pcre/include/pypcre_abi.h` (from PyPcre) | The stable C ABI the engine consumes. Tokenicer never links PCRE2 or compiles its own regex binding. |
| BPE table | `tc_bpe.c` | Immutable open-addressed vocabulary index, direct one- and two-byte rank tables, heap and short-piece mergers. |
| Pre-tokenizer | `tc_regex.c` | Thin wrapper over the PyPcre ABI v2 prefix, accepted from v2 and v3 runtimes. PyPcre owns PCRE2, JIT, and per-thread match state. |
| Cache | `tc_cache.c` | Thread-local bounded piece cache keyed by an encoder id. |
| Fan-out | `tc_parallel.c` | Shared worker pools with dynamic work claiming and a participating caller. |
| SentencePiece | `tc_sentencepiece.c` | Darts-clone charsmap normalizer, BPE and unigram segmenters, id encoding with byte fallback, and decoding. |
| SentencePiece binding | `tc_sp_python.c` | Immutable `SentencePieceNormalizer` and `SentencePieceModel` types, GIL release, error mapping. |
| Binding | `tokenicer_native.c` | Immutable `Encoder` type, GIL release, batch API, error mapping. |

### SentencePiece

Native SentencePiece and saved Unigram models build the same immutable
breadth-first trie. The temporary edge hash starts from the smaller of the
total piece bytes and an estimate based on the vocabulary size. It grows when
distinct prefixes need more slots. Sorting and numbering buffers are freed
as soon as their contents have been consumed.

`tc_sentencepiece.c` is a line-for-line port of the SentencePiece classes in
`tokenicer/engines/_kernels.py`, which stay in the package as the
pure-Python fallback and as the test oracle. The Python wrappers in
`tokenicer/engines/_native_kernels.py` keep the vocabulary metadata, the
constructor validation and the error messages in Python, and call the native
types for normalization, segmentation, id encoding and decoding.

The port reproduces the reference exactly, including the cases that are easy
to get wrong:

- The BPE merge queue replays CPython's `heapq` sift order and Python tuple
  comparison, so equal and NaN scores pick the same merge.
- Unigram Viterbi uses float32 arithmetic and the same renormalization
  threshold, and USER_DEFINED pieces score as in the reference.
- Every charsmap trie index is bounds-checked; a malformed charsmap raises
  the same `IndexError` as the reference instead of reading out of range.
- Decoding replaces invalid UTF-8 with CPython's `errors="replace"` rules.

Inputs the engine does not represent (non-`int` ids, byte pieces whose hex
digits are not ASCII, vocabularies larger than 2^31 entries) fall through to
the Python reference for that call. `tests/test_sentencepiece_native.py`
compares the two on random and malformed models.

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

`SentencePieceNormalizer` and `SentencePieceModel` follow the same rules:
they are immutable after `__new__`, read list inputs under a critical
section, and run with the GIL released. They keep no scratch state between
calls.

Decoding snapshots non-list and non-tuple inputs before attempting native
decoding, so a retry for special IDs sees the same input. Both native and
fallback decoding accept objects that implement Python's integer index
protocol. Native scalar scratch has one thread-local key per process, with
per-thread ownership and teardown.

A forked child replaces an inherited fallback cache lock before first use.
This also covers lazy fallback initialization when a parent thread held the
lock at the time of the fork.

Special-token decoding can initialize the fallback backend on demand. An
encoding publishes the backend only after its helpers are bound, so concurrent
calls share the initialized fallback. If binding fails, a subsequent call can
retry.

### Memory safety

- Every allocation is checked and owned by one function; every error path
  frees what it allocated.
- The Python type owns exactly one `tc_encoder`; `tp_dealloc` frees it once.
- Batch buffers are zero-initialised and freed after the GIL is reacquired.
- The piece cache is thread-local and keyed by a monotonically increasing
  encoder id, so a recycled address can never serve another vocabulary.
- The thread-local cache is bounded (about 5 MiB per active thread) and is
  released by a thread-exit destructor; PyPcre releases its per-thread match
  state the same way.
- The test suite runs the engine under AddressSanitizer and under both
  `PYTHON_GIL=1` and `PYTHON_GIL=0`.

### Threads and `RuntimeConfig`

`encode_ordinary_batch`, `encode_batch`, and `decode_batch` accept a `threads`
keyword. Pass `runtime=RuntimeConfig(threads=N)` to an `Encoding`,
`SentencePieceProcessor`, or `tokenicer.load(...)` to set the instance default;
the per-call keyword overrides it. There is no environment-variable switch.

`threads=0` (the default) uses up to eight physical cores, counting each SMT
core once. On Linux, the default is calculated from CPU affinity when an
automatic batch first needs workers. Loading an encoding and using an explicit
worker count skip this discovery. Native BPE may use fewer threads based on
batch size and document length. A batch with one nonempty document can enter
automatic segmented encoding once that document reaches 512 KiB.
`threads=1` runs inline. Each batch uses at most the requested number of
threads, including the caller, even when the pool has more workers available.
If worker items fail, native encoding reports the first failure in input
order. A mixed interpreted batch collects short rows in a single native call
and restores the original row order when joining the native and fallback
results.

The POSIX fan-out uses a process-wide worker pool. A batch registers a job and the
calling thread also claims items, so small batches never pay for wake-ups and
repeated batches never create threads. The pool grows only when a caller asks
for a larger fan-out than it has seen before.

On Windows, native batches submit work to the system thread pool. The caller
also processes documents, and the total participating workers cannot exceed
the requested width. The native piece cache initializes its thread-local key
once before any request can publish a cache.

### Performance

The tables and charts in this document retain the original benchmark runs.
The current scripts measure actual UTF-8 bytes outside the timed region.
Single-document encode timings also use the same pre-normalized input for
all engines. The original tiktoken single-document timings included NFC
normalization, and the original encode and concurrency throughput figures
used character counts.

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
Llama-3 family, the engine walks UTF-8 input with a hand-written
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

`max_digits` is 1 for Qwen/GPT-2 and 3 for Llama-3. ASCII properties come
from a read-only lookup table. For non-ASCII characters, a fixed PyPcre
pattern supplies letter, number, whitespace, and contraction case-folding
properties from the linked PCRE2 library. For the known Qwen and Llama
patterns passed through Python's `Encoding`, whitespace follows the Unicode
`White_Space` property in both the scanner and its regex fallback. Direct C
ABI patterns retain their supplied PCRE2 semantics. Other patterns, invalid UTF-8, and
classification errors use the original whole-pattern PyPcre path. Tests
compare both paths on characters whose categories differ across Unicode
versions.

### Shared token-id objects

On CPython 3.12 and newer, each eligible native encoder lazily caches one
Python integer per token ID and publishes it atomically for concurrent
callers. The table has at most one slot per ID up to the vocabulary's maximum
ID and is used when that maximum is below 1,048,576. The encoder releases
its cached references on destruction. Returned lists hold their own references
and can outlive the encoder. On free-threaded builds the first thread state
to use the cache owns it for the encoder's lifetime. Other callers create
their own integer objects to avoid contention on shared reference counts.
For batches of at least 4,096 IDs those callers reuse repeated integers
within the current batch through a 1,024-slot table on the stack. Batches
of at least 32,768 IDs try a 16,384-slot temporary table first. The larger
table gives colliding IDs a separate index. IDs from 0 through 256 use
the encoder's cached CPython small integers when slots are available.

On CPython 3.13 and newer, small serial decode batches can collect up to
4,096 ordinary token IDs across up to 16 rows and decode them in one native
call. The call detaches from Python once. Batches up to 512 IDs use stack
buffers with 2 KiB of UTF-8 capacity. Larger eligible batches use one
temporary allocation with space for the IDs and 16 KiB of UTF-8. The engine
checks the batch's ID budget before collecting IDs. Special IDs, nonstandard
input objects, custom error modes, and requests that exceed either buffer
use the ordinary decoder.

On systems using the interpreted regex fallback for long generic inputs, a
mixed batch still uses native batching for runs of short rows. Automatic
Python worker selection on Linux reads topology only until it reaches the
eight-core cap, using the process affinity for the current request.

### Adaptive piece cache

The thread-local piece cache starts at 4k slots (~160 KiB per thread) so a
process with hundreds of short-lived request threads does not pay megabytes
per thread. Document sizes of 32 KiB, 128 KiB, and 512 KiB select tiers of
16k, 64k, and 128k slots respectively. When the table or an arena fills, a
thread can double the cache and retain its entries. Documents of at least
1 KiB, 8 KiB, 16 KiB, and 128 KiB allow growth up to 8k, 32k, 64k, and 128k
slots respectively. This lets a worker reuse pieces across a stream of
different documents. For the same encoder, 64 consecutive cache acquisitions
below the current tier resize the cache to the largest tier requested in
that window. Switching encoders selects a tier from the incoming document
size. At the growth limit or when allocation fails, the cache advances its
generation tag and invalidates the old entries. The table is cleared when
the tag wraps.

Pieces of eight bytes or fewer keep their bytes inline in the cache entry, so
a hit is one key compare and no second read into the key blob. Short-key
packing uses bounded fixed-width loads. Long-key offsets live after the
entry array, keeping more entries in each cache line. Single-ID
results also fit in the entry and leave the ID arena for multi-ID results. The encoder
acquires the thread cache on the first piece that needs it and reuses that
handle for the document or segmented worker run. The direct rank tables
emit one- and two-byte pieces without touching the cache. Pieces longer
than the cache's 255-byte key limit also skip cache acquisition.

The separate Python fallback cache holds up to 16,384 pieces per
encoding. It admits matches of at most 64 characters that emit at most 64 IDs.
Larger matches are encoded without caching. Fallback merging keeps emitted IDs
distinct from merge priorities, including when priorities tie or exceed the
signed 32-bit range.

### Class tables and fused scan

Each encoder using the fast scanner caches non-ASCII properties in 32,768
direct-mapped 32-bit entries. A cache miss queries one UTF-8 scalar and a
fixed ASCII suffix. Concurrent workers publish the code point and its
properties together in one atomic word, so a collision can only require
another lookup. The encoder owns this cache and the compiled property
pattern. ASCII letter runs stay in the scanner's inline loop. The non-ASCII
classifier validates UTF-8 and looks up Unicode properties. The scanner lives
in `tc_scan.h` so the encoder can inline its piece handler and avoid an
indirect call per piece.

Decode uses an immutable token-ID table. The compact table stores short
spellings directly in eight-byte entries. Longer spellings use a tag,
a 24-bit length, and an offset into the padded byte blob. A spelling
that exceeds the 24-bit limit uses the wider offset-length table.
On little-endian CPython 3.12–3.14 with compiler byte-order macros,
decoding exact lists and tuples of
compact integers reads each ID and copies its bytes in one pass. The
decoder borrows list items only while holding the GIL or list lock and falls
back to the general decoder for unsupported IDs or insufficient output
space. Each thread reuses up to 1 MiB of byte and ID scratch storage.
For Python string decode with replacement errors, the native binding first
uses CPython's strict UTF-8 decoder, which can pre-size the Unicode output.
A Unicode decoding error triggers a retry with replacement.
Larger buffers are released after the request. Native decoding accepts integer index objects such as NumPy integer scalars.
It raises `OverflowError` for IDs
outside the unsigned 32-bit range and identifies an unknown in-range ID in
`KeyError`. The Python `Encoding` API still handles special and decode-only
tokens through its Python decoder. Construction rejects vocabularies with
duplicate emitted IDs. Each parallel batch carries the failing worker's
missing span back to the caller. Segmented batches reuse their output arena
for the piece plan, worker output, and final compaction. They plan only the
nonempty rows and hold run counts in the unpublished result. Document workers
use local views of the ID arena and record each result length directly in
its output slot. The C ABI returns compact, contiguous storage. Python
batch encoding reads the offsets and counts of the temporary rows directly.
This lets the Python binding avoid a final cross-row copy and shrink before
creating the ID lists.

### Long-context benchmark

Qwen1.5 vocabulary and pre-tokenizer, one core, NFC-normalized corpus text.
`tokenizers` is the Rust 1.0.0rc5 release; the tiktoken reference maps the
checkpoint's merge priorities back to its token ids.

| Input | Tokenicer encode | tiktoken encode | HF Rust 1.0rc encode |
| --- | ---: | ---: | ---: |
| 32 B | 0.0004 ms | 0.0033 ms | 0.0010 ms |
| 4 KiB | 0.020 ms | 0.384 ms | 0.046 ms |
| 128K chars | 0.94 ms (140 MB/s) | 14.50 ms | 3.36 ms |
| 512K chars | 4.15 ms (126 MB/s) | 73.59 ms | 14.74 ms |
| 1M chars | 9.28 ms (113 MB/s) | 150.64 ms | 30.51 ms |

| Output | Tokenicer decode | tiktoken decode | HF Rust 1.0rc decode |
| --- | ---: | ---: | ---: |
| 8 tokens | 0.0002 ms | 0.0009 ms | 0.0003 ms |
| 1K tokens | 0.0074 ms (640 MB/s) | 0.0665 ms | 0.0224 ms |
| 128K tokens | 1.36 ms (351 MB/s) | 11.03 ms | 3.81 ms |
| 512K tokens | 5.86 ms (332 MB/s) | 51.65 ms | 16.12 ms |
| 1M tokens | 11.86 ms (326 MB/s) | 103.39 ms | 32.56 ms |

The native decoder is a straight byte-concatenation pass with the GIL
released; it is roughly 2.7x faster than the Rust 1.0rc decoder and 8-9x
faster than tiktoken at long-context sizes. Inline entries use a single 64-bit load and store when the output buffer
has eight bytes available. The output cursor advances by the actual token
length.

### Small, medium, and large

Single core, Qwen1.5 vocabulary, best of N on a shared 32-CPU host. `GB/s` is
decimal (10^9 bytes/s) and counts UTF-8 input bytes for encode and decoded
bytes for decode. "Speedup" is the other engine's time divided by Tokenicer's.

![Encode and decode throughput and speedup](assets/speedup.svg)

`x` is the other engine's time divided by Tokenicer's; `%` is the percentage
reduction in wall time (`x - 1`), so `3.58x` is `258%` faster.

Encode:

| Size | Tokenicer ms | Tokenicer GB/s | HF 1.0rc ms | HF GB/s | HF x | HF % | tiktoken ms | tiktoken GB/s | tiktoken x | tiktoken % |
| --- | ---: | ---: | ----: | ---: | ---: | ---: | ----: | ---: | ---: | ---: |
| 32 B | 0.0004 | 0.083 | 0.0010 | 0.031 | 2.50x | 150% | 0.0033 | 0.010 | 8.25x | 725% |
| 4 KiB | 0.0201 | 0.204 | 0.0464 | 0.088 | 2.31x | 131% | 0.3839 | 0.011 | 19.10x | 1810% |
| 128K | 0.9372 | 0.140 | 3.3576 | 0.039 | 3.58x | 258% | 14.5038 | 0.009 | 15.48x | 1448% |
| 512K | 4.1510 | 0.126 | 14.7432 | 0.036 | 3.55x | 255% | 73.5920 | 0.007 | 17.73x | 1673% |
| 1M | 9.2778 | 0.113 | 30.5081 | 0.034 | 3.29x | 229% | 150.6431 | 0.007 | 16.24x | 1524% |

Decode:

| Size | Tokenicer ms | Tokenicer GB/s | HF 1.0rc ms | HF GB/s | HF x | HF % | tiktoken ms | tiktoken GB/s | tiktoken x | tiktoken % |
| --- | ---: | ---: | ----: | ---: | ---: | ---: | ----: | ---: | ---: | ---: |
| 8 tok | 0.0002 | 0.108 | 0.0003 | 0.077 | 1.50x | 50% | 0.0009 | 0.026 | 4.50x | 350% |
| 1K | 0.0074 | 0.640 | 0.0224 | 0.211 | 3.03x | 203% | 0.0665 | 0.071 | 8.99x | 799% |
| 128K | 1.3649 | 0.351 | 3.8140 | 0.126 | 2.79x | 179% | 11.0281 | 0.043 | 8.08x | 708% |
| 512K | 5.8567 | 0.332 | 16.1216 | 0.120 | 2.75x | 175% | 51.6520 | 0.038 | 8.82x | 782% |
| 1M | 11.8613 | 0.326 | 32.5555 | 0.119 | 2.74x | 174% | 103.3862 | 0.037 | 8.72x | 772% |

Encode is 2.3-2.5x faster than HF 1.0rc at small and medium sizes and
3.3-3.6x at long context; against tiktoken it is 8-19x. Decode is 2.7-3.0x
faster than HF 1.0rc at medium and long context and 8-9x faster than
tiktoken.

Reproduce with:

```bash
python benchmarks/bench_vs_tiktoken_hf.py /path/to/checkpoint > bench.txt
python benchmarks/plot_speedup.py bench.txt docs/assets/speedup.svg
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
For few large documents the engine records match and gap lengths in the
batch's ID buffer and stores one descriptor per run. The planner starts a new
run after reaching either its piece count or its matched-byte target, keeping
long pieces intact and giving workers useful work even when a document has
few matches. Workers replace that plan
with token IDs in disjoint slices of the same buffer. The engine compacts
those slices in document order after workers finish. Recording matches against
the original document preserves the pre-tokenizer's context.
The fan-out is size-aware: many small documents use the 8-worker default,
medium documents widen to 32 workers, and large documents keep several
documents per worker so each thread-local piece cache stays warm.

### Concurrent requests

Each request processes 16 documents of up to 4,096 characters on one thread. The
outer concurrency provides the parallelism. This avoids multiplying internal
thread pools. Original throughput in million characters per second, best of six invocations per level on a
shared 32-CPU host:

| Concurrency | Tokenicer encode | HF Rust encode | Tokenicer decode | HF Rust decode |
| ---: | ---: | ---: | ---: | ---: |
| 1 | **213.0** | 84.9 | **364.2** | 102.8 |
| 2 | **424.9** | 164.8 | **721.8** | 200.1 |
| 4 | **792.4** | 324.5 | **1356.2** | 395.9 |
| 8 | **1310.9** | 577.9 | **1717.8** | 668.0 |
| 16 | **1392.7** | 479.7 | **1480.2** | 562.2 |
| 32 | **688.6** | 368.1 | **1072.2** | 623.9 |
| 64 | 810.5 | 809.8 | **1119.6** | 764.5 |
| 128 | **1280.9** | 658.1 | **1330.0** | 995.0 |
| 256 | **1528.7** | 859.5 | **2026.7** | 1139.3 |
| 512 | **2162.3** | 1123.9 | **2232.5** | 1341.8 |
| 1024 | **2309.4** | 1242.3 | **2832.6** | 1524.4 |

![Encode and decode throughput and speedup vs concurrency](assets/concurrency.svg)

The shared worker pool handles 1024 concurrent jobs without per-call thread
creation. Encode at one request is 2.5x the Rust `tokenizers` 1.0rc path and
decode is 3.5x. Above ~16 concurrent Python threads the benchmark's dispatch
and GIL hand-off, not the engine, dominate the wall time; that is why the
curve flattens and dips around 32-64 before recovering as more requests
amortize the dispatch. At 1024 concurrent requests a no-op task tops out near
42k requests/s and the engine reaches ~35k. Decode stays ahead at every
level, 1.4-3.5x over the Rust decoder. The gains come from the fast
pre-tokenizer, the then-current token-ID cache, the smaller adaptive piece cache,
the padded single-word decoder, and the fused scanner below.

These numbers are best-of-N on a shared 32-CPU host, so absolute values move
with background load; the ratios are the stable part.

Reproduce with:

```bash
python benchmarks/bench_concurrency.py /path/to/checkpoint > conc1.txt
python benchmarks/bench_concurrency.py /path/to/checkpoint > conc2.txt
python benchmarks/plot_concurrency.py docs/assets/concurrency.svg conc1.txt conc2.txt
```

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

1. Extend the scanner to cl100k and o200k and profile optional SIMD kernels
   for UTF-8 classification.
2. A wider shared cache with clock eviction, plus zero-copy `bytes` and buffer
   inputs to remove the Python `str` conversion.
3. A whole-corpus batch path that splits on document separators and encodes
   large chunks directly from `mmap`.
4. Optional AVX2/NEON kernels for UTF-8 classification and the one-/two-byte
   rank tables.
