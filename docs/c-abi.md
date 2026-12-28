# C ABI

Tokenicer publishes a versioned C ABI so another CPython extension can run the
native BPE and SentencePiece engines without building Python lists or holding the GIL. The header
ships with the package at `tokenicer/include/tokenicer_abi.h`.

## Getting the table

```python
import tokenicer

capsule = tokenicer.abi()   # builds the JIT module on first use
```

`tokenicer.abi()` returns the `tokenicer._abi` capsule. From C:

```c
PyObject *capsule = PyObject_CallMethod(tokenicer_module, "abi", NULL);
if (capsule == NULL) {
    return NULL;  /* propagate the Python exception */
}
const TokenicerApi *api =
    (const TokenicerApi *)PyCapsule_GetPointer(capsule, TOKENICER_ABI_CAPSULE);
if (api == NULL) {
    Py_DECREF(capsule);
    return NULL;
}
if (api->version < TOKENICER_ABI_VERSION) {
    Py_DECREF(capsule);
    PyErr_SetString(PyExc_RuntimeError, "incompatible Tokenicer ABI version");
    return NULL;
}
```

Keep a reference to the capsule for as long as you use the table.

## Calling it

```c
char error[256];
tokenicer_encoder *enc = api->create(
    pattern, pattern_length,        /* UTF-8 pre-tokenizer regex */
    blob, blob_length,              /* concatenated token bytes */
    offsets, count,                 /* count + 1 uint32 offsets */
    ranks, token_ids,               /* uint32, parallel to offsets */
    error, sizeof(error));

tokenicer_buffer out = {0};
if (api->encode(enc, text, text_length, &out) != 0) { /* -1 or -2 */ }
/* out.ids[0 .. out.length) */

uint8_t bytes[4096];
size_t written = 0;
int rc = api->decode(enc, out.ids, out.length, bytes, sizeof(bytes), &written);
if (rc == -3) { /* buffer too small: grow and retry */ }

api->buffer_free(&out);
api->destroy(enc);
```

`create` copies every buffer, so the caller may free them immediately. Merge
ranks cover the full `uint32_t` range, including `UINT32_MAX`.

### Pre-split pieces (ABI v2)

Call `encode_single_piece(enc, piece, length, &out)` when the caller has
already identified a single pre-tokenizer piece. It uses an exact vocabulary
hit when available and otherwise merges the supplied bytes. It accepts raw
bytes without splitting them or requiring valid UTF-8.
The output appends to a zero-initialized or existing ABI buffer. Release it
with `buffer_free` when finished. A zero-length piece is a no-op.

### SentencePiece (ABI v3)

`sp_create` builds an immutable SentencePiece processor from a flattened
`tokenizer.model`: the pieces in id order, their types and scores, the
trainer and normalizer flags, and the normalizer and denormalizer charsmaps.
It copies every buffer. Set `spec.struct_size = sizeof(spec)`.

```c
tokenicer_sentencepiece_spec spec = {
    .struct_size = sizeof(spec),
    .pieces = blob, .pieces_length = blob_length,
    .piece_offsets = offsets, .piece_count = count,  /* count + 1 offsets */
    .piece_types = types, .piece_scores = scores,
    .model_type = TOKENICER_SP_UNIGRAM, .unk_id = 0,
    .flags = TOKENICER_SP_BYTE_FALLBACK,
    .unk_surface = (const uint8_t *)" \xe2\x81\x87 ", .unk_surface_length = 5,
    .charsmap = charsmap, .charsmap_length = charsmap_length,
    .normalizer_flags = TOKENICER_SP_ADD_DUMMY_PREFIX
        | TOKENICER_SP_REMOVE_EXTRA_WHITESPACES | TOKENICER_SP_ESCAPE_WHITESPACES,
};
tokenicer_sentencepiece *sp = api->sp_create(&spec, error, sizeof(error));

tokenicer_buffer ids = {0};
if (api->sp_encode(sp, text, text_length, &ids) != 0) { /* -1, -2 or -4 */ }
int rc = api->sp_decode(sp, ids.ids, ids.length, bytes, sizeof(bytes), &written);
api->buffer_free(&ids);
api->sp_destroy(sp);
```

`sp_encode` matches `SentencePieceProcessor.encode` without BOS or EOS.
`sp_normalize` and `sp_segment` expose the two halves separately:
`sp_segment` appends each piece id and its end offset in the normalized
bytes. `sp_decode` applies the denormalizer when the spec has one and
replaces invalid UTF-8 as CPython's `errors="replace"` does. The results are
the ones the Python `SentencePieceProcessor` returns for the same model.

### Batches

```c
tokenicer_batch batch;
int rc = api->encode_batch(enc, texts, lengths, count, 0, &batch);
/* item i is batch.ids[batch.offsets[i] .. +batch.counts[i]) */
api->batch_free(&batch);
```

`threads <= 0` selects automatic fan-out up to the physical-core budget
reported by `default_threads` (at most eight). `threads=1` runs inline. A
larger explicit value limits the total number of participants in that batch,
including the caller. The process-wide pool grows on demand and reuses its
workers across batches. Empty rows keep their positions and do not count
toward useful matching work. A batch containing only empty rows returns
without starting or expanding the worker pool.

## Contract

| Call | Success | Failure |
| --- | --- | --- |
| `create` | encoder | `NULL`, message in `errbuf` |
| `encode` | `0` | `-1` OOM, `-2` unrepresentable span |
| `encode_single_piece` | `0` | `-1` bad args or insufficient storage, `-2` unrepresentable span |
| `encode_batch` | `0` | `-1` OOM, `-2` unrepresentable span |
| `decode` | `0`, `*out_len` set | `-1` bad args, `-2` unknown id, `-3` short buffer |
| `sp_create` | processor | `NULL`, message in `errbuf` |
| `sp_normalize` | `0`, `*out_len` set | `-1` bad args or OOM, `-3` short buffer (`*out_len` is the required size), `-4` malformed charsmap |
| `sp_encode`, `sp_segment` | `0` | `-1` bad args or OOM, `-2` no unknown id when one is needed, `-4` malformed charsmap or unknown id; outputs unchanged |
| `sp_decode` | `0`, `*out_len` set | `-1` bad args or OOM, `-2` id out of range or BYTE piece without an ASCII hex value, `-3` short buffer, `-4` malformed denormalizer |

Rules the implementation guarantees:

- No function dereferences a `NULL` argument; `destroy`, `sp_destroy`,
  `buffer_free` and `batch_free` accept `NULL`.
- `create` rejects a `NULL` pattern, a zero-length vocabulary, and
  inconsistent `offsets`/`ranks`/`token_ids` lengths. On failure it
  writes a NUL-terminated diagnostic if the caller supplies a buffer
  and a positive capacity.
- Distinct IDs can share a byte spelling. Encoding uses the lowest merge
  rank for that spelling and the lowest ID when ranks tie. Decoding accepts
  each ID.
- On failure, `encode` preserves the buffer pointer, capacity, length and all IDs
  in the original length. A growing large encode stages IDs as pieces are
  emitted. On success the caller's allocation is reused when the appended IDs
  fit. An exact pre-split token needs one output slot. A pre-split piece of
  up to 256 bytes uses stack staging when the caller's unused ID capacity
  cannot hold the worst-case output. When a large merged pre-split result
  replaces the caller's allocation, Tokenicer attempts to compact the ID
  buffer if the output uses at most half of the staging capacity and can
  save at least 64 KiB.
- `encode_batch` zeroes `out` on failure. A successful empty batch has one
  zero offset and no IDs or counts. An empty item inside a batch can use a
  NULL text pointer with length zero and retains its position in the result.
  Large ID allocations are shrunk when the compact result occupies at most
  half the working storage and can save at least 64 KiB. Release the result
  with `batch_free`.
- `decode` never writes past `capacity`; `-3` means "grow and retry", and
  `*out_len` holds the exact byte length the ids need, so one grow suffices.
- `encode` and `encode_batch` require valid UTF-8 text: the pre-tokenizer is
  a UTF pattern, so a subject that is not valid UTF-8 is rejected with `-2`
  before matching. `encode_single_piece` is the byte-oriented entry point and
  accepts arbitrary bytes.
- Every allocation is owned by exactly one handle and released by the matching
  free function.

## Threading

An encoder is immutable after `create`, and a SentencePiece processor after
`sp_create`; either may be shared by any number of threads. Match state and piece caches are per thread, keyed by the encoder's
identity. No call requires the GIL.

Destroying a handle is not synchronized with concurrent calls on it: every
thread must stop using an encoder or processor before `destroy`/`sp_destroy`
runs, the same ownership rule as any other C object.

## Versioning

`TOKENICER_ABI_VERSION` increments when the struct layout or a function
contract changes. Consumers must compare `api->version` before use. New
functions are appended to the struct; the existing prefix keeps its meaning.

ABI v2 appends `encode_single_piece` and preserves the ABI v1 fields and
their meaning. Use a minimum-version check for the newest entry you call.
Consumers that require an exact version must update that check for v2.

ABI v3 appends `sp_create`, `sp_destroy`, `sp_normalize`, `sp_encode`,
`sp_segment` and `sp_decode`, and the `tokenicer_sentencepiece_spec` type.
It is additive: the v2 fields and their meaning are unchanged, so a consumer
that checks `api->version >= 2` keeps working. Consumers that require an
exact version must update that check for v3.

ABI v4 makes `decode`'s `-3` short-buffer result carry the exact required
`*out_len`, so a consumer can grow once. It changes no layout and appends no
entry; consumers that only check `api->version >= 3` keep working.

ABI v5 appends `encode_wordpiece`. It greedily segments a single UTF-8 word
after normalization and pre-tokenization. Provide a vocabulary to `create`,
the continuation prefix and maximum Unicode scalar count to `encode_wordpiece`,
and space for up to one ID per scalar. `UINT32_MAX` requests an error if the
word is unknown. The buffer belongs to the caller.

ABI v5 also appends a saved Unigram segmenter. Pass the saved vocabulary's
double-precision scores in token ID order to `saved_unigram_create` and
segment normalized UTF-8 pieces with `saved_unigram_encode`.
Free the immutable model with `saved_unigram_destroy`.

ABI v6 adds `pair_bpe_create`, `pair_bpe_destroy`, `pair_bpe_segment`, and
`pair_bpe_encode`. The table copies rank-ordered triples of left, right, and
result symbol IDs. The lowest-ranked pair merges at every non-overlapping
position before the next pair is selected. With
`tokenicer_pair_bpe_text_spec`, the same handle also splits UTF-8 input and
maps each interior or final symbol to its configured output ID. The handle
is immutable and supports concurrent encoding. Free appended output with
`buffer_free`.

ABI v7 appends `create_exact`. It accepts the same vocabulary layout as
`create`, plus the number of leading entries with merge ranks. The remaining
entries can match whole pieces and decode by ID. Their ranks are ignored, and
they cannot participate in merges. The existing `create` entry still treats
every entry as ranked, including entries with the maximum uint32 rank. C
consumers that require an exact ABI version must update the version check.

ABI v8 adds `encode_aligned` and `alignment_free`. Ordinary BPE encoding
can return each ID with a half-open raw byte range and the index of its
nonempty pre-tokenizer match. Text skipped by the regex has no token rows.
A token can consume only part of a UTF-8 scalar, so these ranges are byte
positions into the supplied text. Callers can project them onto character
offsets and apply their own normalization and post-processor metadata.
Free the owned result with `alignment_free`. The existing ABI prefix is
unchanged. Exact-version consumers must update their version check.

ABI v9 appends `encode_aligned_chars`. It emits the same token IDs and
piece indices, with half-open offsets in Unicode scalar values. The range
for a token covers every scalar it touches, so tokens that split a UTF-8
scalar have overlapping ranges. If the regex returns overlapping matches,
character ranges also preserve that overlap. Free the result with `alignment_free`.
The existing ABI prefix is unchanged. Exact-version consumers must update
their version check.

ABI v10 appends `decode_filtered`. It shares the encoder's existing decode
table and takes a caller-owned bitset. Bit `id & 7` in byte `id >> 3` omits an
ID before lookup. Missing bitset bytes describe ordinary IDs. The decoder
does not retain the bitset. Buffer ownership and return codes match `decode`.
Exact-version consumers must update their version check.

ABI v11 appends `create_guarded`. A guarded encoder shares one immutable BPE
table between two pre-tokenizer patterns. Scalar, batch, and aligned encoding
use the alternate pattern when the input contains a non-ASCII Unicode scalar
marked in the supplied bitmap. The encoder copies the bitmap before returning.

ABI v12 appends `saved_unigram_encode_merged_next`. Pass a normalized UTF-8
span and a literal ASCII delimiter byte. Each delimiter starts its own piece
and prefixes any following text before the next delimiter. The function
segments each piece and appends IDs with the saved Unigram model. The output
buffer and error behavior match `saved_unigram_encode`.

ABI v13 appends `validate_bpe_splits`. Supply one split byte per ranked
vocabulary entry in creation order. A single-byte entry uses zero and a
longer entry uses its declared left piece's byte length. Exact-only vocabulary
entries are omitted. The validator replays merges until two pieces remain,
breaking equal ranks by the leftmost position. The immutable encoder and
caller-owned splits can be shared across concurrent calls. A match returns
1, a conflicting merge returns 0, and malformed inputs return -1.

ABI v14 appends `saved_unigram_encode_aligned`. Pass one normalized UTF-8
piece to obtain the same saved Unigram IDs with half-open Unicode scalar
offsets in that piece. Byte-fallback IDs from the same unknown run share
its complete range. The piece index is zero, and `alignment_free` releases
the result.

ABI v15 appends `decode_wordpiece`. It decodes IDs from a table that stores
first-token and subsequent-token surfaces at `id` and `id + first_offset`.
IDs marked in the optional skip bitset are omitted before selection; IDs at or
above `first_offset` and IDs absent from the table are skipped as unknown. The
first retained ID uses `id + first_offset`, and later retained IDs use `id`.
Return codes and buffer ownership match `decode`.

ABI v16 adds `TOKENICER_SP_CHAR` as a model type for `sp_create`.
Use `api->version >= 16` before passing a character model. All table fields,
ownership rules and return codes are unchanged. A consumer requiring an exact
version must accept v16 before using the current header.

## Fuzzing

`tests/fuzz/fuzz_encoder.c` is a libFuzzer harness over the same table. See
`tests/fuzz/README.md`. `tests/test_fuzz_native.py` runs deterministic
adversarial cases in CI, including truncated UTF-8, 64 KiB single pieces,
out-of-range ids, zero-length batches, and backtracking regex subjects.
