/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Stable C ABI for calling Tokenicer's native BPE and SentencePiece engines
 * from another CPython extension, without going through Python objects.
 *
 * Call ``tokenicer.abi()`` for the ``tokenicer._abi`` PyCapsule:
 *
 *     PyObject *capsule = PyObject_CallMethod(tokenicer_module, "abi", NULL);
 *     // Check capsule for NULL before reading the table.
 *     const TokenicerApi *api =
 *         PyCapsule_GetPointer(capsule, TOKENICER_ABI_CAPSULE);
 *
 * Keep a reference to the capsule for as long as you use the table.
 *
 * Every function is safe to call without the GIL.  An encoder is immutable
 * after creation and may be shared by any number of threads.  Output buffers
 * belong to the caller and are never retained by the library.
 */

#ifndef TOKENICER_ABI_H
#define TOKENICER_ABI_H

#include <stddef.h>
#include <stdint.h>

#define TOKENICER_ABI_VERSION 16
#define TOKENICER_UNICODE_GUARD_BYTES (0x110000u / 8u)
#define TOKENICER_ABI_CAPSULE "tokenicer._abi"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tokenicer_encoder tokenicer_encoder;

typedef struct tokenicer_pair_bpe tokenicer_pair_bpe;

/*
 * ABI v6 UTF-8 pair BPE configuration.
 * character_symbols contains character_count ascending triples of Unicode
 * scalar, interior symbol, and final symbol. A missing character takes symbol
 * 0. output_ids has symbol_count pairs of interior and final token IDs, indexed
 * by symbol. Symbol 0's two token IDs are the unknown token.
 */
typedef struct {
    size_t struct_size;
    const char *pattern;
    size_t pattern_length;
    const uint32_t *character_symbols;
    uint32_t character_count;
    const uint32_t *output_ids;
    uint32_t symbol_count;
} tokenicer_pair_bpe_text_spec;


/* Caller-owned growable id buffer.  Free with ``buffer_free``. */
typedef struct {
    uint32_t *ids;
    size_t length;
    size_t capacity;
} tokenicer_buffer;

/*
 * Flat batch result.  Item i occupies
 * ``ids[offsets[i] .. offsets[i] + counts[i])``.
 *
 * ``offsets`` has ``count + 1`` entries, so ``offsets[count]`` is the total
 * number of ids.  A successful empty batch has ``offsets[0] == 0`` and NULL
 * ``ids`` and ``counts``.  Free any successful result with ``batch_free``.
 */
typedef struct {
    uint32_t *ids;
    size_t *offsets;
    size_t *counts;
    size_t count;
} tokenicer_batch;

/* One encoded ID with half-open byte offsets into the original text. */
typedef struct {
    size_t start;
    size_t end;
    size_t piece_index;
    uint32_t id;
} tokenicer_aligned_token;

typedef struct {
    tokenicer_aligned_token *tokens;
    size_t count;
} tokenicer_alignment;

/* ABI v3: SentencePiece (``tokenizer.model``) engine. */
typedef struct tokenicer_sentencepiece tokenicer_sentencepiece;
typedef struct tokenicer_saved_unigram tokenicer_saved_unigram;

/* tokenicer_sentencepiece_spec.model_type (TrainerSpec.model_type). */
#define TOKENICER_SP_UNIGRAM 1
#define TOKENICER_SP_BPE 2
#define TOKENICER_SP_CHAR 4

/* tokenicer_sentencepiece_spec.flags (TrainerSpec). */
#define TOKENICER_SP_BYTE_FALLBACK (1u << 0)
#define TOKENICER_SP_TREAT_WHITESPACE_AS_SUFFIX (1u << 1)

/* normalizer_flags and denormalizer_flags (NormalizerSpec). */
#define TOKENICER_SP_ADD_DUMMY_PREFIX (1u << 0)
#define TOKENICER_SP_REMOVE_EXTRA_WHITESPACES (1u << 1)
#define TOKENICER_SP_ESCAPE_WHITESPACES (1u << 2)

/*
 * The fields of a SentencePiece ``ModelProto`` that encoding and decoding
 * read, flattened.  Set ``struct_size`` to ``sizeof(tokenicer_sentencepiece_spec)``.
 *
 *   pieces/piece_offsets  UTF-8 piece bytes in id order; piece_offsets has
 *                         piece_count + 1 entries
 *   piece_types           SentencePiece.Type per piece (1 NORMAL .. 6 BYTE)
 *   piece_scores          SentencePiece.score per piece
 *   unk_id                TrainerSpec.unk_id, used when no piece is UNKNOWN
 *   unk_surface           TrainerSpec.unk_surface (UTF-8)
 *   charsmap              normalizer_spec.precompiled_charsmap (may be empty)
 *   denormalizer_charsmap denormalizer_spec.precompiled_charsmap; empty means
 *                         no denormalizer
 *
 * User-defined symbols are the USER_DEFINED pieces, as in SentencePiece.
 */
typedef struct {
    size_t struct_size;
    const uint8_t *pieces;
    size_t pieces_length;
    const uint32_t *piece_offsets;
    uint32_t piece_count;
    const uint8_t *piece_types;
    const float *piece_scores;
    int32_t model_type;
    int32_t unk_id;
    uint32_t flags;
    const uint8_t *unk_surface;
    size_t unk_surface_length;
    const uint8_t *charsmap;
    size_t charsmap_length;
    uint32_t normalizer_flags;
    const uint8_t *denormalizer_charsmap;
    size_t denormalizer_charsmap_length;
    uint32_t denormalizer_flags;
} tokenicer_sentencepiece_spec;

typedef struct {
    int version;

    /*
     * Build an encoder.
     *
     *   pattern/pattern_length  UTF-8 pre-tokenizer regex (PCRE2 syntax)
     *   blob/blob_length        concatenated token bytes
     *   offsets                 count + 1 byte offsets into ``blob``
     *   ranks                   merge priority per token
     *   token_ids               emitted id per token
     *
     * ``offsets``, ``ranks`` and ``token_ids`` are uint32 arrays.  Every
     * buffer is copied; the caller may free them immediately. Merge ranks
     * may use any uint32 value, including UINT32_MAX.
     * When multiple IDs have the same bytes, encoding uses the lowest rank,
     * then the lowest ID for ties. Each distinct ID remains decodable.
     *
     * Returns NULL on invalid input or allocation failure.  When ``errbuf``
     * is supplied it receives a NUL-terminated diagnostic.
     */
    tokenicer_encoder *(*create)(const char *pattern, size_t pattern_length,
                                 const uint8_t *blob, size_t blob_length,
                                 const uint32_t *offsets, uint32_t count,
                                 const uint32_t *ranks,
                                 const uint32_t *token_ids, char *errbuf,
                                 size_t errcap);

    void (*destroy)(tokenicer_encoder *encoder);

    /*
     * Encode ordinary text (special-token spellings are plain text).
     *
     * The pattern is a UTF regex, so ``text`` must be valid UTF-8.  A subject
     * that is not valid UTF-8 returns -2 before matching; use
     * ``encode_single_piece`` for arbitrary bytes.
     *
     * Appends to ``out`` and grows it as needed.  Returns 0, -1 on allocation
     * failure, or -2 when the vocabulary cannot represent a byte span.  On
     * failure ``out`` is left unchanged.
     */
    int (*encode)(const tokenicer_encoder *encoder, const uint8_t *text,
                  size_t length, tokenicer_buffer *out);

    /*
     * Encode ``count`` documents. An empty item may use NULL with length zero.
     *
     * Each document must be valid UTF-8; see ``encode``.
     *
     * ``threads`` <= 0 picks the optimal fan-out, 1 runs inline, and larger
     * values limit the participants, including the caller. Empty items have
     * no scheduling work. Returns 0, -1 on allocation failure, or -2 on an
     * unrepresentable byte span. ``out`` is zeroed on failure.
     */
    int (*encode_batch)(const tokenicer_encoder *encoder,
                        const uint8_t *const *texts, const size_t *lengths,
                        size_t count, int threads, tokenicer_batch *out);

    /*
     * Decode ``count`` ids into a caller-owned buffer.
     *
     * Returns 0 and sets ``*out_len``; -1 on invalid arguments; -2 when an id
     * is not in the mergeable vocabulary; -3 when ``capacity`` is too small,
     * in which case ``*out_len`` is the exact required size and the caller
     * grows the buffer once and retries.
     */
    int (*decode)(const tokenicer_encoder *encoder, const uint32_t *ids,
                  size_t count, uint8_t *buffer, size_t capacity,
                  size_t *out_len);

    void (*buffer_free)(tokenicer_buffer *buffer);
    void (*batch_free)(tokenicer_batch *batch);

    /* Largest id the vocabulary can emit (0 for an empty table). */
    uint32_t (*max_id)(const tokenicer_encoder *encoder);

    /* Optimal batch worker count for this host (at least 1). */
    int (*default_threads)(void);

    /*
     * ABI v2: BPE-encode one already split sequence of bytes without invoking
     * the pre-tokenizer. The piece need not be UTF-8.
     *
     * Appends to out and grows it as needed. Initialize out to zero or reuse
     * a buffer previously filled by encode or encode_single_piece, and
     * release it with buffer_free. A NULL piece with length 0 is a no-op.
     *
     * Returns 0, -1 on invalid arguments or insufficient storage, and -2
     * for unrepresentable bytes. On failure, the fields and logical contents
     * of out are unchanged.
     */
    int (*encode_single_piece)(const tokenicer_encoder *encoder,
                               const uint8_t *piece, size_t length,
                               tokenicer_buffer *out);

    /*
     * ABI v3: build a SentencePiece processor.  Every buffer is copied; the
     * caller may free the spec immediately.  Returns NULL on invalid input
     * (including an empty user-defined piece or an incomplete byte-fallback
     * vocabulary) or allocation failure; ``errbuf`` receives a diagnostic.
     * The processor is immutable and may be shared by any number of threads.
     */
    tokenicer_sentencepiece *(*sp_create)(
        const tokenicer_sentencepiece_spec *spec, char *errbuf, size_t errcap);

    void (*sp_destroy)(tokenicer_sentencepiece *processor);

    /*
     * ABI v3: apply the normalizer (``SentencePieceProcessor.Normalize``)
     * with U+2581 escaping, into a caller-owned buffer.  ``text`` is UTF-8.
     *
     * Returns 0 and sets ``*out_len``; -1 on invalid arguments or allocation
     * failure; -3 when ``capacity`` is too small, with ``*out_len`` set to the
     * required size; -4 when the charsmap indexes outside its own trie.
     */
    int (*sp_normalize)(const tokenicer_sentencepiece *processor,
                        const uint8_t *text, size_t length, uint8_t *buffer,
                        size_t capacity, size_t *out_len);

    /*
     * ABI v3: normalize and encode ``text`` into ids
     * (``SentencePieceProcessor.encode`` without BOS/EOS).
     *
     * Appends to ``out`` like ``encode``.  Returns 0, -1 on invalid arguments
     * or allocation failure, -2 when the model has no unknown id but needs one,
     * or -4 for a malformed charsmap or unknown id.  On failure ``out`` is
     * unchanged.
     */
    int (*sp_encode)(const tokenicer_sentencepiece *processor,
                     const uint8_t *text, size_t length, tokenicer_buffer *out);

    /*
     * ABI v3: segment already normalized bytes into pieces
     * (``EncodeAsPieces`` after ``sp_normalize``).  Appends one id to
     * ``ids`` and the end byte offset of that piece to ``ends`` per piece;
     * piece i spans ``[ends[i - 1], ends[i])`` with ``ends[-1] == 0``.
     * Unknown pieces keep their unknown id and bytes. Inputs must be shorter
     * than 4 GiB.  Return codes and rollback match ``sp_encode``.
     */
    int (*sp_segment)(const tokenicer_sentencepiece *processor,
                      const uint8_t *normalized, size_t length,
                      tokenicer_buffer *ids, tokenicer_buffer *ends);

    /*
     * ABI v3: decode ids into UTF-8 (``SentencePieceProcessor.decode``),
     * applying the denormalizer when the model has one.
     *
     * Returns 0 and sets ``*out_len``; -1 on invalid arguments or allocation
     * failure; -2 for an id outside the vocabulary or a BYTE piece whose
     * name has no ASCII hex value; -3 when ``capacity`` is too small, with
     * ``*out_len`` set to the required size; -4 for a malformed denormalizer.
     */
    int (*sp_decode)(const tokenicer_sentencepiece *processor,
                     const uint32_t *ids, size_t count, uint8_t *buffer,
                     size_t capacity, size_t *out_len);
    /*
     * ABI v5: greedily segment one pre-tokenized WordPiece word with the
     * immutable vocabulary from create(). max_chars counts Unicode scalars.
     * unknown is UINT32_MAX when the vocabulary has no unknown token.
     * Supply output space for one ID per scalar (or one ID for oversize input).
     * Returns 0 on success, -1 on invalid input or allocation failure,
     * -2 for an unknown word without an unknown ID, and -3 for short output.
     * Output contents are unspecified on failure and *out_len remains zero.
     */
    int (*encode_wordpiece)(const tokenicer_encoder *encoder, const uint8_t *text,
                            size_t length, const uint8_t *prefix, size_t prefix_length,
                            size_t max_chars, uint32_t unknown, uint32_t *output,
                            size_t capacity, size_t *out_len);

    /*
     * ABI v5: create a saved Unigram segmenter with finite double-precision
     * scores in vocabulary ID order. Every buffer is copied. offsets has count + 1
     * entries. Use -1 for an absent unknown ID and NULL for no byte fallback.
     * With byte fallback, supply 256 IDs in byte order, using -1 for gaps.
     * Returns NULL for invalid inputs or allocation failure.
     */
    tokenicer_saved_unigram *(*saved_unigram_create)(
        const uint8_t *blob, size_t blob_length, const uint32_t *offsets,
        uint32_t count, const double *scores, int32_t unk_id,
        const int32_t *byte_ids);

    void (*saved_unigram_destroy)(tokenicer_saved_unigram *model);

    /*
     * ABI v5: segment a normalized, pre-tokenized UTF-8 piece and append its
     * IDs. Returns 0 on success, -1 on invalid arguments or allocation
     * failure, or -2 on invalid UTF-8 or an unrepresentable unknown piece.
     * A failure leaves the caller's buffer unchanged.
     */
    int (*saved_unigram_encode)(const tokenicer_saved_unigram *model,
                               const uint8_t *piece, size_t length,
                               tokenicer_buffer *out);

    /*
     * ABI v6: build an immutable pair-ranked BPE table. The rank-order array
     * has count triples of left, right, and result symbol IDs. Duplicate
     * pairs are invalid. The input is copied. Returns NULL if invalid or
     * allocation fails. Supply text_spec to also support UTF-8 encoding. The
     * table copies the spec buffers and compiles its pre-tokenization pattern.
     */
    tokenicer_pair_bpe *(*pair_bpe_create)(
        const uint32_t *merges, uint32_t count,
        const tokenicer_pair_bpe_text_spec *text_spec);
    void (*pair_bpe_destroy)(tokenicer_pair_bpe *table);

    /*
     * ABI v6: segment one pre-tokenized symbol sequence in place. The best
     * pair merges at all non-overlapping locations from left to right before
     * selecting the next pair. Returns 0 and sets *out_count, or -1 for
     * invalid arguments or allocation failure, leaving the output unchanged.
     */
    int (*pair_bpe_segment)(const tokenicer_pair_bpe *table, uint32_t *symbols,
                            size_t count, size_t *out_count);

    /*
     * ABI v6: split UTF-8 text into words, segment the corresponding symbols,
     * and append final/interior token IDs to out. Returns 0, -1 for invalid
     * arguments or allocation failure, and -2 for invalid UTF-8. On failure
     * out is unchanged.
     */
    int (*pair_bpe_encode)(
        const tokenicer_pair_bpe *table, const uint8_t *text, size_t length,
        tokenicer_buffer *out);
    /*
     * ABI v7: like create(), with ranked_count leading vocabulary entries
     * eligible for merges. Remaining entries match whole pieces and decode
     * by ID, but their ranks are ignored. A ranked spelling takes priority
     * over a duplicate exact-only spelling. A ranked count above count
     * returns NULL and sets the supplied diagnostic.
     */
    tokenicer_encoder *(*create_exact)(
        const char *pattern, size_t pattern_length, const uint8_t *blob,
        size_t blob_length, const uint32_t *offsets, uint32_t count,
        const uint32_t *ranks, const uint32_t *token_ids, uint32_t ranked_count,
        char *errbuf, size_t errcap);
    /*
     * ABI v8: encode ordinary UTF-8 with raw byte offsets. piece_index is the
     * zero-based index of each nonempty matched pre-tokenizer piece. Gaps
     * between matches are omitted. A byte token can end inside a UTF-8 scalar.
     * Returns 0, -1 for invalid arguments or allocation/matcher failure,
     * or -2 for invalid UTF-8 or unrepresentable bytes. out is zeroed on
     * failure. Pass an unused result and free it with alignment_free.
     */
    int (*encode_aligned)(const tokenicer_encoder *encoder, const uint8_t *text,
                          size_t length, tokenicer_alignment *out);
    void (*alignment_free)(tokenicer_alignment *out);
    /*
     * ABI v9: as encode_aligned, with zero-based Unicode scalar offsets in
     * the original input. Tokens splitting a scalar overlap in character
     * coordinates. Result ownership and status codes match encode_aligned.
     */
    int (*encode_aligned_chars)(const tokenicer_encoder *encoder,
                                const uint8_t *text, size_t length,
                                tokenicer_alignment *out);
    /*
     * ABI v10: decode while omitting IDs whose bit (id & 7) is set in
     * skip_bits[id >> 3]. Bytes outside skip_bytes are treated as zero.
     * Omitted IDs are not looked up, even when absent from the encoder.
     * The caller owns the immutable bitset for the duration of the call;
     * NULL is allowed only when skip_bytes is zero. Other arguments, result
     * size and status codes match decode().
     */
    int (*decode_filtered)(const tokenicer_encoder *encoder,
                           const uint32_t *ids, size_t count,
                           const uint8_t *skip_bits, size_t skip_bytes,
                           uint8_t *buffer, size_t capacity, size_t *out_len);
    /*
     * ABI v11: create one exact BPE table with two UTF-8 pre-tokenizers.
     * Use alternate when any input scalar has its bit set in guard_bits.
     * guard_bytes must equal TOKENICER_UNICODE_GUARD_BYTES. The first 16
     * bytes must be zero (ASCII always uses pattern). The immutable encoder
     * owns copies of all inputs. Error handling matches create_exact.
     */
    tokenicer_encoder *(*create_guarded)(
        const char *pattern, size_t pattern_length,
        const uint8_t *blob, size_t blob_length,
        const uint32_t *offsets, uint32_t count, const uint32_t *ranks,
        const uint32_t *token_ids, uint32_t ranked_count,
        const char *alternate, size_t alternate_length,
        const uint8_t *guard_bits, size_t guard_bytes, char *errbuf, size_t errcap);
    /*
     * ABI v12: apply saved Split(MergedWithNext) for one ASCII delimiter
     * byte (0 through 127) to a normalized UTF-8 span and append its saved
     * Unigram IDs. A delimiter begins a new piece unless it is at offset
     * zero. Adjacent delimiters start separate pieces. Ownership, failure
     * rollback and status codes match saved_unigram_encode.
     */
    int (*saved_unigram_encode_merged_next)(
        const tokenicer_saved_unigram *model, const uint8_t *text, size_t length,
        uint8_t delimiter, tokenicer_buffer *out);
    /*
     * ABI v13: check the byte boundary of each declared rank merge using
     * leftmost rank replay. Splits are parallel to merge-ranked vocabulary
     * rows, omitting exact-only rows, and zero for single-byte rows.
     * Ranked pieces may be up to 256 bytes. The caller owns the immutable
     * splits during the call. Returns 1 for a match, 0 for a conflicting
     * merge, and -1 for invalid input.
     */
    int (*validate_bpe_splits)(const tokenicer_encoder *encoder,
                               const uint8_t *splits, size_t count);
    /*
     * ABI v14: encode one normalized UTF-8 SavedUnigram piece. Each output
     * token holds half-open Unicode scalar offsets in that piece and
     * piece_index 0. Every byte-fallback ID has the same range as its
     * complete unknown run. Free the result with alignment_free.
     * Returns 0 on success, -2 for malformed UTF-8 or an unencodable piece,
     * or -1 for invalid arguments or allocation failure. Clears *out on entry.
     */
    int (*saved_unigram_encode_aligned)(
        const tokenicer_saved_unigram *model, const uint8_t *text, size_t length,
        tokenicer_alignment *out);
    /*
     * ABI v15: decode WordPiece token IDs using a table that stores a
     * separate first-token surface at ``id + first_offset``.
     *
     * IDs whose bit is set in skip_bits are omitted before selection. IDs at
     * or above first_offset, IDs beyond the table, and IDs absent from the
     * decode table are skipped as unknown. The first retained ID is looked up
     * at ``id + first_offset``; later retained IDs use ``id``. If the shifted
     * entry is absent, that ID is skipped as unknown.
     *
     * Return codes and buffer ownership match decode(): 0 on success, -1 for
     * invalid arguments, and -3 with the exact required size in *out_len.
     */
    int (*decode_wordpiece)(const tokenicer_encoder *encoder,
                            const uint32_t *ids, size_t count,
                            uint32_t first_offset, const uint8_t *skip_bits,
                            size_t skip_bytes, uint8_t *buffer, size_t capacity,
                            size_t *out_len);
} TokenicerApi;

#ifdef __cplusplus
}
#endif

#endif /* TOKENICER_ABI_H */
