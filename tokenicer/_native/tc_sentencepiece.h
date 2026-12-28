/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * SentencePiece engine: precompiled-charsmap normalizer, BPE and unigram
 * segmentation, and id decoding.
 *
 * This is the C port of ``tokenicer/engines/_kernels.py``.  The Python module
 * stays the reference implementation and the fallback when no compiler is
 * available, so every behaviour here mirrors it exactly, including the
 * order in which equal BPE merge priorities are resolved.
 *
 * Every object is immutable after creation and may be shared by any number of
 * threads.  Every call allocates its scratch memory and frees it before it
 * returns; nothing is cached between calls.
 */

#ifndef TOKENICER_TC_SENTENCEPIECE_H
#define TOKENICER_TC_SENTENCEPIECE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* SentencePiece piece types (sentencepiece_model.proto). */
enum {
    TC_SP_NORMAL = 1,
    TC_SP_UNKNOWN = 2,
    TC_SP_CONTROL = 3,
    TC_SP_USER_DEFINED = 4,
    TC_SP_UNUSED = 5,
    TC_SP_BYTE = 6,
};

enum {
    TC_SP_MODEL_NONE = 0,
    TC_SP_MODEL_UNIGRAM = 1,
    TC_SP_MODEL_BPE = 2,
    TC_SP_MODEL_SAVED_UNIGRAM = 3,
    TC_SP_MODEL_CHAR = 4,
};

/* Normalizer flags (NormalizerSpec plus the trainer's suffix flag). */
enum {
    TC_SP_ADD_DUMMY_PREFIX = 1u << 0,
    TC_SP_REMOVE_EXTRA_WHITESPACES = 1u << 1,
    TC_SP_ESCAPE_WHITESPACES = 1u << 2,
    TC_SP_TREAT_WHITESPACE_AS_SUFFIX = 1u << 3,
};

/* Model flags. */
enum {
    TC_SP_BYTE_FALLBACK = 1u << 0,
    /* NormalizerSpec flags that change how decode strips the dummy prefix. */
    TC_SP_DECODE_ADD_DUMMY_PREFIX = 1u << 1,
    TC_SP_DECODE_REMOVE_EXTRA_WHITESPACES = 1u << 2,
};

/* Return codes shared by every function below. */
enum {
    TC_SP_OK = 0,
    TC_SP_NO_MEMORY = -1,
    /* An id cannot be represented by the caller (negative unknown id). */
    TC_SP_UNREPRESENTABLE = -2,
    TC_SP_TOO_SMALL = -3,
    /* The model indexes past one of its own tables (Python IndexError). */
    TC_SP_INDEX = -4,
    /* Decode met an id outside the vocabulary. */
    TC_SP_INVALID_ID = -5,
    /* Decode met a BYTE piece whose name has no plain hex value. */
    TC_SP_UNSUPPORTED = -6,
};

typedef struct {
    uint8_t *data;
    size_t length;
    size_t capacity;
} tc_sp_bytes;

void tc_sp_bytes_free(tc_sp_bytes *bytes);

/* One segment of the normalized input: bytes [start, end) and its id. */
typedef struct {
    size_t start;
    size_t end;
    int32_t id;
} tc_sp_span;

typedef struct {
    tc_sp_span *items;
    size_t length;
    size_t capacity;
} tc_sp_spans;

void tc_sp_spans_free(tc_sp_spans *spans);

typedef struct {
    int32_t *ids;
    size_t length;
    size_t capacity;
} tc_sp_ids;

void tc_sp_ids_free(tc_sp_ids *ids);

typedef struct tc_sp_normalizer tc_sp_normalizer;
typedef struct tc_sp_model tc_sp_model;

/*
 * Build a normalizer.
 *
 *   charsmap          NormalizerSpec.precompiled_charsmap (may be empty)
 *   user_blob/offsets user-defined symbols in vocabulary order, offsets has
 *                     user_count + 1 entries
 *   flags             TC_SP_* normalizer flags
 *
 * Every buffer is copied.  Returns NULL and fills errbuf on invalid input.
 */
tc_sp_normalizer *tc_sp_normalizer_create(const uint8_t *charsmap,
                                          size_t charsmap_length,
                                          const uint8_t *user_blob,
                                          size_t user_blob_length,
                                          const uint32_t *user_offsets,
                                          uint32_t user_count, unsigned flags,
                                          char *errbuf, size_t errcap);
void tc_sp_normalizer_free(tc_sp_normalizer *normalizer);

/*
 * Normalize UTF-8 text.  ``out`` is owned by the caller and must start empty;
 * free it with tc_sp_bytes_free.  Returns TC_SP_OK, TC_SP_NO_MEMORY or
 * TC_SP_INDEX.
 */
int tc_sp_normalize(const tc_sp_normalizer *normalizer, const uint8_t *text,
                    size_t length, tc_sp_bytes *out);

/*
 * Build a model from the vocabulary in id order.
 *
 *   blob/offsets  piece bytes (UTF-8), offsets has count + 1 entries
 *   types         SentencePiece piece type per id (1..6)
 *   scores        piece score per id
 *   model_type    TC_SP_MODEL_*; NONE builds decode tables only
 *   trainer_unk_id  TrainerSpec.unk_id, used when no piece is UNKNOWN
 *   flags         TC_SP_BYTE_FALLBACK and TC_SP_DECODE_* flags
 *   unk_surface   TrainerSpec.unk_surface
 */
tc_sp_model *tc_sp_model_create(const uint8_t *blob, size_t blob_length,
                                const uint32_t *offsets, uint32_t count,
                                const uint8_t *types, const float *scores,
                                int model_type, int32_t trainer_unk_id,
                                unsigned flags, const uint8_t *unk_surface,
                                size_t unk_surface_length, char *errbuf,
                                size_t errcap);
tc_sp_model *tc_sp_saved_unigram_create(const uint8_t *blob, size_t blob_length,
                                       const uint32_t *offsets, uint32_t count,
                                       const double *scores, int32_t unk_id,
                                       const int32_t *byte_ids);
void tc_sp_model_free(tc_sp_model *model);

int32_t tc_sp_model_unk_id(const tc_sp_model *model);
uint32_t tc_sp_model_count(const tc_sp_model *model);
int tc_sp_model_type(const tc_sp_model *model);

/*
 * Segment normalized bytes into pieces (``encoder.encode``).  ``out`` must
 * start empty.  Returns TC_SP_OK, TC_SP_NO_MEMORY or TC_SP_INDEX.
 */
int tc_sp_segment(const tc_sp_model *model, const uint8_t *data,
                  size_t length, tc_sp_spans *out);

/*
 * Segment normalized bytes and map pieces to ids (``encoder.encode_ids``):
 * byte fallback expands unknown pieces, otherwise consecutive unknown pieces
 * collapse into one unknown id.  Appends to ``out``.
 */
int tc_sp_encode_ids(const tc_sp_model *model, const uint8_t *data,
                     size_t length, tc_sp_ids *out);
/* Align one normalized saved Unigram piece in Unicode scalar coordinates.
 * `out` must start empty and is reset if alignment fails. */
int tc_sp_saved_unigram_align(const tc_sp_model *model, const uint8_t *data,
                              size_t length, tc_sp_spans *out);
int tc_sp_saved_unigram_encode_merged_next(const tc_sp_model *model,
                                          const uint8_t *data, size_t length,
                                          uint8_t delimiter, tc_sp_ids *out);

/*
 * Decode ids into UTF-8 (``vocab.decode_ids`` without piece surfaces and
 * without the denormalizer).  ``out`` must start empty.  Returns TC_SP_OK,
 * TC_SP_NO_MEMORY, TC_SP_INVALID_ID or TC_SP_UNSUPPORTED.
 */
int tc_sp_decode(const tc_sp_model *model, const int64_t *ids, size_t count,
                 tc_sp_bytes *out);

/*
 * Replace ill-formed UTF-8 with U+FFFD exactly like CPython's
 * ``bytes.decode("utf-8", "replace")`` and re-encode the result.
 */
int tc_sp_utf8_replace(const uint8_t *data, size_t length, tc_sp_bytes *out);

#ifdef __cplusplus
}
#endif

#endif /* TOKENICER_TC_SENTENCEPIECE_H */
