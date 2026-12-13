/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Immutable byte-pair-merge table and encoder.
 *
 * The table is built once from a vocabulary and is read-only afterwards, so a
 * single table may be shared by any number of threads without locking.
 */

#ifndef TOKENICER_TC_BPE_H
#define TOKENICER_TC_BPE_H

#include <stddef.h>
#include <stdint.h>

#include "tokenicer_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tc_bpe tc_bpe;

/*
 * Build a table from a contiguous key blob.
 *
 *   blob/offsets  concatenated token bytes and count+1 offsets
 *   ranks         merge priority for each token (parallel to offsets)
 *   token_ids     emitted id for each token (parallel to offsets)
 *   ranked_count  number of merge-ranked entries at the start of the table
 *
 * Returns NULL on allocation failure or malformed input.
 */
tc_bpe *tc_bpe_create(const uint8_t *blob, size_t blob_len,
                      const uint32_t *offsets, uint32_t count,
                      const uint32_t *ranks, const uint32_t *token_ids,
                      uint32_t ranked_count);

void tc_bpe_free(tc_bpe *table);

/* 1 when the span has a merge rank, 0 otherwise. */
int tc_bpe_lookup(const tc_bpe *table, const uint8_t *key, size_t length,
                  uint32_t *rank_out);

int tc_bpe_validate_splits(const tc_bpe *table, const uint8_t *splits,
                           size_t count);

/* Exact lookup for a validated, nonempty piece. Writes its emitted ID. */
int tc_bpe_lookup_id(const tc_bpe *table, const uint8_t *key, size_t length,
                     uint32_t *id);

/* Lookup for a validated whole piece, excluding spellings with a rank. */
int tc_bpe_lookup_exact_only_id(const tc_bpe *table, const uint8_t *key,
                               size_t length, uint32_t *id);

/*
 * Encode one pre-tokenized piece, using its exact vocabulary entry if present.
 *
 * `out` must have room for `length` ids.  On success `*out_len` is the number
 * of ids written.  Returns 0, -1 on allocation/invalid input, or -2 when a
 * byte span is absent from the vocabulary (tiktoken reports KeyError).
 */
int tc_bpe_encode(const tc_bpe *table, const uint8_t *piece, size_t length,
                  uint32_t *out, size_t out_cap, size_t *out_len);

/*
 * Fast path for 1- and 2-byte pieces, which dominate real text.  Returns 1 and
 * writes the ids when no merge search is needed, 0 when the caller should use
 * tc_bpe_encode instead.
 */
int tc_bpe_encode_trivial(const tc_bpe *table, const uint8_t *piece,
                          size_t length, uint32_t *out, size_t out_cap,
                          size_t *out_len);

/* Span that caused the most recent -2 result on this thread. */
#define TC_MAX_MISSING_SPAN 64
const uint8_t *tc_bpe_last_missing(size_t *length);
void tc_bpe_set_missing(const uint8_t *data, size_t length);

size_t tc_bpe_max_span(const tc_bpe *table);

/* Immutable token-byte storage; valid for the lifetime of the table. */
const uint8_t *tc_bpe_blob(const tc_bpe *table);

tokenicer_pair_bpe *tc_pair_bpe_create(
    const uint32_t *merges, uint32_t count,
    const tokenicer_pair_bpe_text_spec *text_spec);
void tc_pair_bpe_destroy(tokenicer_pair_bpe *table);
int tc_pair_bpe_segment(const tokenicer_pair_bpe *table, uint32_t *symbols,
                        size_t count, size_t *out_count);
int tc_pair_bpe_encode(const tokenicer_pair_bpe *table, const uint8_t *text,
                       size_t length, tokenicer_buffer *out);

#ifdef __cplusplus
}
#endif

#endif /* TOKENICER_TC_BPE_H */
