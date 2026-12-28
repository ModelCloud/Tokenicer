/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * libFuzzer harness for the SentencePiece entries of the Tokenicer C ABI (v3).
 *
 * Input layout:
 *   byte 0      mode: bit 0 BPE (else unigram), bit 1 byte fallback,
 *               bit 2 scores from the input, bit 3 fuzzed charsmap (else the
 *               built-in valid charsmap with one byte flipped), bits 4-6
 *               normalizer flags, bit 7 denormalizer
 *   bytes 1-2   little-endian length L of the fuzzed charsmap or, without
 *               bit 3, the position and value of the flipped byte
 *   next L      charsmap bytes (bit 3 only)
 *   rest        text; also read as uint32 ids for a raw decode
 *
 * Build it like fuzz_encoder.c; see tests/fuzz/README.md.
 * tests/test_fuzz_native.py drives the same entry point deterministically.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "tokenicer_abi.h"

static const TokenicerApi *sp_api;
/* Inputs that built a processor and encoded; drivers check coverage. */
size_t tokenicer_fuzz_sp_built;
size_t tokenicer_fuzz_sp_encoded;

/* <unk> <s> </s> <u> then NORMAL pieces, one UNUSED piece, then 256 bytes. */
#define SP_FIXED 13
#define SP_COUNT (SP_FIXED + 256)
static const char *const k_sp_pieces[SP_FIXED] = {
    "<unk>", "<s>", "</s>", "<u>", "\xe2\x96\x81", "a", "b", "ab",
    "\xe2\x96\x81" "a", "abc", "fi", "ba", "\xe2\x96\x81\xe2\x96\x81"};
static const uint8_t k_sp_types[SP_FIXED] = {2, 3, 3, 4, 1, 1, 1, 1, 1, 1, 1, 5, 1};
static const float k_sp_scores[SP_FIXED] = {0.0f,  0.0f,  0.0f,  0.0f,  -1.0f, -2.0f, -2.5f,
                                            -1.5f, -0.5f, -3.0f, -2.0f, -1.0f, -4.0f};

static uint8_t sp_blob[256 * 6 + 64];
static uint32_t sp_offsets[SP_COUNT + 1];
static uint8_t sp_types[SP_COUNT];
static size_t sp_blob_length;

/* A valid Darts-clone charsmap: A->a, AB->ab, U+FB01->fi, U+3000->' ', x->''. */
#define SP_UNITS 256
static const uint32_t k_sp_units[][2] = {
    {0, 0x400},        {2, 0x80000007},  {3, 0x80000000},  {6, 0x80000008},
    {9, 0x80000005},   {10, 0x80000002}, {64, 0x10d41},    {65, 0x11d42},
    {121, 0x1ed78},    {132, 0x20c80},   {135, 0x23980},   {137, 0x20d81},
    {169, 0x284ac},    {226, 0x398e3},   {238, 0x3acef}};
static const uint8_t k_sp_normalized[] = "a\0fi\0 \0\0ab";
static uint8_t sp_charsmap[4 + SP_UNITS * 4 + sizeof(k_sp_normalized)];

static void sp_put32(uint8_t *out, uint32_t value) {
    out[0] = (uint8_t)value;
    out[1] = (uint8_t)(value >> 8);
    out[2] = (uint8_t)(value >> 16);
    out[3] = (uint8_t)(value >> 24);
}

int tokenicer_fuzz_sp_init(const TokenicerApi *table) {
    static const char hex[] = "0123456789ABCDEF";
    size_t i;
    size_t at = 0;

    if (table == NULL || table->version < 3) {
        return 0;
    }
    sp_api = table;
    sp_offsets[0] = 0;
    for (i = 0; i < SP_FIXED; i++) {
        size_t length = strlen(k_sp_pieces[i]);
        memcpy(sp_blob + at, k_sp_pieces[i], length);
        at += length;
        sp_offsets[i + 1] = (uint32_t)at;
        sp_types[i] = k_sp_types[i];
    }
    for (i = 0; i < 256; i++) {
        uint8_t *piece = sp_blob + at;
        piece[0] = '<';
        piece[1] = '0';
        piece[2] = 'x';
        piece[3] = (uint8_t)hex[i >> 4];
        piece[4] = (uint8_t)hex[i & 15];
        piece[5] = '>';
        at += 6;
        sp_offsets[SP_FIXED + i + 1] = (uint32_t)at;
        sp_types[SP_FIXED + i] = 6;
    }
    sp_blob_length = at;

    memset(sp_charsmap, 0, sizeof(sp_charsmap));
    sp_put32(sp_charsmap, SP_UNITS * 4);
    for (i = 0; i < sizeof(k_sp_units) / sizeof(k_sp_units[0]); i++) {
        sp_put32(sp_charsmap + 4 + k_sp_units[i][0] * 4, k_sp_units[i][1]);
    }
    memcpy(sp_charsmap + 4 + SP_UNITS * 4, k_sp_normalized, sizeof(k_sp_normalized));
    return 1;
}

static void sp_decode_all(const tokenicer_sentencepiece *sp, const uint32_t *ids, size_t count) {
    size_t length = 0;
    uint8_t *out;

    if (sp_api->sp_decode(sp, ids, count, NULL, 0, &length) != -3) {
        return;
    }
    out = (uint8_t *)malloc(length ? length : 1);
    if (out != NULL) {
        (void)sp_api->sp_decode(sp, ids, count, out, length, &length);
        free(out);
    }
}

int tokenicer_fuzz_sp_one(const uint8_t *data, size_t size) {
    tokenicer_sentencepiece_spec spec;
    tokenicer_sentencepiece *sp;
    tokenicer_buffer ids = {0};
    tokenicer_buffer seg_ids = {0};
    tokenicer_buffer seg_ends = {0};
    float scores[SP_COUNT];
    uint8_t *charsmap = NULL;
    uint32_t *raw_ids = NULL;
    const uint8_t *text;
    size_t text_length;
    size_t normalized_length = 0;
    size_t length;
    size_t i;
    uint8_t mode;
    char error[128];

    if (sp_api == NULL || size < 3) {
        return 0;
    }
    mode = data[0];
    length = (size_t)data[1] | ((size_t)data[2] << 8);
    data += 3;
    size -= 3;

    for (i = 0; i < SP_COUNT; i++) {
        scores[i] = i < SP_FIXED ? k_sp_scores[i] : 0.0f;
    }
    if (mode & 4) {
        /* Scores straight from the input, including NaN and infinities. */
        for (i = 0; i < SP_FIXED && size >= 4; i++) {
            memcpy(&scores[i], data, 4);
            data += 4;
            size -= 4;
        }
    }

    memset(&spec, 0, sizeof(spec));
    if (mode & 8) {
        if (length > size) {
            length = size;
        }
        if (length != 0) {
            charsmap = (uint8_t *)malloc(length);
            if (charsmap == NULL) {
                return 0;
            }
            memcpy(charsmap, data, length);
        }
        spec.charsmap = charsmap;
        spec.charsmap_length = length;
        data += length;
        size -= length;
    } else {
        charsmap = (uint8_t *)malloc(sizeof(sp_charsmap));
        if (charsmap == NULL) {
            return 0;
        }
        memcpy(charsmap, sp_charsmap, sizeof(sp_charsmap));
        /* Flip one byte; position 0..0x3ff covers the header and every unit. */
        charsmap[(length & 0x3ff) % sizeof(sp_charsmap)] ^= (uint8_t)(length >> 10);
        spec.charsmap = charsmap;
        spec.charsmap_length = sizeof(sp_charsmap);
    }
    text = data;
    text_length = size;

    spec.struct_size = sizeof(spec);
    spec.pieces = sp_blob;
    spec.pieces_length = sp_blob_length;
    spec.piece_offsets = sp_offsets;
    spec.piece_count = SP_COUNT;
    spec.piece_types = sp_types;
    spec.piece_scores = scores;
    const int32_t model_types[] = {TOKENICER_SP_UNIGRAM, TOKENICER_SP_BPE, TOKENICER_SP_CHAR};
    spec.model_type = model_types[mode % 3];
    spec.unk_id = 0;
    spec.flags = (mode & 2) ? TOKENICER_SP_BYTE_FALLBACK : 0;
    spec.unk_surface = (const uint8_t *)" \xe2\x81\x87 ";
    spec.unk_surface_length = 5;
    spec.normalizer_flags = (uint32_t)((mode >> 4) & 7);
    if (mode & 0x80) {
        spec.denormalizer_charsmap = spec.charsmap;
        spec.denormalizer_charsmap_length = spec.charsmap_length;
        spec.denormalizer_flags = 0;
    }

    sp = sp_api->sp_create(&spec, error, sizeof(error));
    free(charsmap);
    if (sp == NULL) {
        return 0;
    }
    tokenicer_fuzz_sp_built++;

    if (sp_api->sp_normalize(sp, text, text_length, NULL, 0, &normalized_length) == -3) {
        uint8_t *normalized = (uint8_t *)malloc(normalized_length ? normalized_length : 1);
        if (normalized != NULL) {
            (void)sp_api->sp_normalize(sp, text, text_length, normalized, normalized_length,
                                       &normalized_length);
            free(normalized);
        }
    }
    if (sp_api->sp_encode(sp, text, text_length, &ids) == 0) {
        tokenicer_fuzz_sp_encoded++;
        sp_decode_all(sp, ids.ids, ids.length);
    }
    (void)sp_api->sp_segment(sp, text, text_length, &seg_ids, &seg_ends);

    /* The text as raw ids: out-of-range, control and byte ids. */
    if (text_length >= 4) {
        raw_ids = (uint32_t *)malloc(text_length / 4 * sizeof(uint32_t));
        if (raw_ids != NULL) {
            memcpy(raw_ids, text, text_length / 4 * sizeof(uint32_t));
            for (i = 0; i < text_length / 4; i++) {
                if (raw_ids[i] & 0x80000000u) {
                    raw_ids[i] %= SP_COUNT;
                }
            }
            sp_decode_all(sp, raw_ids, text_length / 4);
            free(raw_ids);
        }
    }

    sp_api->buffer_free(&ids);
    sp_api->buffer_free(&seg_ids);
    sp_api->buffer_free(&seg_ends);
    sp_api->sp_destroy(sp);
    return 0;
}

#ifndef TOKENICER_FUZZ_NO_ENTRY
int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    return tokenicer_fuzz_sp_one(data, size);
}
#endif
