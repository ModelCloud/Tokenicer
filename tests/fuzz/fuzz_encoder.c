/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * libFuzzer harness for the Tokenicer C ABI.
 *
 * Build (clang):
 *   clang -g -O1 -fsanitize=fuzzer,address,undefined \
 *       -I tokenicer/include tests/fuzz/fuzz_encoder.c \
 *       -o fuzz_encoder -L <jit cache dir> -l:...  # see tests/fuzz/README.md
 *
 * The harness links against the JIT-built ``_toknicer`` module and pulls the
 * API table from its capsule, so it fuzzes exactly the code users load.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "tokenicer_abi.h"

static const TokenicerApi *api;
static tokenicer_encoder *encoder;
static tokenicer_buffer buffer;

/* a, b, ab, space, and "ab" as a two-byte merge. */
static const uint8_t k_blob[] = {'a', 'b', 'a', 'b', ' '};
static const uint32_t k_offsets[] = {0, 1, 2, 4, 5};
static const uint32_t k_ranks[] = {0, 1, 2, 3};
static const uint32_t k_ids[] = {0, 1, 2, 3};

int tokenicer_fuzz_init(const TokenicerApi *table) {
    api = table;
    static const char pattern[] = "\\p{L}+|\\s+|[^\\s\\p{L}]+";
    encoder = api->create(pattern, sizeof(pattern) - 1, k_blob,
                          sizeof(k_blob), k_offsets, 4, k_ranks, k_ids, NULL,
                          0);
    return encoder != NULL;
}

void tokenicer_fuzz_free(void) {
    api->buffer_free(&buffer);
    api->destroy(encoder);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    size_t split;
    size_t length = 0;
    tokenicer_batch batch;
    const uint8_t *texts[2];
    size_t lengths[2];

    if (encoder == NULL) {
        return 0;
    }
    /* Whole input as one document. */
    buffer.length = 0;
    (void)api->encode(encoder, data, size, &buffer);
    if (buffer.length != 0) {
        (void)api->decode(encoder, buffer.ids, buffer.length, NULL, 0, &length);
        {
            uint8_t *out = (uint8_t *)malloc(length ? length : 1);
            if (out != NULL) {
                (void)api->decode(encoder, buffer.ids, buffer.length, out,
                                  length, &length);
                free(out);
            }
        }
    }

    /* Two documents split at an arbitrary byte. */
    split = size ? data[0] % size : 0;
    texts[0] = data;
    texts[1] = data + split;
    lengths[0] = split;
    lengths[1] = size - split;
    (void)api->encode_batch(encoder, texts, lengths, 2, 0, &batch);
    api->batch_free(&batch);
    return 0;
}
