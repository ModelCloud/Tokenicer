/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef TOKENICER_TC_FAST_SPLIT_H
#define TOKENICER_TC_FAST_SPLIT_H

#include <stddef.h>
#include <stdint.h>

#include "tc_unicode.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef int (*tc_fast_match_fn)(void *context, size_t start, size_t end);

/*
 * Hand-written pre-tokenizer for the GPT-2/Qwen/Llama-3 pattern family:
 *
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)
 *   |[^\r\n\p{L}\p{N}]?\p{L}+
 *   |\p{N}{1,max_digits}
 *   | ?[^\s\p{L}\p{N}]+[\r\n]*
 *   |\s*[\r\n]+
 *   |\s+(?!\S)
 *   |\s+
 *
 * `max_digits` is 1 for the Qwen/GPT-2 variant and 3 for the Llama-3 variant.
 * Returns 0 after emitting every piece, or -1 on UTF-8/classification failure.
 * After -1, discard any emitted prefix and restart with PCRE2.
 */
int tc_fast_for_each(tc_unicode_classifier *classifier, const uint8_t *text,
                     size_t length, int max_digits,
                     tc_fast_match_fn callback, void *context);

#ifdef __cplusplus
}
#endif

#endif /* TOKENICER_TC_FAST_SPLIT_H */
