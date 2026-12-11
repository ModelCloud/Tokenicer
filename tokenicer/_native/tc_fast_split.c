/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Public entry point for the fast pre-tokenizer.  The scanner itself lives in
 * tc_scan.h so the encoder can inline its piece handler.
 */

#include "tc_fast_split.h"

#include "tc_scan.h"

int tc_fast_for_each(tc_unicode_classifier *classifier, const uint8_t *text,
                     size_t length, int max_digits,
                     tc_fast_match_fn callback, void *context) {
    return tc_scan_for_each(classifier, text, length, max_digits, callback, context);
}
