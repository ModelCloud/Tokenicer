/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef TOKENICER_TC_UNICODE_H
#define TOKENICER_TC_UNICODE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TC_CLASS_LETTER 1u
#define TC_CLASS_NUMBER 2u
#define TC_CLASS_SPACE 4u
#define TC_CLASS_FOLD_SHIFT 3u

/* Stable ASCII letter, number and space properties used by the fast scanner. */
extern const uint8_t tc_ascii_class[0x80];

typedef struct tc_unicode_classifier tc_unicode_classifier;

tc_unicode_classifier *tc_unicode_create(int unicode_white_space, int include_marks);
void tc_unicode_free(tc_unicode_classifier *classifier);

/* Read the next UTF-8 scalar. The caller ensures index < length. */
int tc_unicode_read_utf8(const uint8_t *text, size_t length, size_t index,
                         uint32_t *cp, size_t *next);

/* Validate and classify a non-ASCII UTF-8 scalar, or return -1 on failure. */
int tc_unicode_classify_utf8(tc_unicode_classifier *classifier, const uint8_t *text,
                             size_t length, size_t index, uint32_t *cp, size_t *next);

/*
 * Index of the first byte that starts an invalid UTF-8 sequence, or SIZE_MAX
 * when the whole buffer is valid.  Strict RFC 3629: no overlongs, no
 * surrogates, nothing above U+10FFFF.
 */
size_t tc_utf8_invalid_index(const uint8_t *text, size_t length);

#ifdef __cplusplus
}
#endif

#endif /* TOKENICER_TC_UNICODE_H */
