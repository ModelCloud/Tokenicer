/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef TOKENICER_TC_UNICODE_H
#define TOKENICER_TC_UNICODE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TC_CLASS_LETTER 1u
#define TC_CLASS_NUMBER 2u
#define TC_CLASS_SPACE 4u

/* BMP classification bitmap; valid after tc_unicode_prepare(). */
extern uint8_t tc_unicode_bmp[0x10000];

/*
 * Classification of the ASCII range.  The scanner reads this table directly
 * so a plain byte never pays for UTF-8 decoding or a BMP lookup.
 */
extern uint8_t tc_ascii_class[0x80];

/*
 * Classification of the two-byte UTF-8 range U+0080..U+07FF.  Keeping this
 * window in its own 2 KiB table lets the common non-Latin scripts stay in L1
 * instead of reaching into the 64 KiB BMP bitmap.
 */
extern uint8_t tc_class2[0x800 - 0x80];

/* Build the BMP bitmap once.  Safe to call from any thread. */
void tc_unicode_prepare(void);

/* Unicode general-category flags for one code point. */
int tc_unicode_class(uint32_t cp);

static inline int tc_unicode_class_fast(uint32_t cp) {
    return cp < 0x10000u ? (int)tc_unicode_bmp[cp] : tc_unicode_class(cp);
}

#ifdef __cplusplus
}
#endif

#endif /* TOKENICER_TC_UNICODE_H */
