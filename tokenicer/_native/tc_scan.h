/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Hand-written pre-tokenizer for the GPT-2/Qwen/Llama-3 pattern family.
 *
 * PCRE2 is excellent at finding one match, but a tokenizer needs one match
 * per piece: a 64 KiB document is ~14k JIT entries.  This scanner walks the
 * UTF-8 subject once and applies the same alternation in the same order, so
 * the emitted pieces are identical while the per-piece cost drops to a few
 * instructions.  Invalid UTF-8 or classification failure returns -1 and the caller falls
 * back to PCRE2.
 *
 * The scanner lives in a header so the encoder can instantiate it with its
 * piece handler inlined, avoiding an indirect call per piece.
 */

#ifndef TOKENICER_TC_SCAN_H
#define TOKENICER_TC_SCAN_H

#include <stddef.h>
#include <stdint.h>

#include "tc_fast_split.h"
#include "tc_unicode.h"

#ifdef __cplusplus
extern "C" {
#endif

static inline int tc_utf8(const uint8_t *text, size_t length, size_t index,
                   uint32_t *cp, size_t *next) {
    uint8_t b0 = text[index];

    if (b0 < 0x80) {
        *cp = b0;
        *next = index + 1;
        return 0;
    }
    if ((b0 & 0xe0) == 0xc0) {
        uint8_t b1;
        uint32_t value;
        if (index + 1 >= length) {
            return -1;
        }
        b1 = text[index + 1];
        if ((b1 & 0xc0) != 0x80) {
            return -1;
        }
        value = ((uint32_t)(b0 & 0x1f) << 6) | (b1 & 0x3f);
        if (value < 0x80) {
            return -1;
        }
        *cp = value;
        *next = index + 2;
        return 0;
    }
    if ((b0 & 0xf0) == 0xe0) {
        uint8_t b1;
        uint8_t b2;
        uint32_t value;
        if (index + 2 >= length) {
            return -1;
        }
        b1 = text[index + 1];
        b2 = text[index + 2];
        if ((b1 & 0xc0) != 0x80 || (b2 & 0xc0) != 0x80) {
            return -1;
        }
        value = ((uint32_t)(b0 & 0x0f) << 12) |
                ((uint32_t)(b1 & 0x3f) << 6) | (b2 & 0x3f);
        if (value < 0x800 || (value >= 0xd800 && value <= 0xdfff)) {
            return -1;
        }
        *cp = value;
        *next = index + 3;
        return 0;
    }
    if ((b0 & 0xf8) == 0xf0) {
        uint8_t b1;
        uint8_t b2;
        uint8_t b3;
        uint32_t value;
        if (index + 3 >= length) {
            return -1;
        }
        b1 = text[index + 1];
        b2 = text[index + 2];
        b3 = text[index + 3];
        if ((b1 & 0xc0) != 0x80 || (b2 & 0xc0) != 0x80 ||
            (b3 & 0xc0) != 0x80) {
            return -1;
        }
        value = ((uint32_t)(b0 & 0x07) << 18) |
                ((uint32_t)(b1 & 0x3f) << 12) |
                ((uint32_t)(b2 & 0x3f) << 6) | (b3 & 0x3f);
        if (value < 0x10000 || value > 0x10ffff) {
            return -1;
        }
        *cp = value;
        *next = index + 4;
        return 0;
    }
    return -1;
}

static inline int tc_classify(tc_unicode_classifier *classifier,
                              const uint8_t *text, size_t length, size_t index,
                              uint32_t *cp, size_t *next) {
    uint8_t byte = text[index];

    if (byte < 0x80) {
        *cp = byte;
        *next = index + 1;
        return tc_ascii_class[byte];
    }
    if (tc_utf8(text, length, index, cp, next) != 0) {
        return -1;
    }
    return tc_unicode_class(classifier, *cp, text + index, *next - index);
}

static uint32_t tc_fold(uint32_t cp, int cls) {
    if (cp >= 0x80) {
        return (unsigned)cls >> TC_CLASS_FOLD_SHIFT;
    }
    if (cp >= 'A' && cp <= 'Z') {
        return cp + ('a' - 'A');
    }
    return cp;
}

static size_t tc_letter_run(tc_unicode_classifier *classifier,
                            const uint8_t *text, size_t length, size_t index) {
    while (index < length) {
        uint32_t cp;
        size_t next;
        int cls = tc_classify(classifier, text, length, index, &cp, &next);
        if (cls < 0) {
            return (size_t)-1;
        }
        if (!(cls & TC_CLASS_LETTER)) {
            break;
        }
        index = next;
    }
    return index;
}

static inline int tc_scan_for_each(tc_unicode_classifier *classifier,
                                   const uint8_t *text, size_t length,
                                   int max_digits, tc_fast_match_fn callback,
                                   void *context) {
    size_t index = 0;

    if (max_digits < 1) {
        max_digits = 1;
    }
    while (index < length) {
        uint32_t cp;
        size_t next;
        size_t end = 0;
        int cls;

        cls = tc_classify(classifier, text, length, index, &cp, &next);
        if (cls < 0) {
            return -1; /* fall back to PCRE2 */
        }

        /* Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d) */
        if (cp == '\'') {
            uint32_t c1;
            size_t n1;
            if (next < length) {
                int c1class = tc_classify(classifier, text, length, next, &c1, &n1);
                if (c1class < 0) {
                    return -1;
                }
                uint32_t f1 = tc_fold(c1, c1class);
                if (f1 == 's' || f1 == 't' || f1 == 'm' || f1 == 'd') {
                    end = n1;
                } else if (f1 == 'r' || f1 == 'v' || f1 == 'l') {
                    uint32_t c2;
                    size_t n2;
                    if (n1 < length) {
                        int c2class = tc_classify(classifier, text, length, n1, &c2, &n2);
                        if (c2class < 0) {
                            return -1;
                        }
                        uint32_t f2 = tc_fold(c2, c2class);
                        if ((f1 == 'r' && f2 == 'e') ||
                            (f1 == 'v' && f2 == 'e') ||
                            (f1 == 'l' && f2 == 'l')) {
                            end = n2;
                        }
                    }
                }
            }
        }

        /* Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+ */
        if (end == 0 && (cls & TC_CLASS_LETTER)) {
            end = tc_letter_run(classifier, text, length, next);
            if (end == (size_t)-1) {
                return -1;
            }
        }
        if (end == 0 && cp != '\r' && cp != '\n' &&
            !(cls & (TC_CLASS_LETTER | TC_CLASS_NUMBER))) {
            uint32_t d;
            size_t dn;
            if (next < length) {
                int dcls = tc_classify(classifier, text, length, next, &d, &dn);
                if (dcls < 0) {
                    return -1;
                }
                if (dcls & TC_CLASS_LETTER) {
                    end = tc_letter_run(classifier, text, length, dn);
                    if (end == (size_t)-1) {
                        return -1;
                    }
                }
            }
        }

        /* Branch 3: \p{N}{1,max_digits} */
        if (end == 0 && (cls & TC_CLASS_NUMBER)) {
            size_t j = next;
            int count = 1;
            while (count < max_digits && j < length) {
                uint32_t d;
                size_t dn;
                int dcls = tc_classify(classifier, text, length, j, &d, &dn);
                if (dcls < 0) {
                    return -1;
                }
                if (!(dcls & TC_CLASS_NUMBER)) {
                    break;
                }
                j = dn;
                count++;
            }
            end = j;
        }

        /* Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n]* */
        if (end == 0) {
            size_t start = (size_t)-1;
            if (cp == ' ') {
                uint32_t d;
                size_t dn;
                if (next < length) {
                    int dcls = tc_classify(classifier, text, length, next, &d, &dn);
                    if (dcls < 0) {
                        return -1;
                    }
                    if (!(dcls & (TC_CLASS_SPACE | TC_CLASS_LETTER | TC_CLASS_NUMBER))) {
                        start = next;
                    }
                }
            } else if (!(cls & (TC_CLASS_SPACE | TC_CLASS_LETTER |
                                TC_CLASS_NUMBER))) {
                start = index;
            }
            if (start != (size_t)-1) {
                size_t j = start;
                for (;;) {
                    uint32_t d;
                    size_t dn;
                    int dcls;
                    if (j >= length) {
                        break;
                    }
                    dcls = tc_classify(classifier, text, length, j, &d, &dn);
                    if (dcls < 0) {
                        return -1;
                    }
                    if (dcls & (TC_CLASS_SPACE | TC_CLASS_LETTER |
                                TC_CLASS_NUMBER)) {
                        break;
                    }
                    j = dn;
                }
                while (j < length && (text[j] == '\r' || text[j] == '\n')) {
                    j++;
                }
                end = j;
            }
        }

        /* Branches 5-7: \s*[\r\n]+ | \s+(?!\S) | \s+ */
        if (end == 0 && (cls & TC_CLASS_SPACE)) {
            size_t j = index;
            size_t last_newline = 0;
            size_t last_char = index;
            int has_newline = 0;
            int chars = 0;
            for (;;) {
                uint32_t d;
                size_t dn;
                int dcls;
                if (j >= length) {
                    break;
                }
                dcls = tc_classify(classifier, text, length, j, &d, &dn);
                if (dcls < 0) {
                    return -1;
                }
                if (!(dcls & TC_CLASS_SPACE)) {
                    break;
                }
                if (d == '\r' || d == '\n') {
                    last_newline = j;
                    has_newline = 1;
                }
                last_char = j;
                chars++;
                j = dn;
            }
            if (has_newline) {
                size_t e = last_newline + 1;
                while (e < j && (text[e] == '\r' || text[e] == '\n')) {
                    e++;
                }
                end = e;
            } else if (j == length) {
                /* \s+(?!\S): the whole run ends the subject. */
                end = j;
            } else if (chars >= 2) {
                /*
                 * \s+(?!\S) backtracks one character so the lookahead sees
                 * whitespace; the final character is matched by a later
                 * branch (usually " ?..." for the following punctuation).
                 */
                end = last_char;
            } else {
                end = j;
            }
        }

        if (end == 0 || end <= index) {
            end = next; /* guarantee progress */
        }
        if (callback(context, index, end) != 0) {
            break;
        }
        index = end;
    }
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* TOKENICER_TC_SCAN_H */
