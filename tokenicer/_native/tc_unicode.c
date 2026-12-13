/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tc_unicode.h"

#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#include "tc_regex.h"

const uint8_t tc_ascii_class[0x80] = {
    ['\t'] = TC_CLASS_SPACE,
    ['\n'] = TC_CLASS_SPACE,
    ['\v'] = TC_CLASS_SPACE,
    ['\f'] = TC_CLASS_SPACE,
    ['\r'] = TC_CLASS_SPACE,
    [' '] = TC_CLASS_SPACE,
    ['0'] = TC_CLASS_NUMBER, ['1'] = TC_CLASS_NUMBER, ['2'] = TC_CLASS_NUMBER,
    ['3'] = TC_CLASS_NUMBER, ['4'] = TC_CLASS_NUMBER, ['5'] = TC_CLASS_NUMBER,
    ['6'] = TC_CLASS_NUMBER, ['7'] = TC_CLASS_NUMBER, ['8'] = TC_CLASS_NUMBER,
    ['9'] = TC_CLASS_NUMBER,
    ['A'] = TC_CLASS_LETTER, ['B'] = TC_CLASS_LETTER, ['C'] = TC_CLASS_LETTER,
    ['D'] = TC_CLASS_LETTER, ['E'] = TC_CLASS_LETTER, ['F'] = TC_CLASS_LETTER,
    ['G'] = TC_CLASS_LETTER, ['H'] = TC_CLASS_LETTER, ['I'] = TC_CLASS_LETTER,
    ['J'] = TC_CLASS_LETTER, ['K'] = TC_CLASS_LETTER, ['L'] = TC_CLASS_LETTER,
    ['M'] = TC_CLASS_LETTER, ['N'] = TC_CLASS_LETTER, ['O'] = TC_CLASS_LETTER,
    ['P'] = TC_CLASS_LETTER, ['Q'] = TC_CLASS_LETTER, ['R'] = TC_CLASS_LETTER,
    ['S'] = TC_CLASS_LETTER, ['T'] = TC_CLASS_LETTER, ['U'] = TC_CLASS_LETTER,
    ['V'] = TC_CLASS_LETTER, ['W'] = TC_CLASS_LETTER, ['X'] = TC_CLASS_LETTER,
    ['Y'] = TC_CLASS_LETTER, ['Z'] = TC_CLASS_LETTER,
    ['a'] = TC_CLASS_LETTER, ['b'] = TC_CLASS_LETTER, ['c'] = TC_CLASS_LETTER,
    ['d'] = TC_CLASS_LETTER, ['e'] = TC_CLASS_LETTER, ['f'] = TC_CLASS_LETTER,
    ['g'] = TC_CLASS_LETTER, ['h'] = TC_CLASS_LETTER, ['i'] = TC_CLASS_LETTER,
    ['j'] = TC_CLASS_LETTER, ['k'] = TC_CLASS_LETTER, ['l'] = TC_CLASS_LETTER,
    ['m'] = TC_CLASS_LETTER, ['n'] = TC_CLASS_LETTER, ['o'] = TC_CLASS_LETTER,
    ['p'] = TC_CLASS_LETTER, ['q'] = TC_CLASS_LETTER, ['r'] = TC_CLASS_LETTER,
    ['s'] = TC_CLASS_LETTER, ['t'] = TC_CLASS_LETTER, ['u'] = TC_CLASS_LETTER,
    ['v'] = TC_CLASS_LETTER, ['w'] = TC_CLASS_LETTER, ['x'] = TC_CLASS_LETTER,
    ['y'] = TC_CLASS_LETTER, ['z'] = TC_CLASS_LETTER,
};

/* A 128 KiB table keeps the full common Han block resident after warm-up. */
#define TC_CLASS_CACHE_BITS 15u
#define TC_CLASS_CACHE_SIZE (1u << TC_CLASS_CACHE_BITS)
#define TC_CLASS_ENTRY_BITS 11u
#define TC_CLASS_ENTRY_MASK ((1u << TC_CLASS_ENTRY_BITS) - 1u)

struct tc_unicode_classifier {
    tc_regex *pattern;
    _Atomic uint32_t classes[TC_CLASS_CACHE_SIZE];
};

tc_unicode_classifier *tc_unicode_create(int unicode_white_space, int include_marks) {
    /*
     * A fixed ASCII suffix turns the length of the match into its class.
     * Case-folded contraction letters must take precedence over general L.
     */
#define TC_CLASS_PATTERN(ws, letter) \
    "\\A(?:(?i:d)x{11}|(?i:e)x{10}|(?i:l)x{9}|(?i:m)x{8}|" \
    "(?i:r)x{7}|(?i:s)x{6}|(?i:t)x{5}|(?i:v)x{4}|" \
    letter "x{3}|\\p{N}x{2}|" ws "x|(?s:.))"
    /*
     * Only the exact marks-aware Qwen split treats marks as letters.
     * A leading mark may be its optional prefix or start the required
     * letter/mark run. Both choices consume the same maximal span.
     */
    const char *pattern;
    if (include_marks) {
        pattern = TC_CLASS_PATTERN("\\p{White_Space}", "[\\p{L}\\p{M}]");
    } else {
        pattern = unicode_white_space ? TC_CLASS_PATTERN("\\p{White_Space}", "\\p{L}")
                                     : TC_CLASS_PATTERN("\\s", "\\p{L}");
    }
#undef TC_CLASS_PATTERN
    tc_unicode_classifier *classifier = malloc(sizeof(*classifier));
    if (classifier == NULL) {
        return NULL;
    }
    classifier->pattern = tc_regex_create(pattern, strlen(pattern), NULL, 0);
    if (classifier->pattern == NULL) {
        free(classifier);
        return NULL;
    }
    for (size_t i = 0; i < TC_CLASS_CACHE_SIZE; i++) {
        atomic_init(&classifier->classes[i], 0);
    }
    return classifier;
}

void tc_unicode_free(tc_unicode_classifier *classifier) {
    if (classifier != NULL) {
        tc_regex_free(classifier->pattern);
        free(classifier);
    }
}

static int tc_unicode_class(tc_unicode_classifier *classifier, uint32_t cp,
                            const uint8_t *text, size_t length) {
    static const uint8_t folds[] = {'v', 't', 's', 'r', 'm', 'l', 'e', 'd'};
    size_t slot = (cp ^ (cp >> TC_CLASS_CACHE_BITS)) & (TC_CLASS_CACHE_SIZE - 1);
    _Atomic uint32_t *entry = &classifier->classes[slot];
    uint32_t cached = atomic_load_explicit(entry, memory_order_relaxed);
    uint8_t subject[4 + 3 + sizeof(folds)];
    size_t offset = 0, start = 0, end = 0;
    size_t suffix;
    unsigned cls = 0;

    if (cached >> TC_CLASS_ENTRY_BITS == cp) {
        return (int)(cached & TC_CLASS_ENTRY_MASK);
    }
    if (length < 2 || length > 4) {
        return -1;
    }
    memcpy(subject, text, length);
    memset(subject + length, 'x', sizeof(subject) - length);
    if (tc_regex_next(classifier->pattern, subject, sizeof(subject), &offset,
                      &start, &end) != 1 ||
        start != 0 || end < length || end > sizeof(subject)) {
        return -1;
    }
    suffix = end - length;
    if (suffix >= 4 && suffix - 4 < sizeof(folds)) {
        cls = TC_CLASS_LETTER | ((unsigned)folds[suffix - 4] << TC_CLASS_FOLD_SHIFT);
    } else if (suffix == 3) {
        cls = TC_CLASS_LETTER;
    } else if (suffix == 2) {
        cls = TC_CLASS_NUMBER;
    } else if (suffix == 1) {
        cls = TC_CLASS_SPACE;
    } else if (suffix != 0) {
        return -1;
    }

    /*
     * Publish both key and value in a single atomic word. Concurrent
     * replacement is safe because readers match the full code point.
     */
    atomic_store_explicit(entry, (cp << TC_CLASS_ENTRY_BITS) | cls,
                          memory_order_relaxed);
    return (int)cls;
}

static inline int tc_utf8(const uint8_t *text, size_t length, size_t index,
                          uint32_t *cp, size_t *next) {
    uint8_t b0 = text[index];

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

int tc_unicode_read_utf8(const uint8_t *text, size_t length, size_t index,
                         uint32_t *cp, size_t *next) {
    if (text[index] < 0x80) {
        *cp = text[index];
        *next = index + 1;
        return 0;
    }
    return tc_utf8(text, length, index, cp, next);
}

int tc_unicode_classify_utf8(tc_unicode_classifier *classifier, const uint8_t *text,
                             size_t length, size_t index, uint32_t *cp, size_t *next) {
    if (tc_utf8(text, length, index, cp, next) != 0) {
        return -1;
    }
    return tc_unicode_class(classifier, *cp, text + index, *next - index);
}

size_t tc_utf8_invalid_index(const uint8_t *text, size_t length) {
    size_t index = 0;

    while (index < length) {
        uint8_t first = text[index];
        uint32_t cp;
        size_t next;

        if (first < 0x80) {
            index++;
            continue;
        }
        if (tc_utf8(text, length, index, &cp, &next) != 0) {
            return index;
        }
        index = next;
    }
    return SIZE_MAX;
}
