/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pre-tokenization through PyPcre's stable C ABI.
 *
 * Tokenicer never links PCRE2 itself.  The PyPcre extension owns compilation,
 * JIT, and per-thread match state; this module only holds an opaque pattern.
 */

#ifndef TOKENICER_TC_REGEX_H
#define TOKENICER_TC_REGEX_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tc_regex tc_regex;

/*
 * Bind the PyPcre API table (a ``const PyPcreApi *``).  Returns 0 on success.
 * The binding is process-wide and must happen before any pattern is created.
 */
int tc_regex_bind_api(const void *api);

/*
 * Version of the bound PyPcre ABI, or 0 before binding.  ABI v3 validates a
 * subject inside ``for_each_match``; v2 does not, so callers that accept raw
 * bytes must validate the subject themselves before matching.
 */
int tc_regex_abi_version(void);

tc_regex *tc_regex_create(const char *pattern, size_t length, char *errbuf,
                          size_t errcap);
void tc_regex_free(tc_regex *regex);

/*
 * Find the next non-empty match at or after `*offset`.
 *
 * Returns 1 and fills start/end on a match, 0 at end of subject, -1 on error.
 * Safe to call with the GIL released; match state is per thread inside PyPcre.
 */
int tc_regex_next(const tc_regex *regex, const uint8_t *subject, size_t length,
                  size_t *offset, size_t *start, size_t *end);

typedef int (*tc_regex_match_fn)(void *context, size_t start, size_t end);

/*
 * Visit every non-empty match.  Uses PyPcre's streaming ABI when available,
 * otherwise falls back to repeated next_match calls.  The callback returns
 * non-zero to stop early.  Returns 0 on success, -1 on error.
 */
int tc_regex_for_each(const tc_regex *regex, const uint8_t *subject,
                      size_t length, tc_regex_match_fn callback,
                      void *context);

#ifdef __cplusplus
}
#endif

#endif /* TOKENICER_TC_REGEX_H */
