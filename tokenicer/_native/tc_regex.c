/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tc_regex.h"

#include <stdio.h>
#include <stdlib.h>

#include "pypcre_abi.h"

struct tc_regex {
    pypcre_pattern *pattern;
};

static const PyPcreApi *tc_api;

int tc_regex_bind_api(const void *api) {
    const PyPcreApi *candidate = (const PyPcreApi *)api;

    if (candidate == NULL || candidate->version != PYPCRE_ABI_VERSION ||
        candidate->compile == NULL || candidate->free == NULL ||
        candidate->next_match == NULL) {
        return -1;
    }
    tc_api = candidate;
    return 0;
}

tc_regex *tc_regex_create(const char *pattern, size_t length, char *errbuf,
                          size_t errcap) {
    tc_regex *regex;
    pypcre_pattern *compiled;

    if (tc_api == NULL) {
        if (errbuf && errcap) {
            snprintf(errbuf, errcap, "PyPcre ABI is not bound");
        }
        return NULL;
    }
    compiled = tc_api->compile(pattern, length, PYPCRE_UTF | PYPCRE_UCP, errbuf,
                               errcap);
    if (compiled == NULL) {
        return NULL;
    }
    regex = (tc_regex *)calloc(1, sizeof(*regex));
    if (regex == NULL) {
        tc_api->free(compiled);
        return NULL;
    }
    regex->pattern = compiled;
    return regex;
}

void tc_regex_free(tc_regex *regex) {
    if (regex == NULL) {
        return;
    }
    if (tc_api != NULL) {
        tc_api->free(regex->pattern);
    }
    free(regex);
}

int tc_regex_next(const tc_regex *regex, const uint8_t *subject, size_t length,
                  size_t *offset, size_t *start, size_t *end) {
    if (regex == NULL || tc_api == NULL) {
        return -1;
    }
    return tc_api->next_match(regex->pattern, subject, length, offset, start,
                              end);
}
