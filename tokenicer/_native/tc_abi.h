/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Internal glue for the public C ABI: the table accessor used by the module
 * initializer, plus layout checks for the structs the ABI reuses.
 */

#ifndef TOKENICER_TC_ABI_H
#define TOKENICER_TC_ABI_H

#include "tokenicer_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Immutable table; valid for the lifetime of the shared object. */
const TokenicerApi *tc_abi_table(void);

#ifdef __cplusplus
}
#endif

#endif /* TOKENICER_TC_ABI_H */
