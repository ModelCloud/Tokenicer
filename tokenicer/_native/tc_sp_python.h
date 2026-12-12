/*
 * SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Registers the SentencePiece types on the ``_toknicer`` module.
 */

#ifndef TOKENICER_TC_SP_PYTHON_H
#define TOKENICER_TC_SP_PYTHON_H

#include <Python.h>

int tc_sp_register(PyObject *module);

#endif /* TOKENICER_TC_SP_PYTHON_H */
