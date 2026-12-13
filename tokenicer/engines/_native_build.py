# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile the native BPE and SentencePiece engine into the JIT cache.

The engine consumes PyPcre's stable C ABI (``pcre/include/pypcre_abi.h``).  It
does not link PCRE2 and does not compile or bind a regex engine of its own.
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path


_SOURCE_DIR = Path(__file__).resolve().parent.parent / "_native"
_PUBLIC_INCLUDE = _SOURCE_DIR.parent / "include"
_SOURCES = (
    "tc_abi.c",
    "tc_bpe.c",
    "tc_cache.c",
    "tc_fast_split.c",
    "tc_regex.c",
    "tc_parallel.c",
    "tc_unicode.c",
    "tc_encoder.c",
    "tc_sentencepiece.c",
    "tc_sp_python.c",
    "tc_pair_python.c",
    "tokenicer_native.c",
)


def _pypcre_include() -> Path:
    import pcre

    include = Path(pcre.__file__).resolve().parent / "include"
    if not (include / "pypcre_abi.h").is_file():
        raise RuntimeError(
            "PyPcre does not ship pypcre_abi.h; install a PyPcre release with the native ABI"
        )
    return include


def _windows_tool_escapes(command: str) -> str:
    """Translate Windows backslash rules for the shell-style lexer."""
    escaped = []
    quote = ""
    backslashes = 0
    for char in command:
        if char == "\\" and quote != "'":
            backslashes += 1
            continue

        # Before a double quote, leave paired and escaping backslashes for
        # shlex to interpret. Elsewhere Windows treats them as literal.
        escaped_quote = char == '"' and backslashes % 2 == 1
        escaped.append("\\" * (backslashes if char == '"' else 2 * backslashes))
        backslashes = 0
        if not escaped_quote:
            if char == quote:
                quote = ""
            elif not quote and char in ("'", '"'):
                quote = char
        escaped.append(char)
    escaped.append("\\" * (2 * backslashes))
    return "".join(escaped)


def _split_tool_command(command: str) -> list[str]:
    if sys.platform == "win32":
        command = _windows_tool_escapes(command)
    return shlex.split(command)


def _compiler() -> list[str]:
    configured = _split_tool_command(os.environ.get("CC", ""))
    return configured or [shutil.which("cc") or shutil.which("gcc") or "cc"]


def _command(output: Path) -> list[str]:
    command = [
        *_compiler(),
        "-O3",
        "-fPIC",
        "-shared",
        "-std=c11",
        "-fvisibility=hidden",
        "-fno-strict-aliasing",
        "-I",
        sysconfig.get_paths()["include"],
        "-I",
        str(_SOURCE_DIR),
        "-I",
        str(_PUBLIC_INCLUDE),
        "-I",
        str(_pypcre_include()),
    ]
    if sys.platform == "darwin":
        command.extend(["-undefined", "dynamic_lookup"])
    command.extend(str(_SOURCE_DIR / name) for name in _SOURCES)
    command.extend(["-o", str(output)])
    if sys.platform == "win32":
        version = f"{sys.version_info.major}{sys.version_info.minor}"
        free_threaded = sysconfig.get_config_var("Py_GIL_DISABLED")
        threading_suffix = "t" if free_threaded else ""
        if free_threaded:
            # Windows uses shared headers for both CPython object layouts.
            command.append("-DPy_GIL_DISABLED=1")
        debug = sysconfig.get_config_var("Py_DEBUG")
        if debug is None:
            # Older Windows interpreters omit Py_DEBUG from sysconfig.
            debug = hasattr(sys, "gettotalrefcount")
        debug_suffix = "_d" if debug else ""
        if debug:
            command.append("-DPy_DEBUG=1")
        library = f"python{version}{threading_suffix}{debug_suffix}.lib"
        # CPython's DLL search does not include the compiler's PATH.
        command.extend(
            [
                "-Wl,-Bstatic",
                "-static-libgcc",
                str(Path(sys.base_prefix) / "libs" / library),
            ]
        )
    else:
        command.append("-pthread")
    return command


def build(output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        _command(output),
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError("native tokenizer build failed:\n" + result.stdout[-2000:])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()
    try:
        build(Path(arguments.output))
    except Exception as error:  # noqa: BLE001 - reported to the JIT loader
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
