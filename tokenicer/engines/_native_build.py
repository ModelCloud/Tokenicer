# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compile the clean-room native BPE engine into the JIT cache.

The engine consumes PyPcre's stable C ABI (``pcre/include/pypcre_abi.h``).  It
does not link PCRE2 and does not compile or bind a regex engine of its own.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path


_SOURCE_DIR = Path(__file__).resolve().parent.parent / "_native"
_SOURCES = (
    "tc_bpe.c",
    "tc_cache.c",
    "tc_regex.c",
    "tc_parallel.c",
    "tc_encoder.c",
    "tokenicer_native.c",
)


def _pypcre_include() -> Path:
    import pcre

    include = Path(pcre.__file__).resolve().parent / "include"
    if not (include / "pypcre_abi.h").is_file():
        raise RuntimeError("PyPcre does not ship pypcre_abi.h; install a PyPcre release with the native ABI")
    return include


def _compiler() -> str:
    return os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or "cc"


def _command(output: Path, openmp: bool) -> list[str]:
    command = [
        _compiler(),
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
        str(_pypcre_include()),
    ]
    if openmp:
        command.append("-fopenmp")
    if sys.platform == "darwin":
        command.extend(["-undefined", "dynamic_lookup"])
    command.extend(str(_SOURCE_DIR / name) for name in _SOURCES)
    command.extend(["-o", str(output), "-pthread"])
    return command


def build(output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    for openmp in (True, False):
        result = subprocess.run(
            _command(output, openmp),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if result.returncode == 0:
            return
        errors.append(result.stdout[-2000:])
    raise RuntimeError("native tokenizer build failed:\n" + "\n".join(errors))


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
