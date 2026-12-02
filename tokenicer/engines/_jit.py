# SPDX-License-Identifier: Apache-2.0
"""Lazy, ABI-specific JIT cache for the CPU tokenizer kernels."""

import hashlib
import importlib.util
import logging
import os
import platform
import subprocess
import sys
import sysconfig
import tempfile
from importlib.metadata import version
from pathlib import Path
from threading import Lock

from filelock import FileLock

from . import _kernels


_lock = Lock()
_backend = None


def _native():
    root = Path(__file__).parent
    builder = root / "_build.py"
    digest = hashlib.sha256(builder.read_bytes())
    digest.update((root / "_kernels.py").read_bytes())
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    for value in (suffix, sys.version, platform.machine(), sysconfig.get_platform(), version("Cython"),
                  version("setuptools"), *(os.getenv(k, "") for k in ("CC", "CFLAGS", "CPPFLAGS", "LDFLAGS", "ARCHFLAGS"))):
        digest.update(b"\0" + value.encode())
    default_cache = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "tokenicer" / "jit"
    cache = Path(os.environ.get("TOKENICER_JIT_CACHE", default_cache)) / digest.hexdigest()
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = cache / ("_tokenicer_native" + suffix)
    with FileLock(str(cache / "build.lock")):
        if not target.is_file():
            with tempfile.TemporaryDirectory(dir=cache) as build:
                result = subprocess.run([sys.executable, "-I", str(builder.resolve())], cwd=build,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                if result.returncode:
                    raise RuntimeError(result.stdout[-4000:])
                os.replace(Path(build) / target.name, target)
    spec = importlib.util.spec_from_file_location("tokenicer.engines._tokenicer_native", target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def kernels():
    """Select once per interpreter. 0 disables JIT and 1 requires a working compiler."""
    global _backend
    with _lock:
        if _backend is None:
            mode = os.environ.get("TOKENICER_JIT", "auto")
            if mode not in ("auto", "0", "1"):
                raise ValueError("TOKENICER_JIT must be auto, 0, or 1")
            try:
                _backend = _kernels if mode == "0" else _native()
            except (ImportError, OSError, RuntimeError) as exc:
                if mode == "1":
                    raise
                logging.getLogger(__name__).warning("Tokenizer JIT unavailable, using Python kernels: %s", exc)
                _backend = _kernels
        return _backend
