# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Lazy, ABI-specific JIT cache for the CPU tokenizer kernels."""

import hashlib
import importlib.util
import logging
import os
import platform
import site
import subprocess
import sys
import sysconfig
import tempfile
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from threading import Lock

from . import _kernels
from .config import EngineConfig


_lock = Lock()
_backend = None
_native_backend = None
_native_failed = False
_build_lock_fd = None


def _after_fork():
    global _lock, _build_lock_fd
    _lock = Lock()
    # A flock is shared by both copies of the open description. Closing the
    # child's copy lets the remaining owner release it normally.
    if _build_lock_fd is not None:
        os.close(_build_lock_fd)
        _build_lock_fd = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


@contextmanager
def _build_lock(path):
    global _build_lock_fd
    # Both builders call this under _lock.
    # Keep the inode in place so waiters and new builders lock the same file.
    fd = os.open(path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o644)
    owner = os.getpid()
    try:
        if os.name == "nt":
            import errno
            import msvcrt
            import time

            while True:
                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno != errno.EACCES:
                        raise
                    time.sleep(0.05)
            yield
        else:
            import fcntl

            _build_lock_fd = fd
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                if os.getpid() == owner:
                    fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        if os.getpid() == owner:
            _build_lock_fd = None
            os.close(fd)


_USER_SITE_BUILDER = """
import runpy
import sys

user_site, before, *args = sys.argv[1:]
sys.argv = args
index = sys.path.index(before) if before in sys.path else len(sys.path)
sys.path.insert(index, user_site)
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def _builder_command(builder, *args):
    isolated = [sys.executable, "-I"]
    script = [str(builder.resolve()), *args]
    if not site.ENABLE_USER_SITE:
        return [*isolated, *script]
    user_site = os.path.abspath(site.getusersitepackages())
    if user_site not in sys.path:
        return [*isolated, *script]
    # Keep the user site ahead of system packages only when it precedes them
    # in the parent. Do not add the working directory or process user .pth files.
    following = sys.path[sys.path.index(user_site) + 1 :]
    system_sites = site.getsitepackages()
    before = next((path for path in following if path in system_sites), "")
    return [*isolated, "-c", _USER_SITE_BUILDER, user_site, before, *script]


def _native():
    root = Path(__file__).parent
    builder = root / "_build.py"
    digest = hashlib.sha256(builder.read_bytes())
    digest.update((root / "_kernels.py").read_bytes())
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    # Co-installed distributions load extensions in separate Python package namespaces.
    for value in (__package__, suffix, sys.version, platform.machine(), sysconfig.get_platform(), version("Cython"),
                  version("setuptools"), *(os.getenv(k, "") for k in ("CC", "CFLAGS", "CPPFLAGS", "LDFLAGS", "ARCHFLAGS"))):
        digest.update(b"\0" + value.encode())
    cache = Path.home() / ".cache" / "tokenicer" / "jit" / digest.hexdigest()
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = cache / ("_tokenicer_native" + suffix)
    with _build_lock(cache / "build.lock"):
        if not target.is_file():
            with tempfile.TemporaryDirectory(dir=cache) as build:
                result = subprocess.run(
                    _builder_command(builder), cwd=build, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
                )
                if result.returncode:
                    raise RuntimeError(result.stdout[-4000:])
                os.replace(Path(build) / target.name, target)
    spec = importlib.util.spec_from_file_location(f"{__package__}._tokenicer_native", target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def kernels(config: EngineConfig):
    """Disabled engines bypass even an already-loaded native backend."""
    global _backend
    if not config.jit:
        return _kernels
    with _lock:
        if _backend is None:
            try:
                _backend = _native()
            except (ImportError, OSError, RuntimeError) as exc:
                logging.getLogger(__name__).warning("Tokenizer JIT unavailable, using Python kernels: %s", exc)
                _backend = _kernels
        return _backend


def _native_digest():
    root = Path(__file__).parent.parent / "_native"
    digest = hashlib.sha256()
    for directory in (root, root.parent / "include"):
        for path in sorted(directory.glob("*")):
            if path.suffix in (".c", ".h"):
                digest.update(path.name.encode())
                digest.update(path.read_bytes())
    digest.update((Path(__file__).parent / "_native_build.py").read_bytes())
    try:
        import pcre

        abi = Path(pcre.__file__).resolve().parent / "include" / "pypcre_abi.h"
        digest.update(abi.read_bytes())
    except (ImportError, OSError):
        pass
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    for value in (suffix, sys.version, platform.machine(), sysconfig.get_platform(),
                  os.getenv("CC", ""), os.getenv("CFLAGS", "")):
        digest.update(b"\0" + value.encode())
    return digest.hexdigest()


def _build_native():
    builder = Path(__file__).parent / "_native_build.py"
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    cache = Path.home() / ".cache" / "tokenicer" / "native" / _native_digest()
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = cache / ("_toknicer" + suffix)
    with _build_lock(cache / "build.lock"):
        if not target.is_file():
            with tempfile.TemporaryDirectory(dir=cache) as build:
                output = Path(build) / target.name
                result = subprocess.run(
                    _builder_command(builder, "--output", str(output)),
                    cwd=build,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                if result.returncode:
                    raise RuntimeError(result.stdout[-4000:])
                os.replace(output, target)
    spec = importlib.util.spec_from_file_location("tokenicer._toknicer", target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def native(config: EngineConfig):
    """Return the native BPE engine, or None when it is unavailable."""
    global _native_backend, _native_failed
    if not config.jit:
        return None
    with _lock:
        if _native_backend is not None:
            return _native_backend
        if _native_failed:
            return None
        external = os.getenv("TOKENICER_NATIVE_MODULE")
        if external:
            try:
                spec = importlib.util.spec_from_file_location(
                    "tokenicer._toknicer", external
                )
                if spec is None or spec.loader is None:
                    raise ImportError(f"unsupported extension filename: {external}")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                _native_backend = module
                return _native_backend
            except (ImportError, OSError) as exc:
                logging.getLogger(__name__).warning(
                    "TOKENICER_NATIVE_MODULE could not be loaded: %s", exc
                )
        try:
            _native_backend = _build_native()
        except (AttributeError, ImportError, OSError, RuntimeError) as exc:
            logging.getLogger(__name__).warning(
                "Native tokenizer engine unavailable, using compiled fallback: %s", exc
            )
            _native_failed = True
            return None
        return _native_backend
