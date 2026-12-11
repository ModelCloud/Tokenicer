# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Lazy, ABI-specific JIT cache for the CPU tokenizer kernels."""

import hashlib
import importlib.util
import json
import logging
import os
import platform
import shlex
import shutil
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
_native_failed_config = None
_build_lock_fd = None
_MACOS_BUILD_ENV = ("MACOSX_DEPLOYMENT_TARGET", "SDKROOT", "DEVELOPER_DIR")
_C_HEADER_PATHS = ("CPATH", "C_INCLUDE_PATH")
_C_TOOLCHAIN_PATHS = (*_C_HEADER_PATHS, "LIBRARY_PATH", "COMPILER_PATH")
_NATIVE_BUILD_ENV = ("CC", "CFLAGS", *_MACOS_BUILD_ENV, *_C_TOOLCHAIN_PATHS)
_COMPILER_WRAPPERS = {"ccache", "sccache", "distcc", "icecc"}
_MSVC_BUILD_ENV = (
    "CL",
    "_CL_",
    "LINK",
    "_LINK_",
    "DISTUTILS_USE_SDK",
    "INCLUDE",
    "LIB",
    "LIBPATH",
    "VCToolsInstallDir",
    "WindowsSdkDir",
    "WindowsSDKVersion",
)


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


_BUILDER_WITH_DEPENDENCIES = """
import json
import runpy
import sys

paths, *args = sys.argv[1:]
sys.argv = args
for path, before in json.loads(paths):
    index = sys.path.index(before) if before in sys.path else len(sys.path)
    sys.path.insert(index, path)
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def _builder_command(builder, *args, dependencies=()):
    isolated = [sys.executable, "-I"]
    script = [str(builder.resolve()), *args]
    system_sites = {os.path.realpath(path): path for path in site.getsitepackages()}
    parent_paths = list(
        dict.fromkeys(os.path.realpath(path) for path in sys.path if path)
    )
    dependency_paths = set()
    for name in dependencies:
        spec = importlib.util.find_spec(name)
        if spec is not None and spec.submodule_search_locations:
            dependency_paths.update(
                str(Path(path).resolve().parent)
                for path in spec.submodule_search_locations
            )
    if site.ENABLE_USER_SITE:
        user_site = os.path.realpath(site.getusersitepackages())
        if user_site in parent_paths:
            dependency_paths.add(user_site)

    # Only restore known dependency roots and the enabled user site. In
    # particular, do not copy the working directory or arbitrary PYTHONPATH.
    extra_paths = []
    for index, path in enumerate(parent_paths):
        if path in dependency_paths and path not in system_sites:
            before = next(
                (
                    system_sites[item]
                    for item in parent_paths[index + 1 :]
                    if item in system_sites
                ),
                "",
            )
            extra_paths.append((path, before))
    # Editable dependency hooks can resolve an import outside sys.path.
    extra_paths.extend(
        (path, "")
        for path in sorted(dependency_paths - set(parent_paths) - system_sites.keys())
    )
    if not extra_paths:
        return [*isolated, *script]
    return [
        *isolated,
        "-c",
        _BUILDER_WITH_DEPENDENCIES,
        json.dumps(extra_paths),
        *script,
    ]


def _executable_identity(program):
    # Retain both the selected path and the file behind it.
    executable = program if os.path.isabs(program) else shutil.which(program)
    if not executable:
        return "", "", ""
    path = str(Path(executable).absolute())
    real_path = os.path.realpath(path)
    try:
        stat = os.stat(real_path)
    except OSError:
        return path, real_path, ""
    identity = f"{stat.st_dev}:{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}:{stat.st_ctime_ns}"
    return path, real_path, identity


def _toolchain_identity(command):
    identity = []
    for tool in command:
        selected = _executable_identity(tool)
        identity.extend(selected)
        names = (Path(tool).stem.casefold(), Path(selected[1]).stem.casefold())
        if _COMPILER_WRAPPERS.isdisjoint(names):
            break
    return tuple(identity)


def _absolute_search_path(path, *, current_on_empty):
    # Preserve traversal through symlinks in search paths containing "..".
    return os.pathsep.join(
        entry if os.path.isabs(entry) or (not entry and not current_on_empty) else str(Path(entry).absolute())
        for entry in path.split(os.pathsep)
    )


def _build_environment(*tools):
    """Keep the caller's tool lookup when running from the build directory."""
    from ._native_build import _split_tool_command

    env = os.environ.copy()
    if env.get("PATH"):
        env["PATH"] = _absolute_search_path(env["PATH"], current_on_empty=True)
    for name in _C_TOOLCHAIN_PATHS:
        if name in env:
            env[name] = _absolute_search_path(env[name], current_on_empty=name in _C_HEADER_PATHS)
    for name in tools:
        try:
            command = _split_tool_command(env.get(name, ""))
        except ValueError:
            # Let the build subprocess report malformed tool overrides.
            continue
        if command and os.path.dirname(command[0]) and not os.path.isabs(command[0]):
            command[0] = Path(command[0]).absolute().as_posix()
            env[name] = shlex.join(command)
    return env


def _cython_build_tool_identity(name):
    from ._native_build import _split_tool_command

    command = os.environ.get(name, sysconfig.get_config_var(name))
    try:
        arguments = _split_tool_command(command or "")
    except ValueError:
        # The build subprocess still interprets and reports its own options.
        return "", "", ""
    return _toolchain_identity(arguments) if arguments else ("", "", "")


def _load_extension(name, target):
    spec = importlib.util.spec_from_file_location(name, target)
    if spec is None or spec.loader is None:
        raise ImportError(f"unsupported extension filename: {target}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _reuse_extension(name, target):
    if target.is_file():
        try:
            return _load_extension(name, target)
        except (ImportError, OSError):
            # Keep the old file until the builder can replace it atomically.
            pass
    return None


def _native():
    root = Path(__file__).parent
    builder = root / "_build.py"
    digest = hashlib.sha256(builder.read_bytes())
    digest.update((root / "_kernels.py").read_bytes())
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    env = _build_environment("CC", "LDSHARED")
    compiler_env = ("CC", "CFLAGS", "CPPFLAGS", "LDFLAGS", "ARCHFLAGS", "LDSHARED")
    compiler_env += _MACOS_BUILD_ENV + _C_TOOLCHAIN_PATHS
    if sys.platform == "win32":
        compiler_env += _MSVC_BUILD_ENV
    # Co-installed distributions load extensions in separate Python package namespaces.
    for value in (
        __package__,
        suffix,
        sys.version,
        platform.machine(),
        sysconfig.get_platform(),
        version("Cython"),
        version("setuptools"),
        *(env.get(key, "") for key in compiler_env),
        *_cython_build_tool_identity("CC"),
        *_cython_build_tool_identity("LDSHARED"),
    ):
        digest.update(b"\0" + value.encode())
    cache = Path.home() / ".cache" / "tokenicer" / "jit" / digest.hexdigest()
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = cache / ("_tokenicer_native" + suffix)
    module_name = f"{__package__}._tokenicer_native"
    with _build_lock(cache / "build.lock"):
        loaded = _reuse_extension(module_name, target)
        if loaded is not None:
            return loaded
        with tempfile.TemporaryDirectory(dir=cache) as build:
            result = subprocess.run(
                _builder_command(builder, dependencies=("Cython", "setuptools")),
                cwd=build,
                env=env,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
            )
            if result.returncode:
                raise RuntimeError(result.stdout[-4000:])
            os.replace(Path(build) / target.name, target)
        return _load_extension(module_name, target)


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


def _native_digest(env=None):
    from ._native_build import _compiler

    if env is None:
        env = _build_environment("CC")

    try:
        compiler = _compiler()
    except ValueError as exc:
        raise RuntimeError(f"Invalid CC command: {exc}") from exc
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
    for value in (
        suffix,
        sys.version,
        platform.machine(),
        sysconfig.get_platform(),
        *(env.get(key, "") for key in _NATIVE_BUILD_ENV),
        *_toolchain_identity(compiler),
    ):
        digest.update(b"\0" + value.encode())
    return digest.hexdigest()


def _build_native():
    builder = Path(__file__).parent / "_native_build.py"
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    env = _build_environment("CC")
    cache = Path.home() / ".cache" / "tokenicer" / "native" / _native_digest(env)
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = cache / ("_toknicer" + suffix)
    module_name = "tokenicer._toknicer"
    with _build_lock(cache / "build.lock"):
        loaded = _reuse_extension(module_name, target)
        if loaded is not None:
            return loaded
        with tempfile.TemporaryDirectory(dir=cache) as build:
            output = Path(build) / target.name
            result = subprocess.run(
                _builder_command(builder, "--output", str(output), dependencies=("pcre",)),
                cwd=build,
                env=env,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
            )
            if result.returncode:
                raise RuntimeError(result.stdout[-4000:])
            os.replace(output, target)
        return _load_extension(module_name, target)


def native(config: EngineConfig):
    """Return the native BPE engine, or None when it is unavailable."""
    global _native_backend, _native_failed_config
    if not config.jit:
        return None
    with _lock:
        if _native_backend is not None:
            return _native_backend
        external = os.getenv("TOKENICER_NATIVE_MODULE")
        build_config = (
            external,
            os.getenv("PATH"),
            *(os.getenv(key) for key in _NATIVE_BUILD_ENV),
        )
        if build_config == _native_failed_config:
            return None
        if external:
            try:
                _native_backend = _load_extension("tokenicer._toknicer", external)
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
            _native_failed_config = build_config
            return None
        return _native_backend
