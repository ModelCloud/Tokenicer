# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import os
import shlex
import shutil
import site
import subprocess
import sys
from pathlib import Path

import pytest


HF_CACHE_ENV_VARS = ("HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_CACHE", "HF_MODULES_CACHE")


@pytest.mark.parametrize("custom_hub", [False, True], ids=["defaults", "explicit-cache"])
def test_lazy_exports_preserve_huggingface_cache_environment(tmp_path, custom_hub):
    env = {name: value for name, value in os.environ.items() if name not in HF_CACHE_ENV_VARS}
    cache = tmp_path / "caller-cache"
    if custom_hub:
        env["HF_HUB_CACHE"] = str(cache)
    subprocess.run(
        [sys.executable, "-c", f"""
import os

names = {HF_CACHE_ENV_VARS!r}
before = {{name: os.environ.get(name) for name in names}}

import tokenicer

assert {{name: os.environ.get(name) for name in names}} == before
for export in tokenicer.__all__:
    getattr(tokenicer, export)
    assert {{name: os.environ.get(name) for name in names}} == before, export
"""],
        env=env,
        timeout=30,
        check=True,
    )
    assert not cache.exists()


@pytest.mark.parametrize("enabled", [True, False])
def test_isolated_jit_builder_respects_user_site(tmp_path, monkeypatch, enabled):
    from tokenicer.engines import _jit

    user_site = tmp_path / "user-site"
    user_site.mkdir()
    (user_site / "tokenicer_user_site_probe.py").write_text(
        "value = 42\n", encoding="utf-8"
    )
    env_path = tmp_path / "environment"
    env_path.mkdir()
    build_dir = tmp_path / "work"
    build_dir.mkdir()
    builder = tmp_path / "builder.py"
    before = next((path for path in site.getsitepackages() if path in sys.path), None)
    builder.write_text(
        f"""import importlib.util
import sys

assert sys.flags.isolated
assert (importlib.util.find_spec("tokenicer_user_site_probe") is not None) is {enabled!r}
assert sys.argv[1:] == ["--output", "extension"]
assert "" not in sys.path
assert all(path not in sys.path for path in ({str(env_path)!r}, {str(build_dir)!r}))
if {enabled!r} and {before!r} in sys.path:
    assert sys.path.index({str(user_site)!r}) < sys.path.index({before!r})
""",
        encoding="utf-8",
    )

    monkeypatch.setattr(site, "ENABLE_USER_SITE", enabled)
    monkeypatch.setattr(site, "getusersitepackages", lambda: str(user_site))
    parent_path = sys.path.copy()
    parent_path.insert(
        parent_path.index(before) if before else len(parent_path), str(user_site)
    )
    monkeypatch.setattr(sys, "path", parent_path)
    monkeypatch.setenv("PYTHONPATH", str(env_path))
    subprocess.run(
        _jit._builder_command(builder, "--output", "extension"),
        cwd=build_dir,
        check=True,
        timeout=30,
    )


def test_isolated_jit_builder_resolves_target_dependencies(tmp_path, monkeypatch):
    from tokenicer.engines import _jit

    target = tmp_path / "target"
    target.mkdir()
    package = target / "build_dependency"
    package.mkdir()
    (package / "__init__.py").write_text("value = 42\n", encoding="utf-8")
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "unrelated_dependency.py").touch()

    builder = tmp_path / "builder.py"
    builder.write_text(
        """import importlib.util
import sys

import build_dependency

assert build_dependency.value == 42
assert importlib.util.find_spec("unrelated_dependency") is None
assert sys.flags.isolated
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(target))
    monkeypatch.setenv("PYTHONPATH", str(unrelated))
    subprocess.run(
        _jit._builder_command(builder, dependencies=("build_dependency",)),
        cwd=unrelated,
        check=True,
        timeout=30,
    )


@pytest.mark.parametrize(
    ("build", "variable"),
    [("_build_native", "CC"), ("_native", "CC"), ("_native", "LDSHARED")],
)
def test_jit_resolves_relative_tool_paths_before_changing_directory(tmp_path, monkeypatch, build, variable):
    from tokenicer.engines import _jit

    def stop_before_compile(command, *, cwd, env, **kwargs):
        assert Path(cwd) != tmp_path
        assert Path(env["PATH"].split(os.pathsep)[0]) == Path.cwd() / "tool bin" / "link" / ".." / "bin"
        tool, *args = shlex.split(env[variable])
        assert Path(tool).resolve() == (tmp_path / "tool bin" / "compiler").resolve()
        assert args == ["-pipe"]
        return subprocess.CompletedProcess(command, 1, stdout="stop before compile")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(_jit.subprocess, "run", stop_before_compile)
    monkeypatch.setenv("PATH", str(Path("tool bin") / "link" / ".." / "bin"), prepend=os.pathsep)
    monkeypatch.setenv(variable, "'./tool bin/compiler' -pipe")

    with pytest.raises(RuntimeError, match="stop before compile"):
        getattr(_jit, build)()


@pytest.mark.parametrize("setting", ["MACOSX_DEPLOYMENT_TARGET", "SDKROOT", "DEVELOPER_DIR"])
def test_native_jit_cache_separates_apple_toolchain_settings(monkeypatch, setting):
    from tokenicer.engines import _jit

    monkeypatch.setenv(setting, "first")
    first = _jit._native_digest()
    monkeypatch.setenv(setting, "second")
    assert _jit._native_digest() != first


@pytest.mark.parametrize(
    ("build", "variable"),
    [("_build_native", "CC"), ("_native", "CC"), ("_native", "LDSHARED")],
)
def test_jit_cache_separates_tools_updated_in_place(tmp_path, monkeypatch, build, variable):
    from tokenicer.engines import _jit

    tool = tmp_path / "compiler"
    monkeypatch.setenv(variable, shlex.quote(tool.as_posix()))
    cache_dirs = set()

    def stop_before_compile(command, *, cwd, **kwargs):
        cache_dirs.add(Path(cwd).parent)
        return subprocess.CompletedProcess(command, 1, stdout="stop before compile")

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(_jit.subprocess, "run", stop_before_compile)
    for body in ("first tool", "updated tool"):
        tool.write_text(body, encoding="utf-8")
        with pytest.raises(RuntimeError, match="stop before compile"):
            getattr(_jit, build)()
    assert len(cache_dirs) == 2


@pytest.mark.parametrize("setting", ["CC", "PATH", "TOKENICER_NATIVE_MODULE"])
def test_native_jit_retries_after_configuration_changes(monkeypatch, setting):
    import tokenicer
    from tokenicer.engines import _jit

    calls = []

    class Backend:
        _abi = object()

    backend = Backend()

    def build_native():
        calls.append("build")
        if len(calls) == 1:
            raise RuntimeError("native compiler unavailable")
        return backend

    monkeypatch.delenv("TOKENICER_NATIVE_MODULE", raising=False)
    monkeypatch.setattr(_jit, "_native_backend", None)
    monkeypatch.setattr(_jit, "_native_failed_config", None)
    monkeypatch.setattr(_jit, "_build_native", build_native)
    monkeypatch.setattr(_jit, "_load_extension", lambda *args: backend)

    for _ in range(2):
        with pytest.raises(RuntimeError, match="C ABI needs a working JIT build"):
            tokenicer.abi()
    assert calls == ["build"]

    monkeypatch.setenv(setting, "recovered-toolchain")
    assert tokenicer.abi() is backend._abi
    expected_builds = 1 if setting == "TOKENICER_NATIVE_MODULE" else 2
    assert calls == ["build"] * expected_builds


@pytest.mark.parametrize("backend", ["native", "kernels"])
def test_jit_falls_back_after_non_utf8_compiler_error(tmp_path, monkeypatch, caplog, backend):
    from tokenicer.engines import _jit

    run = subprocess.run

    def run_utf8(command, **kwargs):
        return run(command, encoding="utf-8", **kwargs)

    failing_builder = [sys.executable, "-c", "import os; os.write(2, b'compiler failed: \\xe9'); raise SystemExit(1)"]
    monkeypatch.setattr(_jit, "_builder_command", lambda *args, **kwargs: failing_builder)
    monkeypatch.setattr(_jit.subprocess, "run", run_utf8)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(_jit, "_native_backend", None)
    monkeypatch.setattr(_jit, "_native_failed_config", None)
    monkeypatch.setattr(_jit, "_backend", None)
    config = _jit.EngineConfig()

    expected = None if backend == "native" else _jit._kernels
    assert getattr(_jit, backend)(config) is expected
    assert "compiler failed:" in caplog.text


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (r"C:\mingw64\bin\gcc.exe -pipe", r"C:\mingw64\bin\gcc.exe"),
        (r".\tools\gcc.exe -pipe", r".\tools\gcc.exe"),
        (r'"C:\Program Files\toolchain\gcc.exe" -pipe', r"C:\Program Files\toolchain\gcc.exe"),
    ],
)
def test_windows_jit_keeps_backslashes_in_compiler_paths(monkeypatch, command, expected):
    from tokenicer.engines import _native_build

    monkeypatch.setattr(_native_build.sys, "platform", "win32")
    monkeypatch.setenv("CC", command)
    assert _native_build._compiler() == [expected, "-pipe"]


@pytest.mark.parametrize(
    ("command", "arguments"),
    [
        (r'gcc -DNAME=\"ready\"', ["gcc", '-DNAME="ready"']),
        (r'"C:\Program Files\gcc.exe" -DNAME=\"ready\"', [r"C:\Program Files\gcc.exe", '-DNAME="ready"']),
        (r'\\host\tools\gcc.exe -I.\headers -DNAME=\"ready\"', [r"\\host\tools\gcc.exe", r"-I.\headers", '-DNAME="ready"']),
        (r'gcc "-IC:\SDK\\" -pipe', ["gcc", "-IC:\\SDK\\", "-pipe"]),
        (r"gcc '-DNAME=\"ready\"'", ["gcc", r'-DNAME=\"ready\"']),
    ],
)
def test_windows_jit_preserves_literal_quotes_in_compiler_options(monkeypatch, command, arguments):
    from tokenicer.engines import _native_build

    monkeypatch.setattr(_native_build.sys, "platform", "win32")
    monkeypatch.setenv("CC", command)
    assert _native_build._compiler() == arguments


@pytest.mark.parametrize("name", ["CL", "_CL_", "LINK", "_LINK_", "DISTUTILS_USE_SDK", "WindowsSDKVersion"])
def test_windows_cython_cache_separates_msvc_settings(tmp_path, monkeypatch, name):
    from tokenicer.engines import _jit

    cache_dirs = set()

    def stop_before_compile(command, *, cwd, env, **kwargs):
        assert env[name] == os.environ[name]
        cache_dirs.add(Path(cwd).parent)
        return subprocess.CompletedProcess(command, 1, stdout="stop before compile")

    monkeypatch.setattr(_jit.sys, "platform", "win32")
    monkeypatch.setattr(_jit.sysconfig, "get_config_var", {"EXT_SUFFIX": ".pyd"}.get)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(_jit.subprocess, "run", stop_before_compile)
    for value in ("first", "second"):
        monkeypatch.setenv(name, value)
        with pytest.raises(RuntimeError, match="stop before compile"):
            _jit._native()
    assert len(cache_dirs) == 2


@pytest.mark.parametrize("build", ["_build_native", "_native"])
@pytest.mark.parametrize("name", ["CPATH", "C_INCLUDE_PATH", "LIBRARY_PATH", "COMPILER_PATH"])
def test_jit_cache_separates_compiler_search_paths(tmp_path, monkeypatch, build, name):
    from tokenicer.engines import _jit

    cache_dirs = set()
    child_paths = []

    def stop_before_compile(command, *, cwd, env, **kwargs):
        cache_dirs.add(Path(cwd).parent)
        child_paths.append(Path(env[name]))
        return subprocess.CompletedProcess(command, 1, stdout="stop before compile")

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(_jit.subprocess, "run", stop_before_compile)
    monkeypatch.setenv(name, "toolchain")
    expected = []
    for application in ("one", "two"):
        work = tmp_path / application
        work.mkdir()
        monkeypatch.chdir(work)
        expected.append(Path.cwd() / "toolchain")
        with pytest.raises(RuntimeError, match="stop before compile"):
            getattr(_jit, build)()
    assert child_paths == expected
    assert len(cache_dirs) == 2


@pytest.mark.parametrize(
    ("build", "variable"),
    [("_build_native", "CC"), ("_native", "CC"), ("_native", "LDSHARED")],
)
def test_jit_cache_tracks_compiler_selected_by_wrapper(tmp_path, monkeypatch, build, variable):
    from tokenicer.engines import _jit

    wrapper = tmp_path / "ccache"
    wrapper.touch()
    monkeypatch.setenv(variable, f"{shlex.quote(wrapper.as_posix())} audit-gcc")
    cache_dirs = []

    def stop_before_compile(command, *, cwd, **kwargs):
        cache_dirs.append(Path(cwd).parent)
        return subprocess.CompletedProcess(command, 1, stdout="stop before compile")

    def which(name):
        if name == "audit-gcc":
            return str(Path(os.environ["PATH"].split(os.pathsep)[0]) / name)

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(_jit.subprocess, "run", stop_before_compile)
    monkeypatch.setattr(shutil, "which", which)
    for selected, unrelated in (("first", "extra-one"), ("first", "extra-two"), ("second", "extra-two")):
        monkeypatch.setenv("PATH", os.pathsep.join((str(tmp_path / selected), str(tmp_path / unrelated))))
        with pytest.raises(RuntimeError, match="stop before compile"):
            getattr(_jit, build)()
    assert cache_dirs[0] == cache_dirs[1] != cache_dirs[2]


@pytest.mark.parametrize(
    ("build", "module"),
    [("_build_native", "_toknicer"), ("_native", "_tokenicer_native")],
)
def test_unreadable_jit_cache_gets_one_rebuild(tmp_path, monkeypatch, build, module):
    from tokenicer.engines import _jit

    attempts = []
    suffix = _jit.sysconfig.get_config_var("EXT_SUFFIX")

    def produce_unreadable_binary(command, *, cwd, **kwargs):
        output = Path(cwd) / (module + suffix)
        output.write_bytes(b"not a dynamic library")
        attempts.append(output)
        return subprocess.CompletedProcess(command, 0, stdout="")

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(_jit.subprocess, "run", produce_unreadable_binary)
    for expected in (1, 2):
        with pytest.raises(ImportError):
            getattr(_jit, build)()
        assert len(attempts) == expected


def test_cython_jit_cache_separates_linker_overrides(tmp_path, monkeypatch):
    from tokenicer.engines import _jit

    cache_dirs = []

    def stop_before_compile(command, *, cwd, **kwargs):
        cache_dirs.append(Path(cwd).parent)
        return subprocess.CompletedProcess(command, 1, stdout="stop before compile")

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(_jit.subprocess, "run", stop_before_compile)

    for linker in ("cc -shared", "clang -shared"):
        monkeypatch.setenv("LDSHARED", linker)
        with pytest.raises(RuntimeError, match="stop before compile"):
            _jit._native()

    assert cache_dirs[0] != cache_dirs[1]


@pytest.mark.parametrize("setting", ["CC", "LDSHARED"])
def test_cython_jit_cache_separates_resolved_toolchains(tmp_path, monkeypatch, setting):
    from tokenicer.engines import _jit

    cache_dirs = set()

    def stop_before_compile(command, *, cwd, **kwargs):
        cache_dirs.add(Path(cwd).parent)
        return subprocess.CompletedProcess(command, 1, stdout="stop before compile")

    def which(name):
        if name == "test-tool":
            return str(tmp_path / os.environ["PATH"] / name)

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(_jit.subprocess, "run", stop_before_compile)
    monkeypatch.setattr(shutil, "which", which)
    monkeypatch.setenv(setting, "test-tool -pipe")

    for bin_dir in ("first-bin", "second-bin"):
        monkeypatch.setenv("PATH", bin_dir)
        with pytest.raises(RuntimeError, match="stop before compile"):
            _jit._native()

    assert len(cache_dirs) == 2


@pytest.mark.parametrize("cc", [None, "cc -pipe"], ids=["default", "configured"])
def test_native_jit_cache_separates_resolved_compilers(tmp_path, monkeypatch, cc):
    from tokenicer.engines import _jit

    def which(name):
        return str(tmp_path / os.environ["PATH"] / name)

    monkeypatch.setattr(shutil, "which", which)
    if cc is None:
        monkeypatch.delenv("CC", raising=False)
    else:
        monkeypatch.setenv("CC", cc)

    monkeypatch.setenv("PATH", "first-bin")
    first = _jit._native_digest()
    monkeypatch.setenv("PATH", "second-bin")
    assert _jit._native_digest() != first


@pytest.mark.parametrize(
    ("free_threaded", "debug_config", "has_debug_api", "suffix"),
    [
        (False, None, False, ""),
        (True, 0, False, "t"),
        (False, None, True, "_d"),
        (False, 1, True, "_d"),
        (True, 1, True, "t_d"),
    ],
    ids=["release", "free-threaded", "legacy-debug", "debug", "free-threaded-debug"],
)
def test_windows_native_link_uses_cpython_import_library(
    tmp_path, monkeypatch, free_threaded, debug_config, has_debug_api, suffix
):
    from tokenicer.engines import _native_build

    libs = tmp_path / "libs"
    libs.mkdir()
    import_library = (
        libs / f"python{sys.version_info.major}{sys.version_info.minor}{suffix}.lib"
    )
    import_library.touch()
    monkeypatch.setattr(_native_build, "_compiler", lambda: ["cc"])
    monkeypatch.setattr(_native_build.sys, "platform", "win32")
    monkeypatch.setattr(_native_build.sys, "base_prefix", str(tmp_path))
    if has_debug_api:
        monkeypatch.setattr(
            _native_build.sys, "gettotalrefcount", lambda: 0, raising=False
        )
    else:
        monkeypatch.delattr(_native_build.sys, "gettotalrefcount", raising=False)
    config = {"Py_GIL_DISABLED": int(free_threaded), "Py_DEBUG": debug_config}
    monkeypatch.setattr(
        _native_build.sysconfig,
        "get_config_var",
        config.get,
    )
    monkeypatch.setattr(
        _native_build.sysconfig, "get_paths", lambda: {"include": str(tmp_path)}
    )
    monkeypatch.setattr(_native_build, "_pypcre_include", lambda: tmp_path)

    command = _native_build._command(tmp_path / "_toknicer.pyd")
    assert str(import_library) in command
    assert "-pthread" not in command
    assert "-Wl,-Bstatic" in command
    assert "-static-libgcc" in command
    assert ("-DPy_GIL_DISABLED=1" in command) is free_threaded
    assert ("-DPy_DEBUG=1" in command) is suffix.endswith("_d")
