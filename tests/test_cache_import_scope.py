# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import os
import site
import subprocess
import sys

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
    (user_site / "tokenicer_user_site_probe.py").write_text("value = 42\n", encoding="utf-8")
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
    parent_path.insert(parent_path.index(before) if before else len(parent_path), str(user_site))
    monkeypatch.setattr(sys, "path", parent_path)
    monkeypatch.setenv("PYTHONPATH", str(env_path))
    subprocess.run(
        _jit._builder_command(builder, "--output", "extension"),
        cwd=build_dir,
        check=True,
        timeout=30,
    )
