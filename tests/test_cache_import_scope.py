# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import os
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
