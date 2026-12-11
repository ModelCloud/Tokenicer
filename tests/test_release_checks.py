# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import runpy
from pathlib import Path

import pytest


@pytest.fixture
def check_release_version():
    script = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "check_release.py"
    return runpy.run_path(str(script))["check_release_version"]


@pytest.mark.parametrize(
    ("version", "tag", "prerelease"),
    [("0.1.0", "v0.1.0", False), ("0.1.0rc1", "v0.1.0-rc1", True)],
)
def test_matching_release_tag(check_release_version, version, tag, prerelease):
    check_release_version(version, tag, prerelease)


@pytest.mark.parametrize(
    ("tag", "prerelease", "message"),
    [
        ("v0.1.0-rc1", True, "does not match"),
        ("v0.1.0", True, "requires a prerelease"),
        ("release-candidate", False, "is not a Python package version"),
    ],
)
def test_invalid_release_tag(check_release_version, tag, prerelease, message):
    with pytest.raises(SystemExit, match=message):
        check_release_version("0.1.0", tag, prerelease)
