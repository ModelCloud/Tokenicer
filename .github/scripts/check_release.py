# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

"""Match a GitHub release against the installed source distribution."""

import os
from importlib.metadata import version

from packaging.version import InvalidVersion, Version


def check_release_version(version: str, tag: str, prerelease: bool) -> None:
    try:
        expected = Version(tag)
    except InvalidVersion:
        raise SystemExit(f"Release tag {tag!r} is not a Python package version.") from None

    actual = Version(version)
    if actual != expected:
        raise SystemExit(f"Release tag {tag!r} does not match distribution version {version!r}.")
    if prerelease and not actual.is_prerelease:
        raise SystemExit(f"GitHub prerelease {tag!r} requires a prerelease distribution.")


if __name__ == "__main__":
    check_release_version(
        version("Tokenicer"),
        os.environ["TOKENICER_RELEASE_TAG"],
        os.environ["TOKENICER_GITHUB_PRERELEASE"] == "true",
    )
