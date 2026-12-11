# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path


def test_sdist_reproducible_with_source_date_epoch(tmp_path, monkeypatch):
    epoch = 1760000000
    monkeypatch.setenv("SOURCE_DATE_EPOCH", str(epoch))
    repo = Path(__file__).resolve().parents[1]
    archives = []
    for sample, mtime in (("first", 100), ("second", 200)):
        source = tmp_path / sample
        source.mkdir()
        for name in ("pyproject.toml", "setup.cfg", "setup.py", "README.md", "requirements.txt"):
            path = repo / name
            if path.is_file():
                shutil.copyfile(path, source / name)
        package = source / "tokenicer"
        package.mkdir()
        module = package / "__init__.py"
        module.write_text("# Test package\n", encoding="utf-8")
        os.utime(module, (mtime, mtime))
        output = tmp_path / f"{sample}-dist"
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                "from setuptools.build_meta import build_sdist; import sys; build_sdist(sys.argv[1])",
                str(output),
            ],
            cwd=source,
            check=True,
        )
        (archive,) = output.glob("*.tar.gz")
        archives.append(archive.read_bytes())
        with tarfile.open(archive) as opened:
            assert all(member.mtime == epoch and member.uid == member.gid == 0 for member in opened)
    assert archives[0] == archives[1]
