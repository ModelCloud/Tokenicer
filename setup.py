# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

"""Setuptools command for reproducible source archives."""

import gzip
import os
import tarfile
from pathlib import Path

from setuptools import setup
from setuptools.command.sdist import sdist


class ReproducibleSdist(sdist):
    def make_archive(self, base_name, format, root_dir=None, base_dir=None, owner=None, group=None):
        epoch = os.environ.get("SOURCE_DATE_EPOCH")
        if epoch is None or format != "gztar" or owner is not None or group is not None:
            return super().make_archive(base_name, format, root_dir, base_dir, owner, group)

        mtime = int(epoch)
        archive_path = Path(f"{base_name}.tar.gz")
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        tree = base_dir or "."

        def normalize(member: tarfile.TarInfo) -> tarfile.TarInfo:
            member.mtime = mtime
            member.uid = member.gid = 0
            member.uname = member.gname = ""
            member.mode = 0o755 if member.isdir() or member.mode & 0o111 else 0o644
            return member

        with (
            archive_path.open("wb") as destination,
            gzip.GzipFile(filename="", mode="wb", fileobj=destination, mtime=mtime) as compressed,
            tarfile.open(fileobj=compressed, mode="w|") as archive,
        ):
            archive.add(Path(root_dir or ".") / tree, arcname=tree, filter=normalize)
        return str(archive_path)


setup(cmdclass={"sdist": ReproducibleSdist})
