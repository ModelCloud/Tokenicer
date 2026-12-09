# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Build the tokenizer-only wheel from Tokenicer's local asset loader."""

import argparse
import subprocess
import sys
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from setuptools.config.pyprojecttoml import read_configuration


ROOT = Path(__file__).resolve().parents[1]
ENGINE_SOURCES = (
    "_batch.py", "_build.py", "_jit.py", "_kernels.py", "config.py", "sentencepiece.py", "sentencepiece_model_pb2.py",
    "tiktoken.py",
)


def build_serialized_wheel(out_dir):
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    project = read_configuration(ROOT / "pyproject.toml", expand=False)["project"]
    with TemporaryDirectory() as directory:
        stage = Path(directory)
        package = stage / "tokenicer_serialized"
        package.mkdir()
        copyfile(ROOT / "tokenicer" / "local_asset.py", package / "__init__.py")
        copyfile(ROOT / "tokenicer" / "chat_asset.py", package / "chat_asset.py")
        engine_dir = package / "engines"
        engine_dir.mkdir()
        for filename in ENGINE_SOURCES:
            copyfile(ROOT / "tokenicer" / "engines" / filename, engine_dir / filename)
        copyfile(ROOT / "scripts" / "serialized-wheel.toml", stage / "pyproject.toml")
        copyfile(ROOT / "LICENSE", stage / "LICENSE")
        copyfile(ROOT / "LICENSE-tiktoken", stage / "LICENSE-tiktoken")
        (stage / "VERSION").write_text(project["version"] + "\n", encoding="utf-8")
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from setuptools.build_meta import build_wheel; build_wheel(sys.argv[1])",
                str(out_dir),
            ],
            cwd=stage,
            check=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out-dir", type=Path, default=Path("dist"))
    build_serialized_wheel(cli.parse_args().out_dir)
