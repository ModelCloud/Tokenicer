# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Build in a temporary directory in a separate interpreter."""

from pathlib import Path
from shutil import copyfile

from Cython.Build import cythonize
from setuptools import Extension, setup

if __name__ == "__main__":
    source = Path("_kernels.py")
    # An absolute source path becomes part of both Cython's generated
    # path and the object path, which can exceed Windows compiler limits.
    copyfile(Path(__file__).with_name(source.name), source)
    setup(
        name="tokenicer-jit",
        packages=[],
        ext_modules=cythonize(
            [Extension("_tokenicer_native", [str(source)])],
            build_dir="generated",
            compiler_directives={
                "language_level": 3,
                "annotation_typing": False,
                "freethreading_compatible": True,
            },
        ),
        script_args=["build_ext", "--build-lib", "."],
    )
