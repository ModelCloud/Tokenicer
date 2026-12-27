# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
from importlib.util import find_spec

import pytest


@pytest.mark.parametrize("provider", ["BertTokenizer", "Wav2Vec2CTCTokenizer"])
def test_compat_tokenizer_round_trip_without_model_packages(tmp_path, provider):
    for dependency in ("torch", "tokenizers", "numpy", "huggingface_hub"):
        if find_spec(dependency) is None:
            pytest.skip(f"{dependency} is required for the compatibility layer")

    program = r"""
import importlib.abc
import json
import sys
from pathlib import Path

class BlockModelPackages(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in ("gptqmodel", "gptqmodel_torch", "transformers"):
            raise AssertionError(fullname)

sys.meta_path.insert(0, BlockModelPackages())

from tokenicer.compat.tokenization.tokenicer import Tokenicer

directory = Path(sys.argv[1])
provider = sys.argv[2]
config = {"tokenizer_class": provider}
if provider == "BertTokenizer":
    (directory / "vocab.txt").write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\nworld\n", encoding="utf-8"
    )
    text = "hello world"
    ids = [5, 6]
else:
    (directory / "vocab.json").write_text(
        json.dumps({"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4, "A": 5, "B": 6}),
        encoding="utf-8",
    )
    config["do_lower_case"] = False
    text = "A B"
    ids = [5, 4, 6]
(directory / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
tokenizer = Tokenicer.load(str(directory))
assert type(tokenizer.tokenizer).__module__.startswith("tokenicer.compat.tokenization.")
assert tokenizer.encode(text, add_special_tokens=False) == ids
assert tokenizer.decode(ids, skip_special_tokens=True) == text

export = directory / "export"
tokenizer.save(export)
reloaded = Tokenicer.load(str(export))
assert reloaded.encode(text, add_special_tokens=False) == ids
assert reloaded.decode(ids, skip_special_tokens=True) == text
"""
    subprocess.run(
        [sys.executable, "-c", program, os.fspath(tmp_path), provider],
        check=True,
        capture_output=True,
        text=True,
    )
