# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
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


def test_owned_parakeet_preserves_saved_unigram_graph(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    pytest.importorskip("torch")
    pytest.importorskip("huggingface_hub")
    from tokenicer.compat.models.owned_serialized_providers import ParakeetTokenizer

    special = ["<s>", "<pad>", "</s>", "<unk>"]
    graph = tokenizers.Tokenizer(
        tokenizers.models.Unigram(
            [(piece, 0.0) for piece in [*special, "a", "b", " "]],
            unk_id=3,
        )
    )
    graph.normalizer = tokenizers.normalizers.Lowercase()
    graph.decoder = tokenizers.decoders.Fuse()
    graph.add_special_tokens(special)
    graph.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "ParakeetTokenizer",
                "bos_token": "<s>",
                "pad_token": "<pad>",
                "eos_token": "</s>",
                "unk_token": "<unk>",
            }
        )
    )

    tokenizer = ParakeetTokenizer.load(tmp_path, local_files_only=True)
    assert tokenizer.encode("A b", add_special_tokens=False) == graph.encode("A b").ids
    frame_ids = [0, 4, 4, 0, 4, 5, 5, 1]
    assert (
        tokenizer.decode(frame_ids, skip_special_tokens=True)
        == graph.decode([0, 4, 0, 4, 5, 1])
        == "aab"
    )
    tokenizer.save(tmp_path / "export")
    reloaded = ParakeetTokenizer.load(tmp_path / "export", local_files_only=True)
    assert reloaded.batch_decode([frame_ids], skip_special_tokens=True) == ["aab"]
