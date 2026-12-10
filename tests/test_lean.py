# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The lean loader reads checkpoint files without Transformers tokenizer APIs."""

import json
import subprocess
import sys

from tokenicer.lean import load


def _write_checkpoint(root):
    graph = {
        "model": {
            "type": "BPE",
            "vocab": {"a": 0, "b": 1, "ab": 2, " ": 3, "c": 4},
            "merges": ["a b"],
        },
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"Regex": r"\S+|\s+"},
            "behavior": "Isolated",
        },
        "added_tokens": [{"id": 5, "content": "<|end|>", "special": True}],
    }
    (root / "tokenizer.json").write_text(json.dumps(graph))
    (root / "tokenizer_config.json").write_text(json.dumps({"add_bos_token": False, "add_eos_token": False}))


def test_lean_load_reads_hf_format_without_hf_apis(tmp_path):
    _write_checkpoint(tmp_path)
    tokenizer = load(tmp_path)
    assert tokenizer.encode("ab", add_special_tokens=False) == [2]
    assert tokenizer.encode("a b", add_special_tokens=False) == [0, 3, 1]
    assert tokenizer.decode([2, 3, 0, 1]) == "ab ab"
    assert tokenizer.encode("a<|end|>b", add_special_tokens=False) == [0, 5, 1]
    batch = tokenizer(["ab", "a b"], padding=True)
    assert batch["input_ids"] == [[2, 0, 0], [0, 3, 1]]
    assert batch["attention_mask"] == [[1, 0, 0], [1, 1, 1]]


def test_lean_loader_does_not_import_transformers_or_tokenizers(tmp_path):
    _write_checkpoint(tmp_path)
    code = (
        "import sys;"
        "from tokenicer.lean import load;"
        f"load({str(tmp_path)!r});"
        "print('transformers' in sys.modules, 'tokenizers' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "False False"
