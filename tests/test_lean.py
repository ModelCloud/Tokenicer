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
    (root / "tokenizer_config.json").write_text(
        json.dumps({"add_bos_token": False, "add_eos_token": False})
    )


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


def test_lean_load_wordpiece_checkpoint(tmp_path):
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "hello": 4,
        "world": 5,
        "##ing": 6,
        "!": 7,
        "play": 8,
    }
    graph = {
        "model": {
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100,
            "vocab": vocab,
        },
        "normalizer": {
            "type": "BertNormalizer",
            "clean_text": True,
            "handle_chinese_chars": True,
            "strip_accents": None,
            "lowercase": True,
        },
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
            ],
        },
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": True},
        "added_tokens": [
            {"id": 0, "content": "[PAD]", "special": True},
            {"id": 1, "content": "[UNK]", "special": True},
            {"id": 2, "content": "[CLS]", "special": True},
            {"id": 3, "content": "[SEP]", "special": True},
        ],
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(graph))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({}))
    tokenizer = load(tmp_path)
    assert tokenizer.encode("Hello world!") == [2, 4, 5, 7, 3]
    assert tokenizer.encode("Hello world!", add_special_tokens=False) == [4, 5, 7]
    assert tokenizer.encode("playing") == [2, 8, 6, 3]
    assert tokenizer.decode([2, 4, 5, 7, 3]) == "hello world!"


def test_lean_load_accepts_a_tokenizer_json_file(tmp_path):
    _write_checkpoint(tmp_path)
    from_directory = load(tmp_path)
    from_file = load(tmp_path / "tokenizer.json")
    text = "ab a b"
    assert from_file.encode(text, add_special_tokens=False) == from_directory.encode(
        text, add_special_tokens=False
    )
    assert from_file.decode([2, 3, 0, 1]) == "ab ab"


def test_package_exposes_one_loader():
    import tokenicer

    assert callable(tokenicer.load)
    assert not hasattr(tokenicer, "load_serialized")
