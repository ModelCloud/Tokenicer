# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
from pathlib import Path

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors

from tokenicer import load_serialized


def test_exact_local_asset_without_model_dependencies(tmp_path):
    backend = Tokenizer(models.WordLevel({"<unk>": 0, "<s>": 1, "one": 2}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.add_special_tokens(["<s>"])
    backend.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 1)])
    backend.decoder = decoders.Fuse()
    asset = tmp_path / "tokenizer.json"
    backend.save(str(asset))
    (tmp_path / "tokenizer_config.json").write_text('{"auto_map":{"AutoTokenizer":["checkpoint.Poison",null]}}')
    (tmp_path / "checkpoint.py").write_text("raise RuntimeError('unexpected checkpoint import')")
    subprocess.run([sys.executable, "-c", """
import sys

class BlockModelDependencies:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'gptqmodel', 'transformers', 'checkpoint'}:
            raise AssertionError(fullname)

sys.meta_path.insert(0, BlockModelDependencies())
from tokenicer import load_serialized
tokenizer = load_serialized(sys.argv[1])
assert tokenizer.encode('one') == [1, 2]
assert tokenizer.encode('one', add_special_tokens=False) == [2]
assert tokenizer.decode([1, 2]) == '<s>one'
assert tokenizer.decode([1, 2], skip_special_tokens=True) == 'one'
""", str(asset)], check=True)
    with pytest.raises(ValueError, match="explicit local tokenizer.json"):
        load_serialized(tmp_path)


def test_real_checkpoint_serialized_parity():
    checkpoint = os.getenv("TOKENICER_TEST_SERIALIZED_CHECKPOINT")
    if not checkpoint:
        pytest.skip("Set TOKENICER_TEST_SERIALIZED_CHECKPOINT to a local checkpoint directory")
    from transformers import AutoTokenizer

    from tokenicer import Tokenicer

    asset = load_serialized(Path(checkpoint) / "tokenizer.json")
    auto = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    wrapped = Tokenicer.load(checkpoint, local_files_only=True, trust_remote_code=False)
    for text in ("", "Test Case String", " leading  spaces\n", "café e\u0301 日本語🙂", auto.eos_token):
        for add in (True, False):
            ids = asset.encode(text, add_special_tokens=add)
            assert ids == auto.encode(text, add_special_tokens=add) == wrapped.encode(text, add_special_tokens=add)
            for skip in (True, False):
                expected = auto.decode(ids, skip_special_tokens=skip, clean_up_tokenization_spaces=False)
                assert asset.decode(ids, skip_special_tokens=skip) == expected
                assert wrapped.decode(ids, skip_special_tokens=skip, clean_up_tokenization_spaces=False) == expected
