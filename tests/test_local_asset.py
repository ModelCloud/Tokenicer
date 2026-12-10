# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
from pathlib import Path

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors

from tokenicer.local_asset import load_serialized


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
from importlib import import_module

package = sys.argv[2]
forbidden = {'gptqmodel', 'transformers', 'checkpoint'}

class BlockModelDependencies:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in forbidden:
            raise AssertionError(fullname)

sys.meta_path.insert(0, BlockModelDependencies())
runtime = import_module(package)
loader = getattr(runtime, 'load_serialized', None) or runtime.load
tokenizer = loader(sys.argv[1])
assert tokenizer.encode('one') == [1, 2]
assert tokenizer.encode('one', add_special_tokens=False) == [2]
assert tokenizer.decode([1, 2]) == '<s>one'
assert tokenizer.decode([1, 2], skip_special_tokens=True) == 'one'
""", str(asset), "tokenicer"], check=True)
    with pytest.raises(ValueError, match="explicit local tokenizer.json"):
        load_serialized(tmp_path)


def test_native_local_assets_without_model_dependencies():
    import_path = Path(__file__).resolve().parents[1]
    script = Path(__file__).with_name("standalone_native_wheel_smoke.py")
    subprocess.run([sys.executable, "-I", str(script), str(import_path)], check=True)


def test_native_asset_loaders_require_local_files(tmp_path):
    from tokenicer.local_asset import load_sentencepiece, load_tiktoken

    with pytest.raises(ValueError, match="explicit local tokenizer file"):
        load_sentencepiece(tmp_path)
    with pytest.raises(ValueError, match="explicit local tokenizer file"):
        load_tiktoken("https://example.invalid/vocab.tiktoken", pattern=".", special_tokens={})
