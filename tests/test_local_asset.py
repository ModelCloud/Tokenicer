# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import json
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
assert tokenizer.encode('one', special_tokens=False) == [2]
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


def test_named_special_tokens_reads_configured_roles():
    from tokenicer.local_asset import named_special_tokens

    config = {
        "bos_token": {"content": "<s>"},
        "eos_token": "</s>",
        "unk_token": None,
        "additional_special_tokens": ["<a>", {"content": "<b>"}],
    }
    assert named_special_tokens(config) == {"<s>", "</s>", "<a>", "<b>"}


def test_copy_assets_preserves_names_and_skips_missing_sources(tmp_path):
    from tokenicer.local_asset import copy_assets

    source = tmp_path / "source"
    source.mkdir()
    vocab = source / "vocab.json"
    vocab.write_text('{"a": 0}', encoding="utf-8")
    target = tmp_path / "target"
    target.mkdir()
    saved = copy_assets({"vocab.json": vocab, "missing.json": None}, target, "pre")
    assert saved == (str(target / "pre-vocab.json"),)
    assert (target / "pre-vocab.json").read_text(encoding="utf-8") == '{"a": 0}'


def test_local_qwen_bpe_can_require_native_encoding_and_decode(tmp_path, monkeypatch):
    from tokenicer.engines import EngineConfig
    from tokenicer.engines._jit import native
    from tokenicer.local_asset import load_qwen_bpe

    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps({"a": 0, "b": 1, "ab": 2}))
    merges = tmp_path / "merges.txt"
    merges.write_text("#version: 0.2\na b\n")
    config = tmp_path / "tokenizer_config.json"
    config.write_text(
        json.dumps({"tokenizer_class": "DreamTokenizer", "added_tokens_decoder": {}})
    )
    options = {"merges_file": merges, "tokenizer_config_file": config}

    if native(EngineConfig()) is not None:
        tokenizer = load_qwen_bpe(vocab, require_native_bpe=True, **options)
        assert tokenizer.encode("ab") == [2]
        assert tokenizer.decode([2]) == "ab"

    monkeypatch.setattr("tokenicer.engines._jit.native", lambda _config: None)
    assert load_qwen_bpe(vocab, **options).encode("ab") == [2]
    with pytest.raises(NotImplementedError, match="native BPE is unavailable"):
        load_qwen_bpe(vocab, require_native_bpe=True, **options)
