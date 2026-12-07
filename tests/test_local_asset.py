# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

import pytest
from packaging.requirements import Requirement
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors

from tokenicer import load_serialized


@pytest.mark.parametrize("package", ["tokenicer", "tokenicer_serialized"])
def test_exact_local_asset_without_model_dependencies(tmp_path, package):
    backend = Tokenizer(models.WordLevel({"<unk>": 0, "<s>": 1, "one": 2}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.add_special_tokens(["<s>"])
    backend.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 1)])
    backend.decoder = decoders.Fuse()
    asset = tmp_path / "tokenizer.json"
    backend.save(str(asset))
    (tmp_path / "tokenizer_config.json").write_text('{"auto_map":{"AutoTokenizer":["checkpoint.Poison",null]}}')
    (tmp_path / "checkpoint.py").write_text("raise RuntimeError('unexpected checkpoint import')")
    wheel = ""
    if package == "tokenicer_serialized":
        root = Path(__file__).resolve().parents[1]
        subprocess.run(
            [sys.executable, str(root / "scripts/build_serialized_wheel.py"), "--out-dir", str(tmp_path)], check=True,
        )
        (artifact,) = tmp_path.glob("tokenicer_serialized-*.whl")
        wheel = str(artifact)
        with ZipFile(artifact) as archive:
            runtime_files = [name for name in archive.namelist() if name.endswith(".py")]
            assert runtime_files == ["tokenicer_serialized/__init__.py"]
            assert archive.read(runtime_files[0]) == (root / "tokenicer/local_asset.py").read_bytes()
            (metadata,) = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
            record = BytesParser().parsebytes(archive.read(metadata))
            assert [Requirement(item).name for item in record.get_all("Requires-Dist")] == ["tokenizers"]
    subprocess.run([sys.executable, "-c", """
import sys
from importlib import import_module

package, wheel = sys.argv[2:]
forbidden = {'gptqmodel', 'transformers', 'checkpoint'}
if wheel:
    sys.path.insert(0, wheel)
    forbidden.add('tokenicer')

class BlockModelDependencies:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in forbidden:
            raise AssertionError(fullname)

sys.meta_path.insert(0, BlockModelDependencies())
tokenizer = import_module(package).load_serialized(sys.argv[1])
assert tokenizer.encode('one') == [1, 2]
assert tokenizer.encode('one', add_special_tokens=False) == [2]
assert tokenizer.decode([1, 2]) == '<s>one'
assert tokenizer.decode([1, 2], skip_special_tokens=True) == 'one'
""", str(asset), package, wheel], check=True)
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
