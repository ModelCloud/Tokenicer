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


@pytest.fixture(scope="module")
def serialized_wheel(tmp_path_factory):
    root = Path(__file__).resolve().parents[1]
    output = tmp_path_factory.mktemp("serialized-wheel")
    subprocess.run(
        [sys.executable, str(root / "scripts/build_serialized_wheel.py"), "--out-dir", str(output)], check=True,
    )
    (wheel,) = output.glob("tokenicer_serialized-*.whl")
    return wheel


@pytest.mark.parametrize("package", ["tokenicer", "tokenicer_serialized"])
def test_exact_local_asset_without_model_dependencies(tmp_path, package, request):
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
        wheel = str(request.getfixturevalue("serialized_wheel"))
        with ZipFile(wheel) as archive:
            runtime_files = [name for name in archive.namelist() if name.endswith(".py")]
            assert "tokenicer_serialized/__init__.py" in runtime_files
            assert not any(name.endswith("sentencepiece_backend.py") for name in runtime_files)
            for name in runtime_files:
                relative = Path(name).relative_to("tokenicer_serialized")
                source = "local_asset.py" if relative.name == "__init__.py" else relative
                assert archive.read(name) == (root / "tokenicer" / source).read_bytes()
            (metadata,) = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
            record = BytesParser().parsebytes(archive.read(metadata))
            requirements = [Requirement(item) for item in record.get_all("Requires-Dist")]
            assert {req.name for req in requirements if req.marker is None} == {"tokenizers"}
            assert {req.name for req in requirements if req.marker and req.marker.evaluate({"extra": "native"})} == {
                "pypcre", "Cython", "setuptools",
            }
    subprocess.run([sys.executable, "-c", """
import sys
from importlib import import_module

package, wheel = sys.argv[2:]
forbidden = {'gptqmodel', 'transformers', 'checkpoint'}
if wheel:
    sys.path.insert(0, wheel)
    forbidden.update({'tokenicer', 'cython', 'Cython', 'pcre'})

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


@pytest.mark.parametrize("package", ["tokenicer", "tokenicer_serialized"])
def test_native_local_assets_without_model_dependencies(package, request, tmp_path):
    if package == "tokenicer_serialized":
        with ZipFile(request.getfixturevalue("serialized_wheel")) as archive:
            archive.extractall(tmp_path)
        import_path = tmp_path
    else:
        import_path = Path(__file__).resolve().parents[1]
    script = Path(__file__).with_name("standalone_native_wheel_smoke.py")
    subprocess.run([sys.executable, "-I", str(script), str(import_path), "--package", package], check=True)


def test_native_asset_loaders_require_local_files(tmp_path):
    from tokenicer.local_asset import load_sentencepiece, load_tiktoken

    with pytest.raises(ValueError, match="explicit local tokenizer file"):
        load_sentencepiece(tmp_path)
    with pytest.raises(ValueError, match="explicit local tokenizer file"):
        load_tiktoken("https://example.invalid/vocab.tiktoken", pattern=".", special_tokens={})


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
