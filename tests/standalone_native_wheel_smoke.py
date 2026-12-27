# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the standalone wheel with an isolated import path."""

import json
import sys
from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
from importlib.metadata import requires
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("import_path", nargs="?")
    options = parser.parse_args()
    package = "tokenicer"
    forbidden = {"gptqmodel", "torch", "transformers", "sentencepiece", "tiktoken", "tokenizers"}
    # The JIT build needs only a C compiler; the runtime never imports these.
    build_only = {"Cython", "cython", "setuptools", "distutils"}
    if options.import_path:
        sys.path.insert(0, options.import_path)
    else:
        assert all(find_spec(name) is None for name in forbidden)
        assert all(not requirement.lower().startswith(("tokenizers", "cython", "setuptools"))
                   for requirement in requires("TokeNicer") or () if "extra ==" not in requirement)

    class BlockModelDependencies:
        def find_spec(self, fullname, path=None, target=None):
            if fullname.partition(".")[0] in forbidden | build_only:
                raise AssertionError(fullname)

    sys.meta_path.insert(0, BlockModelDependencies())

    runtime = import_module(package)
    assets = import_module("tokenicer.local_asset")
    kernels = import_module(f"{package}.engines._jit").kernels
    config = import_module(f"{package}.engines.config").EngineConfig
    sentencepiece = import_module(f"{package}.engines.sentencepiece_model_pb2")

    with TemporaryDirectory() as directory:
        path = Path(directory)
        graph = path / "tokenizer.json"
        for model in (
            {"type": "WordLevel", "vocab": {"<unk>": 0, "hello": 1}, "unk_token": "<unk>"},
            {"type": "Unigram", "vocab": [["<unk>", 0], ["hello", -1]], "unk_id": 0},
            {"type": "WordPiece", "vocab": {"<unk>": 0, "hello": 1}, "unk_token": "<unk>"},
            {"type": "BPE", "vocab": {"<unk>": 0, "hello": 1}, "merges": [], "ignore_merges": True},
        ):
            graph.write_text(json.dumps({
                "version": "1.0",
                "model": model,
                "normalizer": {"type": "Lowercase"},
                "pre_tokenizer": {"type": "Whitespace"},
            }), encoding="utf-8")
            serialized = runtime.load(graph)
            assert serialized.encode("HELLO") == [1]
            assert serialized.decode([1]) == "hello"

        vocab_file = path / "vocab.json"
        merges_file = path / "merges.txt"
        config_file = path / "tokenizer_config.json"
        vocab_file.write_text(json.dumps({
            "1": 0, "2": 1, "12": 2, "Ã": 3, "©": 4, "Ã©": 5,
        }), encoding="utf-8")
        merges_file.write_text("#version: 0.2\n1 2\nÃ ©\n", encoding="utf-8")
        config_file.write_text(json.dumps({
            "tokenizer_class": "DreamTokenizer",
            "mask_token": "<mask>",
            "added_tokens_decoder": {
                "6": {"content": "<turn>", "normalized": False, "special": True},
                "7": {"content": "<mask>", "normalized": False, "special": True},
            },
        }), encoding="utf-8")
        qwen = runtime.load_qwen_bpe(vocab_file, merges_file=merges_file, tokenizer_config_file=config_file)
        ids = qwen.encode("12<turn>e\u0301<mask>")
        assert ids == [0, 1, 6, 5, 7]
        assert qwen.decode(ids) == "12<turn>é<mask>"
        assert qwen.decode(ids, skip_special_tokens=True) == "12<turn>é"

        sp_file = path / "spiece.model"
        proto = sentencepiece.ModelProto()
        proto.pieces.add(piece="<unk>", type=sentencepiece.UNKNOWN)
        proto.pieces.add(piece="<s>", type=sentencepiece.CONTROL)
        proto.pieces.add(piece="hello", type=sentencepiece.NORMAL)
        proto.normalizer_spec.add_dummy_prefix = False
        sp_file.write_bytes(proto.SerializeToString())
        sp = assets.load_sentencepiece(sp_file, add_bos=True)
        assert sp.encode(["hello", "hello"]) == [[1, 2], [1, 2]]
        assert sp.decode([1, 2]) == "hello"
        assert type(sp._model.encoder).__module__ == f"{package}.engines._native_kernels"

        ranks = path / "vocab.tiktoken"
        raw = b"YQ== 0\nYg== 1\nYWI= 2\n"
        ranks.write_bytes(raw)
        options = {"pattern": r"\p{L}+", "special_tokens": {"<eos>": 3}, "expected_hash": sha256(raw).hexdigest()}
        pure = assets.load_tiktoken(ranks, engine_config=config(jit=False), **options)
        assert pure._native_encoder is None
        assert pure._backend.__name__ == f"{package}.engines._kernels"
        assert pure.encode_ordinary_batch(["ab", "a"]) == [[2], [0]]
        assert pure.decode([2, 3]) == "ab<eos>"

        bpe = assets.load_tiktoken(ranks, **options)
        assert bpe._native_encoder is not None
        assert bpe.encode_ordinary("a") == [0]
        assert bpe.encode_ordinary_batch(["ab", "a"]) == [[2], [0]]
        assert bpe.encode("ab<eos>", allowed_special={"<eos>"}) == [2, 3]
        assert bpe.decode([2, 3]) == "ab<eos>"

    assert kernels(config()).__name__ == f"{package}.engines._native_kernels"
    assert kernels(config(jit=False)).__name__ == f"{package}.engines._kernels"


if __name__ == "__main__":
    main()
