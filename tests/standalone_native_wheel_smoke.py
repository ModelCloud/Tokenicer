# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Exercise the standalone wheel with an isolated import path."""

import sys
from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("import_path", nargs="?")
    parser.add_argument("--package", choices=("tokenicer", "tokenicer_serialized"), default="tokenicer_serialized")
    options = parser.parse_args()
    package = options.package
    other = "tokenicer" if package == "tokenicer_serialized" else "tokenicer_serialized"
    forbidden = {"gptqmodel", other, "torch", "transformers", "sentencepiece", "tiktoken"}
    if options.import_path:
        sys.path.insert(0, options.import_path)
    else:
        assert all(find_spec(name) is None for name in forbidden)

    class BlockModelDependencies:
        def find_spec(self, fullname, path=None, target=None):
            if fullname.partition(".")[0] in forbidden:
                raise AssertionError(fullname)

    sys.meta_path.insert(0, BlockModelDependencies())
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    runtime = import_module(package)
    assets = import_module("tokenicer.local_asset") if package == "tokenicer" else runtime
    kernels = import_module(f"{package}.engines._jit").kernels
    config = import_module(f"{package}.engines.config").EngineConfig
    sentencepiece = import_module(f"{package}.engines.sentencepiece_model_pb2")

    with TemporaryDirectory() as directory:
        path = Path(directory)
        graph = path / "tokenizer.json"
        Tokenizer(WordLevel({"<unk>": 0, "hello": 1}, unk_token="<unk>")).save(str(graph))
        serialized = runtime.load_serialized(graph)
        assert serialized.encode("hello") == [1]
        assert serialized.decode([1]) == "hello"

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

        ranks = path / "vocab.tiktoken"
        raw = b"YQ== 0\nYg== 1\nYWI= 2\n"
        ranks.write_bytes(raw)
        bpe = assets.load_tiktoken(ranks, pattern=r"\p{L}+", special_tokens={"<eos>": 3}, expected_hash=sha256(raw).hexdigest())
        assert bpe.encode_ordinary_batch(["ab", "a"]) == [[2], [0]]
        assert bpe.encode("ab<eos>", allowed_special={"<eos>"}) == [2, 3]
        assert bpe.decode([2, 3]) == "ab<eos>"

    assert kernels(config()).__name__ == f"{package}.engines._tokenicer_native"


if __name__ == "__main__":
    main()
