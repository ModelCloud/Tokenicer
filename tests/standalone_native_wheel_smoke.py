# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Exercise the standalone wheel with an isolated import path."""

import sys
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    forbidden = {"gptqmodel", "tokenicer", "torch", "transformers", "sentencepiece", "tiktoken"}
    if len(sys.argv) == 2:
        sys.path.insert(0, sys.argv[1])
    else:
        assert all(find_spec(name) is None for name in forbidden)

    class BlockModelDependencies:
        def find_spec(self, fullname, path=None, target=None):
            if fullname.partition(".")[0] in forbidden:
                raise AssertionError(fullname)

    sys.meta_path.insert(0, BlockModelDependencies())
    from tokenicer_serialized import load_sentencepiece, load_tiktoken
    from tokenicer_serialized.engines._jit import kernels
    from tokenicer_serialized.engines.config import EngineConfig
    from tokenicer_serialized.engines.sentencepiece_model_pb2 import CONTROL, NORMAL, UNKNOWN, ModelProto

    with TemporaryDirectory() as directory:
        path = Path(directory)
        sp_file = path / "spiece.model"
        proto = ModelProto()
        proto.pieces.add(piece="<unk>", type=UNKNOWN)
        proto.pieces.add(piece="<s>", type=CONTROL)
        proto.pieces.add(piece="hello", type=NORMAL)
        proto.normalizer_spec.add_dummy_prefix = False
        sp_file.write_bytes(proto.SerializeToString())
        sp = load_sentencepiece(sp_file, add_bos=True)
        assert sp.encode(["hello", "hello"]) == [[1, 2], [1, 2]]
        assert sp.decode([1, 2]) == "hello"

        ranks = path / "vocab.tiktoken"
        raw = b"YQ== 0\nYg== 1\nYWI= 2\n"
        ranks.write_bytes(raw)
        bpe = load_tiktoken(ranks, pattern=r"\p{L}+", special_tokens={"<eos>": 3}, expected_hash=sha256(raw).hexdigest())
        assert bpe.encode_ordinary_batch(["ab", "a"]) == [[2], [0]]
        assert bpe.encode("ab<eos>", allowed_special={"<eos>"}) == [2, 3]
        assert bpe.decode([2, 3]) == "ab<eos>"

    assert kernels(EngineConfig()).__name__ == "tokenicer_serialized.engines._tokenicer_native"


if __name__ == "__main__":
    main()
