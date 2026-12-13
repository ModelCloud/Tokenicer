# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import json
import pickle
from concurrent.futures import ThreadPoolExecutor

import pytest

from tokenicer import load


def _checkpoint(tmp_path, config):
    (tmp_path / "config.json").write_text('{"model_type": "ctrl"}', encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )
    vocab = {
        "<unk>": 0,
        "a@@": 1,
        "ab@@": 2,
        "c": 3,
        "abc": 4,
        "é": 5,
        "a": 6,
        "b": 7,
        "xa@@": 8,
        "\n": 9,
        "bc": 10,
    }
    (tmp_path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    # The same spelling can have two pair ranks. Only the prescribed pairs
    # can merge, and the same spelling at an unmarked edge is distinct.
    (tmp_path / "merges.txt").write_text(
        "#version: 0.2\nab c</w>\n\u00a0 k\nb c</w> ignored\nx a\na b\na bc</w>\n",
        encoding="utf-8",
    )


def test_ctrl_pair_ranks_and_legacy_decode(tmp_path):
    _checkpoint(tmp_path, {"model_max_length": 256})
    tokenizer = load(tmp_path)
    assert tokenizer.encode("xabc") == [8, 10]
    assert tokenizer.encode("abc ab é") == [4, 1, 7, 5]
    assert tokenizer.encode(" a\n\n   b\u00a0é ") == [1, 9, 7, 5]
    assert tokenizer.encode("a<unk>b 🦊") == [6, 0, 7, 0]
    assert tokenizer.decode([1, 9, 7, 5]) == "a\n b é"
    assert tokenizer.decode([1]) == "a@@"
    assert tokenizer.decode([6, 0, 7, 0], skip_special_tokens=True) == "a b"
    assert tokenizer.decode(iter([6, 1234, 7])) == "a <unk> b"
    assert pickle.loads(pickle.dumps(tokenizer)).encode("abc") == [4]


@pytest.mark.parametrize(
    "config",
    [
        {"tokenizer_class": "CustomTokenizer"},
        {"auto_map": {"AutoTokenizer": ["custom.Tokenizer", None]}},
    ],
)
def test_ctrl_only_loads_the_declared_tokenizer(tmp_path, config):
    _checkpoint(tmp_path, config)
    with pytest.raises(ValueError, match="not a checkpoint"):
        load(tmp_path)


def test_native_ctrl_is_shareable_across_threads(tmp_path):
    _checkpoint(tmp_path, {})
    tokenizer = load(tmp_path)
    if tokenizer._backend._native is None:
        pytest.skip("native engine unavailable")
    text = "xabc abc ab é a\n<unk> 🦊"
    reference_ids = [8, 10, 4, 1, 7, 5, 1, 9, 0, 0]

    def round_trip(_index):
        return tokenizer.decode(tokenizer.encode(text))

    reference = tokenizer.decode(reference_ids)
    assert tokenizer.encode(text) == reference_ids
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(round_trip, range(64))) == [reference] * 64
