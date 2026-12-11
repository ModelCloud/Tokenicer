# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import pickle

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors

from tokenicer import load
from tokenicer.local_asset import _SerializedTokenizer


def _write_checkpoint(root, post_processor):
    reference = Tokenizer(
        models.WordPiece({"[UNK]": 0, "a": 1, "b": 2, "[CLS]": 3, "[SEP]": 4})
    )
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    reference.decoder = decoders.WordPiece()
    reference.post_processor = post_processor
    reference.save(str(root / "tokenizer.json"))
    return reference


def _repeated_template():
    return processors.TemplateProcessing(
        single="[CLS] $A $A [SEP]", special_tokens=[("[CLS]", 3), ("[SEP]", 4)]
    )


@pytest.mark.parametrize("bert", [False, True])
def test_wordpiece_boundary_processor_survives_pickle(tmp_path, bert):
    processor = (
        processors.BertProcessing(("[SEP]", 4), ("[CLS]", 3))
        if bert
        else _repeated_template()
    )
    reference = _write_checkpoint(tmp_path, processor)
    original = load(tmp_path)
    restored = pickle.loads(pickle.dumps(original))
    assert restored.encode("a b") == reference.encode("a b").ids
    assert restored("a b", truncation=True, max_length=4) == original(
        "a b", truncation=True, max_length=4
    )


@pytest.mark.parametrize(
    ("side", "length", "expected"),
    [
        ("right", 4, [3, 1, 1, 4]),
        ("left", 4, [3, 2, 2, 4]),
        ("left", 2, [3, 4]),
        ("right", 6, [3, 1, 2, 1, 2, 4]),
        ("right", 12, [3, 1, 2, 1, 2, 4]),
    ],
)
def test_serialized_truncation_budgets_repeated_input(tmp_path, side, length, expected):
    _write_checkpoint(tmp_path, processors.Sequence([_repeated_template()]))
    (tmp_path / "tokenizer_config.json").write_text(
        '{"truncation_side": "' + side + '"}'
    )
    tokenizer = load(tmp_path)
    assert tokenizer("a b", truncation=True, max_length=length)["input_ids"] == [
        expected
    ]


def test_serialized_truncation_does_not_materialize_untruncated_ids():
    class Row:
        def __len__(self):
            return 200_000

        @property
        def ids(self):
            raise AssertionError("untruncated IDs were materialized")

        def truncate(self, limit, *, direction):
            assert (limit, direction) == (2, "right")

    class Backend:
        @staticmethod
        def num_special_tokens_to_add(is_pair):
            assert not is_pair
            return 2

        @staticmethod
        def encode(text, *, add_special_tokens):
            assert not add_special_tokens
            return Row()

        @staticmethod
        def post_process(row):
            return type("Processed", (), {"ids": [3, 1, 2, 4]})()

    assert _SerializedTokenizer(Backend())._encode_truncated("a b", 4, "right") == [
        3,
        1,
        2,
        4,
    ]


def test_serialized_checkpoint_reuses_bytes_and_applies_batch_options(
    tmp_path, monkeypatch
):
    from tokenicer import local_asset

    reference = _write_checkpoint(tmp_path, processors.Sequence([_repeated_template()]))
    reference.enable_padding(length=8, pad_id=5)
    reference.enable_truncation(4)
    reference.save(str(tmp_path / "tokenizer.json"))

    def fail_if_serialized(*args, **kwargs):
        raise AssertionError("original checkpoint graph was re-serialized")

    monkeypatch.setattr(local_asset.json, "dumps", fail_if_serialized)
    tokenizer = load(tmp_path)
    assert tokenizer.encode("a b") == [3, 1, 2, 1, 2, 4]
    assert tokenizer("a b", truncation=True, max_length=4, padding="max_length")[
        "input_ids"
    ] == [[3, 1, 1, 4]]
