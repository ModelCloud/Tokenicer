# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import transformers

from tokenicer.engines.sentencepiece_model_pb2 import ModelProto
from tokenicer.legacy_bert import (
    BertGenerationTokenizer,
    BertTokenizer,
    BigBirdTokenizer,
    RoCBertTokenizer,
    RoFormerTokenizer,
)


@pytest.mark.parametrize("cls", [BertTokenizer, RoCBertTokenizer, RoFormerTokenizer])
def test_wordpiece_asset_fields_pairs_and_saved_reload(cls, tmp_path):
    if cls is RoFormerTokenizer:
        pytest.importorskip("rjieba")
    words = [
        "[PAD]",
        "[MASK]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "hello",
        "汉",
        "字",
        "e",
        "##cole",
        "!",
        "if",
    ]
    (tmp_path / "vocab.txt").write_text("\n".join(words) + "\n", encoding="utf-8")
    for i, key in enumerate(("shape", "pronunciation")):
        table = {w: k + i for k, w in enumerate(words) if w not in ("[CLS]", "[SEP]")}
        table["[PAD]"] = 0
        (tmp_path / f"word_{key}.json").write_text(json.dumps(table))
    local = cls.from_pretrained(tmp_path)
    reference = getattr(transformers, cls.__name__).from_pretrained(tmp_path)
    samples = [" ÉCOLE! 汉字 \U0010ffff", "Ὀδυσσεύς if مرحبا", "hello"]
    kwargs = dict(
        text_pair=samples[::-1],
        padding=True,
        return_special_tokens_mask=True,
        return_token_type_ids=True,
    )
    expected = reference(samples, **kwargs)
    assert local(samples, **kwargs) == expected
    assert local.batch_decode(expected.input_ids) == reference.batch_decode(
        expected.input_ids
    )
    local.save_pretrained(tmp_path / "saved")
    assert cls.from_pretrained(tmp_path / "saved")(samples, **kwargs) == expected


@pytest.mark.parametrize("cls", [BertGenerationTokenizer, BigBirdTokenizer])
def test_sentencepiece_checkpoint_format_and_pair_templates(cls, tmp_path):
    proto = ModelProto()
    for word, kind in [
        ("<unk>", 2),
        ("<s>", 3),
        ("</s>", 3),
        ("[CLS]", 3),
        ("[SEP]", 3),
        ("<pad>", 3),
        ("▁", 1),
        ("a", 1),
        ("b", 1),
    ]:
        proto.pieces.add(piece=word, type=kind, score=-1)
    path = tmp_path / "spiece.model"
    path.write_bytes(proto.SerializeToString())
    local = cls.from_pretrained(tmp_path)
    first, second = (
        local.encode("a", add_special_tokens=False),
        local.encode("b", add_special_tokens=False),
    )
    expected = (
        first + second if cls is BertGenerationTokenizer else [3, *first, 4, *second, 4]
    )
    assert local("a", "b").input_ids == expected
    assert local("a  ").input_ids == local("a").input_ids
    local.save_pretrained(tmp_path / "saved")
    assert cls.from_pretrained(tmp_path / "saved")("a", "b").input_ids == expected
