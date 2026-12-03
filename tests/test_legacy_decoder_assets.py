# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from tokenicer import Tokenicer
from tokenicer.legacy import load_legacy_tokenizer

from test_engines import _identity_unigram_model


@pytest.mark.parametrize(
    "family,text,ids",
    [
        ("ctrl", "hi!", [1, 2, 3]),
        ("blenderbot-small", "HI!", [1, 2, 3]),
        ("gpt_neox_japanese", "ね 🦊", [0, 1, 2]),
        ("marian", "hello", [1, 2]),
        ("plbart", "hello", [2, 2]),
        ("prophetnet", "Hi!\U0010ffff", [5, 6, 1]),
    ],
)
def test_original_assets_and_saved_reload(tmp_path, family, text, ids):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": family}))
    if family in {"ctrl", "blenderbot-small"}:
        vocab = {"<unk>": 0, "h@@": 1, "i@@" if family == "ctrl" else "i": 2, "!": 3}
        if family == "blenderbot-small":
            vocab.update({"__null__": 4, "__unk__": 5, "__start__": 6, "__end__": 7})
        (tmp_path / "vocab.json").write_text(json.dumps(vocab))
        (tmp_path / "merges.txt").write_text("#version: 0.2\n")
    elif family == "gpt_neox_japanese":
        (tmp_path / "vocab.txt").write_text("ね\n<SP>\n<emoji1>\n<|endoftext|>\n")
        (tmp_path / "emoji.json").write_text(
            json.dumps({"emoji": {"🦊": "<emoji1>"}, "emoji_inv": {"<emoji1>": "🦊"}})
        )
    elif family in {"marian", "plbart"}:
        from tokenicer.engines import sentencepiece_model_pb2 as pb

        proto = pb.ModelProto.FromString(_identity_unigram_model())
        if family == "plbart":
            # Match the three reserved ids used by released PLBART models.
            proto.pieces[1].piece = "<s>"
            proto.pieces[1].type = pb.CONTROL
            proto.pieces.add(piece="</s>", type=pb.CONTROL)
            proto.pieces.add(piece="hello", type=pb.NORMAL)
            ids = [4, 2]
        for filename in (
            ["source.spm", "target.spm"]
            if family == "marian"
            else ["sentencepiece.bpe.model"]
        ):
            (tmp_path / filename).write_bytes(proto.SerializeToString())
        if family == "marian":
            (tmp_path / "vocab.json").write_text(
                json.dumps({"<unk>": 0, "hello": 1, "</s>": 2, "<pad>": 3})
            )
    else:
        (tmp_path / "prophetnet.tokenizer").write_text(
            "[PAD]\n[SEP]\n[UNK]\n[MASK]\n[X_SEP]\nhi\n!\n"
        )
    tokenizer = load_legacy_tokenizer(str(tmp_path))
    assert tokenizer.encode(text) == ids
    if family == "prophetnet":
        assert tokenizer("Hi", "!").input_ids == [5, 1, 6, 1]
    if family == "plbart":
        multi = load_legacy_tokenizer(
            str(tmp_path), language_codes="multi", tgt_lang="java"
        )
        en = multi.lang_code_to_id["__en_XX__"]
        java = multi.lang_code_to_id["__java__"]
        assert multi("hello", text_target="<mask>").input_ids == [4, 2, en]
        assert multi("hello", text_target="<mask>").labels == [3, 2, java]
        assert len(multi) == multi.vocab_size
        assert "<mask>" not in multi.get_vocab()
    saved = tmp_path / "saved"
    tokenizer.save_pretrained(saved)
    assert Tokenicer._load_tokenizer(str(saved)).encode(text) == ids


@pytest.mark.parametrize(
    "metadata",
    [
        {"tokenizer_class": "CustomTokenizer"},
        {"auto_map": {"AutoTokenizer": ["custom.Tokenizer", None]}},
        {
            "tokenizer_class": 3,
            "auto_map": {"AutoTokenizer": ["custom.Tokenizer", None]},
        },
    ],
)
def test_family_never_overrides_checkpoint_custom_class(tmp_path, metadata):
    (tmp_path / "config.json").write_text('{"model_type":"ctrl"}')
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(metadata))
    (tmp_path / "merges.txt").touch()
    assert load_legacy_tokenizer(str(tmp_path)) is None


def test_japanese_optional_content_cleaner(tmp_path):
    from tokenicer.legacy_japanese import GPTNeoXJapaneseTokenizer

    vocab = [
        "<|endoftext|>",
        "<EMAIL>",
        "<URL>",
        "<DATE>",
        "<PRICE>",
        "<BLOCK>",
        "<TEL>",
    ]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab) + "\n")
    (tmp_path / "emoji.json").write_text('{"emoji": {}, "emoji_inv": {}}')
    tokenizer = GPTNeoXJapaneseTokenizer.from_pretrained(tmp_path, do_clean_text=True)
    for index, sample in enumerate(
        [
            "@user",
            "ftp://example.com/path",
            "2024年2月3日",
            "１０万円(税込)",
            "─█",
            "03-1234-5678",
        ],
        1,
    ):
        assert tokenizer.encode(sample, add_special_tokens=False) == [index]
