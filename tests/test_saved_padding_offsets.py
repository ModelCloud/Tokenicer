# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors

from tokenicer.engines import EngineConfig
from tokenicer.engines._jit import native
from tokenicer.lean import _bytes_to_unicode
from tokenicer.local_asset import load_serialized


@pytest.fixture
def reference():
    if native(EngineConfig()) is None:
        pytest.skip("requires native BPE")
    vocab = {
        token: token_id for token_id, token in enumerate(_bytes_to_unicode().values())
    }
    for special in ("<s>", "</s>", "<pad>"):
        vocab[special] = len(vocab)
    tokenizer = Tokenizer(models.BPE(vocab, []))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.RobertaProcessing(
        ("</s>", vocab["</s>"]), ("<s>", vocab["<s>"]), add_prefix_space=False
    )
    return tokenizer


@pytest.mark.parametrize("direction", ["left", "right"])
def test_saved_batch_longest_without_multiple_preserves_scalar_metadata(
    tmp_path, reference, direction
):
    reference.enable_padding(
        direction=direction,
        pad_id=reference.token_to_id("<pad>"),
        pad_type_id=7,
        pad_token="<pad>",
    )
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    actual = load_serialized(path)
    cases = [
        (" Aé😀中", None, False),
        ("Don't  trim\t\n", "第二🙂", False),
        ("", " ", False),
        ("", "", False),
        ([" ", "é", "", "😀"], None, True),
        (["", "é😀"], ["中", "", " a"], True),
        ([], [], True),
    ]

    def compare(case):
        text, pair, pretokenized = case
        for specials in (False, True):
            row = actual.encode_with_offsets(
                text, pair, special_tokens=specials, is_pretokenized=pretokenized
            )
            expected = reference.encode(
                text, pair, add_special_tokens=specials, is_pretokenized=pretokenized
            )
            for field in (
                "ids",
                "tokens",
                "offsets",
                "word_ids",
                "sequence_ids",
                "type_ids",
                "special_tokens_mask",
                "attention_mask",
            ):
                assert getattr(row, field) == getattr(expected, field), field

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(compare, cases))


@pytest.mark.parametrize("constraint", ["fixed", "multiple", "truncation"])
def test_saved_alignment_keeps_padding_and_truncation_guards(
    tmp_path, reference, constraint
):
    padding = {"pad_id": reference.token_to_id("<pad>"), "pad_token": "<pad>"}
    if constraint == "fixed":
        padding["length"] = 16
    elif constraint == "multiple":
        padding["pad_to_multiple_of"] = 8
    else:
        reference.enable_truncation(max_length=8)
    reference.enable_padding(**padding)
    path = tmp_path / "tokenizer.json"
    reference.save(str(path))
    actual = load_serialized(path)
    with pytest.raises(NotImplementedError, match="offsets are unavailable"):
        actual.encode_with_offsets("é")
    assert actual.encode("é") == reference.encode("é").ids
