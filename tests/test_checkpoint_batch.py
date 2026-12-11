# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors

from tokenicer import load
from tokenicer.engines.config import RuntimeConfig
from tokenicer.lean import _bytes_to_unicode


def _wordpiece(root, config=None):
    reference = Tokenizer(
        models.WordPiece(
            {"[UNK]": 0, "a": 1, "b": 2, "[CLS]": 3, "[SEP]": 4, "[PAD]": 5}
        )
    )
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    reference.decoder = decoders.WordPiece()
    reference.save(str(root / "tokenizer.json"))
    if config is not None:
        (root / "tokenizer_config.json").write_text(json.dumps(config))
    return reference


def test_batch_uses_finite_checkpoint_model_length(tmp_path):
    _wordpiece(tmp_path, {"model_max_length": 4})
    tokenizer = load(tmp_path)
    assert tokenizer(["a", "a b"], padding="max_length")["input_ids"] == [
        [1, 0, 0, 0],
        [1, 2, 0, 0],
    ]
    assert tokenizer("a b a b a", truncation=True)["input_ids"] == [[1, 2, 1, 2]]
    assert tokenizer("a b a", truncation=True, max_length=2)["input_ids"] == [[1, 2]]
    assert tokenizer("a", padding="max_length", max_length=2)["input_ids"] == [[1, 0]]


def test_batch_explicitly_skips_padding_and_validates_tensor_format(tmp_path):
    _wordpiece(tmp_path)
    tokenizer = load(tmp_path)
    assert tokenizer(["a", "a b"], padding="do_not_pad") == {
        "input_ids": [[1], [1, 2]],
        "attention_mask": [[1], [1, 1]],
    }
    with pytest.raises(ValueError, match="return_tensors"):
        tokenizer("a", return_tensors="pt")


def test_empty_numpy_rows_have_integer_dtype(tmp_path):
    numpy = pytest.importorskip("numpy")
    _wordpiece(tmp_path)
    result = load(tmp_path)([""], return_tensors="np")
    for value in result.values():
        assert value.shape == (1, 0)
        assert numpy.issubdtype(value.dtype, numpy.integer)


@pytest.mark.parametrize("pad_source", ["model", "graph"])
def test_batch_skips_configured_padding_when_decoding(tmp_path, pad_source):
    ref = _wordpiece(tmp_path)
    if pad_source == "model":
        (tmp_path / "config.json").write_text('{"pad_token_id": 5}')
    else:
        ref.enable_padding(pad_id=5, pad_token="[PAD]")
        ref.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)
    ids = tokenizer(["a", "a b"], padding=True)["input_ids"][0]
    assert ids == [1, 5]
    assert tokenizer.decode(ids, skip_special_tokens=True) == "a"
    assert tokenizer.decode([0], skip_special_tokens=True) == "[UNK]"


def test_batch_uses_saved_padding_multiple_and_skips_named_boundaries(tmp_path):
    ref = _wordpiece(tmp_path, {"cls_token": "[CLS]", "sep_token": "[SEP]"})
    ref.post_processor = processors.BertProcessing(("[SEP]", 4), ("[CLS]", 3))
    ref.enable_padding(pad_id=5, pad_token="[PAD]", pad_to_multiple_of=4)
    ref.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)
    texts = ["a a a", "a"]
    expected = ref.encode_batch(texts)
    result = tokenizer(texts, padding=True)
    assert result["input_ids"] == [row.ids for row in expected]
    assert result["attention_mask"] == [row.attention_mask for row in expected]
    assert tokenizer.decode(tokenizer.encode("a"), skip_special_tokens=True) == "a"


def test_checkpoint_batch_uses_configured_bpe_batch_path(tmp_path, monkeypatch):
    vocabulary = {char: byte for byte, char in _bytes_to_unicode().items()}
    reference = Tokenizer(models.BPE(vocabulary, []))
    reference.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    reference.decoder = decoders.ByteLevel()
    reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path, runtime=RuntimeConfig(threads=3))
    backend = tokenizer._backend
    batch = backend.encode_ordinary_batch
    calls = []

    def spy(texts, *, threads=None):
        calls.append(threads)
        return batch(texts, threads=threads)

    monkeypatch.setattr(backend, "encode_ordinary_batch", spy)
    texts = ["a", "ab", ""]
    assert tokenizer(texts)["input_ids"] == [
        row.ids for row in reference.encode_batch(texts)
    ]
    assert calls == [3]
