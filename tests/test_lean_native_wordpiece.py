# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

import pickle
from concurrent.futures import ThreadPoolExecutor

import pytest
from tokenizers import (
    AddedToken,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
)

from tokenicer import EngineConfig, load
from tokenicer.engines._jit import native
from tokenicer.engines.wordpiece import WordPieceProcessor


@pytest.mark.parametrize("vocab_only", [False, True])
def test_lean_wordpiece_checkpoint_uses_native_segmentation(
    tmp_path, monkeypatch, vocab_only
):
    backend = native(EngineConfig())
    if not hasattr(getattr(backend, "Encoder", None), "encode_wordpieces"):
        pytest.skip("native WordPiece engine unavailable")

    vocab = {"[UNK]": 0, "ab": 1, "a": 2, "##b": 3, "!": 4, "[SEP]": 5}
    reference = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    reference.normalizer = normalizers.BertNormalizer()
    reference.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    reference.decoder = decoders.WordPiece()
    reference.add_special_tokens([AddedToken("[SEP]", normalized=False, special=True)])
    if vocab_only:
        (tmp_path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
        (tmp_path / "tokenizer_config.json").write_text(
            '{"tokenizer_class":"BertTokenizer"}', encoding="utf-8"
        )
    else:
        reference.save(str(tmp_path / "tokenizer.json"))
    tokenizer = load(tmp_path)

    def unexpected_python(*_args):
        pytest.fail("Lean checkpoint WordPiece used the Python word segmenter")

    monkeypatch.setattr(WordPieceProcessor, "_wordpiece_ids", unexpected_python)
    texts = ["AB! ab", "a\x0bB a\tB", "AB[SEP]a", "a" * 101, "xa!", ""]
    expected = [reference.encode(text).ids for text in texts]
    assert [tokenizer.encode(text) for text in texts] == expected
    restored = pickle.loads(pickle.dumps(tokenizer))
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(restored.encode, texts * 8)) == expected * 8


def test_direct_wordpiece_processor_keeps_live_vocabulary():
    processor = WordPieceProcessor({"[UNK]": 0, "ab": 1})
    assert processor.encode("ab") == [1]
    processor.vocab["ab"] = 9
    assert processor.encode("ab") == [9]
