# SPDX-License-Identifier: Apache-2.0
import json
import string
from concurrent.futures import ThreadPoolExecutor

import pytest
import transformers

from tokenicer.legacy_moses import BioGptTokenizer, XLMTokenizer


@pytest.fixture()
def assets(tmp_path):
    special = ["<s>", "</s>", "<pad>", "<unk>", *[f"<special{i}>" for i in range(10)]]
    characters = list(string.printable.rstrip() + "ÀÉéüβ１２’‐—")
    vocabulary = special + characters + [c + "</w>" for c in characters] + ["he", "the</w>", "@-", "@-@</w>"]
    (tmp_path / "vocab.json").write_text(json.dumps({word: i for i, word in enumerate(vocabulary)}))
    (tmp_path / "merges.txt").write_text("h e 100\nt he</w> 40\n@ - 15\n@- @</w> 8\n")
    return tmp_path


@pytest.mark.parametrize("cls", [BioGptTokenizer, XLMTokenizer])
def test_moses_word_bpe_pair_masks_and_reload(cls, assets):
    pytest.importorskip("sacremoses")
    local = cls.from_pretrained(assets)
    reference = getattr(transformers, cls.__name__).from_pretrained(assets)
    samples = [
        "The T-cell count is 3.14%",
        "L’Été… le Café: Très BIEN!",
        "It's (IL-6) & p53 < 2.5; OK?",
        "X，Y １２３\tβ\nœuvre «é»",
        "  <unk>\x02... À bientôt!",
        "",
    ]
    for sample in samples:
        for pair in (None, "", "Dr. A’s report"):
            kwargs = {"text_pair": pair, "return_special_tokens_mask": True, "return_token_type_ids": True}
            expected = reference(sample, **kwargs)
            assert local(sample, **kwargs) == expected
            assert local.decode(expected.input_ids) == reference.decode(expected.input_ids)
        assert local._tokenize(sample, bypass_tokenizer=True) == reference._tokenize(sample, bypass_tokenizer=True)
    target = assets / "saved"
    local.save_pretrained(target)
    reloaded = cls.from_pretrained(target)
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(reloaded.encode, samples * 3)) == [reference.encode(text) for text in samples] * 3


def test_xlm_language_specific_normalization(assets):
    pytest.importorskip("sacremoses")
    local = XLMTokenizer.from_pretrained(assets, do_lowercase_and_remove_accent=False)
    reference = transformers.XLMTokenizer.from_pretrained(assets, do_lowercase_and_remove_accent=False)
    for lang in ("ro", "fr", "de", "en"):
        for sample in ("Știință şi Literatură: Ţ ţ", "L’ADN a-t-il changé?", "  «Été» — l'œuvre…  "):
            assert local._tokenize(sample, lang=lang) == reference._tokenize(sample, lang=lang)


@pytest.mark.parametrize(("lang", "dependency", "sample"), [
    ("zh", "rjieba", "北京的天气不错；温度是３２度。"),
    ("th", "pythainlp", "วันนี้อากาศดีมาก และอุณหภูมิ ๒๘ องศา"),
])
def test_optional_xlm_word_segmenters(assets, lang, dependency, sample):
    pytest.importorskip("sacremoses")
    pytest.importorskip(dependency)
    local = XLMTokenizer.from_pretrained(assets)
    reference = transformers.XLMTokenizer.from_pretrained(assets)
    assert local._tokenize(sample, lang=lang) == reference._tokenize(sample, lang=lang)
