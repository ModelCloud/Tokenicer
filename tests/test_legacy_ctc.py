# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace

from tokenicer.legacy_ctc import Wav2Vec2CTCTokenizerMixin


class _Backend:
    def __init__(self, *, unk_token, pad_token, bos_token, eos_token, **kwargs):
        self.unk_token = unk_token
        self.pad_token = pad_token
        self.all_special_tokens = [unk_token, pad_token, bos_token, eos_token]
        self.init_kwargs = kwargs
        self.clean_up_tokenization_spaces = False
        self.verbose = False
        self._added_tokens_decoder = {}
        self._added_tokens_encoder = {}

    def add_tokens(self, token):
        token_id = self._convert_token_to_id(token.content)
        self._added_tokens_encoder[token.content] = token_id
        self._added_tokens_decoder[token_id] = token

    def convert_tokens_to_ids(self, token):
        return self._convert_token_to_id(token)

    @property
    def all_special_ids(self):
        return [self._convert_token_to_id(token) for token in self.all_special_tokens]

    @property
    def added_tokens_encoder(self):
        return self._added_tokens_encoder


class _Provider(Wav2Vec2CTCTokenizerMixin, _Backend):
    _added_token_type = staticmethod(lambda content, **kwargs: SimpleNamespace(content=content))
    _ctc_output_type = SimpleNamespace


def _vocab(*letters):
    return {piece: index for index, piece in enumerate(("<pad>", "<s>", "</s>", "<unk>", "|", *letters))}


def test_ctc_provider_owns_vocabulary_and_case_normalization(tmp_path):
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps(_vocab("A", "B", "AB")), encoding="utf-8")
    provider = _Provider(path, do_lower_case=True)
    tokens = provider._tokenize("a b")
    assert tokens == ["A", "|", "B"]
    assert [provider.convert_tokens_to_ids(token) for token in tokens] == [5, 4, 6]
    assert provider.added_tokens_encoder["AB"] == 7
    assert provider.convert_ids_to_tokens(7) == "AB"
    assert provider.decode(7) == "ab"
    path.unlink()
    (saved,) = provider.save_vocabulary(tmp_path)
    assert _Provider(saved).convert_ids_to_tokens(7) == "AB"


def test_ctc_grouping_and_frame_offsets(tmp_path):
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps(_vocab("a", "b")), encoding="utf-8")
    provider = _Provider(path)
    ids = [5, 5, 0, 5, 4, 4, 6, 6, 0]
    result = provider.decode(ids, output_char_offsets=True, output_word_offsets=True)
    assert result.text == "aa b"
    assert result.char_offsets == [
        {"char": "a", "start_offset": 0, "end_offset": 2},
        {"char": "a", "start_offset": 3, "end_offset": 4},
        {"char": " ", "start_offset": 4, "end_offset": 6},
        {"char": "b", "start_offset": 6, "end_offset": 8},
    ]
    assert result.word_offsets == [
        {"word": "aa", "start_offset": 0, "end_offset": 4},
        {"word": "b", "start_offset": 6, "end_offset": 8},
    ]
    assert provider.decode(ids, group_tokens=False) == "aaa  bb"
    batch = provider.batch_decode([ids, [0]], output_word_offsets=True)
    assert batch.text == ["aa b", ""]
    assert batch.word_offsets == [result.word_offsets, []]


def test_ctc_provider_switches_nested_vocabulary(tmp_path):
    path = tmp_path / "vocab.json"
    vocab = {"en": _vocab("A", "AB"), "fr": _vocab("É", "ÉÉ")}
    path.write_text(json.dumps(vocab), encoding="utf-8")
    provider = _Provider(path, target_lang="en")
    assert provider.decode([5, 6]) == "AAB"
    provider.set_target_lang("fr")
    assert provider.decode([5, 6]) == "ÉÉÉ"
    assert provider.init_kwargs["target_lang"] == "fr"
    assert "AB" not in provider.get_vocab()
