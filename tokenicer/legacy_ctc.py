# Adapted from huggingface/transformers v5.26.0 (Apache-2.0).
# Copyright 2021 The Facebook Inc. and the HuggingFace Inc. team.
# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Framework-neutral vocabulary provider for Wav2Vec2 character CTC tokenizers."""

from __future__ import annotations

import json
import logging
import os
from itertools import groupby


logger = logging.getLogger(__name__)
VOCAB_FILES_NAMES = {
    "vocab_file": "vocab.json",
    "tokenizer_config_file": "tokenizer_config.json",
}


class Wav2Vec2CTCTokenizerMixin:
    """Wav2Vec2 character CTC provider for a Python tokenizer backend.

    The backend supplies added-token registration, padding, and the result
    type for optional offsets. The provider owns vocabulary assets, character
    encoding, multilingual vocabulary switches, CTC decoding, and offsets.
    """

    _added_token_type: type
    _ctc_output_type: type

    vocab_files_names = VOCAB_FILES_NAMES
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(
        self,
        vocab_file,
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
        word_delimiter_token="|",
        replace_word_delimiter_char=" ",
        do_lower_case=False,
        target_lang=None,
        **kwargs,
    ):
        self._word_delimiter_token = word_delimiter_token

        self.do_lower_case = do_lower_case
        self.replace_word_delimiter_char = replace_word_delimiter_char
        self.target_lang = target_lang

        with open(vocab_file, encoding="utf-8") as vocab_handle:
            self.vocab = json.load(vocab_handle)

        # If target lang is defined the vocab must be a nested dict with each
        # target language mapping to its own vocabulary.
        if target_lang is not None:
            self.encoder = self.vocab[target_lang]
        else:
            self.encoder = self.vocab

        self.decoder = {v: k for k, v in self.encoder.items()}

        super().__init__(
            unk_token=unk_token,
            bos_token=bos_token,
            eos_token=eos_token,
            pad_token=pad_token,
            do_lower_case=do_lower_case,
            word_delimiter_token=word_delimiter_token,
            replace_word_delimiter_char=replace_word_delimiter_char,
            target_lang=target_lang,
            special_tokens_pattern="none",
            **kwargs,
        )
        # Make sure tokens made of several characters are not split at
        # tokenization time.
        for token in self.encoder:
            if len(token) > 1:
                self.add_tokens(
                    self._added_token_type(token, rstrip=True, lstrip=True, normalized=False)
                )

    def set_target_lang(self, target_lang: str):
        """Set the target language of a nested multi-lingual dictionary."""
        if self.vocab == self.encoder:
            raise ValueError(
                f"{self.vocab} is not a multi-lingual, nested tokenizer. "
                "Cannot set target language."
            )

        if target_lang not in self.vocab:
            raise ValueError(
                f"{target_lang} does not exist. Choose one of "
                f"{', '.join(self.vocab.keys())}."
            )

        self.target_lang = target_lang
        self.init_kwargs["target_lang"] = target_lang
        self.encoder = self.vocab[target_lang]
        self.decoder = {v: k for k, v in self.encoder.items()}

        # Remove conflicting entries from both added-token dicts so vocabulary
        # tokens take precedence.
        for token_id in list(self._added_tokens_decoder.keys()):
            if token_id in self.decoder:
                self._added_tokens_encoder.pop(
                    self._added_tokens_decoder.pop(token_id).content, None
                )

        # Make sure tokens made of several characters are not split at
        # tokenization time.
        for token in self.encoder:
            if len(token) > 1:
                self.add_tokens(
                    self._added_token_type(token, rstrip=True, lstrip=True, normalized=False)
                )

    @property
    def word_delimiter_token(self) -> str:
        if self._word_delimiter_token is None and self.verbose:
            logger.error("Using word_delimiter_token, but it is not set yet.")
            return None
        return str(self._word_delimiter_token)

    @property
    def word_delimiter_token_id(self) -> int | None:
        if self._word_delimiter_token is None:
            return None
        return self.convert_tokens_to_ids(self.word_delimiter_token)

    @word_delimiter_token.setter
    def word_delimiter_token(self, value):
        self._word_delimiter_token = value

    @word_delimiter_token_id.setter
    def word_delimiter_token_id(self, value):
        self._word_delimiter_token = self.convert_tokens_to_ids(value)

    @property
    def vocab_size(self) -> int:
        return len(self.decoder)

    def get_vocab(self) -> dict:
        vocab = dict(self.encoder)
        vocab.update(self.added_tokens_encoder)
        return vocab

    def _add_tokens(
        self, new_tokens: list, special_tokens: bool = False
    ) -> int:
        # Overwritten to never strip!
        to_add = []
        for token in new_tokens:
            if isinstance(token, str):
                to_add.append(
                    self._added_token_type(token, rstrip=False, lstrip=False, normalized=False)
                )
            else:
                to_add.append(token)

        return super()._add_tokens(to_add, special_tokens)

    def _tokenize(self, text, **kwargs):
        if self.do_lower_case:
            text = text.upper()

        return list(text.replace(" ", self.word_delimiter_token))

    def _convert_token_to_id(self, token: str) -> int:
        return self.encoder.get(token, self.encoder.get(self.unk_token))

    def _convert_id_to_token(self, index: int) -> str:
        result = self.decoder.get(index, self.unk_token)
        return result

    def convert_ids_to_tokens(
        self, ids: int | list[int], skip_special_tokens: bool = False
    ) -> str | list[str]:
        """Prioritize vocabulary tokens over added tokens for nested vocabularies."""
        if isinstance(ids, int):
            if ids in self.decoder:
                return self.decoder[ids]
            return (
                self._added_tokens_decoder[ids].content
                if ids in self._added_tokens_decoder
                else self.unk_token
            )

        tokens = []
        all_special_ids = set(self.all_special_ids)
        for index in ids:
            index = int(index)
            if skip_special_tokens and index in all_special_ids:
                continue
            if index in self.decoder:
                tokens.append(self.decoder[index])
            elif index in self._added_tokens_decoder:
                tokens.append(self._added_tokens_decoder[index].content)
            else:
                tokens.append(self.unk_token)
        return tokens

    def convert_tokens_to_string(
        self,
        tokens: list[str],
        group_tokens: bool = True,
        spaces_between_special_tokens: bool = False,
        output_char_offsets: bool = False,
        output_word_offsets: bool = False,
    ) -> dict[str, str | float]:
        """Convert a CTC output token sequence into a single string."""
        if len(tokens) == 0:
            return {"text": "", "char_offsets": [], "word_offsets": []}
        # Group same tokens into non-repeating tokens in CTC style decoding.
        if group_tokens:
            chars, char_repetitions = zip(
                *(
                    (token, len(list(group_iter)))
                    for token, group_iter in groupby(tokens)
                )
            )
        else:
            chars = tokens
            char_repetitions = len(tokens) * [1]

        # Filter self.pad_token which is used as CTC-blank token.
        processed_chars = list(
            filter(lambda char: char != self.pad_token, chars)
        )

        # Replace delimiter token.
        processed_chars = [
            self.replace_word_delimiter_char
            if char == self.word_delimiter_token
            else char
            for char in processed_chars
        ]

        # Retrieve offsets.
        char_offsets = word_offsets = None
        if output_char_offsets or output_word_offsets:
            char_offsets = self._compute_offsets(
                char_repetitions, chars, self.pad_token
            )

            if len(char_offsets) != len(processed_chars):
                raise ValueError(
                    f"`char_offsets`: {char_offsets} and `processed_tokens`: {processed_chars}"
                    " have to be of the same length, but are: "
                    f"`len(offsets)`: {len(char_offsets)} and `len(processed_tokens)`:"
                    f" {len(processed_chars)}"
                )

            # Set tokens to correct processed token.
            for i, char in enumerate(processed_chars):
                char_offsets[i]["char"] = char

            # Retrieve word offsets from character offsets.
            word_offsets = None
            if output_word_offsets:
                word_offsets = self._get_word_offsets(
                    char_offsets, self.replace_word_delimiter_char
                )

            # Don't output chars if not set to True.
            if not output_char_offsets:
                char_offsets = None

        # Join to string.
        join_char = " " if spaces_between_special_tokens else ""
        string = join_char.join(processed_chars).strip()

        if self.do_lower_case:
            string = string.lower()

        return {
            "text": string,
            "char_offsets": char_offsets,
            "word_offsets": word_offsets,
        }

    @staticmethod
    def _compute_offsets(
        char_repetitions: list[int], chars: list[str], ctc_token: str
    ) -> list[dict[str, str | int]]:
        offsets = []
        start = 0
        for token, count in zip(chars, char_repetitions, strict=True):
            end = start + count
            if token != ctc_token:
                offsets.append({"char": token, "start_offset": start, "end_offset": end})
            start = end
        return offsets

    @staticmethod
    def _get_word_offsets(
        offsets: dict[str, str | float], word_delimiter_char: str = " "
    ) -> dict[str, str | float]:
        word_offsets = []

        last_state = "SPACE"
        word = ""
        start_offset = 0
        end_offset = 0
        for offset in offsets:
            char = offset["char"]
            state = "SPACE" if char == word_delimiter_char else "WORD"

            if state == last_state:
                end_offset = offset["end_offset"]
                word += char
            else:
                if state == "SPACE":
                    word_offsets.append(
                        {
                            "word": word,
                            "start_offset": start_offset,
                            "end_offset": end_offset,
                        }
                    )
                else:
                    start_offset = offset["start_offset"]
                    end_offset = offset["end_offset"]
                    word = char

            last_state = state
        if last_state == "WORD":
            word_offsets.append(
                {
                    "word": word,
                    "start_offset": start_offset,
                    "end_offset": end_offset,
                }
            )

        return word_offsets

    def prepare_for_tokenization(
        self, text, is_split_into_words=False, **kwargs
    ):
        if is_split_into_words:
            text = " " + text
        return (text, kwargs)

    def _decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool | None = None,
        group_tokens: bool = True,
        spaces_between_special_tokens: bool = False,
        output_word_offsets: bool | None = False,
        output_char_offsets: bool | None = False,
    ) -> str:
        # Don't skip special tokens in convert_ids_to_tokens so we can handle
        # word_delimiter_token specially.
        filtered_tokens = self.convert_ids_to_tokens(
            token_ids, skip_special_tokens=False
        )

        result = []
        all_special_tokens = set(self.all_special_tokens)
        for token in filtered_tokens:
            if (
                skip_special_tokens
                and token in all_special_tokens
                and token != self.word_delimiter_token
            ):
                continue
            result.append(token)

        string_output = self.convert_tokens_to_string(
            result,
            group_tokens=group_tokens,
            spaces_between_special_tokens=spaces_between_special_tokens,
            output_word_offsets=output_word_offsets,
            output_char_offsets=output_char_offsets,
        )

        text = string_output["text"]

        clean_up_tokenization_spaces = (
            clean_up_tokenization_spaces
            if clean_up_tokenization_spaces is not None
            else self.clean_up_tokenization_spaces
        )
        if clean_up_tokenization_spaces:
            text = self.clean_up_tokenization(text)

        if output_word_offsets or output_char_offsets:
            return self._ctc_output_type(
                text=text,
                char_offsets=string_output["char_offsets"],
                word_offsets=string_output["word_offsets"],
            )
        else:
            return text

    def batch_decode(
        self,
        sequences,
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool | None = None,
        output_char_offsets: bool = False,
        output_word_offsets: bool = False,
        **kwargs,
    ) -> list[str]:
        batch_decoded = [
            self.decode(
                seq,
                skip_special_tokens=skip_special_tokens,
                clean_up_tokenization_spaces=clean_up_tokenization_spaces,
                output_char_offsets=output_char_offsets,
                output_word_offsets=output_word_offsets,
                **kwargs,
            )
            for seq in sequences
        ]
        if output_char_offsets or output_word_offsets:
            return self._ctc_output_type(
                text=[item.text for item in batch_decoded],
                char_offsets=[item.char_offsets for item in batch_decoded] if output_char_offsets else None,
                word_offsets=[item.word_offsets for item in batch_decoded] if output_word_offsets else None,
            )

        return batch_decoded

    def decode(
        self,
        token_ids,
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool | None = None,
        output_char_offsets: bool = False,
        output_word_offsets: bool = False,
        **kwargs,
    ) -> str:
        token_ids = token_ids.tolist() if hasattr(token_ids, "tolist") else token_ids
        if isinstance(token_ids, int):
            token_ids = [token_ids]

        return self._decode(
            token_ids=token_ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            output_char_offsets=output_char_offsets,
            output_word_offsets=output_word_offsets,
            **kwargs,
        )

    def save_vocabulary(
        self, dst: str, filename_prefix: str | None = None
    ) -> tuple[str]:
        if not os.path.isdir(dst):
            logger.error(
                "Vocabulary path (%s) should be a directory", dst
            )
            return
        vocab_file = os.path.join(
            dst,
            (filename_prefix + "-" if filename_prefix else "")
            + VOCAB_FILES_NAMES["vocab_file"],
        )

        with open(vocab_file, "w", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    self.vocab, indent=2, sort_keys=True, ensure_ascii=False
                )
                + "\n"
            )

        return (vocab_file,)


__all__ = ["Wav2Vec2CTCTokenizerMixin"]
