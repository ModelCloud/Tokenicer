# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Lean WordPiece tokenizer for BERT-family checkpoints.

This is the encoder used by :func:`tokenicer.load` when a checkpoint's
``tokenizer.json`` describes a WordPiece model (BERT, ELECTRA, CamemBERT,
ERNIE, BigBird, ...).  It implements the BERT normalizer, the BERT
pre-tokenizer, greedy longest-match WordPiece, and the ``##`` continuation
prefix.  It has no dependency on a tokenizer framework.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable, Sequence
from functools import cache
from operator import index as integer_index
from threading import Lock

import pcre


def _is_control(char: str) -> bool:
    if char in ("\t", "\n", "\r"):
        return False
    return unicodedata.category(char) in ("Cc", "Cf", "Co", "Cs")


def _is_whitespace(char: str) -> bool:
    if char in (" ", "\t", "\n", "\r"):
        return True
    return unicodedata.category(char) in ("Zs", "Zl", "Zp")


def _is_punctuation(char: str) -> bool:
    code = ord(char)
    if 33 <= code <= 47 or 58 <= code <= 64 or 91 <= code <= 96 or 123 <= code <= 126:
        return True
    return unicodedata.category(char).startswith("P")


def _is_chinese_char(code: int) -> bool:
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x20000 <= code <= 0x2A6DF
        or 0x2A700 <= code <= 0x2B73F
        or 0x2B740 <= code <= 0x2B81F
        or 0x2B920 <= code <= 0x2CEAF
        or 0xF900 <= code <= 0xFAFF
        or 0x2F800 <= code <= 0x2FA1F
    )


def _clean_text(text: str) -> str:
    output: list[str] = []
    for char in text:
        if char == "\ufffd" or _is_control(char):
            continue
        output.append(" " if _is_whitespace(char) else char)
    return "".join(output)


def _tokenize_chinese_chars(text: str) -> str:
    output: list[str] = []
    for char in text:
        if _is_chinese_char(ord(char)):
            output.append(" ")
            output.append(char)
            output.append(" ")
        else:
            output.append(char)
    return "".join(output)


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(char for char in decomposed if unicodedata.category(char) != "Mn")


class WordPieceProcessor:
    """A small, exact WordPiece encoder."""

    handles_special_tokens = True

    def __init__(
        self,
        vocab: dict[str, int],
        *,
        unk_token: str = "[UNK]",
        continuing_subword_prefix: str = "##",
        max_input_chars_per_word: int = 100,
        lowercase: bool = True,
        strip_accents: bool | None = None,
        clean_text: bool = True,
        handle_chinese_chars: bool = True,
        special_tokens: dict[str, int] | None = None,
        post_processor=None,
        cleanup: bool = True,
    ):
        self.vocab = {token: int(index) for token, index in vocab.items()}
        self.unk_token = unk_token
        self.unk_id = self.vocab.get(unk_token)
        self.prefix = continuing_subword_prefix
        self.max_input_chars_per_word = max_input_chars_per_word
        self.lowercase = lowercase
        self.strip_accents = lowercase if strip_accents is None else strip_accents
        self.clean_text = clean_text
        self.handle_chinese_chars = handle_chinese_chars
        self.special_tokens = dict(special_tokens or {})
        self._id_to_token = {index: token for token, index in self.vocab.items()}
        for token, index in self.special_tokens.items():
            self._id_to_token.setdefault(index, token)
        self.special_tokens_set = set(self.special_tokens)
        self._post_processor = post_processor
        self.cleanup = cleanup
        self._max_token = max((len(token) for token in self.vocab), default=1)
        self._max_continuation = max(
            (
                len(token) - len(self.prefix)
                for token in self.vocab
                if token.startswith(self.prefix)
            ),
            default=0,
        )

    def _build_native_wordpiece(self):
        from ._jit import native
        from .config import EngineConfig
        from .tiktoken import _pack_vocabulary

        if (
            not self.vocab
            or not isinstance(self.prefix, str)
            or type(self.max_input_chars_per_word) is not int
            or not 0 <= self.max_input_chars_per_word < 2**31
        ):
            return None
        backend = native(EngineConfig())
        if not hasattr(getattr(backend, "Encoder", None), "encode_wordpieces"):
            return None
        try:
            token_ids = {piece.encode(): index for piece, index in self.vocab.items()}
            return backend.Encoder(".", *_pack_vocabulary(token_ids))
        except (ValueError, OverflowError):
            return None

    def _normalize(self, text: str) -> str:
        if self.clean_text:
            text = _clean_text(text)
        if self.handle_chinese_chars:
            text = _tokenize_chinese_chars(text)
        if self.strip_accents:
            text = _strip_accents(text)
        if self.lowercase:
            text = "".join(char.lower() for char in text)
        return text

    def _pre_tokenize(self, text: str) -> list[str]:
        tokens: list[str] = []
        current: list[str] = []
        for char in text:
            if _is_whitespace(char) or char in "\v\f\x85":
                if current:
                    tokens.append("".join(current))
                    current = []
            elif _is_punctuation(char):
                if current:
                    tokens.append("".join(current))
                    current = []
                tokens.append(char)
            else:
                current.append(char)
        if current:
            tokens.append("".join(current))
        return tokens

    def _wordpiece(self, word: str) -> list[str]:
        if len(word) > self.max_input_chars_per_word:
            return [self.unk_token]
        output: list[str] = []
        start = 0
        length = len(word)
        while start < length:
            limit = self._max_continuation if start else self._max_token
            end = min(length, start + limit)
            found: str | None = None
            while start < end:
                piece = word[start:end]
                if start > 0:
                    piece = self.prefix + piece
                if piece in self.vocab:
                    found = piece
                    break
                end -= 1
            if found is None:
                return [self.unk_token]
            output.append(found)
            start = end
        return output

    def _wordpiece_ids(self, word: str) -> list[int]:
        ids = []
        for piece in self._wordpiece(word):
            token_id = self.vocab.get(piece)
            if token_id is None:
                raise ValueError(
                    f"WordPiece error: Missing {self.unk_token} token from the vocabulary"
                )
            ids.append(token_id)
        return ids

    def _wordpieces_ids(self, words: Sequence[str], native_wordpiece) -> list[int]:
        if native_wordpiece is not None:
            words = tuple(words)
            try:
                ids = native_wordpiece.encode_wordpieces(
                    words,
                    self.prefix,
                    self.max_input_chars_per_word,
                    self.unk_id if self.unk_id is not None else 0xFFFFFFFF,
                )
            except UnicodeEncodeError:
                ids = None
            if ids is not None:
                return ids
        return [index for word in words for index in self._wordpiece_ids(word)]

    def encode_ordinary(self, text: str) -> list[int]:
        return self._wordpieces_ids(self._pre_tokenize(self._normalize(text)), None)

    def encode(
        self,
        text: str,
        *,
        allowed_special: Iterable[str] | None = None,
        special_tokens: bool = True,
    ) -> list[int]:
        allowed = (
            set(allowed_special)
            if allowed_special is not None
            else set(self.special_tokens_set)
        )
        pattern = "|".join(
            pcre.escape(token)
            for token in sorted(allowed, key=len, reverse=True)
            if token
        )
        ids: list[int] = []
        if pattern:
            position = 0
            for match in pcre.finditer(pattern, text):
                if match.start() > position:
                    ids.extend(self.encode_ordinary(text[position : match.start()]))
                token_id = self.special_tokens.get(match.group(0))
                if token_id is not None:
                    ids.append(token_id)
                position = match.end()
            if position < len(text):
                ids.extend(self.encode_ordinary(text[position:]))
        else:
            ids = self.encode_ordinary(text)
        if special_tokens and self._post_processor is not None:
            ids = self._post_processor(ids)
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        pieces: list[str] = []
        for token_id in ids:
            token = self._id_to_token.get(integer_index(token_id))
            if token is None:
                continue
            if pieces:
                token = (
                    token.removeprefix(self.prefix)
                    if token.startswith(self.prefix)
                    else " " + token
                )
            # Cleanup follows the serialized decoder's token boundaries.
            if self.cleanup:
                token = (
                    token.replace(" .", ".")
                    .replace(" ?", "?")
                    .replace(" !", "!")
                    .replace(" ,", ",")
                    .replace(" ' ", "'")
                    .replace(" n't", "n't")
                    .replace(" 'm", "'m")
                    .replace(" do not", " don't")
                    .replace(" 's", "'s")
                    .replace(" 've", "'ve")
                    .replace(" 're", "'re")
                )
            pieces.append(token)
        return "".join(pieces)


_ASCII_BERT_CLEAN = dict.fromkeys((*range(32), 127), None)
_ASCII_BERT_CLEAN.update(dict.fromkeys(b"\t\n\r", ord(" ")))
_SHORT_COLD_DECODE_IDS = 32


@cache
def _checkpoint_bert_pattern():
    from ._saved_text import _bert_pretokenizer_pattern

    return pcre.compile(_bert_pretokenizer_pattern())


class _CheckpointWordPieceProcessor(WordPieceProcessor):
    """Use a native vocabulary snapshot for a loader-owned processor."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._init_native_tables()

    def _init_native_tables(self):
        self._native_wordpiece = self._build_native_wordpiece()
        self._native_decode = None
        self._native_decode_lock = Lock()

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_native_wordpiece", None)
        state.pop("_native_decode", None)
        state.pop("_native_decode_lock", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._init_native_tables()

    def encode_ordinary(self, text: str) -> list[int]:
        if type(text) is str and text.isascii():
            # Accent removal and Han splitting have no effect on ASCII.
            if self.clean_text:
                text = text.translate(_ASCII_BERT_CLEAN)
            if self.lowercase:
                text = text.lower()
            words = _checkpoint_bert_pattern().findall(text)
        else:
            words = self._pre_tokenize(self._normalize(text))
        return self._wordpieces_ids(words, self._native_wordpiece)

    def decode(self, ids: Sequence[int]) -> str:
        if type(ids) in (list, tuple) and not ids:
            return ""
        tables = self._native_decode
        if tables is None:
            # Keep short cold rows from paying to build the full vocabulary
            # table. On BERT-base the direct path handles 32 IDs in ~6 µs.
            if type(ids) in (list, tuple) and len(ids) <= _SHORT_COLD_DECODE_IDS:
                return super().decode(ids)
            from ._saved_graph import _native_wordpiece_decoder

            with self._native_decode_lock:
                if self._native_decode is None:
                    self._native_decode = _native_wordpiece_decoder(
                        self._id_to_token,
                        {"prefix": self.prefix, "cleanup": self.cleanup},
                    )
                tables = self._native_decode
        decoder, first_offset = tables
        if decoder is None:
            return super().decode(ids)
        selected = [
            number for number in map(integer_index, ids) if number in self._id_to_token
        ]
        if selected:
            selected[0] += first_offset
        return decoder.decode_str(selected)


__all__ = ["WordPieceProcessor"]
