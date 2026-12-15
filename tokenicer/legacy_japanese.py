# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Framework-neutral GPT-NeoX Japanese vocabulary helpers.

The original ABEJA GPT-NeoX-Japanese checkpoint ships ``vocab.txt`` and
``emoji.json`` instead of a serialized tokenizer graph.  This module owns the
comma-aliased vocabulary table, the emoji/byte-fallback tokenizer, and the
token spelling used by native decode tables.
"""

from __future__ import annotations

import json
from pathlib import Path

import pcre

from .legacy_bpe import native_bpe_decoder


_MONTH = r"(?:0?[1-9]|1[0-2])"
_DAY = r"(?:0?[1-9]|[12][0-9]|3[01])"
_TIME = r"(?:\d{1,2}|:|\d{1,2}[時分]|\([日月火水木金土]\)|[㈰㈪㈫㈬㈭㈮㈯])*"
# ABEJA's released tokenizer identifies these content classes, including bare
# handles and partial dates. The order matters when the classes overlap.
_CLEAN = (
    (pcre.compile(r"(?:https?|ftp)://[A-Za-z0-9_.!~*'();/?:@&=+$,%#-]+"), "<URL>"),
    (pcre.compile(r"[A-Za-z0-9._+]*@[-_0-9A-Za-z]+(?:\.[A-Za-z]+)*"), "<EMAIL>"),
    (pcre.compile(r"\(?[0-9]{2,4}[)(-]?[0-9]{2,4}[)-]?[0-9]{3,4}"), "<TEL>"),
    (
        pcre.compile(r"(?:[12]\d{3}[/年-])*" + _MONTH + r"[/月-](?:" + _DAY + r"日?)*" + _TIME),
        "<DATE>",
    ),
    (
        pcre.compile(r"(?:明治|大正|昭和|平成|令和|[㍾㍽㍼㍻㋿])\d{1,2}年" + _MONTH + "月" + _DAY + "日" + _TIME),
        "<DATE>",
    ),
    (
        pcre.compile(
            r"(?:\d,\d{3}|[\d億])*+(?:\d,\d{3}|[\d万])*+(?:\d,\d{3}|[\d千])*+"
            r"(?:(?:千|万|千万)?(?:円|ドル|ユーロ))+(?:\(税込\)|\(税抜\)|\+tax)*"
        ),
        "<PRICE>",
    ),
    (pcre.compile(r"[\x{2500}-\x{259F}]+"), "<BLOCK>"),
)
_SPACE = {
    " ": "<SP>",
    "\u3000": "<SP>",
    "\n": "<BR>",
    "\r": "<BR>",
    "\t": "<TAB>",
    "−": "ー",
    "—": "ー",
}
_DECODE = {
    "<SP>": " ",
    "<BR>": "\n",
    "<TAB>": "\t",
    "<BLOCK>": "▀",
    "<KIGOU>": "ǀ",
    "<U2000U2BFF>": "‖",
}


def _render_token(token, emoji_inv):
    if token.startswith("<|byte") and token.endswith("|>"):
        return bytes([int(token[6:-2])]).decode("utf-8", errors="replace")
    return emoji_inv.get(token, _DECODE.get(token, token))


class JapaneseVocabulary:
    """The ABEJA GPT-NeoX-Japanese vocabulary and emoji lookup tables."""

    def __init__(self, vocab_file, emoji_file):
        lines = Path(vocab_file).read_text(encoding="utf-8").splitlines()
        self.raw = dict(zip(lines, range(len(lines))))
        self.ids = {}
        self.canonical = []
        lengths = set()
        for index, line in enumerate(lines):
            variants = line.split(",")
            self.canonical.append(variants[0])
            for token in variants:
                if token:
                    self.ids[token] = index
                    lengths.add(len(token))
        self.lengths = sorted(lengths, reverse=True)
        emoji = json.loads(Path(emoji_file).read_text(encoding="utf-8"))
        self.emoji = emoji["emoji"]
        self.emoji_inv = emoji["emoji_inv"]
        # Match sequences in asset order, including variation selectors and joiners.
        self.emoji_by_initial = {}
        for token in self.emoji:
            self.emoji_by_initial.setdefault(token[0], []).append(token)

    def tokenize(self, text, *, clean=False):
        """Tokenize ``text`` into the vocabulary's canonical piece spellings."""
        text = text.replace("\r\n", "\n")
        if clean:
            for pattern, value in _CLEAN:
                text = pattern.sub(value, text)
        text = "".join(_SPACE.get(char, char) for char in text)
        out = []
        i = 0
        while i < len(text):
            emoji = next(
                (token for token in self.emoji_by_initial.get(text[i], ()) if text.startswith(token, i)),
                None,
            )
            if emoji is not None:
                out.append(self.emoji[emoji])
                i += len(emoji)
                continue
            if text[i] == "<":
                end = text.find(">", i + 1, i + self.lengths[0] + 1)
                if end >= 0 and text[i : end + 1] in self.ids:
                    out.append(text[i : end + 1])
                    i = end + 1
                    continue
            options = [
                text[i : i + n] for n in self.lengths if n <= min(3, len(text) - i) and text[i : i + n] in self.ids
            ]
            if options:
                token = min(options, key=self.ids.__getitem__)
                out.append(token)
                i += len(token)
                continue
            cp = ord(text[i])
            if 0x2000 <= cp <= 0x2BFF:
                out.append("<U2000U2BFF>")
            elif 0xA1 <= cp <= 0xBF or 0x1C0 <= cp <= 0x1C3 or 0x2B9 <= cp <= 0x362:
                out.append("<KIGOU>")
            else:
                out.extend(f"<|byte{b}|>" for b in text[i].encode("utf-8"))
            i += 1
        return out

    def render_token(self, token):
        return _render_token(token, self.emoji_inv)

    def render_id(self, index):
        return self.render_token(self.canonical[index])

    def render_all(self):
        return [_render_token(token, self.emoji_inv) for token in self.canonical]

    def native_decoder(self):
        """Return ``(decoder, rendered)`` or ``(None, None)`` when unavailable."""
        try:
            rendered = self.render_all()
        except (TypeError, ValueError):
            return None, None
        decoder = native_bpe_decoder(dict(enumerate(rendered)))
        if decoder is None:
            return None, None
        return decoder, rendered


__all__ = ["JapaneseVocabulary"]
