# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Lean tokenizer loading from Hugging Face model files.

This module reads the checkpoint's own ``tokenizer.json``, ``tokenizer.model``,
and ``tokenizer_config.json``.  It never calls ``from_pretrained``; encoding
and decoding go through Tokenicer's engines.  The legacy Qwen2/Dream
``vocab.json`` + ``merges.txt`` layout runs through the local graph engine.
"""

from __future__ import annotations

import json
import operator
import os
import unicodedata
from codecs import charmap_build, charmap_encode
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from threading import Lock
from typing import Any, Literal

import pcre

from .engines._ctrl import _CtrlBPE
from .engines.config import RuntimeConfig
from .engines.sentencepiece import (
    ModelProto,
    SentencePieceProcessor,
    TrainerSpec,
)
from .engines.sentencepiece_model_pb2 import CONTROL
from .engines.tiktoken import (
    Encoding,
    _FULL_COVERAGE_SPLITS,
    _saved_split_can_match_empty,
)
from .engines.wordpiece import WordPieceProcessor, _CheckpointWordPieceProcessor
from .local_asset import (
    _QWEN_BPE_TOKENIZER_CLASSES,
    _load_fast_llama_model,
    _load_serialized_graph,
    _load_wordpiece_backend,
    _qwen_bytelevel_split,
    _SerializedTokenizer,
)


_GPT2_PATTERN = (
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
)
_DEEPSEEK_DIGITS = r"\p{N}{1,3}"
_DEEPSEEK_CJK = "一-龥぀-ゟ゠-ヿ"
# Unassigned Unicode 16 code points within the checkpoint's CJK ranges.
_DEEPSEEK_CJK_GAP = "\u3040\u3097\u3098"
_DEEPSEEK_PUNCT_WORD = r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+"""
_DEEPSEEK_SPLITS = (
    _DEEPSEEK_DIGITS,
    f"[{_DEEPSEEK_CJK}]+",
    _DEEPSEEK_PUNCT_WORD
    + r"|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
)


def _bytes_to_unicode() -> dict[int, str]:
    values = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    chars = values[:]
    extra = 0
    for value in range(256):
        if value not in values:
            values.append(value)
            chars.append(256 + extra)
            extra += 1
    return dict(zip(values, (chr(char) for char in chars)))


_BYTE_ENCODER = _bytes_to_unicode()
_BYTE_DECODER = {char: value for value, char in _BYTE_ENCODER.items()}
_BYTE_CHARMAP = charmap_build("".join(_BYTE_ENCODER[value] for value in range(256)))


def _token_bytes(token: str) -> bytes:
    # ASCII pieces produce the same bytes whether decoded or kept literally.
    if token.isascii():
        return token.encode("ascii")
    try:
        return charmap_encode(token, "strict", _BYTE_CHARMAP)[0]
    except UnicodeEncodeError:
        # One unmapped scalar makes the whole piece literal in ByteLevel.
        return token.encode("utf-8")


def _parse_json_object(content: bytes, path: Path) -> dict[str, Any]:
    value = json.loads(content)
    if isinstance(value, dict):
        return value
    raise ValueError(f"Tokenicer: {path} must contain a JSON object")


def _normalizer_chain(node: Any) -> list[Any]:
    if not isinstance(node, dict):
        return []
    if node.get("type") == "Sequence":
        chain: list[Any] = []
        for child in node.get("normalizers", []):
            chain.extend(_normalizer_chain(child))
        return chain
    return [node]


# The saved Strip normalizer uses Unicode White_Space. Python also treats
# U+001C through U+001F as whitespace.
_STRIP_SPACE = (
    " \t\n\r\v\f\x85\xa0\u1680"
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000"
)


def _apply_normalizer(text: str, node: Any) -> str:
    for step in _normalizer_chain(node):
        kind = step.get("type")
        if kind == "NFC":
            text = unicodedata.normalize("NFC", text)
        elif kind == "NFKC":
            text = unicodedata.normalize("NFKC", text)
        elif kind == "NFD":
            text = unicodedata.normalize("NFD", text)
        elif kind == "NFKD":
            text = unicodedata.normalize("NFKD", text)
        elif kind == "Lowercase":
            text = text.lower()
        elif kind == "Strip":
            strip_left = step.get("strip_left", True)
            strip_right = step.get("strip_right", True)
            if strip_left:
                text = (
                    text.strip(_STRIP_SPACE)
                    if strip_right
                    else text.lstrip(_STRIP_SPACE)
                )
            elif strip_right:
                text = text.rstrip(_STRIP_SPACE)
        elif kind == "Prepend":
            if text:
                text = str(step.get("prepend", "")) + text
        elif kind == "Replace":
            pattern = step.get("pattern") or {}
            if "String" in pattern:
                text = text.replace(pattern["String"], str(step.get("content", "")))
            elif "Regex" in pattern:
                replacement = str(step.get("content", ""))
                text = pcre.sub(str(pattern["Regex"]), lambda _match: replacement, text)
            else:
                raise ValueError(f"Tokenicer: unsupported Replace normalizer: {step}")
        elif kind in ("BertNormalizer", "Precompiled", "ByteLevel"):
            continue
        else:
            raise ValueError(f"Tokenicer: unsupported normalizer {kind!r}")
    return text


def _pre_tokenizer_pattern(node: Any) -> str | None:
    if not isinstance(node, dict):
        return None
    kind = node.get("type")
    if kind == "Sequence":
        combined = _combined_split_pattern(_pre_tokenizer_stages(node))
        if combined is not None:
            return combined
        for child in node.get("pretokenizers", []):
            pattern = _pre_tokenizer_pattern(child)
            if pattern is not None:
                return pattern
        return None
    if kind == "Split":
        pattern = node.get("pattern") or {}
        if "Regex" in pattern:
            return pattern["Regex"]
        if "String" in pattern:
            return pcre.escape(pattern["String"])
        return None
    if kind == "ByteLevel":
        return _GPT2_PATTERN if node.get("use_regex", True) else r"(?s).+"
    return None


def _find_pre_tokenizer(node: Any, kind: str) -> dict[str, Any] | None:
    if not isinstance(node, dict):
        return None
    if node.get("type") == "Sequence":
        for child in node.get("pretokenizers", []):
            found = _find_pre_tokenizer(child, kind)
            if found is not None:
                return found
        return None
    return node if node.get("type") == kind else None


def _pre_tokenizer_stages(node: Any) -> list[Any]:
    """Flatten nested ``Sequence`` pre-tokenizers into stage order."""
    if not isinstance(node, dict):
        return []
    if node.get("type") == "Sequence":
        stages: list[Any] = []
        for child in node.get("pretokenizers", []):
            stages.extend(_pre_tokenizer_stages(child))
        return stages
    return [node]


@cache
def _pcre2_supports_class_intersection() -> bool:
    try:
        pcre.compile(r"(*NO_JIT)(?[[a]&[a]])")
    except pcre.PcreErrorInvalidAfterParensQuery:
        return False
    return True


@cache
def _deepseek_split_pattern(extended: bool, host_categories: bool) -> str | None:
    classes = {
        "letters": r"[\p{L}\p{M}]",
        "punctuation": r"[\p{P}\p{S}]",
        "prefix": r"[^\r\n\p{L}\p{P}\p{S}\p{N}]",
        "gap": rf"[^\p{{White_Space}}\p{{L}}\p{{M}}\p{{P}}\p{{S}}\p{{N}}{_DEEPSEEK_CJK}]+",
        "number": r"[\p{N}]",
    }
    definitions = ""
    if not host_categories:
        from .engines._saved_text import _saved_categories

        # Compiling each expanded Unicode class at every use can exceed the
        # linked PCRE2's pattern limit. Define each category once instead.
        definitions = "".join(
            f"(?<{name}>{_saved_categories(atom)})"
            for name, atom in classes.items()
        )
        classes = {name: f"(?&{name})" for name in classes}
    number = r"\p{N}" if host_categories else classes["number"]

    def within_span(atom: str, cjk: bool) -> str:
        if extended and host_categories and not cjk:
            return rf"(?[{atom}&[^{_DEEPSEEK_CJK}]])"
        guard = "=" if cjk else "!"
        return rf"(?:(?{guard}[{_DEEPSEEK_CJK}]){atom})"

    def parts(cjk: bool) -> tuple[str, ...]:
        letters = within_span(classes["letters"], cjk)
        punctuation = within_span(classes["punctuation"], cjk)
        prefix = within_span(classes["prefix"], cjk)
        words = rf"{prefix}?{letters}+"
        # Match the gap as a class run so long inputs stay within PCRE2's match
        # budget. Backtrack one character if a word can consume it as a prefix.
        gap = rf"[{_DEEPSEEK_CJK_GAP}]+" if cjk else classes["gap"]
        unmatched = rf"{gap}(?!{letters})"
        if cjk:
            # The third stage also splits punctuation within isolated CJK runs.
            return words, rf"{punctuation}+", unmatched
        return (
            _DEEPSEEK_PUNCT_WORD,
            words,
            rf" ?{punctuation}+[\r\n]*",
            r"\p{White_Space}*[\r\n]+",
            # Whitespace before either earlier split ends its current span.
            rf"\p{{White_Space}}+(?:(?!\P{{White_Space}})|(?={number})|(?=[{_DEEPSEEK_CJK}]))",
            r"\p{White_Space}+",
            unmatched,
        )

    pattern = "|".join((rf"{number}{{1,3}}", *parts(False), *parts(True)))
    if definitions:
        pattern = f"(?(DEFINE){definitions})(?:{pattern})"
        try:
            pcre.compile(pattern)
        except pcre.PcreErrorPatternTooLarge:
            # PCRE2's maximum bytecode size depends on its build. Saved stages
            # compile their smaller patterns separately on those builds.
            return None
    return pattern


def _combined_split_pattern(stages: list[Any]) -> str | None:
    """Recognize only the DeepSeek split sequence the native regex mirrors."""
    if len(stages) != len(_DEEPSEEK_SPLITS) + 1:
        return None
    last = stages[-1]
    if (
        last.get("type") != "ByteLevel"
        or last.get("use_regex", True)
        or last.get("add_prefix_space", False)
    ):
        return None
    for stage, pattern in zip(stages[:-1], _DEEPSEEK_SPLITS):
        raw = stage.get("pattern")
        if (
            stage.get("type") != "Split"
            or stage.get("behavior", "Isolated") != "Isolated"
            or stage.get("invert", False)
            or raw not in (
                {"Regex": pattern},
                {"Regex": pattern.replace(r"\r\n", "\r\n")},
            )
        ):
            return None
    from .engines._saved_text import _host_has_saved_categories

    return _deepseek_split_pattern(
        _pcre2_supports_class_intersection(), _host_has_saved_categories()
    )


_SPECIAL_TOKEN_FIELDS = (
    "bos_token",
    "eos_token",
    "unk_token",
    "sep_token",
    "pad_token",
    "cls_token",
    "mask_token",
)
_BERT_PAD_TOKEN = "[PAD]"


def _special_tokens(graph: dict[str, Any], config: dict[str, Any]) -> dict[str, int]:
    special: dict[str, int] = {}
    for entry in graph.get("added_tokens", []):
        if entry.get("special"):
            special[str(entry["content"])] = int(entry["id"])
    for field in _SPECIAL_TOKEN_FIELDS:
        content = _token_content(config.get(field))
        if isinstance(content, str) and content:
            token_id = config.get(f"{field}_id", -1)
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                token_id = -1
            special.setdefault(content, token_id)
    return {token: token_id for token, token_id in special.items() if token_id >= 0}


def _graph_extra_special_tokens(
    graph: dict[str, Any], config: dict[str, Any], *, only_undeclared: bool = False
) -> Iterable[tuple[str, Any]]:
    entries = config.get("extra_special_tokens")
    if isinstance(entries, dict):
        entries = tuple(entries.values())
    if not isinstance(entries, (list, tuple)) or not entries:
        return

    added_tokens = graph.get("added_tokens", ())
    configured = config.get("added_tokens_decoder")
    if isinstance(configured, dict):
        added_tokens = (*added_tokens, *configured.values())
    declared_special = {
        token: bool(entry.get("special"))
        for entry in added_tokens
        if isinstance(entry, dict) and isinstance(token := _token_content(entry), str)
    }
    for entry in entries:
        token = _token_content(entry)
        if not isinstance(token, str) or not token:
            continue
        if only_undeclared and token in declared_special:
            continue
        if declared_special.get(token, True):
            yield token, entry


class _ByteLevelPrefixEncoding(Encoding):
    """Apply standalone ByteLevel prefixing to each ordinary text segment."""

    def _encode_ordinary_range(
        self, text: str, start: int, end: int, output: list[int]
    ) -> None:
        if start < end and text[start] != " ":
            segment = " " + text[start:end]
            super()._encode_ordinary_range(segment, 0, len(segment), output)
        else:
            super()._encode_ordinary_range(text, start, end, output)

    def encode_ordinary_aligned(self, text: str) -> list[tuple[int, int, int, int]]:
        if isinstance(text, str) and text and text[0] != " ":
            raise NotImplementedError(
                "Tokenicer: aligned encoding does not insert a synthetic prefix space"
            )
        return super().encode_ordinary_aligned(text)

    def encode_ordinary_batch(
        self, text: list[str], *, threads: int | None = None
    ) -> list[list[int]]:
        prefixed = [" " + item if item and item[0] != " " else item for item in text]
        return super().encode_ordinary_batch(prefixed, threads=threads)


def _can_flatten_bpe_merges(
    declared: dict[bytes, tuple[bytes, bytes]], ranks: dict[bytes, int]
) -> bool:
    # Operations outside a token's byte interval can delay an internal merge,
    # but cannot alter its order. If a merge crosses the interval boundary,
    # the interval can no longer form a token because merges only join pieces.
    # Replay each result through the flattened rank table and verify its last
    # pair. This also validates the whole-piece shortcut for vocabulary hits.
    from .engines._kernels import _byte_pair_merge_small

    for result, (left, right) in declared.items():
        if left not in ranks or right not in ranks or len(result) > 256:
            return False
        if len(result) <= 2:
            continue
        if _byte_pair_merge_small(result, ranks, minimum_parts=2) != [
            ranks[left],
            ranks[right],
        ]:
            return False
    return True


def _complex_added_tokens(graph: dict[str, Any], *, before_normalization: bool) -> bool:
    # An empty ``Sequence`` normalizer is the identity; it cannot reorder the
    # raw/special matching passes the way a real normalizer can.
    normalizes = bool(_normalizer_chain(graph.get("normalizer")))
    return any(
        not token.get("special")
        or any(token.get(flag) for flag in ("lstrip", "rstrip", "single_word"))
        or (
            normalizes
            and "normalized" in token
            and bool(token["normalized"]) == before_normalization
        )
        for token in graph.get("added_tokens", [])
    )


def _bpe_added_tokens_complex(graph: dict[str, Any]) -> bool:
    """BPE can match ordinary added tokens natively unless they trim words."""
    normalizes = bool(_normalizer_chain(graph.get("normalizer")))
    for token in graph.get("added_tokens", []):
        if any(token.get(flag) for flag in ("lstrip", "rstrip", "single_word")):
            return True
        if normalizes and "normalized" in token:
            return True
    return False


def _added_tokens_map(graph: dict[str, Any]) -> dict[str, int]:
    """Every added token is matched literally before pre-tokenization."""
    added: dict[str, int] = {}
    for entry in graph.get("added_tokens", []):
        content = entry.get("content")
        token_id = entry.get("id")
        if isinstance(content, str) and content and type(token_id) is int:
            added[content] = token_id
    return added


def _load_serialized_content(
    graph: dict[str, Any], content: bytes | None = None
) -> _SerializedTokenizer:
    """Load a graph for a facade that applies padding and truncation per call."""
    return _load_serialized_graph(graph, content, apply_batch_defaults=False)


_unicode_load_lock = Lock()


def _reset_unicode_load_lock():
    global _unicode_load_lock
    _unicode_load_lock = Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_unicode_load_lock)


class _UnicodeContent:
    """Lazily load an exact Unicode pipeline for an eligible checkpoint."""

    def __init__(self, content: bytes | WordPieceProcessor):
        self._content = content
        self._backend = None

    def encode(self, text):
        if self._backend is None:
            with _unicode_load_lock:
                if self._backend is None:
                    if isinstance(self._content, WordPieceProcessor):
                        # The facade already owns this processor and pickle can
                        # reuse it to rebuild the derived Unicode backend.
                        backend = _load_wordpiece_backend(self._content)
                    else:
                        # Compatible lean pipelines need no legacy graph rewrite.
                        backend = _load_serialized_content({}, self._content)
                        backend._backend.post_processor = None
                        self._content = None
                    self._backend = backend
        try:
            return self._backend.encode(text, special_tokens=False)
        except (UnicodeEncodeError, TypeError):
            # Retain the lean path's behavior for Python strings with surrogates.
            return None

    def __getstate__(self):
        with _unicode_load_lock:
            if self._content is not None:
                return self._content
            return self._backend._backend.to_str().encode("utf-8")

    def __setstate__(self, state):
        self.__init__(state)


def _needs_saved_unicode(graph, backend):
    if getattr(backend, "_lean_splits", False):
        return False
    if isinstance(backend, WordPieceProcessor):
        return True
    if not isinstance(backend, Encoding):
        return False
    pre_tokenizer = graph.get("pre_tokenizer") or {}
    if pre_tokenizer.get("type") == "ByteLevel":
        return bool(pre_tokenizer.get("use_regex", True))
    split = _find_pre_tokenizer(pre_tokenizer, "Split") or {}
    regex = (split.get("pattern") or {}).get("Regex", "")
    return any(
        category in regex
        for category in (r"\p", r"\P", r"\w", r"\W", r"\d", r"\D", r"\s", r"\S")
    )


def _bpe_requires_serialized(
    graph: dict[str, Any], model: dict[str, Any], split: dict[str, Any] | None
) -> bool:
    pre = graph.get("pre_tokenizer") or {}
    decoder = graph.get("decoder") or {}
    combined: str | None = None
    if pre.get("type") == "Sequence":
        stages = _pre_tokenizer_stages(pre)
        if _qwen_bytelevel_split(stages) is not None:
            return True
        combined = _combined_split_pattern(stages)
        if combined is None:
            stages = pre.get("pretokenizers", [])
            if (
                len(stages) != 2
                or stages[0] is not split
                or stages[1].get("type") != "ByteLevel"
                or stages[1].get("use_regex", True)
                or stages[1].get("add_prefix_space", False)
            ):
                return True
    elif pre.get("type") not in ("ByteLevel", "Split"):
        return True
    vocab = model.get("vocab") or {}
    if pre.get("type") == "Split":
        if any(not token.isascii() for token in vocab):
            return True
    elif any(char not in vocab for char in _BYTE_ENCODER.values()):
        return True

    if decoder.get("type") == "ByteLevel" and any(
        entry.get("special")
        and isinstance(piece := entry.get("content"), str)
        and not piece.isascii()
        and all(char in _BYTE_DECODER for char in piece)
        for entry in graph.get("added_tokens", [])
    ):
        # ByteLevel decodes even special pieces through its byte alphabet.
        return True

    split_pattern = (split or {}).get("pattern") or {}
    regex = combined if combined is not None else split_pattern.get("Regex")
    if (
        isinstance(regex, str)
        and regex not in _FULL_COVERAGE_SPLITS
        and pcre.search(r"\(\?[imsx-]*i", regex)
    ):
        # The saved engine can fold one Unicode character to several.
        return True

    normalizers = _normalizer_chain(graph.get("normalizer"))
    if "version" in graph:
        special_normalization_modes = {
            bool(entry.get("normalized"))
            for entry in graph.get("added_tokens", [])
            if entry.get("special")
        }
        if combined is None and True in special_normalization_modes and (
            normalizers or False in special_normalization_modes
        ):
            # The saved matcher runs the raw pass before normalizing and
            # matching the remaining text, even without a normalizer.
            return True

        if combined is None and isinstance(regex, str) and (
            "$" in regex
            or "^" in regex.replace("[^", "[")
            or pcre.search(r"\\[hHvV]|\(\?[isx-]*m", regex)
            or (regex != _GPT2_PATTERN and _saved_split_can_match_empty(regex))
        ):
            # Preserve the saved graph's regex dialect and empty-match advancement.
            return True

        for step in normalizers:
            if step.get("type") == "Replace":
                pattern = step.get("pattern") or {}
                if "Regex" in pattern or pattern.get("String") == "":
                    # The saved engine owns regex dialect and zero-width replacement.
                    return True

    return (
        model.get("unk_token") is not None
        or model.get("byte_fallback", False)
        or model.get("ignore_merges", False)
        or model.get("dropout")
        or model.get("continuing_subword_prefix")
        or model.get("end_of_word_suffix")
        or ("decoder" in graph and decoder.get("type") != "ByteLevel")
        or any(
            step.get("type")
            in {
                "NFC",
                "NFD",
                "NFKC",
                "NFKD",
                "Lowercase",
                "BertNormalizer",
                "Precompiled",
                "ByteLevel",
                "Nmt",
                "StripAccents",
            }
            for step in normalizers
        )
        or (
            split is not None
            and (
                split.get("behavior", "Isolated") not in ("Isolated", "Removed")
                or split.get("invert", False)
                or (split.get("pattern") or {}).get("String") == ""
            )
        )
    )


def _flatten_bpe_vocabulary(
    vocab, merges, added_ids=(), *, validate_saved_merges=False, native_splits=None
):
    token_ids: dict[bytes, int] = {}
    vocabulary_bytes: dict[str, bytes] = {}
    merge_ranks: dict[bytes, int] = {}
    priority = 0
    for token, token_id in vocab.items():
        token_id = int(token_id)
        if token_id in added_ids:
            # The saved decoder gives the added piece precedence over the model.
            return None
        raw = _token_bytes(token)
        vocabulary_bytes[token] = raw
        token_ids.setdefault(raw, token_id)
        if len(raw) == 1:
            merge_ranks.setdefault(raw, priority)
            priority += 1
    if len(token_ids) != len(vocab):
        # Distinct saved pieces with the same decoded bytes still have distinct IDs.
        return None

    if native_splits is not None:
        # Only the ranked portion of the native table has declared splits.
        native_splits.extend(bytes(len(merge_ranks)))
    declared: dict[bytes, tuple[bytes, bytes]] = {}
    requires_pairs = False
    for index, merge in enumerate(merges):
        if validate_saved_merges and not isinstance(merge, (list, tuple, str)):
            return None
        parts = (
            merge
            if isinstance(merge, list)
            or (validate_saved_merges and isinstance(merge, tuple))
            else str(merge).split(" ")
        )
        if len(parts) != 2:
            if validate_saved_merges:
                return None
            continue
        first, second = parts
        left = vocabulary_bytes.get(first) if isinstance(first, str) else None
        right = vocabulary_bytes.get(second) if isinstance(second, str) else None
        missing_part = left is None or right is None
        saved_piece = None
        if validate_saved_merges:
            saved_piece = None if missing_part else vocabulary_bytes.get(first + second)
            if saved_piece is None:
                # Fall back to the saved interpreter for its validation error.
                return None
        if missing_part:
            left, right = _token_bytes(first), _token_bytes(second)
        merged = left + right
        if merged == saved_piece:
            merged = saved_piece
        # A merge without a result in the vocabulary cannot emit that token.
        if merged not in token_ids:
            continue
        if native_splits is not None:
            if len(merged) > 256 or merged in merge_ranks:
                return None
            native_splits.append(len(left))
            merge_ranks[merged] = 256 + index
            continue
        requires_pairs |= merged in declared or missing_part
        declared[merged] = left, right
        merge_ranks.setdefault(merged, 256 + index)
    del vocabulary_bytes
    if native_splits is None and (
        requires_pairs or not _can_flatten_bpe_merges(declared, merge_ranks)
    ):
        return None
    return merge_ranks, token_ids


def _bpe_encoding(
    graph: dict[str, Any],
    config: dict[str, Any],
    name: str,
    runtime: RuntimeConfig,
    content: bytes | None = None,
) -> Encoding | _SerializedTokenizer:
    model = graph.get("model") or {}
    vocab: dict[str, int] = model.get("vocab") or {}
    merges = model.get("merges") or []
    pre_tokenizer = graph.get("pre_tokenizer")
    if _find_pre_tokenizer(pre_tokenizer, "Digits") is not None:
        # Digits changes the text spans seen by each following stage.
        return _load_serialized_content(graph, content)
    pattern = _pre_tokenizer_pattern(pre_tokenizer)
    if pattern is None:
        raise ValueError(
            "Tokenicer: tokenizer.json has no usable pre-tokenizer pattern"
        )
    split = _find_pre_tokenizer(pre_tokenizer, "Split")
    split_mode = "none"
    combined_split = pre_tokenizer.get("type") == "Sequence" and (
        _combined_split_pattern(_pre_tokenizer_stages(pre_tokenizer)) is not None
    )
    if combined_split:
        split_mode = "isolated"
    elif (
        split is not None
        and _pre_tokenizer_pattern(split) == pattern
        and not split.get("invert", False)
    ):
        split_mode = (
            "isolated" if split.get("behavior", "Isolated") != "Removed" else "removed"
        )

    added_tokens = _added_tokens_map(graph)
    added_ids = {
        token_id
        for content, token_id in added_tokens.items()
        if vocab.get(content) != token_id
    }
    tables = _flatten_bpe_vocabulary(vocab, merges, added_ids)
    if tables is None:
        return _load_serialized_content(graph, content)
    merge_ranks, token_ids = tables

    encoding_class = Encoding
    if pre_tokenizer.get("type") == "ByteLevel" and pre_tokenizer.get("add_prefix_space"):
        encoding_class = _ByteLevelPrefixEncoding

    matched_specials = dict(_special_tokens(graph, config))
    matched_specials.update(added_tokens)
    encoding = encoding_class(
        name,
        pat_str=pattern,
        mergeable_ranks=merge_ranks,
        token_ids=token_ids,
        special_tokens=matched_specials,
        runtime=runtime,
        split_mode=split_mode,
        full_coverage_override=True if combined_split else None,
    )
    if combined_split:
        encoding._lean_splits = True
    return encoding


def _has_legacy_metaspace_pipeline(graph: dict[str, Any]) -> bool:
    return (
        graph.get("pre_tokenizer") is None
        and graph.get("decoder") is None
        and _normalizer_chain(graph.get("normalizer"))
        == [
            {"type": "Prepend", "prepend": "▁"},
            {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        ]
    )


def _sentencepiece_bpe_encoding(
    graph: dict[str, Any],
    config: dict[str, Any],
    runtime: RuntimeConfig,
) -> SentencePieceProcessor:
    """Rebuild a SentencePiece BPE model from a ``tokenizer.json`` graph.

    Some checkpoints ship only ``tokenizer.json`` for a SentencePiece BPE
    vocabulary (no ``tokenizer.model``).  The pieces, merge order, and byte
    fallback are all present in the graph, so they can be projected onto the
    SentencePiece protobuf the engine already reads.
    """
    model = graph.get("model") or {}
    vocab: dict[str, int] = {
        str(token): int(index) for token, index in (model.get("vocab") or {}).items()
    }
    if not vocab:
        raise ValueError(
            "Tokenicer: SentencePiece BPE tokenizer.json has no vocabulary"
        )
    merges = model.get("merges") or []
    merge_rank: dict[str, int] = {}
    for index, merge in enumerate(merges):
        parts = merge if isinstance(merge, list) else str(merge).split(" ")
        if len(parts) == 2:
            merge_rank.setdefault(str(parts[0]) + str(parts[1]), index)

    max_id = max(vocab.values())
    tokens: list[str | None] = [None] * (max_id + 1)
    for token, token_id in vocab.items():
        tokens[token_id] = token
    for index, token in enumerate(tokens):
        if token is None:
            tokens[index] = f"<unused_{index}>"

    proto = ModelProto()
    trainer = proto.trainer_spec
    trainer.model_type = 2  # BPE
    trainer.byte_fallback = bool(model.get("byte_fallback"))
    unk_token = str(model.get("unk_token") or "<unk>")
    trainer.unk_id = vocab.get(unk_token, 0)
    trainer.unk_surface = "\u2047"

    special = _special_tokens(graph, config)
    special_ids = set(special.values())
    byte_fallback = bool(model.get("byte_fallback"))
    last_rank = len(merges) + 1
    for token_id, token in enumerate(tokens):
        piece = proto.pieces.add()
        piece.piece = token
        if (
            byte_fallback
            and len(token) == 6
            and token.startswith("<0x")
            and token.endswith(">")
        ):
            piece.type = 6  # BYTE
            piece.score = 0.0
        elif token_id in special_ids:
            piece.type = 3  # CONTROL
            piece.score = 0.0
        else:
            piece.type = 1  # NORMAL
            piece.score = -float(merge_rank.get(token, last_rank))

    normalizer = graph.get("normalizer") or {}
    normalizers = (
        normalizer.get("normalizers", [])
        if normalizer.get("type") == "Sequence"
        else [normalizer]
    )
    prepend = any(
        step.get("type") == "Prepend" and str(step.get("prepend", "")) == "\u2581"
        for step in normalizers
        if isinstance(step, dict)
    )
    pre_tokenizer = graph.get("pre_tokenizer") or {}
    metaspace = pre_tokenizer
    if isinstance(pre_tokenizer, dict) and pre_tokenizer.get("type") == "Sequence":
        for child in pre_tokenizer.get("pretokenizers", []):
            if isinstance(child, dict) and child.get("type") == "Metaspace":
                metaspace = child
                break
    if isinstance(metaspace, dict) and metaspace.get("type") == "Metaspace":
        prepend = prepend or metaspace.get("prepend_scheme", "always") == "always"

    spec = proto.normalizer_spec
    spec.escape_whitespaces = True
    spec.add_dummy_prefix = prepend
    spec.remove_extra_whitespaces = False
    return SentencePieceProcessor(
        model_proto=proto.SerializeToString(), runtime=runtime
    )


@dataclass(frozen=True)
class _TokenPostProcessor:
    steps: tuple[tuple[int, ...] | None, ...]

    def __call__(self, ids: list[int]) -> list[int]:
        output: list[int] = []
        for step in self.steps:
            output.extend(ids if step is None else step)
        return output

    def content_only(self, ids: list[int]) -> list[int]:
        copies = self.steps.count(None)
        return ids if copies == 1 else ids * copies


def _template_post_processor(node: dict[str, Any], vocab: dict[str, int]):
    single = node.get("single")
    if not isinstance(single, list):
        return None
    special_tokens = node.get("special_tokens")
    if not isinstance(special_tokens, dict):
        special_tokens = {}

    steps: list[tuple[int, ...] | None] = []
    for entry in single:
        if not isinstance(entry, dict):
            continue
        if "SpecialToken" in entry:
            value = entry["SpecialToken"].get("id")
            if isinstance(value, int):
                steps.append((value,))
            elif isinstance(value, str):
                descriptor = special_tokens.get(value)
                if isinstance(descriptor, dict) and isinstance(
                    token_ids := descriptor.get("ids"), list
                ):
                    if any(
                        type(token_id) is not int or token_id < 0
                        for token_id in token_ids
                    ):
                        raise ValueError(
                            "Tokenicer: template special token IDs must be nonnegative integers"
                        )
                    steps.append(tuple(token_ids))
                elif value in vocab:
                    steps.append((vocab[value],))
        elif "Sequence" in entry:
            steps.append(None)

    return _TokenPostProcessor(tuple(steps))


def _json_vocab(graph: dict[str, Any]) -> dict[str, int]:
    model = graph.get("model") or {}
    vocab = model.get("vocab")
    if isinstance(vocab, dict):
        return {str(token): int(index) for token, index in vocab.items()}
    if isinstance(vocab, list):
        output: dict[str, int] = {}
        for index, entry in enumerate(vocab):
            if isinstance(entry, (list, tuple)) and entry:
                output.setdefault(str(entry[0]), index)
        return output
    return {}


def _post_processor(graph: dict[str, Any], vocab: dict[str, int] | None = None):
    vocab = vocab or _json_vocab(graph)
    node = graph.get("post_processor")
    if not isinstance(node, dict):
        return None
    kind = node.get("type")
    if kind == "TemplateProcessing":
        return _template_post_processor(node, vocab)
    if kind in ("BertProcessing", "RobertaProcessing"):
        cls = node.get("cls")
        sep = node.get("sep")
        prefix = (int(cls[1]),) if isinstance(cls, (list, tuple)) and len(cls) == 2 else ()
        suffix = (int(sep[1]),) if isinstance(sep, (list, tuple)) and len(sep) == 2 else ()
        return _TokenPostProcessor((prefix, None, suffix))
    return None


class _RemappedSentencePiece:
    """Map a SentencePiece model's ids onto a tokenizer.json vocabulary."""

    def __init__(self, backend, vocab: dict[str, int]):
        self.backend = backend
        self.to_json: dict[int, int] = {}
        self.to_sp: dict[int, int] = {}
        piece_to_id = getattr(getattr(backend, "_model", None), "vocab", None)
        piece_to_id = getattr(piece_to_id, "piece_to_id", {})
        for token, json_id in vocab.items():
            sp_id = piece_to_id.get(token)
            if sp_id is not None:
                self.to_json[int(sp_id)] = int(json_id)
                self.to_sp[int(json_id)] = int(sp_id)
    def encode(self, text: str, **kwargs) -> list[int]:
        return [
            self.to_json.get(int(i), int(i))
            for i in self.backend.encode(text, **kwargs)
        ]

    def decode(self, ids, **kwargs) -> str:
        mapped = [self.to_sp.get(int(i), -1) for i in ids]
        return self.backend.decode(mapped, **kwargs)

    def encode_batch(self, texts, *, threads: int) -> list[list[int]]:
        return [
            [self.to_json.get(i, i) for i in row]
            for row in self.backend.encode(texts, threads=threads)
        ]


def _wordpiece_encoding(
    graph: dict[str, Any],
    config: dict[str, Any],
    name: str,
    content: bytes | None = None,
) -> WordPieceProcessor | _SerializedTokenizer:
    model = graph.get("model") or {}
    normalizer = graph.get("normalizer") or {}
    pre_tokenizer = graph.get("pre_tokenizer") or {}
    decoder = graph.get("decoder") or {}
    prefix = str(model.get("continuing_subword_prefix", "##"))
    if (
        (normalizer and normalizer.get("type") != "BertNormalizer")
        or pre_tokenizer.get("type") != "BertPreTokenizer"
        or decoder.get("type") != "WordPiece"
        or decoder.get("prefix", "##") != prefix
        or _complex_added_tokens(graph, before_normalization=True)
    ):
        return _load_serialized_content(graph, content)
    vocab = {
        str(token): int(index) for token, index in (model.get("vocab") or {}).items()
    }
    if not vocab:
        raise ValueError("Tokenicer: WordPiece tokenizer.json has no vocabulary")
    bert_defaults = bool(normalizer)
    special = _special_tokens(graph, config)
    return _CheckpointWordPieceProcessor(
        vocab,
        unk_token=str(model.get("unk_token", "[UNK]")),
        continuing_subword_prefix=prefix,
        max_input_chars_per_word=int(model.get("max_input_chars_per_word", 100)),
        lowercase=bool(normalizer.get("lowercase", bert_defaults)),
        strip_accents=normalizer.get("strip_accents"),
        clean_text=bool(normalizer.get("clean_text", bert_defaults)),
        handle_chinese_chars=bool(
            normalizer.get("handle_chinese_chars", bert_defaults)
        ),
        special_tokens=special,
        post_processor=_post_processor(graph, vocab),
        cleanup=bool(decoder.get("cleanup", True)),
    )


def _read_legacy_wordpiece_metadata(vocab_path: Path, config: dict[str, Any]) -> None:
    special_map = vocab_path.with_name("special_tokens_map.json")
    legacy_roles = (
        _parse_json_object(special_map.read_bytes(), special_map)
        if special_map.is_file()
        else {}
    )
    config.update(
        (field, legacy_roles[field])
        for field in _SPECIAL_TOKEN_FIELDS
        if field in legacy_roles
    )
    extra = legacy_roles.get("additional_special_tokens")
    if isinstance(extra, list):
        existing = config.get("additional_special_tokens")
        config["additional_special_tokens"] = (
            [*existing, *extra] if isinstance(existing, list) else extra
        )
    added_path = vocab_path.with_name("added_tokens.json")
    if not added_path.is_file():
        return

    descriptors = [config.get(field) for field in _SPECIAL_TOKEN_FIELDS]
    for metadata in (config, legacy_roles):
        for field in ("extra_special_tokens", "additional_special_tokens"):
            entries = metadata.get(field)
            if isinstance(entries, dict):
                entries = list(entries.values())
            if isinstance(entries, list):
                descriptors.extend(entries)
    special: dict[str, dict[str, Any]] = {}
    for entry in descriptors:
        if isinstance(token := _token_content(entry), str):
            if isinstance(entry, dict):
                special[token] = entry
            else:
                special.setdefault(token, {})
    legacy_added = _parse_json_object(added_path.read_bytes(), added_path)
    declarations: dict[str, dict[str, Any]] = {}
    for token, token_id in legacy_added.items():
        if not token or type(token_id) is not int or token_id < 0:
            raise ValueError(f"Tokenicer: invalid added token or ID in {added_path}")
        key = str(token_id)
        if key in declarations:
            raise ValueError(
                f"Tokenicer: duplicate added token ID {key} in {added_path}"
            )
        declarations[key] = special.get(token, {}) | {
            "content": token,
            "special": token in special,
        }
    config["added_tokens_decoder"] = declarations


def _wordpiece_added_declarations(config: dict[str, Any]):
    declarations = config.get("added_tokens_decoder")
    if not isinstance(declarations, dict):
        return
    for declared_id, entry in declarations.items():
        if not isinstance(entry, dict) or not isinstance(
            token := entry.get("content"), str
        ):
            continue
        if token and declared_id.isascii() and declared_id.isdecimal():
            yield int(declared_id), token, entry


def _wordpiece_from_vocab(
    vocab_path: Path,
    config: dict[str, Any],
) -> tuple[WordPieceProcessor | _SerializedTokenizer, int | None, dict[str, str]]:
    if "added_tokens_decoder" not in config:
        _read_legacy_wordpiece_metadata(vocab_path, config)
    with vocab_path.open(encoding="utf-8", newline="\n") as rows:
        vocab = {line.rstrip(_STRIP_SPACE): index for index, line in enumerate(rows)}

    defaults = {
        "unk_token": "[UNK]",
        "cls_token": "[CLS]",
        "sep_token": "[SEP]",
        "pad_token": _BERT_PAD_TOKEN,
        "mask_token": "[MASK]",
    }
    role_config = config.copy()
    explicit_ids = {}
    for field in _SPECIAL_TOKEN_FIELDS:
        token_id = config.get(f"{field}_id")
        if type(token_id) is not int or token_id < 0:
            token_id = _token_content(config.get(field))
        if type(token_id) is int and token_id >= 0:
            explicit_ids[field] = token_id
    if explicit_ids:
        requested_ids = set(explicit_ids.values())
        names_by_id = {
            token_id: token
            for token, token_id in vocab.items()
            if token_id in requested_ids
        }
        unresolved_ids = requested_ids - names_by_id.keys()
        if unresolved_ids:
            names_by_id.update(
                (token_id, token)
                for token_id, token, _ in _wordpiece_added_declarations(config)
                if token_id in unresolved_ids
            )
        for field, token_id in explicit_ids.items():
            if token_id in names_by_id:
                role_config[field] = names_by_id[token_id]
                role_config[f"{field}_id"] = token_id
    names = {
        field: _token_content(role_config.get(field)) or defaults.get(field)
        for field in _SPECIAL_TOKEN_FIELDS
    }
    special = _special_tokens({}, role_config)
    for token in names.values():
        if isinstance(token, str) and token in vocab:
            special.setdefault(token, vocab[token])

    added_tokens = {}

    def add_token(token, token_id, entry, *, is_special):
        added_tokens[token] = {
            "id": token_id,
            "content": token,
            "special": is_special,
            "normalized": entry.get("normalized", not is_special),
            "single_word": entry.get("single_word", False),
            "lstrip": entry.get("lstrip", False),
            "rstrip": entry.get("rstrip", False),
        }
        if is_special:
            special.setdefault(token, token_id)

    for token_id, token, entry in _wordpiece_added_declarations(config):
        vocab_id = vocab.get(token)
        if vocab_id is not None and vocab_id != token_id:
            raise ValueError(
                f"Tokenicer: added token {token!r} does not occupy ID {token_id}"
            )
        add_token(token, token_id, entry, is_special=entry.get("special") is True)

    # An ID-specific declaration owns the flags when both forms name a token.
    for field in _SPECIAL_TOKEN_FIELDS:
        entry = config.get(field)
        if (
            isinstance(entry, dict)
            and isinstance(token := entry.get("content"), str)
            and token
            and token == names[field]
            and token not in added_tokens
            and (token_id := vocab.get(token)) is not None
        ):
            if special[token] != token_id:
                raise ValueError(
                    f"Tokenicer: added token {token!r} does not occupy ID {special[token]}"
                )
            add_token(token, token_id, entry, is_special=True)

    extras = config.get("extra_special_tokens")
    if isinstance(extras, dict):
        extras = list(extras.values())
    for entries in (config.get("additional_special_tokens"), extras):
        if not isinstance(entries, list):
            continue
        for entry in entries:
            token = _token_content(entry)
            if (
                isinstance(token, str)
                and token
                and token not in added_tokens
                and (token_id := vocab.get(token)) is not None
            ):
                if isinstance(entry, dict):
                    add_token(token, token_id, entry, is_special=True)
                else:
                    special.setdefault(token, token_id)

    needs_serialized = any(
        not descriptor["special"]
        or token not in vocab
        or any(
            descriptor[flag]
            for flag in ("normalized", "single_word", "lstrip", "rstrip")
        )
        for token, descriptor in added_tokens.items()
    )

    cls, sep = names["cls_token"], names["sep_token"]
    boundaries = None
    if (
        isinstance(cls, str)
        and isinstance(sep, str)
        and cls in special
        and sep in special
    ):
        boundaries = {
            "type": "BertProcessing",
            "cls": (cls, special[cls]),
            "sep": (sep, special[sep]),
        }
    processor_class = (
        WordPieceProcessor if needs_serialized else _CheckpointWordPieceProcessor
    )
    processor = processor_class(
        vocab,
        unk_token=str(names["unk_token"]),
        continuing_subword_prefix=str(config.get("continuing_subword_prefix") or "##"),
        lowercase=bool(config.get("do_lower_case", True)),
        strip_accents=config.get("strip_accents"),
        handle_chinese_chars=bool(config.get("tokenize_chinese_chars", True)),
        special_tokens=special,
        post_processor=_post_processor({"post_processor": boundaries}, vocab),
    )
    pad_id = special.get(_BERT_PAD_TOKEN)
    roles = {
        field: token
        for field, token in (("cls_token", cls), ("sep_token", sep))
        if isinstance(token, str) and token in special
    }
    if needs_serialized:
        backend = _load_wordpiece_backend(
            processor, added_tokens=added_tokens, post_processor=boundaries
        )
        return backend, pad_id, roles
    return processor, pad_id, roles


def _token_content(value: Any) -> Any:
    return value.get("content") if isinstance(value, dict) else value


class LeanTokenizer:
    """A small tokenizer facade backed by Tokenicer's engines."""

    _graph_pad_multiple = 1
    _graph_padding_length: int | None = None
    _graph_truncate_second_only = False
    _graph_truncation_length: int | None = None
    _inferred_chat_roles: dict[str, str] | None = None
    _serialized_wide_special_ids: frozenset[int] | None = None
    _serialized_decode_skip_bits: bytes | None | Literal[False] = False
    _skip_unknown_bpe_ids = False
    _missing_symbol_content: _UnicodeContent | None = None

    def __init__(
        self,
        backend,
        config: dict[str, Any],
        normalizer: Any = None,
        runtime: RuntimeConfig = RuntimeConfig(),
        post_processor=None,
        special_ids: Iterable[int] | None = None,
    ):
        self._backend = backend
        self.config = config
        self._checkpoint_dir = Path(".")
        self._normalizer = normalizer
        self._unicode_content = None
        self._post_processor = (
            backend._post_processor
            if isinstance(backend, WordPieceProcessor)
            else post_processor
        )
        self._serialized_post_processor = False
        self._special_ids = set(special_ids or ())
        self.runtime = runtime
        self._bos = self._token_id("bos_token")
        self._eos = self._token_id("eos_token")
        if isinstance(backend, SentencePieceProcessor):
            if self._bos is None and _token_content(config.get("bos_token")) is None:
                bos_id = backend.bos_id()
                if bos_id >= 0:
                    self._bos = bos_id
            if self._eos is None and _token_content(config.get("eos_token")) is None:
                eos_id = backend.eos_id()
                if eos_id >= 0:
                    self._eos = eos_id
        self._pad = self._token_id("pad_token")
        self._special_ids.update(
            token_id
            for field in _SPECIAL_TOKEN_FIELDS
            if (token_id := self._token_id(field)) is not None
        )
        additional = config.get("additional_special_tokens")
        if isinstance(additional, (list, tuple)):
            for entry in additional:
                token = _token_content(entry)
                if (
                    isinstance(token, str)
                    and (token_id := self._lookup_token_id(token)) is not None
                ):
                    self._special_ids.add(token_id)
        self._graph_pad_id = 0
        self._graph_padding_side = "right"
        self._graph_truncation_side = "right"
        self._add_bos = bool(config.get("add_bos_token", False))
        self._add_eos = bool(config.get("add_eos_token", False))
        self._special = set(getattr(backend, "special_tokens_set", set()))

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_checkpoint_dir"] = os.fspath(self._checkpoint_dir)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._checkpoint_dir = Path(state.get("_checkpoint_dir", "."))

    def _token_id(self, field: str) -> int | None:
        token_id = self.config.get(f"{field}_id")
        if type(token_id) is int and token_id >= 0:
            return token_id
        token = _token_content(self.config.get(field))
        if type(token) is int and token >= 0:
            return token
        return self._lookup_token_id(token) if isinstance(token, str) else None

    def _add_graph_extra_special_ids(self, graph: dict[str, Any]) -> None:
        for token, _entry in _graph_extra_special_tokens(graph, self.config):
            if (token_id := self._lookup_token_id(token)) is not None:
                self._special_ids.add(token_id)

    def _lookup_token_id(self, token: str) -> int | None:
        if not token:
            return None

        backend = self._backend
        if isinstance(backend, (_SerializedTokenizer, _CtrlBPE)):
            return backend._token_to_id(token)
        if isinstance(backend, WordPieceProcessor):
            return backend.special_tokens.get(token, backend.vocab.get(token))
        if isinstance(backend, Encoding):
            if token in backend._special_tokens:
                return backend._special_tokens[token]
            checkpoint_vocab = getattr(backend, "_checkpoint_vocab", None)
            if checkpoint_vocab is not None:
                return checkpoint_vocab.get(token)
            try:
                return backend.encode_single_token(_token_bytes(token))
            except KeyError:
                return None
        remapped = isinstance(backend, _RemappedSentencePiece)
        processor = backend.backend if remapped else backend
        if isinstance(processor, SentencePieceProcessor):
            token_id = processor.piece_to_id(token)
            if processor.id_to_piece(token_id) == token:
                return backend.to_json.get(token_id, token_id) if remapped else token_id
        return None

    def _normalize(self, text: str) -> str:
        return _apply_normalizer(text, self._normalizer) if self._normalizer else text

    def _encode_ordinary(self, text: str) -> list[int]:
        if hasattr(self._backend, "encode_ordinary"):
            return self._backend.encode_ordinary(text)
        return self._backend.encode(text)

    def _encode_content(self, text: str) -> list[int]:
        backend = self._backend
        if (
            type(backend) is _SerializedTokenizer
            and backend._direct_ids
            and self._normalizer is None
            and self._unicode_content is None
        ):
            return backend._backend._content(text)
        normalized = self._normalize(text)
        saved_content = self._unicode_content
        if saved_content is not None and not normalized.isascii():
            ids = saved_content.encode(text)
            if ids is not None:
                return ids
        if isinstance(backend, _SerializedTokenizer):
            return backend.encode(normalized, special_tokens=False)
        if isinstance(backend, WordPieceProcessor):
            return backend.encode(
                normalized, allowed_special=self._special, special_tokens=False
            )
        if hasattr(backend, "special_tokens_set"):
            try:
                return backend.encode(normalized, allowed_special=self._special)
            except KeyError:
                retry = self._missing_symbol_content
                if saved_content is not None and normalized.isascii():
                    retry = saved_content
                if retry is not None:
                    # The saved BPE can skip unknown symbols and merge across them.
                    ids = retry.encode(text)
                    if ids is not None:
                        return ids
                raise
        return self._encode_ordinary(normalized)

    def _encode_content_batch(self, texts: list[str]) -> list[list[int]]:
        backend = self._backend
        threads = self.runtime.threads
        if (
            isinstance(backend, _SerializedTokenizer)
            and self._normalizer is None
            and self._unicode_content is None
        ):
            return backend._encode_batch(texts, special_tokens=False, threads=threads)
        if (
            isinstance(backend, Encoding)
            and not self._special
            and (
                len(texts) > 1
                or (texts and backend._can_use_segmented_batch(texts[0], threads))
            )
        ):
            normalized = [self._normalize(text) for text in texts]
            if self._unicode_content is None or all(
                text.isascii() for text in normalized
            ):
                try:
                    return backend.encode_ordinary_batch(normalized, threads=threads)
                except KeyError:
                    if (
                        self._unicode_content is None
                        and self._missing_symbol_content is None
                    ):
                        raise
                    # Retry by row so only missing symbols use the saved graph.
        if len(texts) > 1:
            if isinstance(backend, SentencePieceProcessor):
                return backend.encode(
                    [self._normalize(text) for text in texts], threads=threads
                )
            if isinstance(backend, _RemappedSentencePiece):
                return backend.encode_batch(
                    [self._normalize(text) for text in texts], threads=threads
                )
        return [self._encode_content(text) for text in texts]

    def _add_boundary_tokens(self, ids: list[int]) -> list[int]:
        if self._post_processor is not None:
            return self._post_processor(ids)
        if isinstance(self._backend, WordPieceProcessor):
            return ids
        if self._add_bos and self._bos is not None:
            ids = [self._bos] + ids
        if self._add_eos and self._eos is not None:
            ids = ids + [self._eos]
        return ids

    def encode(self, text: str, *, special_tokens: bool = True) -> list[int]:
        if self._serialized_post_processor:
            return self._backend.encode(text, special_tokens=special_tokens)
        ids = self._encode_content(text)
        if special_tokens:
            if (
                self._post_processor is None
                and not self._add_bos
                and not self._add_eos
                and type(self) is LeanTokenizer
            ):
                return ids
            return self._add_boundary_tokens(ids)
        if self._post_processor is not None:
            return self._post_processor.content_only(ids)
        return ids

    def _content_limit(self, max_length: int) -> int:
        special_count = len(self._add_boundary_tokens([]))
        if max_length < special_count:
            raise ValueError("max_length must fit the tokenizer's special tokens")
        # A template can insert the input sequence more than once.
        sequence_count = len(self._add_boundary_tokens([0])) - special_count
        return (max_length - special_count) // max(sequence_count, 1)

    def _decode_special_ids(self) -> set[int]:
        return self._special_ids | {
            value for value in (self._bos, self._eos, self._pad) if value is not None
        }

    def decode(
        self, ids: Sequence[int] | Iterator[int], *, skip_special_tokens: bool = False
    ) -> str:
        backend = self._backend
        # After the first wide-ID check, ordinary rows can go straight to
        # the graph. Subclasses retain their own decode dispatch.
        if skip_special_tokens is False and type(backend) is _SerializedTokenizer:
            wide = self._serialized_wide_special_ids
            if wide is not None and not wide:
                graph = backend._backend
                compact = graph._compact_decode
                if compact is not None and (type(ids) is list or type(ids) is tuple):
                    decoded = compact(ids)
                    if decoded is not None:
                        return decoded
                    return graph._decode_compact_miss(ids)
                return graph.decode(ids, skip_special_tokens=False)
        if skip_special_tokens is True and isinstance(backend, _SerializedTokenizer):
            skip_bits = self._serialized_decode_skip_bits
            if skip_bits is False:
                skip_bits = backend._extra_decode_skip_bits(self._decode_special_ids())
                self._serialized_decode_skip_bits = skip_bits
            if skip_bits is not None:
                if (
                    type(backend) is _SerializedTokenizer
                    and (type(ids) is list or type(ids) is tuple)
                    and (decoder := backend._backend._compact_filtered_decode) is not None
                ):
                    decoded = decoder(ids, skip_bits, False)
                else:
                    decoded = backend._try_decode_filtered(ids, skip_bits)
                if decoded is not None:
                    return decoded
        if skip_special_tokens:
            special = self._decode_special_ids()
            ids = [token for token in map(operator.index, ids) if token not in special]
        if isinstance(backend, _SerializedTokenizer):
            if not skip_special_tokens:
                wide_special_ids = self._serialized_wide_special_ids
                if wide_special_ids is None:
                    # The saved decoder skips absent IDs. Wider virtual IDs
                    # must be skipped before it converts the row to uint32.
                    wide_special_ids = frozenset(
                        token_id
                        for token_id in self._special_ids
                        if token_id > 0xFFFFFFFF
                    )
                    self._serialized_wide_special_ids = wide_special_ids
                if wide_special_ids:
                    ids = [
                        token
                        for token in map(operator.index, ids)
                        if token not in wide_special_ids
                    ]
            return backend.decode(ids, skip_special_tokens=skip_special_tokens)
        if not self._skip_unknown_bpe_ids:
            if isinstance(backend, SentencePieceProcessor) and isinstance(
                ids, Iterator
            ):
                ids = tuple(ids)
            return backend.decode(ids)
        if type(ids) not in (list, tuple):
            ids = tuple(ids)
        try:
            return backend.decode(ids)
        except KeyError:
            # The saved decoder skips unmapped IDs. Keep invalid IDs for the
            # existing range validation and decode the retained bytes together.
            known_ids = backend._decoder
            retained_ids = [
                token_id
                for token_id in map(operator.index, ids)
                if token_id in known_ids or not 0 <= token_id <= 0xFFFFFFFF
            ]
            return backend.decode(retained_ids)

    def __call__(
        self,
        texts: str | Sequence[str],
        *,
        padding: bool | str = False,
        truncation: bool = False,
        max_length: int | None = None,
        return_tensors: str | None = None,
    ) -> dict[str, Any]:
        if return_tensors not in (None, "np"):
            raise ValueError("return_tensors must be None or 'np'")
        if padding not in (False, True, "longest", "max_length", "do_not_pad"):
            raise ValueError(
                "padding must be a bool, 'longest', 'max_length', or 'do_not_pad'"
            )
        if max_length is not None:
            try:
                max_length = operator.index(max_length)
            except TypeError as exc:
                raise TypeError("max_length must be an integer") from exc
            if max_length < 0:
                raise ValueError("max_length must be nonnegative")
        batch = [texts] if isinstance(texts, str) else list(texts)
        if max_length is None and (truncation or padding == "max_length"):
            model_max_length = self.config.get("model_max_length")
            # Transformers uses very large sentinel values for unbounded models.
            if type(model_max_length) is int and 0 < model_max_length < 10**20:
                max_length = model_max_length
        truncation_length = (
            max_length if max_length is not None else self._graph_truncation_length
        )
        truncate = truncation and truncation_length is not None
        if truncate:
            side = self.config.get("truncation_side") or self._graph_truncation_side
            only_second = self._graph_truncate_second_only
        if self._serialized_post_processor:
            if truncate:
                limit = self._backend._truncation_limit(truncation_length)
                rows = self._backend._encode_truncated_batch(
                    batch,
                    limit,
                    side,
                    only_second=only_second,
                    threads=self.runtime.threads,
                )
            else:
                rows = self._backend._encode_batch(
                    batch, special_tokens=True, threads=self.runtime.threads
                )
        else:
            boundaries = (
                self._post_processor is not None
                or self._add_bos
                or self._add_eos
                or type(self) is not LeanTokenizer
            )
            if truncate:
                limit = (
                    self._content_limit(truncation_length) if boundaries else truncation_length
                )
                keep = slice(-limit, None) if side == "left" and limit else slice(limit)
            rows = self._encode_content_batch(batch)
            if truncate and max(map(len, rows), default=0) > limit:
                if limit and only_second:
                    raise ValueError("Truncation error: Second sequence not provided")
                rows = [ids[keep] if len(ids) > limit else ids for ids in rows]
            if boundaries:
                rows = [self._add_boundary_tokens(ids) for ids in rows]
        width = 0
        if padding in (True, "longest", "max_length"):
            if padding == "max_length":
                width = (
                    max_length if max_length is not None else self._graph_padding_length
                )
                if width is None and truncation:
                    width = truncation_length
            if padding != "max_length" or width is None:
                width = max(map(len, rows), default=0)
            multiple = self._graph_pad_multiple
            width = ((width + multiple - 1) // multiple) * multiple
            pad_id = self._pad if self._pad is not None else self._graph_pad_id
            side = self.config.get("padding_side") or self._graph_padding_side
        needs_padding = width and rows and min(map(len, rows)) < width
        if return_tensors == "np":
            import numpy as np

            if needs_padding:
                if max(map(len, rows)) > width:
                    raise ValueError("Cannot create a rectangular array from uneven rows")
                shape = (len(rows), width)
                ids = np.full(shape, pad_id, dtype=np.int64)
                # Short rows amortize the outer comparison across a batch.
                # Keep sparse writes for wide masks with long padding runs.
                bulk_mask = width <= 64 and len(rows) >= 32
                if bulk_mask:
                    lengths = np.fromiter(map(len, rows), dtype=np.intp, count=len(rows))
                    positions = np.arange(width)
                    if side == "left":
                        positions = positions[::-1]
                    mask = np.empty(shape, dtype=np.int64)
                    np.greater.outer(lengths, positions, out=mask)
                else:
                    mask = np.zeros(shape, dtype=np.int64)
                for i, row in enumerate(rows):
                    start = width - len(row) if side == "left" else 0
                    ids[i, start : start + len(row)] = row
                    if not bulk_mask:
                        mask[i, start : start + len(row)] = 1
            else:
                ids = (
                    np.asarray(rows, dtype=np.int64)
                    if rows
                    else np.empty((0, width), dtype=np.int64)
                )
                mask = np.ones(ids.shape, dtype=np.int64)
            return {"input_ids": ids, "attention_mask": mask}

        if needs_padding:
            masks = []
            padded = []
            left = side == "left"
            # Slice across the zero/one boundary for short masks. Keep the
            # template local and bounded regardless of the requested width.
            template = None
            if width < 64:
                template = [0] * width + [1] * width if left else [1] * width + [0] * width
            for row in rows:
                size = len(row)
                if size >= width:
                    padded.append(row)
                    masks.append([1] * size)
                    continue
                if template is not None:
                    start = size if left else width - size
                    masks.append(template[start : start + width])
                    pad = [pad_id] * (width - size)
                    padded.append(pad + row if left else row + pad)
                    continue
                start = width - size if left else 0
                ids = [pad_id] * width
                ids[start : start + size] = row
                mask = [0] * width
                mask[start : start + size] = [1] * size
                padded.append(ids)
                masks.append(mask)
            rows = padded
        else:
            masks = [[1] * len(row) for row in rows]
        return {"input_ids": rows, "attention_mask": masks}

    def _chat_template_name(self) -> str:
        template_file = self.config.get("chat_template")
        if (self._checkpoint_dir / "chat_template.jinja").is_file():
            template_file = "chat_template.jinja"
        if not isinstance(template_file, str):
            raise TypeError("Tokenicer: checkpoint does not declare a chat template")
        return template_file

    def _chat_template_source(self) -> str | None:
        from .chat_asset import _checkpoint_source

        return _checkpoint_source(self._chat_template_name(), self._checkpoint_dir)

    def _chat_template_variables(self) -> dict[str, str]:
        variables = {
            field: content
            for field in _SPECIAL_TOKEN_FIELDS
            if isinstance(content := _token_content(self.config.get(field)), str)
        }
        if self._inferred_chat_roles:
            variables.update(self._inferred_chat_roles)
        return variables

    def apply_chat_template(self, messages: Iterable[dict[str, Any]], **kwargs) -> str:
        from .chat_asset import _checkpoint_template

        if isinstance(messages, (str, bytes, bytearray, memoryview, Mapping)):
            raise TypeError("Tokenicer expects a conversation of message dictionaries")
        template = _checkpoint_template(self._chat_template_name(), self._checkpoint_dir)
        return template.render(list(messages), **(self._chat_template_variables() | kwargs))


def _local_files(path: str | os.PathLike[str]) -> Path:
    root = Path(path)
    if root.is_file():
        return root
    if not root.is_dir():
        raise ValueError(
            f"Tokenicer: expected a local tokenizer directory, got {path!r}"
        )
    return root


def _declared_versioned_graph(directory: Path, filenames: Any) -> Path | None:
    if not isinstance(filenames, list):
        return None
    candidates = {
        path
        for filename in filenames
        if isinstance(filename, str)
        and pcre.fullmatch(r"tokenizer\.[0-9]+(?:\.[0-9]+)*\.json", filename)
        and (path := directory / filename).is_file()
    }
    return candidates.pop() if len(candidates) == 1 else None


def _sentencepiece_checkpoint(
    model_file: Path, config: dict[str, Any], runtime: RuntimeConfig
) -> SentencePieceProcessor | _SerializedTokenizer:
    prefix = config.get("add_prefix_space")
    tokenizer_class = config.get("tokenizer_class")
    if tokenizer_class not in ("LlamaTokenizer", "LlamaTokenizerFast"):
        return SentencePieceProcessor(model_file=model_file, runtime=runtime)
    fast = config.get("use_fast")
    legacy = config.get("legacy")
    declarations = config.get("added_tokens_decoder")
    has_declarations = isinstance(declarations, dict) and bool(declarations)
    legacy_fast = legacy is True and (
        fast is True or (fast is None and tokenizer_class == "LlamaTokenizerFast")
    )
    nonlegacy_fast = legacy is False and fast is not False
    if not (legacy_fast or nonlegacy_fast):
        return SentencePieceProcessor(model_file=model_file, runtime=runtime)

    payload = model_file.read_bytes()
    try:
        proto = ModelProto.FromString(payload)
    except ValueError as exc:
        raise RuntimeError(f"Failed to parse SentencePiece model: {exc}") from exc
    spec = proto.normalizer_spec
    compatible = (
        proto.trainer_spec.model_type == TrainerSpec.BPE
        and not proto.trainer_spec.treat_whitespace_as_suffix
        and spec.name in ("", "identity")
        and not spec.precompiled_charsmap
        and not spec.normalization_rule_tsv
        and not spec.remove_extra_whitespaces
        and spec.escape_whitespaces
        and not proto.denormalizer_spec.precompiled_charsmap
    )
    controls = (
        {piece.piece for piece in proto.pieces if piece.type == CONTROL}
        if compatible
        else set()
    )
    legacy_added = None
    if compatible and legacy_fast:
        added_path = model_file.with_name("added_tokens.json")
        has_added_file = added_path.is_file()
        if controls or has_declarations or has_added_file:
            legacy_added = (
                _parse_json_object(added_path.read_bytes(), added_path)
                if has_added_file
                else {}
            )
    if compatible and (nonlegacy_fast or legacy_added is not None):
        tokenizer = _load_fast_llama_model(
            proto,
            config,
            add_prefix_space=prefix is not False,
            legacy_added=legacy_added,
        )
        trainer = proto.trainer_spec
        for field, piece in (
            ("bos_token", trainer.bos_piece),
            ("eos_token", trainer.eos_piece),
            ("pad_token", trainer.pad_piece),
        ):
            if piece in controls:
                config.setdefault(field, piece)
        return tokenizer
    if compatible and legacy_fast and spec.add_dummy_prefix != (prefix is not False):
        # This model uses identity normalization and escapes spaces, so its
        # dummy prefix implements the fast checkpoint's prefix override.
        spec.add_dummy_prefix = prefix is not False
        payload = proto.SerializeToString()
    return SentencePieceProcessor(model_proto=payload, runtime=runtime)


def _legacy_ctrl(checkpoint, config):
    vocab = checkpoint / "vocab.json"
    merges = checkpoint / "merges.txt"
    if not vocab.is_file() or not merges.is_file():
        return None
    model_config_path = checkpoint / "config.json"
    model_config = (
        _parse_json_object(model_config_path.read_bytes(), model_config_path)
        if model_config_path.is_file()
        else {}
    )
    declared = config.get("tokenizer_class", model_config.get("tokenizer_class"))
    auto_map = config.get("auto_map") or model_config.get("auto_map")
    if isinstance(auto_map, (tuple, list)) or (
        isinstance(auto_map, dict) and "AutoTokenizer" in auto_map
    ):
        return None
    if declared != "CTRLTokenizer" and (
        declared is not None or model_config.get("model_type") != "ctrl"
    ):
        return None
    config.setdefault("unk_token", "<unk>")
    return _CtrlBPE(
        _parse_json_object(vocab.read_bytes(), vocab),
        merges,
        _token_content(config["unk_token"]),
        split_special_tokens=bool(config.get("split_special_tokens", False)),
    )


def load(
    path: str | os.PathLike[str],
    *,
    name: str | None = None,
    runtime: RuntimeConfig = RuntimeConfig(),
) -> Any:
    """Load a tokenizer from a checkpoint directory or a tokenizer file.

    This is the single loading entry point.  A directory is read as a
    checkpoint (``tokenizer.json``, ``tokenizer.model`` or ``spiece.model``,
    ``tokenizer_config.json``); the legacy Qwen2/Dream and CTRL ``vocab.json`` +
    ``merges.txt`` layouts are also accepted.  A file path is read as a
    serialized tokenizer graph.  A graph whose model type the lean engines do
    not implement is loaded with the serialized backend. BPE graphs with
    ordinary added tokens also use that backend for content tokenization.
    """
    root = _local_files(path)
    is_directory = root.is_dir()
    checkpoint = root if is_directory else root.parent
    graph_path = checkpoint / "tokenizer.json" if is_directory else root
    config_path = checkpoint / "tokenizer_config.json"
    config = {}
    if config_path.is_file():
        config = _parse_json_object(config_path.read_bytes(), config_path)
    # Qwen4 publishes an equivalent graph under tokenizer-compat rather
    # than beside its rank file. Use the graph's own tokenizer metadata.
    if (
        is_directory
        and not graph_path.is_file()
        and config.get("tokenizer_class") == "Qwen4Tokenizer"
        and (checkpoint / "tokenizer-compat" / "tokenizer.json").is_file()
    ):
        return load(checkpoint / "tokenizer-compat", name=name or root.name, runtime=runtime)
    graph_exists = graph_path.is_file()
    if is_directory and not graph_exists:
        versioned = _declared_versioned_graph(
            checkpoint, config.get("fast_tokenizer_files")
        )
        if versioned is not None:
            graph_path = versioned
            graph_exists = True
    vocab_file = root / "vocab.txt" if is_directory else None
    if vocab_file is not None and not vocab_file.is_file():
        vocab_file = None
    legacy_qwen = False
    if (
        is_directory
        and not graph_exists
        and config.get("tokenizer_class") in _QWEN_BPE_TOKENIZER_CLASSES
    ):
        qwen_vocab = root / "vocab.json"
        qwen_merges = root / "merges.txt"
        legacy_qwen = qwen_vocab.is_file() and qwen_merges.is_file()
    legacy_ctrl = (
        _legacy_ctrl(checkpoint, config)
        if is_directory and not graph_exists and not legacy_qwen
        else None
    )
    model_file = None
    for candidate in (
        "tokenizer.model",
        "spiece.model",
        "sentencepiece.bpe.model",
        "sentencepiece.model",
        "spm.model",
    ):
        candidate_path = config_path.parent / candidate
        if candidate_path != graph_path and candidate_path.is_file():
            model_file = candidate_path
            break
    if (
        not graph_exists
        and not legacy_qwen
        and legacy_ctrl is None
        and model_file is None
        and vocab_file is None
    ):
        raise ValueError(
            f"Tokenicer: {path!r} is not a checkpoint directory or a tokenizer graph file"
        )
    content = graph_path.read_bytes() if graph_exists else None
    prefer_wordpiece = (
        content is None
        and vocab_file is not None
        and config.get("tokenizer_class") in ("BertTokenizer", "BertTokenizerFast")
    )
    graph = _parse_json_object(content, graph_path) if content is not None else {}
    if content is not None and not graph:
        raise ValueError(f"Tokenicer: {graph_path} must contain a tokenizer model")
    model = graph.get("model") or {}
    model_type = model.get("type")
    if model_type is None:
        if "merges" in model:
            model_type = "BPE"
        elif "continuing_subword_prefix" in model:
            model_type = "WordPiece"
        elif "unk_id" in model or "scores" in model:
            model_type = "Unigram"
    if model_type is None and (graph.get("decoder") or {}).get("type") == "WordPiece":
        model_type = "WordPiece"
    label = name or (root.name if is_directory else checkpoint.name)
    pattern = _pre_tokenizer_pattern(graph.get("pre_tokenizer"))
    json_vocab = _json_vocab(graph)
    special_ids = _special_tokens(graph, config).values()
    vocab_only_wordpiece = False
    vocab_pad_id = None
    wordpiece_roles = None
    processor_type = (graph.get("post_processor") or {}).get("type")
    wordpiece_extras = {}
    if model_type == "WordPiece":
        wordpiece_extras = {
            token: entry if isinstance(entry, dict) else {}
            for token, entry in _graph_extra_special_tokens(
                graph, config, only_undeclared=True
            )
            if token in json_vocab
        }
    if processor_type == "Sequence" or wordpiece_extras:
        backend = _load_serialized_content(graph, content)
        if wordpiece_extras:
            backend._register_special_tokens(wordpiece_extras)
        normalizer = None
    elif legacy_ctrl is not None:
        backend = legacy_ctrl
        normalizer = None
    elif legacy_qwen:
        from .local_asset import load_qwen_bpe

        backend = load_qwen_bpe(
            qwen_vocab, merges_file=qwen_merges, tokenizer_config_file=config_path
        )
        normalizer = None
    elif model_type == "BPE" and _bpe_added_tokens_complex(graph):
        backend = _load_serialized_content(graph, content)
        normalizer = None
    elif (
        model_file is not None
        and model_file.is_file()
        and (
            (content is None and not prefer_wordpiece)
            or (
                model_type == "BPE"
                and "version" not in graph
                and "merges" not in model
                and (pattern is None or model.get("byte_fallback"))
            )
        )
    ):
        backend = (
            _sentencepiece_checkpoint(model_file, config, runtime)
            if content is None
            else SentencePieceProcessor(model_file=model_file, runtime=runtime)
        )
        if json_vocab:
            if backend._model.vocab.piece_to_id.keys() == json_vocab.keys():
                backend = _RemappedSentencePiece(backend, json_vocab)
            else:
                backend = _load_serialized_content(graph, content)
        normalizer = None
    elif model_type == "BPE":
        split_node = _find_pre_tokenizer(graph.get("pre_tokenizer"), "Split")
        if (
            "version" not in graph
            and any("▁" in token for token in json_vocab)
            and _has_legacy_metaspace_pipeline(graph)
        ):
            backend = _sentencepiece_bpe_encoding(graph, config, runtime)
            normalizer = None
        elif _bpe_requires_serialized(graph, model, split_node):
            backend = _load_serialized_content(graph, content)
            normalizer = None
        else:
            backend = _bpe_encoding(graph, config, label, runtime, content)
            normalizer = (
                None if isinstance(backend, _SerializedTokenizer) else graph.get("normalizer")
            )
    elif model_type == "WordPiece":
        backend = _wordpiece_encoding(graph, config, label, content)
        normalizer = None
    elif model_type == "Unigram":
        backend = _load_serialized_content(graph, content)
        normalizer = None
    elif content is None and vocab_file is not None:
        vocab_only_wordpiece = True
        backend, vocab_pad_id, wordpiece_roles = _wordpiece_from_vocab(
            vocab_file, config
        )
        if isinstance(backend, WordPieceProcessor):
            special_ids = backend.special_tokens.values()
        normalizer = None
    else:
        # A serialized graph whose model type the lean engines do not
        # implement (for example WordLevel).  Fall back to the graph backend,
        # which executes the checkpoint's saved stages directly.
        backend = _load_serialized_content(graph, content)
        normalizer = None
    if (
        model_type in ("BPE", "WordPiece")
        and graph.get("normalizer") is not None
        and isinstance(backend, _SerializedTokenizer)
    ):
        # The serialized decoder filters normalized special pieces by its own rules.
        special_ids = set(special_ids).difference(
            int(entry["id"])
            for entry in graph.get("added_tokens", [])
            if entry.get("special") and entry.get("normalized")
        )
    serialized_post_processor = isinstance(backend, _SerializedTokenizer) and (
        vocab_only_wordpiece
        or processor_type
        in ("Sequence", "TemplateProcessing", "BertProcessing", "RobertaProcessing")
    )
    if isinstance(backend, Encoding):
        # Resolve checkpoint metadata while its vocabulary spellings are available.
        backend._checkpoint_vocab = json_vocab
    tokenizer = LeanTokenizer(
        backend,
        config,
        normalizer,
        runtime,
        post_processor=(
            None
            if serialized_post_processor or isinstance(backend, WordPieceProcessor)
            else _post_processor(graph, json_vocab)
        ),
        special_ids=special_ids,
    )
    tokenizer._serialized_post_processor = serialized_post_processor
    if isinstance(backend, SentencePieceProcessor):
        size = backend.GetPieceSize()
        tokenizer._inferred_chat_roles = {
            field: backend.IdToPiece(token_id)
            for field, token_id in (
                ("bos_token", tokenizer._bos),
                ("eos_token", tokenizer._eos),
            )
            if token_id is not None and 0 <= token_id < size
        }
    elif wordpiece_roles:
        tokenizer._inferred_chat_roles = wordpiece_roles
    standalone_split = (
        isinstance(backend, Encoding)
        and (graph.get("pre_tokenizer") or {}).get("type") == "Split"
    )
    if content is not None and "version" in graph:
        tokenizer._skip_unknown_bpe_ids = isinstance(backend, Encoding)
        if standalone_split or _needs_saved_unicode(graph, backend):
            tokenizer._unicode_content = _UnicodeContent(content)
    elif (
        content is not None
        and standalone_split
        and (graph.get("decoder") or {}).get("type") == "ByteLevel"
    ):
        # Legacy graphs retain their lean split semantics for known symbols.
        tokenizer._missing_symbol_content = _UnicodeContent(content)
    elif (
        content is None
        and isinstance(backend, WordPieceProcessor)
        and backend.unk_id is not None
        and all(
            backend.vocab.get(token) == token_id
            for token, token_id in backend.special_tokens.items()
        )
    ):
        # The serialized backend assigns added-token IDs itself. Use it only
        # when every special already has its checkpoint ID in the vocabulary.
        tokenizer._unicode_content = _UnicodeContent(backend)
    tokenizer._checkpoint_dir = config_path.parent.absolute()
    padding = graph.get("padding")
    pad_id = padding.get("pad_id") if isinstance(padding, dict) else None
    if isinstance(padding, dict):
        if padding.get("direction") == "Left":
            tokenizer._graph_padding_side = "left"
        strategy = padding.get("strategy")
        fixed_width = strategy.get("Fixed") if isinstance(strategy, dict) else None
        if type(fixed_width) is int and fixed_width >= 0:
            tokenizer._graph_padding_length = fixed_width
        multiple = padding.get("pad_to_multiple_of")
        if type(multiple) is int and multiple > 0:
            tokenizer._graph_pad_multiple = multiple
    if tokenizer._pad is None and not (type(pad_id) is int and pad_id >= 0):
        model_config = config_path.parent / "config.json"
        if model_config.is_file():
            pad_id = _parse_json_object(model_config.read_bytes(), model_config).get(
                "pad_token_id"
            )
        if content is None and not (type(pad_id) is int and pad_id >= 0):
            if vocab_only_wordpiece:
                pad_id = vocab_pad_id
            elif isinstance(backend, SentencePieceProcessor):
                pad_id = backend.pad_id()
    if tokenizer._pad is None and type(pad_id) is int and pad_id >= 0:
        tokenizer._graph_pad_id = pad_id
        tokenizer._special_ids.add(pad_id)
    truncation = graph.get("truncation")
    if isinstance(truncation, dict):
        if truncation.get("direction") == "Left":
            tokenizer._graph_truncation_side = "left"
        tokenizer._graph_truncate_second_only = truncation.get("strategy") == "OnlySecond"
        truncation_length = truncation.get("max_length")
        if type(truncation_length) is int and truncation_length >= 0:
            tokenizer._graph_truncation_length = truncation_length
    if content is not None:
        tokenizer._add_graph_extra_special_ids(graph)
    if isinstance(backend, Encoding):
        del backend._checkpoint_vocab
    return tokenizer


__all__ = ["LeanTokenizer", "load"]
