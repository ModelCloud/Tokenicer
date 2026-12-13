# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Dependency-free tiktoken BPE engine for tokenizer ports.

This is a small port of the encoding/decoding paths of openai/tiktoken (MIT).
It keeps the same merge order, special-token rules, and regex pre-tokenization
as the Rust implementation, using pypcre (PCRE2) for pre-tokenization.  The
result is a drop-in ``Encoding`` class and ``load_tiktoken_bpe`` reader for
Qwen, Kimi, and ChatGLM vocabularies.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import os
from array import array
from collections.abc import Collection, Sequence
from collections.abc import Set as AbstractSet
from functools import lru_cache
from operator import index as integer_index
from threading import Lock
from typing import NamedTuple
from urllib.request import urlopen

import pcre

from ._batch import map_batch
from ._jit import kernels, native
from .config import EngineConfig, RuntimeConfig, default_threads


def byte_pair_encode(
    piece: bytes,
    ranks: dict[bytes, int],
    *,
    engine_config: EngineConfig = EngineConfig(),
) -> list[int]:
    return kernels(engine_config).byte_pair_encode(piece, ranks)


_cache_fork_lock = Lock()


def _reset_cache_fork_lock() -> None:
    global _cache_fork_lock
    _cache_fork_lock = Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_cache_fork_lock)


_CACHE_LIMIT = 1 << 14
_INTERPRETED_SCAN_LIMIT = 4096
_CLASS_INTERSECTION = pcre.compile(r"\[(.*?)&&\[\^(.*?)\]\]", pcre.DOTALL)

# These are the Qwen and Llama patterns recognized by the native scanner.
# Their letter, number, punctuation and whitespace alternatives cover all text.
_FULL_COVERAGE_SPLITS = frozenset(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|"
    + numbers
    + r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    for numbers in (r"\p{N}", r"\p{N}{1,3}")
)

_KIMI_RANK_PATTERN = (
    r"[\p{Han}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*"
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+"
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _pypcre_streaming_is_linear() -> bool:
    """PyPcre 0.9 validates each streaming UTF subject once."""
    try:
        version = tuple(int(part) for part in pcre.__version__.split(".")[:2])
    except (AttributeError, ValueError):
        return False
    return version >= (0, 9)


def _pack_vocabulary(
    ranks: dict[bytes, int], token_ids: dict[bytes, int] | None = None
) -> tuple[bytes, array, array, array]:
    """Flatten a BPE vocabulary into the native engine's immutable layout."""
    blob = bytearray()
    offsets = array("I", [0])
    values = array("I")
    ids = array("I")
    for token, rank in ranks.items():
        blob += token
        offsets.append(len(blob))
        values.append(rank)
        ids.append(rank if token_ids is None else token_ids[token])
    return bytes(blob), offsets, values, ids


def read_file(path: str) -> bytes:
    path = os.fspath(path)
    if "://" not in path:
        with open(path, "rb") as file:
            return file.read()
    if path.startswith(("http://", "https://")):
        with urlopen(path, timeout=30) as response:
            return response.read()
    raise ValueError(f"unsupported tiktoken BPE path: {path!r}")


def load_tiktoken_bpe(
    tiktoken_bpe_file: str, expected_hash: str | None = None
) -> dict[bytes, int]:
    """Read a ``base64 token`` + ``rank`` vocabulary, verifying the optional SHA-256."""

    contents = read_file(tiktoken_bpe_file)
    if (
        expected_hash is not None
        and hashlib.sha256(contents).hexdigest() != expected_hash
    ):
        raise ValueError(
            f"Hash mismatch for data downloaded from {tiktoken_bpe_file} (expected {expected_hash})."
        )
    ranks: dict[bytes, int] = {}
    for line in contents.splitlines():
        if not line:
            continue
        try:
            token, rank = line.split()
            ranks[base64.b64decode(token, validate=True)] = int(rank)
        except Exception as error:
            raise ValueError(
                f"Error parsing line {line!r} in {tiktoken_bpe_file}"
            ) from error
    return ranks


def _translate_rust_class_intersection(pattern: str) -> str:
    """Rewrite Rust-regex ``[A&&[^B]]`` classes for PCRE2.

    PCRE2 (as bundled by PyPcre) does not implement Rust's character-class
    intersection.  ``[A&&[^B]]`` is exactly "one character from A that is not
    in B", which PCRE2 expresses as ``(?:(?!B)[A])``.
    """

    output = []
    index = 0
    while index < len(pattern):
        if pattern[index] == "\\":
            # Rust regex accepts \uXXXX, \u{...} and \UXXXXXXXX; PCRE2 spells
            # the same code point as \x{...}.
            if pattern.startswith("\\u{", index):
                close = pattern.find("}", index + 3)
                if close != -1:
                    output.append(f"\\x{{{pattern[index + 3 : close]}}}")
                    index = close + 1
                    continue
            if pattern.startswith("\\u", index) and index + 6 <= len(pattern):
                digits = pattern[index + 2 : index + 6]
                if all(char in "0123456789abcdefABCDEF" for char in digits):
                    output.append(f"\\x{{{digits}}}")
                    index += 6
                    continue
            if pattern.startswith("\\U", index) and index + 10 <= len(pattern):
                digits = pattern[index + 2 : index + 10]
                if all(char in "0123456789abcdefABCDEF" for char in digits):
                    output.append(f"\\x{{{digits}}}")
                    index += 10
                    continue
            output.append(pattern[index : index + 2])
            index += 2
            continue
        if pattern[index] != "[":
            output.append(pattern[index])
            index += 1
            continue
        depth = 1
        end = index + 1
        while end < len(pattern) and depth:
            if pattern[end] == "\\":
                end += 2
                continue
            if pattern[end] == "[":
                depth += 1
            elif pattern[end] == "]":
                depth -= 1
            end += 1
        character_class = pattern[index:end]
        match = _CLASS_INTERSECTION.fullmatch(character_class)
        if match:
            output.append(f"(?:(?!(?:[{match.group(2)}]))[{match.group(1)}])")
            index = end
            continue
        output.append(character_class)
        index = end
    return "".join(output)


def _parse_character_class(pattern: str, start: int):
    """Parse ``[...]`` at ``start`` and flatten nested union classes.

    Rust's regex crate accepts nested classes such as ``[^(\\s|[.,!?])]``
    and treats the inner class as a union.  PCRE2 does not, so the inner
    content is merged into the outer class.  Returns ``(text, end, nested)``
    or ``None`` when the class uses set operations or is malformed.
    """
    index = start + 1
    negated = False
    if index < len(pattern) and pattern[index] == "^":
        negated = True
        index += 1
    content: list[str] = []
    first = True
    nested = False
    while index < len(pattern):
        char = pattern[index]
        if char == "\\":
            if index + 1 >= len(pattern):
                return None
            content.append(pattern[index : index + 2])
            index += 2
            first = False
            continue
        if char == "[":
            if pattern.startswith("[:", index):
                close = pattern.find(":]", index + 2)
                if close == -1:
                    return None
                content.append(pattern[index : close + 2])
                index = close + 2
                first = False
                continue
            inner = _parse_character_class(pattern, index)
            if inner is None:
                return None
            text, end, _ = inner
            if text.startswith("[^"):
                return None
            content.append(text[1:-1])
            index = end
            nested = True
            first = False
            continue
        if char == "]" and not first:
            body = "".join(content)
            if "&&" in body or "--" in body or "~~" in body:
                return None
            return ("[" + ("^" if negated else "") + body + "]", index + 1, nested)
        content.append(char)
        first = False
        index += 1
    return None


def _flatten_nested_classes(pattern: str) -> str:
    output: list[str] = []
    index = 0
    changed = False
    while index < len(pattern):
        if pattern[index] != "[":
            output.append(pattern[index])
            index += 1
            continue
        parsed = _parse_character_class(pattern, index)
        if parsed is None:
            output.append(pattern[index])
            index += 1
            continue
        text, end, nested = parsed
        output.append(text)
        index = end
        changed = changed or nested
    return "".join(output) if changed else pattern


def _saved_split_can_match_empty(pattern: str) -> bool:
    """Allow the saved engine to advance after a zero-width match."""
    translated = _translate_rust_class_intersection(_flatten_nested_classes(pattern))
    if translated in _FULL_COVERAGE_SPLITS:
        return False
    # Assertions can match empty at a position in nonempty text even when an
    # empty subject cannot satisfy them.
    if pcre.search(r"\\[bBGK]|\(\?<?[=!]", pattern):
        return True
    try:
        return pcre.search(translated, "") is not None
    except pcre.PcreError:
        # A construct that only the saved regex engine can compile belongs
        # on that path as well.
        return True


class _LiteralMatch(NamedTuple):
    token: bytes
    position: int

    def start(self):
        return self.position

    def end(self):
        return self.position + len(self.token)

    def group(self):
        return self.token


class _LargeSpecialVocabulary:
    """Find the earliest, longest literal without compiling a vocabulary-sized pattern."""

    def __init__(self, tokens):
        self.tokens = frozenset(tokens)
        self.lengths = sorted({len(token) for token in self.tokens}, reverse=True)
        prefix = os.path.commonprefix(list(self.tokens))
        # A shared prefix skips ordinary text in one PCRE call (e.g. Emu3's "<|").
        starts = {token[:1] for token in self.tokens}
        candidate = (
            pcre.escape(prefix) if prefix else b"|".join(pcre.escape(c) for c in starts)
        )
        # Rejected prefixes can overlap the beginning of a real special.
        self.pattern = pcre.compile(b"(?=" + candidate + b")")

    def finditer(self, text):
        end = 0
        for match in self.pattern.finditer(text):
            start = match.start()
            if start < end:
                continue
            for length in self.lengths:
                if start + length <= len(text):
                    token = text[start : start + length]
                    if token in self.tokens:
                        end = start + length
                        yield _LiteralMatch(token, start)
                        break


@lru_cache(maxsize=128)
def _special_regex(special_tokens: frozenset[str]):
    if not special_tokens:
        return None
    # Longest first so overlapping specials resolve deterministically.
    tokens = [token.encode() for token in special_tokens]
    tokens.sort(key=len, reverse=True)
    try:
        return pcre.compile(b"|".join(pcre.escape(token) for token in tokens))
    except pcre.PcreErrorPatternTooLarge:
        return _LargeSpecialVocabulary(tokens)


_ENCODE_MAX_CHUNKS = 8
_ENCODE_CHUNK_MIN_CHARS = 16 * 1024


def _split_encode_chunks(text: str, count: int) -> list[str]:
    """Cut ``text`` after complete newline runs for parallel BPE.

    ``\\s*[\\r\\n]+`` is an isolated split, so a cut after the last newline of
    a run never crosses a pre-token boundary.  Documents without enough
    newlines stay whole.
    """
    if count <= 1 or len(text) < _ENCODE_CHUNK_MIN_CHARS:
        return [text]
    step = max(1, len(text) // count)
    cuts: list[int] = []
    for index in range(1, count):
        position = index * step
        cut = None
        while position < len(text):
            newline = text.find("\n", position)
            if newline < 0:
                break
            position = newline + 1
            if position == len(text) or text[position] not in "\r\n":
                cut = position
                break
        if cut is not None and (not cuts or cut > cuts[-1]):
            cuts.append(cut)
    if not cuts:
        return [text]
    chunks: list[str] = []
    start = 0
    for cut in cuts:
        chunks.append(text[start:cut])
        start = cut
    if start < len(text):
        chunks.append(text[start:])
    return chunks


class Encoding:
    """A dependency-free drop-in for ``tiktoken.Encoding``."""

    def __init__(
        self,
        name: str,
        *,
        pat_str: str,
        mergeable_ranks: dict[bytes, int],
        special_tokens: dict[str, int],
        explicit_n_vocab: int | None = None,
        engine_config: EngineConfig = EngineConfig(),
        runtime: RuntimeConfig = RuntimeConfig(),
        token_ids: dict[bytes, int] | None = None,
        split_mode: str = "none",
        full_coverage_override: bool | None = None,
    ):
        mergeable_ranks = dict(mergeable_ranks)
        special_tokens = dict(special_tokens)
        self._token_ids = (
            dict(mergeable_ranks) if token_ids is None else dict(token_ids)
        )
        self._id_by_rank = None
        self._fallback_ids = None
        if self._token_ids != mergeable_ranks:
            by_rank = {
                rank: self._token_ids[token] for token, rank in mergeable_ranks.items()
            }
            if len(by_rank) == len(mergeable_ranks):
                self._id_by_rank = by_rank
            else:
                self._fallback_ids = {
                    token: self._token_ids[token] for token in mergeable_ranks
                }
        self._engine_config = engine_config
        self._runtime = runtime
        self._mergeable_ranks = mergeable_ranks
        translated = _translate_rust_class_intersection(
            _flatten_nested_classes(pat_str)
        )
        full_coverage = (
            translated in _FULL_COVERAGE_SPLITS
            if full_coverage_override is None
            else bool(full_coverage_override)
        )
        kimi_pattern = pat_str == _KIMI_RANK_PATTERN
        if full_coverage or kimi_pattern:
            # The published Qwen, Llama and Kimi patterns use Rust's Unicode
            # White_Space property. PCRE2's \s additionally includes U+180E.
            translated = translated.replace(r"\s", r"\p{White_Space}").replace(
                r"\S", r"\P{White_Space}"
            )
        compatibility = None
        if kimi_pattern:
            # The Rust pattern's Han property means Script=Han.
            translated = translated.replace(r"\p{Han}", r"\p{sc:Han}")
            from ._saved_text import _kimi_unicode_compatibility

            compatibility = _kimi_unicode_compatibility()
        self._native_encoder = None
        native_backend = native(engine_config)
        self._discover_default_threads = (
            native_backend.default_threads
            if native_backend is not None
            else default_threads
        )
        self._default_threads = None
        if native_backend is not None:
            blob, offsets, ranks, ids = _pack_vocabulary(
                mergeable_ranks, self._token_ids
            )
            try:
                options = (
                    (len(mergeable_ranks), *compatibility) if compatibility else ()
                )
                self._native_encoder = native_backend.Encoder(
                    translated, blob, offsets, ranks, ids, *options
                )
            except (MemoryError, ValueError) as error:
                logging.getLogger(__name__).warning(
                    "Native BPE encoder unavailable, using Python kernels: %s", error
                )
        # The native engine owns its own copy of the table. The Python kernel
        # fallback is bound lazily, so the native path never pays for it.
        self._backend = None
        self._merge = None
        self._append_matches = None
        self._decode_bytes = None
        self._cache_lock = Lock()
        self._cache_lock_epoch = _cache_fork_lock
        if self._native_encoder is None:
            self._ensure_backend()
        self.name = name
        self._pat_str = pat_str
        self._special_tokens = special_tokens
        self.max_token_value = max(
            max(self._token_ids.values()), max(special_tokens.values(), default=0)
        )
        if explicit_n_vocab:
            assert len(self._token_ids) + len(special_tokens) == explicit_n_vocab
            assert self.max_token_value == explicit_n_vocab - 1
        # Kimi's vocabulary uses Rust-style class intersection
        # (``[\p{Lu}&&[^\p{Han}]]``), which is rewritten for PCRE2.
        self._pat = pcre.compile(compatibility[0] if compatibility else translated)
        # Older PyPcre can report JIT for a pattern with (*NO_JIT), even
        # though the engine interprets it.
        self._native_scan_is_linear = (
            (self._pat.jit and "(*NO_JIT)" not in translated)
            or full_coverage
            or _pypcre_streaming_is_linear()
        )
        self._split_mode = split_mode
        self._split_gaps = split_mode == "removed" or (
            split_mode == "isolated" and not full_coverage
        )
        # The tiktoken patterns have no capture groups, so findall() returns
        # the same full-match strings as finditer() on the fast C path.
        self._findall_full_matches = self._pat.groups == 0
        self._special_token_values = set(special_tokens.values())
        # Native decoding validates uint32 IDs before it can look them up.
        # A vocabulary with wider special IDs needs the Python decoder.
        self._has_wide_special_id = any(
            not 0 <= token_id <= 0xFFFFFFFF for token_id in self._special_token_values
        )
        if "" in special_tokens:
            raise ValueError("special token strings must be non-empty")
        self._all_special_tokens = frozenset(special_tokens)
        self._special_regex = _special_regex(self._all_special_tokens)
        prefix = os.path.commonprefix(list(special_tokens))
        self._special_ascii_prefix = prefix if prefix.isascii() else ""
        # A short set of leading two-character prefixes catches vocabularies
        # whose specials share no single common prefix but still start with a
        # handful of markers (DeepSeek: ``<|`` and ``<｜``).  Skipping the
        # 1,000+ alternative regex when none appear is a large encode win.
        if special_tokens and all(len(token) >= 2 for token in special_tokens):
            prefixes = {token[:2] for token in special_tokens}
            self._special_prefixes = (
                frozenset(prefixes) if len(prefixes) <= 16 else frozenset()
            )
        else:
            self._special_prefixes = frozenset()
        groups: dict[str, set[str]] = {}
        for token in self._special_prefixes:
            groups.setdefault(token[0], set()).add(token[1])
        self._special_prefix_groups = {
            first: frozenset(seconds) for first, seconds in groups.items()
        }
        self._decoder = {value: key for key, value in self._token_ids.items()}
        if len(self._decoder) != len(self._token_ids):
            raise ValueError(
                "Encoder and decoder must be of equal length; duplicate token indices in encoder?"
            )
        for key, value in reversed(special_tokens.items()):
            self._decoder.setdefault(value, key.encode())
        self._bpe_cache: dict[str, tuple[int, ...]] = {}

    def __repr__(self) -> str:
        return f"<Encoding {self.name!r}>"

    def _fallback_lock(self):
        # A lock acquired by a vanished parent thread cannot be reused in
        # the child. Publish its replacement under the child's new guard.
        epoch = _cache_fork_lock
        if self._cache_lock_epoch is not epoch:
            with epoch:
                if self._cache_lock_epoch is not epoch:
                    self._cache_lock = Lock()
                    self._cache_lock_epoch = epoch
        return self._cache_lock

    def _ensure_backend(self) -> None:
        """Bind the Python kernel fallback only when a non-native path needs it."""
        if self._backend is not None:
            return
        with self._fallback_lock():
            if self._backend is not None:
                return
            backend = kernels(self._engine_config)
            if self._fallback_ids is None:
                merge = backend.bind_byte_pair_encoder(self._mergeable_ranks)
            else:
                merge = backend.bind_byte_pair_encoder(
                    self._mergeable_ranks, output_ids=self._fallback_ids
                )
            append_matches = backend.append_matches
            decode_bytes = backend.decode_token_bytes
            self._merge = merge
            self._append_matches = append_matches
            self._decode_bytes = decode_bytes
            self._backend = backend

    @property
    def n_vocab(self) -> int:
        return self.max_token_value + 1

    @property
    def special_tokens_set(self) -> set[str]:
        return set(self._special_tokens)

    @property
    def eot_token(self) -> int:
        return self._special_tokens["<|endoftext|>"]

    def _encode_ordinary_range(
        self, text: str, start: int, end: int, output: list[int]
    ) -> None:
        if start >= end:
            return
        if self._split_gaps:
            # Each gap is its own piece, even when the delimiter is removed.
            keep_delimiters = self._split_mode == "isolated"
            # Added tokens isolate the surrounding regex subjects.
            span = text[start:end]
            position = 0
            for match in self._pat.finditer(span):
                if match.start() > position:
                    output.extend(
                        self.encode_single_piece(span[position : match.start()])
                    )
                if keep_delimiters and match.end() > match.start():
                    output.extend(self.encode_single_piece(match.group()))
                position = match.end()
            if position < len(span):
                output.extend(self.encode_single_piece(span[position:]))
            return
        if self._native_encoder is not None and (
            self._native_scan_is_linear or end - start < _INTERPRETED_SCAN_LIMIT
        ):
            output.extend(self._native_encoder.encode_ordinary(text[start:end]))
            return
        self._ensure_backend()
        offset = len(output)
        try:
            if self._findall_full_matches:
                matches = self._pat.findall(text[start:end])
            else:
                matches = (
                    match.group() for match in self._pat.finditer(text[start:end])
                )
            self._append_matches(
                matches,
                output,
                self._bpe_cache,
                self._mergeable_ranks,
                self._merge,
                self._fallback_lock(),
                _CACHE_LIMIT,
                self._fallback_ids,
            )
        except pcre.PcreError as error:
            if self._native_encoder is None:
                raise
            raise MemoryError(
                "Tokenicer native encoder could not complete the request"
            ) from error
        if self._id_by_rank is not None:
            output[offset:] = [self._id_by_rank[rank] for rank in output[offset:]]

    def encode_ordinary(self, text: str) -> list[int]:
        if self._native_encoder is not None and self._native_scan_is_linear:
            chunked = self._encode_ordinary_chunked(
                text, self._automatic_decode_threads()
            )
            if chunked is not None:
                return chunked
        try:
            output: list[int] = []
            self._encode_ordinary_range(text, 0, len(text), output)
            return output
        except UnicodeEncodeError:
            text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
            output = []
            self._encode_ordinary_range(text, 0, len(text), output)
            return output

    def encode_ordinary_aligned(self, text: str) -> list[tuple[int, int, int, int]]:
        """Encode to (ID, byte start, byte end, piece index) rows."""
        encode = getattr(self._native_encoder, "encode_aligned", None)
        if self._split_gaps or encode is None:
            raise NotImplementedError(
                "Tokenicer: aligned encoding requires native regex pre-tokenization"
            )
        return encode(text)

    def _encode_ordinary_chunked(
        self, text: str, threads: int
    ) -> list[int] | None:
        """Encode one large document across threads at newline piece boundaries.

        The split pattern isolates newline runs, so cutting after the last
        newline of a run is a pre-token boundary and concatenating the rows is
        exact.  Small documents stay on the scalar path.
        """
        if threads <= 1:
            return None
        chunks = _split_encode_chunks(
            text, min(threads * 2, _ENCODE_MAX_CHUNKS)
        )
        if len(chunks) <= 1:
            return None
        return self.encode_ordinary_batch_flat(chunks, threads=threads)

    def _threads(self, threads: int | None) -> int:
        if threads is None:
            return self._runtime.threads
        if isinstance(threads, bool) or not isinstance(threads, int):
            raise TypeError("threads must be an int")
        if threads < 0:
            raise ValueError("threads must be >= 0; use 0 for the optimal default")
        return threads

    def _ordinary_batch_fallback(self, text: list[str], threads: int) -> list[list[int]]:
        return map_batch(
            self.encode_ordinary,
            text,
            threads,
            auto_parallel=False,
        )

    def _automatic_decode_threads(self) -> int:
        if self._default_threads is None:
            with self._fallback_lock():
                if self._default_threads is None:
                    self._default_threads = self._discover_default_threads()
        return self._default_threads

    def _ordinary_batch_native(self, text: list[str], threads: int) -> list[list[int]]:
        try:
            return self._native_encoder.encode_batch(text, threads)
        except UnicodeEncodeError:
            # Apply the scalar path's surrogate repair to this batch.
            return self._ordinary_batch_fallback(text, threads)

    def _can_use_segmented_batch(self, text: str, threads: int) -> bool:
        # Match the native single-document thresholds. Character count is a
        # lower bound on UTF-8 byte length and avoids encoding text twice.
        minimum_length = (512 if threads == 0 else 64) << 10
        return (
            threads != 1
            and self._native_encoder is not None
            and not self._split_gaps
            and self._native_scan_is_linear
            and isinstance(text, str)
            and len(text) >= minimum_length
        )

    def encode_ordinary_batch(
        self, text: list[str], *, threads: int | None = None
    ) -> list[list[int]]:
        threads = self._threads(threads)
        if self._native_encoder is None or self._split_gaps:
            return self._ordinary_batch_fallback(text, threads)
        if self._native_scan_is_linear:
            return self._ordinary_batch_native(text, threads)

        def short_row(row):
            return isinstance(row, str) and len(row) < _INTERPRETED_SCAN_LIMIT

        if all(map(short_row, text)):
            return self._ordinary_batch_native(text, threads)

        native_rows = []
        fallback_rows = []
        for index, row in enumerate(text):
            group = native_rows if short_row(row) else fallback_rows
            group.append((index, row))

        output: list[list[int]] = [[]] * len(text)
        try:
            for encode, group in (
                (self._ordinary_batch_native, native_rows),
                (self._ordinary_batch_fallback, fallback_rows),
            ):
                if group:
                    encoded = encode([row for _, row in group], threads)
                    for (index, _), ids in zip(group, encoded):
                        output[index] = ids
        except (KeyError, TypeError, ValueError, pcre.PcreError):
            # A later item can fail in the first partition. Revisit only the
            # failing batch in input order to expose the earliest row's error.
            for row in text:
                self.encode_ordinary(row)
            raise
        return output

    def encode_ordinary_batch_flat(
        self, text: list[str], *, threads: int | None = None
    ) -> list[int]:
        """Encode several documents into one flat id list.

        Avoids materializing one Python list per row when the caller only
        needs the concatenation (large single-document chunking).
        """
        threads = self._threads(threads)
        if self._native_encoder is not None and self._native_scan_is_linear:
            try:
                return self._native_encoder.encode_batch_flat(text, threads)
            except UnicodeEncodeError:
                pass
        return [
            token
            for row in self.encode_ordinary_batch(text, threads=threads)
            for token in row
        ]

    def encode_batch(
        self,
        text: list[str],
        *,
        threads: int | None = None,
        allowed_special=frozenset(),
        disallowed_special="all",
    ) -> list[list[int]]:
        def encode_one(item):
            return self.encode(
                item,
                allowed_special=allowed_special,
                disallowed_special=disallowed_special,
            )

        return map_batch(
            encode_one,
            text,
            self._threads(threads),
            auto_parallel=False,
        )

    def decode_batch(
        self,
        batch: Sequence[Sequence[int]],
        *,
        errors: str = "replace",
        threads: int | None = None,
    ) -> list[str]:
        threads = self._threads(threads)
        if (
            threads in (0, 1)
            and type(self) is Encoding
            and "decode" not in vars(self)
            and type(batch) in (list, tuple)
            and len(batch) <= 16
            and type(errors) is str
            and errors == "replace"
            and not self._has_wide_special_id
        ):
            decode_batch = getattr(self._native_encoder, "decode_small_batch", None)
            if decode_batch is not None:
                decoded = decode_batch(batch)
                if decoded is not None:
                    return decoded
        return map_batch(
            lambda ids: self.decode(ids, errors),
            batch,
            threads,
            auto_parallel=True,
            worker_default=self._automatic_decode_threads,
        )

    def _raise_disallowed(self, token: str):
        raise ValueError(
            f"Encountered text corresponding to disallowed special token {token!r}.\n"
            "If you want this text to be encoded as a special token, pass it to `allowed_special`, e.g. "
            f"`allowed_special={{{token!r}, ...}}`.\n"
            "If you want this text to be encoded as normal text, disable the check for this token by passing "
            f"`disallowed_special=(enc.special_tokens_set - {{{token!r}}})`.\n"
            "To disable this check for all special tokens, pass `disallowed_special=()`.\n"
        )

    def _has_special_prefix(self, text: str) -> bool:
        """Return whether any added-token two-character prefix occurs."""
        for first, seconds in self._special_prefix_groups.items():
            position = text.find(first)
            while position >= 0:
                if position + 1 < len(text) and text[position + 1] in seconds:
                    return True
                position = text.find(first, position + 1)
        return False

    def encode(
        self,
        text: str,
        *,
        allowed_special: str | AbstractSet[str] = frozenset(),
        disallowed_special: str | Collection[str] = "all",
    ) -> list[int]:
        # Surrogate repair cannot introduce an ASCII special-token prefix.
        if disallowed_special == "all" and (
            allowed_special == "all"
            or isinstance(allowed_special, (set, frozenset))
        ):
            if self._special_ascii_prefix and self._special_ascii_prefix not in text:
                return self.encode_ordinary(text)
            if self._special_prefixes and not self._has_special_prefix(text):
                return self.encode_ordinary(text)
        if allowed_special == "all":
            allowed_special = self._all_special_tokens
        if disallowed_special == "all":
            disallowed_special = (
                ()
                if allowed_special is self._all_special_tokens
                else self._all_special_tokens - allowed_special
            )
        blocked = (
            _special_regex(frozenset(disallowed_special))
            if disallowed_special
            else None
        )
        allowed = self._special_regex
        if allowed_special is not self._all_special_tokens:
            allowed = _special_regex(
                self._all_special_tokens.intersection(allowed_special)
            )
        if blocked is None and allowed is None:
            return self.encode_ordinary(text)

        try:
            subject = str.encode(text)
        except UnicodeEncodeError:
            text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
            subject = text.encode()

        if blocked is not None:
            match = next(blocked.finditer(subject), None)
            if match is not None:
                self._raise_disallowed(match.group().decode())
        if allowed is None:
            return self.encode_ordinary(text)

        # Byte offsets avoid walking the Unicode prefix again for each match.
        # Every literal starts and ends on a UTF-8 code point boundary.
        output: list[int] = []
        start = 0
        for match in allowed.finditer(subject):
            end = match.start()
            if start < end:
                span = subject[start:end].decode()
                self._encode_ordinary_range(span, 0, len(span), output)
            output.append(self._special_tokens[match.group().decode()])
            start = match.end()
        if start == 0:
            return self.encode_ordinary(text)
        if start < len(subject):
            span = subject[start:].decode()
            self._encode_ordinary_range(span, 0, len(span), output)
        return output

    def encode_single_token(self, text_or_bytes: str | bytes) -> int:
        if isinstance(text_or_bytes, str):
            text_or_bytes = text_or_bytes.encode("utf-8")
        if not isinstance(text_or_bytes, bytes):
            raise TypeError("text_or_bytes must be str or bytes")
        token_id = self._token_ids.get(text_or_bytes)
        if token_id is not None:
            return token_id
        try:
            special = text_or_bytes.decode("utf-8")
        except UnicodeDecodeError:
            special = None
        if special is not None and special in self._special_tokens:
            return self._special_tokens[special]
        raise KeyError(text_or_bytes)

    def encode_single_piece(self, text_or_bytes: str | bytes) -> list[int]:
        if isinstance(text_or_bytes, str):
            text_or_bytes = text_or_bytes.encode("utf-8")
        token = self._mergeable_ranks.get(text_or_bytes)
        if token is not None:
            return [self._token_ids[text_or_bytes]]
        if self._native_encoder is not None:
            return self._native_encoder.encode_single_piece(text_or_bytes)
        self._ensure_backend()
        ids = self._merge(text_or_bytes, self._mergeable_ranks)
        if self._id_by_rank is not None:
            ids = [self._id_by_rank[rank] for rank in ids]
        return ids

    def decode_bytes(self, tokens: Sequence[int]) -> bytes:
        if self._native_encoder is not None and not self._has_wide_special_id:
            # The native attempt may consume an iterable before requesting
            # the special-token-capable fallback.
            if type(tokens) not in (list, tuple):
                tokens = tuple(tokens)
            try:
                return self._native_encoder.decode_bytes(tokens)
            except KeyError:
                pass  # Special and decode-only tokens use the Python decoder.
        return self._decode_fallback(tokens)

    def _decode_fallback(self, tokens: Sequence[int]) -> bytes:
        self._ensure_backend()
        return self._decode_bytes(map(integer_index, tokens), self._decoder)

    def decode(self, tokens: Sequence[int], errors: str = "replace") -> str:
        if self._native_encoder is not None and not self._has_wide_special_id:
            if type(tokens) not in (list, tuple):
                tokens = tuple(tokens)
            try:
                return self._native_encoder.decode_str(tokens, errors)
            except KeyError:
                pass  # Special and decode-only tokens use the Python decoder.
        return self._decode_fallback(tokens).decode("utf-8", errors=errors)

    def decode_single_token_bytes(self, token: int) -> bytes:
        return self._decoder[integer_index(token)]

    def decode_tokens_bytes(self, tokens: Sequence[int]) -> list[bytes]:
        return [self.decode_single_token_bytes(token) for token in tokens]

    def token_byte_values(self) -> list[bytes]:
        return sorted(self._token_ids)

    def is_special_token(self, token: int) -> bool:
        return token in self._special_token_values

    def __getstate__(self):
        state = {
            "name": self.name,
            "pat_str": self._pat_str,
            "engine_config": self._engine_config,
            "runtime": self._runtime,
            "mergeable_ranks": self._mergeable_ranks.copy(),
            "special_tokens": self._special_tokens.copy(),
        }
        if self._split_mode != "none":
            state["split_mode"] = self._split_mode
        if self._token_ids != self._mergeable_ranks:
            state["token_ids"] = self._token_ids.copy()
        return state

    def __setstate__(self, state):
        self.__init__(**state)


__all__ = ["Encoding", "byte_pair_encode", "load_tiktoken_bpe", "read_file"]
