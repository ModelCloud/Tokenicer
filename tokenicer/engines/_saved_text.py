# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

"""Text stages from a saved tokenizer graph."""

import base64
import os
import sys
import unicodedata
from array import array
from bisect import bisect_right
from collections import Counter
from functools import cache, lru_cache, partial
from itertools import groupby, pairwise
from string import hexdigits
from threading import Lock

import pcre

from ._kernels import _Normalizer
from ._saved_unicode9 import (
    ASSIGNED,
    BERT_NONSPACING,
    CONTROL,
    MARK,
    PUNCTUATION,
    SCRIPT_STARTS,
    SCRIPT_VALUES,
)
from .sentencepiece_model_pb2 import NormalizerSpec, TrainerSpec
from .tiktoken import _flatten_nested_classes, _translate_rust_class_intersection
from .wordpiece import _tokenize_chinese_chars

BYTE_PATTERN = (
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
)
SPACE = (
    " \t\n\r\v\f\x85\xa0\u1680"
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000"
)


def byte_alphabet():
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    next_char = 256
    alphabet = {}
    for byte in range(256):
        if byte in direct:
            alphabet[byte] = chr(byte)
        else:
            alphabet[byte] = chr(next_char)
            next_char += 1
    return alphabet


BYTE_ENCODER = tuple(byte_alphabet().values())
BYTE_DECODER = {character: byte for byte, character in enumerate(BYTE_ENCODER)}
_BYTE_TRANSLATION = str.maketrans(
    {byte: char for byte, char in enumerate(BYTE_ENCODER) if byte != ord(char)}
)


def byte_encode(text):
    return text.encode().decode("latin-1").translate(_BYTE_TRANSLATION)


def byte_decode(tokens):
    raw = bytearray()
    for token in tokens:
        if all(character in BYTE_DECODER for character in token):
            raw.extend(BYTE_DECODER[character] for character in token)
        else:
            raw.extend(token.encode())
    return [raw.decode(errors="replace")]


@cache
def _host_has_saved_categories():
    letter = pcre.compile(r"\p{L}")
    return bool(letter.fullmatch("\U000105c9")) and not letter.fullmatch("\U00016ea0")


_QWEN_UNICODE_UNBUILT = object()
_qwen_unicode_guards = {}
_unicode_guard_lock = Lock()


def _reset_unicode_guard_lock():
    global _unicode_guard_lock
    _unicode_guard_lock = Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_unicode_guard_lock)


def _build_qwen_unicode_guard(*, include_marks=False):
    from ._saved_unicode16 import CATEGORY_RANGES

    # A span is eligible only when both versions agree on membership in
    # each category used by the splitter. Match host ranges in bounded
    # chunks of Unicode scalars.
    endpoints = {
        category: Counter(
            point
            for label, ranges in CATEGORY_RANGES.items()
            if label.startswith(category)
            for point in ranges
        )
        for category in (("L", "M", "N") if include_marks else ("L", "N"))
    }
    patterns = {category: pcre.compile(rf"\p{{{category}}}+") for category in endpoints}
    # The scanner also classifies letters matched by contraction case folds
    # as L. If any fold reached a non-letter, its classification and the
    # scanner's fallback regex would need different guards.
    unexpected_fold = pcre.compile(r"(?!\p{L})(?i:[delmrstv])")
    merged = _unicode_disagreement_ranges(endpoints, patterns, unexpected_fold)
    if merged is None:
        return None
    if not merged:
        return pcre.compile(r"(?!)")
    return _compile_unicode_guard(merged)


def _compile_unicode_guard(ranges):
    exact = f"[{_unicode_class_contents(ranges)}]"
    # An interpreted PCRE scan checks many disjoint supplementary ranges
    # per character. Bridge small gaps for the scan, then verify the same
    # scalar against the exact class. Never broaden the fallback decision.
    coarse = []
    for start, stop in ranges:
        if coarse and coarse[-1][0] >= 0x10000 and start - coarse[-1][1] <= 0x4000:
            coarse[-1] = coarse[-1][0], stop
        else:
            coarse.append((start, stop))
    if len(coarse) * 2 >= len(ranges):
        return pcre.compile(exact)
    return pcre.compile(f"[{_unicode_class_contents(coarse)}](?<={exact})")


def _unicode_disagreement_ranges(endpoints, patterns, unexpected_fold=None):
    """Union of scalar ranges where any host property differs from its table."""
    utf32 = "utf-32-le" if sys.byteorder == "little" else "utf-32-be"
    for start, stop in ((0, 0xD800), (0xE000, 0x110000)):
        for first in range(start, stop, 0x10000):
            points = array("I", range(first, min(first + 0x10000, stop)))
            text = points.tobytes().decode(utf32)
            if unexpected_fold is not None and unexpected_fold.search(text) is not None:
                return None
            for category, pattern in patterns.items():
                counts = endpoints[category]
                for match in pattern.finditer(text):
                    left, right = match.span()
                    counts[first + left] += 1
                    counts[first + right] += 1
    mismatches = []
    for counts in endpoints.values():
        # Odd endpoints remain after XOR of the host and saved ranges.
        odd = sorted(point for point, count in counts.items() if count % 2)
        mismatches.extend(zip(odd[::2], odd[1::2]))
    merged = []
    for first, stop in sorted(mismatches):
        if merged and first <= merged[-1][1]:
            first, previous_stop = merged[-1]
            merged[-1] = first, max(previous_stop, stop)
        else:
            merged.append((first, stop))
    return merged


def _unicode_class_contents(ranges):
    return "".join(
        rf"\x{{{first:x}}}"
        if stop == first + 1
        else rf"\x{{{first:x}}}-\x{{{stop - 1:x}}}"
        for first, stop in ranges
    )


def _kimi_unicode_compatibility():
    if _host_has_saved_categories():
        return None
    with _unicode_guard_lock:
        return _build_kimi_unicode_compatibility()


@cache
def _build_kimi_unicode_compatibility():
    from ._saved_unicode16 import CATEGORY_RANGES, HAN_SCRIPT_RANGES

    categories = {
        "letters_numbers": ("L", "N"),
        "upper": ("Lu", "Lt", "Lm", "Lo", "M"),
        "lower": ("Ll", "Lm", "Lo", "M"),
        "number": ("N",),
    }
    endpoints = {
        name: Counter(
            point
            for label, ranges in CATEGORY_RANGES.items()
            if label.startswith(members)
            for point in ranges
        )
        for name, members in categories.items()
    }
    endpoints["han"] = Counter(HAN_SCRIPT_RANGES)
    patterns = {
        name: pcre.compile(
            "[" + "".join(rf"\p{{{member}}}" for member in members) + "]+"
        )
        for name, members in categories.items()
    }
    patterns["han"] = pcre.compile(r"\p{sc:Han}+")
    differing = _unicode_disagreement_ranges(endpoints, patterns)
    if not differing:
        return None

    han = _unicode_class_contents(zip(HAN_SCRIPT_RANGES[::2], HAN_SCRIPT_RANGES[1::2]))
    classes = {
        "han": f"[{han}]",
        "prefix": r"[^\r\n\p{L}\p{N}]",
        "upper": r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]",
        "lower": r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]",
        "number": r"\p{N}",
        "punctuation": r"[^\p{White_Space}\p{L}\p{N}]",
    }
    # Define each large Unicode range once to stay within PCRE2's code limit.
    definitions = "".join(
        f"(?<{name}>{_saved_categories(pattern)})" for name, pattern in classes.items()
    )
    upper = r"(?:(?!(?&han))(?&upper))"
    lower = r"(?:(?!(?&han))(?&lower))"
    contractions = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    pattern = (
        f"(?(DEFINE){definitions})"
        rf"(?:(?&han)+|(?&prefix)?{upper}*{lower}+{contractions}"
        rf"|(?&prefix)?{upper}+{lower}*{contractions}"
        r"|(?&number){1,3}| ?(?&punctuation)+[\r\n]*"
        r"|\p{White_Space}*[\r\n]+|\p{White_Space}+(?!\P{White_Space})|\p{White_Space}+)"
    )
    guard = bytearray(0x110000 // 8)
    for start, stop in differing:
        for point in range(start, stop):
            guard[point >> 3] |= 1 << (point & 7)
    return pattern, bytes(guard)


def _qwen_unicode_span_qualifies(text, *, include_marks=False):
    guard = _qwen_unicode_guards.get(include_marks, _QWEN_UNICODE_UNBUILT)
    if guard is _QWEN_UNICODE_UNBUILT:
        with _unicode_guard_lock:
            if include_marks not in _qwen_unicode_guards:
                try:
                    _qwen_unicode_guards[include_marks] = _build_qwen_unicode_guard(
                        include_marks=include_marks
                    )
                except pcre.error:
                    _qwen_unicode_guards[include_marks] = None
            guard = _qwen_unicode_guards[include_marks]
    try:
        return guard is not None and guard.search(text) is None
    except pcre.error:
        return False


@cache
def _category_contents(category, complement):
    from ._saved_unicode16 import CATEGORY_RANGES

    if category in CATEGORY_RANGES:
        keys = (category,)
    elif category in {"L", "M", "N", "P", "S", "Z", "C"}:
        keys = tuple(key for key in CATEGORY_RANGES if key.startswith(category))
    else:
        return None
    ranges = sorted(
        (start, stop)
        for key in keys
        for start, stop in zip(CATEGORY_RANGES[key][::2], CATEGORY_RANGES[key][1::2])
    )
    if complement:
        ranges = [(0, 0), *ranges, (0x110000, 0x110000)]
        ranges = [
            (left[1], right[0])
            for left, right in pairwise(ranges)
            if left[1] < right[0]
        ]
    merged = []
    for start, stop in ranges:
        if merged and merged[-1][1] == start:
            merged[-1] = merged[-1][0], stop
        else:
            merged.append((start, stop))
    # PCRE UTF patterns cannot mention surrogate code units.
    scalar_ranges = [
        (max(start, low), min(stop, high))
        for start, stop in merged
        for low, high in ((0, 0xD800), (0xE000, 0x110000))
        if max(start, low) < min(stop, high)
    ]
    return "".join(
        f"\\x{{{start:x}}}"
        if stop == start + 1
        else f"\\x{{{start:x}}}-\\x{{{stop - 1:x}}}"
        for start, stop in scalar_ranges
    )


def _saved_categories(pattern):
    # A wheel can use the system PCRE2, with a Unicode version different
    # from the saved graph dialect. Only that case needs explicit ranges.
    if "\\p{" not in pattern and "\\P{" not in pattern:
        return pattern
    if _host_has_saved_categories():
        return pattern
    output = []
    in_class = False
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if char == "\\" and index + 1 < len(pattern):
            mode = pattern[index + 1 : index + 3]
            if mode in ("p{", "P{"):
                stop = pattern.find("}", index + 3)
                if stop >= 0:
                    category = pattern[index + 3 : stop]
                    explicit = _category_contents(category, in_class and mode == "P{")
                    if explicit:
                        prefix = "" if in_class else "[^" if mode == "P{" else "["
                        suffix = "" if in_class else "]"
                        output.append(prefix + explicit + suffix)
                        index = stop + 1
                        continue
            output.append(pattern[index : index + 2])
            index += 2
            continue
        if char == "[":
            in_class = True
        elif char == "]":
            in_class = False
        output.append(char)
        index += 1
    return "".join(output)


def _saved_regex_pattern(pattern):
    # The saved graph dialect uses line anchors and m for dot-all.
    pattern = _translate_rust_class_intersection(_flatten_nested_classes(pattern))
    pattern = pcre.sub(
        r"\(\?([imsx-]+)(?=[:)])",
        lambda match: "(?" + match[1].translate(str.maketrans("ms", "sm")),
        pattern,
    )
    escapes = {
        "h": r"\p{AHex}",
        "H": r"\P{AHex}",
        "v": r"\x0b",
        "V": "V",
        # Some system PCRE2 releases include U+180E in \s.
        "s": r"\p{White_Space}",
        "S": r"\P{White_Space}",
    }
    pattern = pcre.sub(
        r"\\([\\hHvVsS])", lambda match: escapes.get(match[1], match[0]), pattern
    )
    return _saved_categories(pattern)


def _saved_regex(pattern):
    return pcre.compile(_saved_regex_pattern(pattern), pcre.MULTILINE)


@cache
def _byte_split_pattern():
    return _saved_regex(BYTE_PATTERN)


@cache
def _whitespace_pattern():
    from ._saved_unicode16 import ADDITIONAL_WORD_RANGES

    extra = "".join(
        rf"\x{{{first:x}}}-\x{{{stop - 1:x}}}"
        for first, stop in zip(
            ADDITIONAL_WORD_RANGES[::2], ADDITIONAL_WORD_RANGES[1::2], strict=True
        )
    )
    word = r"\p{L}\p{M}\p{Nl}\p{Nd}\p{Pc}" + extra
    return _saved_regex(f"[{word}]+|[^{word}\\s]+")


def _literal_fold(pattern):
    match = pcre.fullmatch(r"\(\?i\)([\p{L}]+)|\(\?i:([\p{L}]+)\)", pattern)
    return (match[1] or match[2]).casefold() if match else None


def _fold_spans(text, needle):
    # Map full Unicode folds back to source boundaries, so a match cannot
    # consume half of a character that folds to several code points.
    parts = []
    offsets = {0: 0}
    size = 0
    for end, character in enumerate(text, 1):
        folded = character.casefold()
        parts.append(folded)
        size += len(folded)
        offsets[size] = end
    haystack = "".join(parts)
    start = 0
    while (found := haystack.find(needle, start)) >= 0:
        end = found + len(needle)
        if found in offsets and end in offsets:
            yield offsets[found], offsets[end]
            start = end
        else:
            start = found + 1


def _match_spans(regex, text):
    # Oniguruma advances by one character after an empty match, and ignores
    # an empty match at the end of the preceding nonempty match.
    position = 0
    last_end = -1
    while position <= len(text):
        for match in regex.finditer(text, position):
            start, end = match.span()
            if start != end:
                yield start, end
                last_end = end
                continue
            if start != last_end:
                yield start, end
            last_end = end
            # Restart at the next character. The PCRE iterator would first
            # retry a nonempty match at the same position.
            position = end + 1
            break
        else:
            return


def _literal_alternatives(pattern):
    metacharacters = ".^$*+?{}[]()|\\"
    alternatives = []
    literal = []
    escaped = False
    for character in pattern:
        if escaped:
            if character not in metacharacters:
                return None
            escaped = False
        elif character == "\\":
            escaped = True
            continue
        elif character == "|":
            if not literal:
                return None
            alternatives.append("".join(literal))
            literal.clear()
            continue
        elif character in metacharacters:
            return None
        literal.append(character)
    if escaped or not literal:
        return None
    alternatives.append("".join(literal))
    return alternatives


def _literal_split_spans(alternatives):
    groups = {}
    for priority, literal in enumerate(alternatives):
        widths = groups.setdefault(literal[0], {})
        widths.setdefault(len(literal), {}).setdefault(literal, priority)

    by_initial = {initial: tuple(widths.items()) for initial, widths in groups.items()}
    no_match = len(alternatives)

    def spans(text):
        start = 0
        length = len(text)
        while start < length:
            best = no_match
            stop = start
            for width, choices in by_initial.get(text[start], ()):
                end = start + width
                priority = choices.get(text[start:end], best)
                if priority < best:
                    best = priority
                    stop = end
            if stop > start:
                yield start, stop
                start = stop
            else:
                start += 1

    return spans


def _spans(pattern):
    if "String" in pattern:
        regex = pcre.compile(pcre.escape(pattern["String"]))
    elif "Regex" in pattern:
        source = pattern["Regex"]
        if needle := _literal_fold(source):
            return lambda text: _fold_spans(text, needle)
        try:
            regex = _saved_regex(source)
        except pcre.PcreErrorPatternTooLarge:
            # A fully literal disjunction needs only leftmost-first text
            # matching. Keep the saved alternatives' order at each start.
            alternatives = _literal_alternatives(source)
            if alternatives is None:
                raise
            return _literal_split_spans(alternatives)
    else:
        raise ValueError("Tokenicer: invalid saved text pattern")
    return lambda text: _match_spans(regex, text)


def _replace(spans, replacement, text):
    if not text:
        return text
    output = []
    cursor = 0
    for start, end in spans(text):
        output.extend((text[cursor:start], replacement))
        cursor = end
    output.append(text[cursor:])
    return "".join(output)


_NMT_REPLACEMENTS = dict.fromkeys(
    map(ord, "\t\n\f\r\u1680\u200b\u200c\u200d\u200e\u200f\u2028\u2029▁\ufeff\ufffd"),
    " ",
)
_NMT_REPLACEMENTS.update(
    dict.fromkeys(
        (*range(1, 9), 11, *range(14, 32), 0x7F, 0x8F, 0x9F),
        None,
    )
)


def _in_ranges(ranges, char):
    return bool(bisect_right(ranges, ord(char)) % 2)


def _normalize_unicode(form, text):
    if text.isascii():
        return text
    # NFC is closed under taking substrings. Each span of Unicode 9 assigned
    # characters in already-NFC text is normalized under Unicode 9 as well.
    if form == "NFC" and type(text) is str and unicodedata.is_normalized(form, text):
        return text
    # Newer characters were inert, with combining class zero, in Unicode 9.
    # Python's normalization is stable for text already assigned in Unicode 9.
    output = []
    start = 0
    for end, character in enumerate(text):
        if not _in_ranges(ASSIGNED, character):
            output.extend((unicodedata.normalize(form, text[start:end]), character))
            start = end + 1
    output.append(unicodedata.normalize(form, text[start:]))
    return "".join(output)


def _unicode9_combining_class(char):
    return unicodedata.combining(char) if _in_ranges(ASSIGNED, char) else 0


def _ordered_nfc_source_offsets(source, normalized):
    """Map NFC scalars when they consume ordered, whole source scalars."""
    origins = array("Q")
    cursor = 0
    length = len(source)
    previous_class = 0
    for char in normalized:
        if char.isascii() and cursor < length and source[cursor] == char:
            origins.append(cursor)
            cursor += 1
            previous_class = 0
            continue
        # If both sides decompose to this same ordered stream, the Rust
        # normalization alignment consumes each contiguous original group
        # and attaches the composed scalar to that group's first character.
        decomposed = _normalize_unicode("NFD", char)
        for scalar in decomposed:
            combining_class = _unicode9_combining_class(scalar)
            if combining_class and combining_class < previous_class:
                return None
            previous_class = combining_class
        origins.append(cursor)
        if cursor < length and source[cursor] == char:
            cursor += 1
            continue
        matched = 0
        while matched < len(decomposed) and cursor < length:
            unit = _normalize_unicode("NFD", source[cursor])
            if not decomposed.startswith(unit, matched):
                return None
            matched += len(unit)
            cursor += 1
        if matched != len(decomposed):
            return None
    return origins if cursor == length else None


def _nfc_decomposition(source):
    pending = []
    for original in source:
        for index, char in enumerate(_normalize_unicode("NFD", original)):
            combining_class = _unicode9_combining_class(char)
            unit = combining_class, char, int(index != 0)
            if combining_class:
                pending.append(unit)
                continue
            if pending:
                pending.sort(key=lambda item: item[0])
                yield from pending
                pending.clear()
            yield unit
    pending.sort(key=lambda item: item[0])
    yield from pending


def _recomposed_nfc_source_offsets(source, normalized):
    composed = []
    starter_index = None
    last_class = 0
    for combining_class, char, delta in _nfc_decomposition(source):
        if starter_index is not None and (
            not last_class or last_class < combining_class
        ):
            starter, starter_delta = composed[starter_index]
            if _in_ranges(ASSIGNED, starter) and _in_ranges(ASSIGNED, char):
                combined = unicodedata.normalize("NFC", starter + char)
                if len(combined) == 1 and _in_ranges(ASSIGNED, combined):
                    composed[starter_index] = combined, starter_delta + delta - 1
                    continue
        if not combining_class:
            starter_index = len(composed)
        composed.append((char, delta))
        last_class = combining_class
    if "".join(char for char, _ in composed) != normalized:
        return None

    # Tokenizers' normalization alignment carries a delta of +1 for an
    # inserted scalar. It shares the previous source scalar's coordinates.
    # A negative delta consumes that many additional source scalars.
    origins = array("Q")
    cursor = 0
    for _, delta in composed:
        if delta == 1:
            if not cursor:
                return None
            origins.append(cursor - 1)
        else:
            if cursor >= len(source):
                return None
            origins.append(cursor)
            cursor += 1 - delta
    return origins if cursor == len(source) else None


def _nfc_source_offsets(source, normalized):
    # ASCII whitespace separates independent normalization spans. Matching
    # ends outside those boundaries retain their original coordinates.
    boundaries = " \t\n\r\v\f"
    start = suffix = 0
    for index, (before, after) in enumerate(zip(source, normalized), 1):
        if before != after:
            break
        if before in boundaries:
            start = index
    for width in range(1, min(len(source), len(normalized)) - start + 1):
        before = source[-width]
        if before != normalized[-width]:
            break
        if before in boundaries:
            suffix = width

    stop = len(source) - suffix
    original_span = source[start:stop]
    normalized_span = normalized[start : len(normalized) - suffix]
    origins = _ordered_nfc_source_offsets(original_span, normalized_span)
    if origins is None:
        origins = _recomposed_nfc_source_offsets(original_span, normalized_span)
    if origins is None or (not start and not suffix):
        return origins
    result = array("Q", range(start))
    result.extend(start + origin for origin in origins)
    result.extend(range(stop, len(source)))
    return result


def _remove_marks(marks, text):
    if text.isascii():
        return text
    return "".join(char for char in text if not _in_ranges(marks, char))


_BERT_ASCII_CLEAN = dict.fromkeys((*range(32), 127))
_BERT_ASCII_CLEAN.update(dict.fromkeys(map(ord, "\t\n\r"), ord(" ")))


def _bert(node, text):
    lower = node.get("lowercase", True)
    clean = node.get("clean_text", True)
    if text.isascii():
        if clean:
            text = text.translate(_BERT_ASCII_CLEAN)
        return text.lower() if lower else text
    strip = node.get("strip_accents")
    if clean:
        text = "".join(
            " " if char in SPACE else char
            for char in text
            if char in "\t\n\r" or (char != "\ufffd" and not _in_ranges(CONTROL, char))
        )
    if node.get("handle_chinese_chars", True):
        text = _tokenize_chinese_chars(text)
    if lower if strip is None else strip:
        text = _remove_marks(BERT_NONSPACING, _normalize_unicode("NFD", text))
    if lower:
        text = "".join(character.lower() for character in text)
    return text


def _saved_precompiled(blob):
    from ._saved_grapheme import graphemes

    spec = NormalizerSpec()
    spec.precompiled_charsmap = blob
    compiled = _Normalizer(spec, TrainerSpec())
    trie, normalized = compiled.trie, compiled.normalized
    if trie is None or not trie.units:
        return str

    # Only scalar and short-cluster lookups enter this cache. Keys are at
    # most five bytes and values are offsets into the original charsmap.
    @lru_cache(maxsize=256)
    def replacement_offsets(raw):
        end = raw.find(b"\0")
        match = next(
            trie.common_prefix_search(raw, 0, len(raw) if end < 0 else end), None
        )
        if match is None:
            return None
        start, _ = match
        end = normalized.find(b"\0", start)
        return start, None if end < 0 else end

    def replacement(raw):
        offsets = replacement_offsets(raw)
        return None if offsets is None else normalized[slice(*offsets)].decode()

    ascii_replacements = {
        codepoint: result
        for codepoint in range(128)
        if (result := replacement(bytes((codepoint,)))) is not None
    }

    def scalar(char):
        if char.isascii():
            return ascii_replacements.get(ord(char), char)
        result = replacement(char.encode())
        return char if result is None else result

    def normalize(text):
        if text.isascii() and "\r\n" not in text:
            return text.translate(ascii_replacements)
        output = []
        for grapheme in graphemes(text):
            if len(grapheme) == 1:
                output.append(scalar(grapheme))
                continue
            raw = grapheme.encode()
            # Saved graphs look up a short cluster's shortest trie prefix.
            # Long clusters and unmatched short clusters use scalar lookups.
            if len(raw) < 6 and (result := replacement(raw)) is not None:
                output.append(result)
            else:
                output.extend(map(scalar, grapheme))
        return "".join(output)

    return normalize


def normalizer(node, *, duplicate_empty_prefix=True):
    if node is None:
        return str
    kind = node["type"]
    if kind == "Sequence":
        stages = tuple(map(normalizer, node["normalizers"]))

        def normalize(text):
            for stage in stages:
                text = stage(text)
            return text

        return normalize
    if kind in ("NFC", "NFD", "NFKC", "NFKD"):
        return partial(_normalize_unicode, kind)
    if kind == "Lowercase":
        return lambda text: "".join(character.lower() for character in text)
    if kind == "StripAccents":
        return partial(_remove_marks, MARK)
    if kind == "Nmt":
        return lambda text: text.translate(_NMT_REPLACEMENTS)
    if kind == "BertNormalizer":
        return partial(_bert, node)
    if kind == "ByteLevel":
        return byte_encode
    if kind == "Strip":
        left, right = node.get("strip_left", True), node.get("strip_right", True)
        if left and right:
            return lambda text: text.strip(SPACE)
        if left:
            return lambda text: text.lstrip(SPACE)
        if right:
            return lambda text: text.rstrip(SPACE)
        return str
    if kind == "Prepend":
        return lambda text: node["prepend"] + text if text else text
    if kind == "Replace":
        pattern = node["pattern"]
        literal = pattern.get("String")
        replacement = node["content"]
        if literal == "":
            return lambda text: (
                replacement * (2 if duplicate_empty_prefix else 1)
                + replacement.join(text)
                + replacement
                if text
                else text
            )
        if isinstance(literal, str) and isinstance(replacement, str):
            literal.encode("utf-8")
            return lambda text: str.replace(text, literal, replacement)
        return partial(_replace, _spans(pattern), replacement)
    if kind == "Precompiled":
        return _saved_precompiled(
            base64.b64decode(node["precompiled_charsmap"], validate=True)
        )
    raise ValueError(f"Tokenicer: unsupported saved normalizer {kind!r}")


def _split(spans, behavior, invert, text):
    runs = []
    cursor = 0
    for start, end in spans(text):
        if start > cursor:
            runs.append((text[cursor:start], invert))
        if end > start:
            runs.append((text[start:end], not invert))
        cursor = end
    if cursor < len(text):
        runs.append((text[cursor:], invert))
    if behavior == "Isolated":
        return [part for part, _ in runs]
    if behavior == "Removed":
        return [part for part, selected in runs if not selected]
    if behavior == "MergedWithNext":
        reversed_runs = [(part[::-1], selected) for part, selected in reversed(runs)]
        return [
            part[::-1]
            for part in reversed(_merge_runs(reversed_runs, "MergedWithPrevious"))
        ]
    return _merge_runs(runs, behavior)


def _merge_runs(runs, behavior):
    output = []
    previous = None
    for part, selected in runs:
        merge = (
            selected and previous is False
            if behavior == "MergedWithPrevious"
            else previous is selected
        )
        if merge:
            output[-1].append(part)
        else:
            output.append([part])
        previous = selected
    return ["".join(parts) for parts in output]


def _byte_level(prefix_space, use_regex, text, _first):
    if prefix_space and not text.startswith(" "):
        text = " " + text
    parts = _byte_split_pattern().findall(text) if use_regex else (text,)
    return [byte_encode(part) for part in parts]


def _metaspace(replacement, scheme, split, text, first):
    value = text.replace(" ", replacement)
    if (scheme == "always" or (scheme == "first" and first)) and not value.startswith(
        replacement
    ):
        value = replacement + value
    if not split:
        return [value]
    return [value[start:end] for start, end in _split_at_delimiter(value, replacement)]


def _split_at_delimiter(text, delimiter):
    start = 0
    pos = text.find(delimiter, 1)
    while pos >= 0:
        yield start, pos
        start = pos
        pos = text.find(delimiter, pos + len(delimiter))
    if start < len(text):
        yield start, len(text)


@cache
def _bert_pretokenizer_pattern():
    # The saved BERT pre-tokenizer uses Unicode 9 punctuation plus the
    # ASCII punctuation ranges. Use those exact ranges on every host.
    punctuation = r"\x{21}-\x{2f}\x{3a}-\x{40}\x{5b}-\x{60}\x{7b}-\x{7e}"
    punctuation += "".join(
        rf"\x{{{start:x}}}-\x{{{end - 1:x}}}"
        for start, end in zip(PUNCTUATION[::2], PUNCTUATION[1::2], strict=True)
    )
    whitespace = "".join(rf"\x{{{ord(char):x}}}" for char in SPACE)
    return f"[{punctuation}]|[^{punctuation}{whitespace}]+"


def _bert_pretokenize(text, _first):
    output = []
    start = 0
    for index, char in enumerate(text):
        whitespace = char in SPACE
        punctuation = (
            33 <= ord(char) <= 47
            or 58 <= ord(char) <= 64
            or 91 <= ord(char) <= 96
            or 123 <= ord(char) <= 126
            or _in_ranges(PUNCTUATION, char)
        )
        if whitespace or punctuation:
            if index > start:
                output.append(text[start:index])
            if punctuation:
                output.append(char)
            start = index + 1
    if start < len(text):
        output.append(text[start:])
    return output


def _unicode_scripts(text, _first):
    pieces = []
    script = None
    start = None
    for index, char in enumerate(text):
        current = (
            0
            if char == " "
            else 1
            if char == "ー"
            else SCRIPT_VALUES[bisect_right(SCRIPT_STARTS, ord(char)) - 1]
        )
        if current and script != current:
            if start is not None:
                pieces.append(text[start:index])
            start = index
            script = current
    if start is not None:
        pieces.append(text[start:])
    return pieces


def pretokenizer(node):
    if node is None:
        return lambda text, _first: [text]
    kind = node["type"]
    if kind == "Sequence":
        stages = tuple(map(pretokenizer, node["pretokenizers"]))

        def tokenize(text, first):
            parts = [text]
            for stage in stages:
                parts = [
                    piece
                    for index, part in enumerate(parts)
                    for piece in stage(part, first and index == 0)
                ]
            return parts

        return tokenize
    if kind == "ByteLevel":
        return partial(
            _byte_level, node.get("add_prefix_space", True), node.get("use_regex", True)
        )
    if kind == "Metaspace":
        return partial(
            _metaspace,
            node.get("replacement", "▁"),
            node.get("prepend_scheme", "always"),
            node.get("split", True),
        )
    if kind == "FixedLength":
        length = node.get("length", 5)
        if type(length) is not int or length <= 0:
            raise ValueError("Tokenicer: fixed pre-tokenizer length must be positive")
        return lambda text, _first: [
            text[i : i + length] for i in range(0, len(text), length)
        ]
    if kind == "UnicodeScripts":
        return _unicode_scripts
    if kind == "Whitespace":
        regex = _whitespace_pattern()
        return lambda text, _first: regex.findall(text)
    if kind == "WhitespaceSplit":
        regex = pcre.compile(r"\P{White_Space}+")
        return lambda text, _first: regex.findall(text)
    if kind == "BertPreTokenizer":
        return _bert_pretokenize
    if kind == "Digits":
        regex = _saved_regex(r"\p{N}" if node.get("individual_digits") else r"\p{N}+")
        return lambda text, _first: _split(
            partial(_match_spans, regex), "Isolated", False, text
        )
    if kind == "Split":
        spans = _spans(node["pattern"])
    elif kind == "Punctuation":
        spans = partial(_match_spans, _saved_regex(r"[!-/:-@\[-`{-~]|\p{P}"))
    elif kind == "CharDelimiterSplit":
        spans = _spans({"String": node["delimiter"]})
    else:
        raise ValueError(f"Tokenicer: unsupported saved pre-tokenizer {kind!r}")
    behavior = node.get(
        "behavior", "Removed" if kind == "CharDelimiterSplit" else "Isolated"
    )
    if behavior not in {
        "Isolated",
        "Removed",
        "MergedWithPrevious",
        "MergedWithNext",
        "Contiguous",
    }:
        raise ValueError(f"Tokenicer: unsupported saved split behavior {behavior!r}")
    return lambda text, _first: _split(spans, behavior, node.get("invert", False), text)


def _byte_fallback_value(token):
    if (
        len(token) == 6
        and token.startswith("<0x")
        and token.endswith(">")
        and (token[3] in hexdigits or token[3] == "+")
        and token[4] in hexdigits
    ):
        return int(token[3:5], 16)
    return None


def _byte_fallback(tokens):
    output = []
    raw = bytearray()
    for token in tokens:
        value = _byte_fallback_value(token)
        if value is not None:
            raw.append(value)
            continue
        if raw:
            output.extend(_decode_bytes(raw))
            raw.clear()
        output.append(token)
    if raw:
        output.extend(_decode_bytes(raw))
    return output


def _decode_bytes(raw):
    try:
        return [raw.decode()]
    except UnicodeDecodeError:
        return ["\ufffd"] * len(raw)


_WORDPIECE_CLEANUP = (
    (" .", "."),
    (" ?", "?"),
    (" !", "!"),
    (" ,", ","),
    (" ' ", "'"),
    (" n't", "n't"),
    (" 'm", "'m"),
    (" do not", " don't"),
    (" 's", "'s"),
    (" 've", "'ve"),
    (" 're", "'re"),
)
_WORDPIECE_TRIM_AFTER_SPACE = tuple(
    source[1:]
    for source, replacement in _WORDPIECE_CLEANUP
    if source == " " + replacement and " " not in replacement
)


def _wordpiece_surface(prefix, cleanup, token, *, first):
    if not first:
        if token.startswith(prefix):
            token = token[len(prefix) :]
        elif " " not in token:
            if cleanup and token.startswith(_WORDPIECE_TRIM_AFTER_SPACE):
                # The added separator would be the only space.
                return token
            return " " + token
        else:
            token = " " + token
    if cleanup and " " in token:
        for source, replacement in _WORDPIECE_CLEANUP:
            token = token.replace(source, replacement)
    return token


def _wordpiece_decode(prefix, cleanup, tokens, *, first=True):
    return [
        _wordpiece_surface(prefix, cleanup, token, first=first and index == 0)
        for index, token in enumerate(tokens)
    ]


def _ctc_decode(pad, delimiter, cleanup, tokens):
    output = []
    for token, _ in groupby(tokens):
        token = token.replace(pad, "")
        if cleanup:
            for source, replacement in _WORDPIECE_CLEANUP:
                token = token.replace(source, replacement)
            token = token.replace(delimiter, " ")
        if token:
            output.append(token)
    return output


def decoder(node):
    if node is None:
        return " ".join
    stages = _decoder_stage(node)
    return lambda tokens: "".join(stages(tokens))


def _decoder_stage(node):
    kind = node["type"]
    if kind == "Sequence":
        stages = tuple(map(_decoder_stage, node["decoders"]))

        def decode(tokens):
            for stage in stages:
                tokens = stage(tokens)
            return tokens

        return decode
    if kind == "ByteLevel":
        return byte_decode
    if kind == "ByteFallback":
        return _byte_fallback
    if kind == "CTC":
        return partial(
            _ctc_decode,
            node.get("pad_token", "<pad>"),
            node.get("word_delimiter_token", "|"),
            node.get("cleanup", True),
        )
    if kind == "Fuse":
        return lambda tokens: ["".join(tokens)]
    if kind == "WordPiece":
        return partial(
            _wordpiece_decode, node.get("prefix", "##"), node.get("cleanup", True)
        )
    if kind == "Metaspace":
        replacement = node.get("replacement", "▁")
        prepend = node.get("prepend_scheme", "always") != "never"
        return lambda tokens: [
            token.replace(replacement, "" if prepend and index == 0 else " ")
            for index, token in enumerate(tokens)
        ]
    if kind == "BPEDecoder":
        suffix = node.get("suffix", "</w>")
        return lambda tokens: [
            token.replace(suffix, " " if index + 1 < len(tokens) else "")
            for index, token in enumerate(tokens)
        ]
    if kind == "Replace":
        replace = partial(_replace, _spans(node["pattern"]), node["content"])
        return lambda tokens: list(map(replace, tokens))
    if kind == "Strip":
        char, start, stop = node["content"], node["start"], node["stop"]

        def strip(tokens):
            output = []
            for token in tokens:
                left, right = 0, len(token)
                while left < min(start, right) and token[left] == char:
                    left += 1
                while right > max(left, len(token) - stop) and token[right - 1] == char:
                    right -= 1
                output.append(token[left:right])
            return output

        return strip
    raise ValueError(f"Tokenicer: unsupported saved decoder {kind!r}")
