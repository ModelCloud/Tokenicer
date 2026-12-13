# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

"""Character alignment for qualified saved tokenizer pipelines."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import repeat

from ._saved_text import SPACE, _literal_alternatives, _nfc_source_offsets

_CONTINUATION_BYTES = bytes(range(0x80, 0xC0))
_TRIM_CHARS = SPACE + "Ġ"
_TRIM_EDGES = frozenset(_TRIM_CHARS)
_UNAVAILABLE = "Tokenicer: offsets are unavailable for this saved graph"
_SPACE_TO_METASPACE = {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
_UNIGRAM_METASPACE_PREFIX = {
    "type": "Sequence",
    "normalizers": [
        {"type": "Prepend", "prepend": "▁"},
        _SPACE_TO_METASPACE,
    ],
}
_METASPACE_FIRST = {
    "type": "Metaspace",
    "replacement": "▁",
    "prepend_scheme": "first",
    "split": False,
}


@dataclass
class _AlignedEncoding:
    ids: list[int] = field(default_factory=list)
    tokens: list[str] = field(default_factory=list)
    offsets: list[tuple[int, int]] = field(default_factory=list)
    word_ids: list[int | None] = field(default_factory=list)
    sequence_ids: list[int | None] = field(default_factory=list)
    type_ids: list[int] = field(default_factory=list)
    special_tokens_mask: list[int] = field(default_factory=list)
    attention_mask: list[int] = field(default_factory=list)

    def append_boundary(self, token_id, token, type_id=0):
        self.ids.append(token_id)
        self.tokens.append(token)
        self.offsets.append((0, 0))
        self.word_ids.append(None)
        self.sequence_ids.append(None)
        self.type_ids.append(type_id)
        self.special_tokens_mask.append(1)


def _rows(backend, align, raw_offsets, text):
    source_is_ascii = text.isascii()
    missing = backend._missing_bytes
    normalize = (
        backend.normalize if backend.graph.get("normalizer") is not None else None
    )
    qualify_unicode = backend._native_scan in (
        "ascii",
        "qwen-system",
        "qwen-system-marks",
    )
    check_ascii = raw_offsets or qualify_unicode
    source_bytes = (
        str.encode(text) if not source_is_ascii and (raw_offsets or missing) else None
    )
    piece_index = 0
    for raw, raw_id, raw_start in backend.raw_tokens.split(text):
        origins = None
        if raw_id is None:
            normalized = normalize(raw) if normalize is not None else raw
            if normalized != raw:
                origins = _nfc_source_offsets(raw, normalized)
                if origins is None:
                    raise NotImplementedError(
                        "Tokenicer: offsets are unavailable for this NFC alignment"
                    )
                origins = memoryview(origins)
            subparts = backend.normalized_tokens.split(normalized)
        else:
            subparts = ((raw, raw_id, 0),)
        for part, token_id, part_start in subparts:
            part_origins = (
                origins[part_start : part_start + len(part)]
                if origins is not None
                else None
            )
            position = raw_start if part_origins is not None else raw_start + part_start
            if token_id is not None:
                start, end = (
                    (part_origins[0], part_origins[-1] + 1)
                    if part_origins is not None
                    else (0, len(part))
                )
                yield token_id, part, position + start, position + end, piece_index
                piece_index += 1
            else:
                non_ascii = check_ascii and not (source_is_ascii or part.isascii())
                if (
                    qualify_unicode
                    and non_ascii
                    and not backend._can_encode_native_span(part)
                ):
                    raise NotImplementedError(
                        "Tokenicer: offsets require the native Unicode split for this input"
                    )
                project = raw_offsets and non_ascii
                data = None
                if project or missing:
                    data = (
                        source_bytes
                        if part is text and source_bytes is not None
                        else str.encode(part)
                    )
                    if missing and len(data.translate(None, missing)) != len(data):
                        raise NotImplementedError(
                            "Tokenicer: offsets are unavailable for input bytes absent from the saved BPE vocabulary"
                        )
                first_piece = piece_index
                byte_cursor = char_cursor = 0
                for number, start, end, split in align(part):
                    if project:
                        # Several byte pieces may overlap the same Unicode scalar.
                        if byte_cursor != start:
                            char_cursor += len(
                                data[byte_cursor:start].translate(
                                    None, _CONTINUATION_BYTES
                                )
                            )
                        char_start = char_cursor - (0x80 <= data[start] < 0xC0)
                        piece = data[start:end]
                        char_cursor += (
                            len(piece)
                            if piece.isascii()
                            else len(piece.translate(None, _CONTINUATION_BYTES))
                        )
                        byte_cursor = end
                        start, end = char_start, char_cursor
                    if part_origins is not None:
                        start, end = part_origins[start], part_origins[end - 1] + 1
                    piece_index = first_piece + split + 1
                    yield (
                        number,
                        backend.id_to_piece[number],
                        position + start,
                        position + end,
                        piece_index - 1,
                    )


def _trim(token, start, end, index, add_prefix_space):
    if token[:1] in _TRIM_EDGES:
        leading = len(token) - len(token.lstrip(_TRIM_CHARS))
        if not (add_prefix_space and leading == 1 and (index == 0 or start == 0)):
            start = min(start + leading, end)
    if token[-1:] in _TRIM_EDGES:
        trailing = len(token) - len(token.rstrip(_TRIM_CHARS))
        if end >= trailing:
            end = max(start, end - trailing)
    return start, end


def _sequence(backend, align, raw_offsets, value, is_pretokenized):
    if not is_pretokenized:
        if not isinstance(value, str):
            raise TypeError("Tokenicer: expected text as a string")
        yield from _rows(backend, align, raw_offsets, value)
        return
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise TypeError("Tokenicer: expected a pre-tokenized sequence of strings")
    for word_id, word in enumerate(value):
        if not isinstance(word, str):
            raise TypeError("Tokenicer: expected pre-tokenized words as strings")
        for token_id, token, start, end, _ in _rows(backend, align, raw_offsets, word):
            yield token_id, token, start, end, word_id


def _template_slots(processor, paired):
    if processor.keys() != {"type", "single", "pair", "special_tokens"}:
        return None
    specials = processor["special_tokens"]
    if not isinstance(specials, dict):
        return None
    plans = []
    for key, sequences in (("single", "A"), ("pair", "AB")):
        steps = processor[key]
        if not isinstance(steps, list):
            return None
        plan = []
        sequence = 0
        for step in steps:
            if not isinstance(step, dict) or len(step) != 1:
                return None
            ((kind, slot),) = step.items()
            if not isinstance(slot, dict) or slot.keys() != {"id", "type_id"}:
                return None
            name, type_id = slot["id"], slot["type_id"]
            if not isinstance(name, str) or type(type_id) is not int:
                return None
            if kind == "Sequence":
                if sequence >= len(sequences) or (name, type_id) != (
                    sequences[sequence],
                    sequence,
                ):
                    return None
                plan.append(sequence)
                sequence += 1
                continue
            descriptor = specials.get(name)
            if (
                kind != "SpecialToken"
                or not 0 <= type_id <= 0xFFFFFFFF
                or not isinstance(descriptor, dict)
                or descriptor.keys() != {"id", "ids", "tokens"}
                or descriptor["id"] != name
            ):
                return None
            ids, tokens = descriptor["ids"], descriptor["tokens"]
            if (
                not isinstance(ids, list)
                or len(ids) != 1
                or type(ids[0]) is not int
                or not 0 <= ids[0] <= 0xFFFFFFFF
                or not isinstance(tokens, list)
                or len(tokens) != 1
                or not isinstance(tokens[0], str)
            ):
                return None
            plan.append((ids[0], tokens[0], type_id))
        if sequence != len(sequences):
            return None
        plans.append(plan)
    return plans[paired]


def encode_saved_bytelevel(backend, text, pair, *, special_tokens, is_pretokenized):
    align = getattr(backend._native_bpe, "encode_aligned_chars", None)
    raw_offsets = not callable(align)
    if raw_offsets:
        align = getattr(backend._native_bpe, "encode_aligned", None)
    processor = backend.graph.get("post_processor") or {}
    kind = processor.get("type")
    scan = backend._native_scan
    normalizer = backend.graph.get("normalizer")
    padding = backend.padding
    if (
        not callable(align)
        or scan
        not in ("bytelevel", "ascii", "qwen-system", "qwen-system-marks", "unicode")
        or not backend._native_decode
        or (
            normalizer is not None
            and (scan == "bytelevel" or normalizer != {"type": "NFC"})
        )
        # A single result is already the longest row in its batch.
        or (
            padding is not None
            and (
                not isinstance(padding, dict)
                or padding.get("strategy") != "BatchLongest"
                or padding.get("pad_to_multiple_of") is not None
            )
        )
        or backend.truncation is not None
        or kind not in (None, "ByteLevel", "RobertaProcessing", "TemplateProcessing")
    ):
        raise NotImplementedError(_UNAVAILABLE)
    roberta = kind == "RobertaProcessing"
    add_boundaries = roberta and special_tokens
    trim_offsets = processor.get("trim_offsets", False)
    add_prefix_space = processor.get("add_prefix_space", False)
    values = (text,) if pair is None else (text, pair)
    slots = (
        _template_slots(processor, pair is not None)
        if kind == "TemplateProcessing"
        else range(len(values))
    )
    if slots is None:
        raise NotImplementedError(_UNAVAILABLE)
    result = _AlignedEncoding()
    for slot in slots:
        if isinstance(slot, tuple):
            if special_tokens:
                result.append_boundary(*slot)
            continue
        sequence_id, value = slot, values[slot]
        if add_boundaries:
            token, token_id = processor["cls" if sequence_id == 0 else "sep"]
            result.append_boundary(token_id, token)
        before = len(result.ids)
        rows = _sequence(backend, align, raw_offsets, value, is_pretokenized)
        for index, (token_id, token, start, end, word_id) in enumerate(rows):
            offsets = (
                _trim(token, start, end, index, add_prefix_space)
                if trim_offsets
                else (start, end)
            )
            result.ids.append(token_id)
            result.tokens.append(token)
            result.offsets.append(offsets)
            result.word_ids.append(word_id)
        count = len(result.ids) - before
        result.sequence_ids.extend(repeat(sequence_id, count))
        result.type_ids.extend(repeat(0 if roberta else sequence_id, count))
        result.special_tokens_mask.extend(repeat(0, count))
        if add_boundaries:
            token, token_id = processor["sep"]
            result.append_boundary(token_id, token)
    result.attention_mask = [1] * len(result.ids)
    return result


def _unigram_alignment_profile(graph):
    normalizer = graph.get("normalizer")
    pre_tokenizer = graph.get("pre_tokenizer")
    if pre_tokenizer is None:
        if normalizer is None:
            return "identity"
        if normalizer == _UNIGRAM_METASPACE_PREFIX:
            return "prefix"
        return None
    if (
        normalizer
        != {
            "type": "Sequence",
            "normalizers": [_SPACE_TO_METASPACE],
        }
        or pre_tokenizer.get("type") != "Sequence"
    ):
        return None
    stages = pre_tokenizer.get("pretokenizers", ())
    if len(stages) != 2 or stages[0] != _METASPACE_FIRST:
        return None
    split = stages[1]
    pattern = split.get("pattern") or {}
    if (
        split.get("type") != "Split"
        or split.get("behavior") != "Isolated"
        or split.get("invert", False)
    ):
        return None
    if pattern.keys() == {"String"} and isinstance(pattern["String"], str):
        return "metaspace_split" if pattern["String"] else None
    if pattern.keys() == {"Regex"} and isinstance(pattern["Regex"], str):
        if _literal_alternatives(pattern["Regex"]) is not None:
            return "metaspace_split"
    return None


def _unigram_pieces(backend, profile, text):
    with_split = profile == "metaspace_split"
    word = 0
    first = True
    for raw, raw_id, raw_start in backend.raw_tokens.split(text):
        if raw_id is not None:
            yield raw_id, raw, raw_start, word, None
            word += 1
            first = False
            continue
        normalized = backend.normalize(raw)
        parts = (
            backend.normalized_tokens.split(normalized)
            if with_split
            else ((normalized, None, 0),)
        )
        for part, added, part_start in parts:
            origin = raw_start + part_start
            if added is not None:
                yield added, part, origin, word, None
                word += 1
            elif part:
                prefix = (
                    first and not part.startswith("▁")
                    if with_split
                    else profile == "prefix"
                )
                pieces = backend.pre_tokenize(part, first) if with_split else (part,)
                position = origin
                for piece in pieces:
                    yield None, piece, position, word, origin if prefix else None
                    position += len(piece)
                    word += 1
            first = False


def _encode_saved_unigram(backend, text, pair, *, special_tokens, is_pretokenized):
    model = backend.encode_piece
    align = getattr(model._native, "encode_aligned", None)
    graph = backend.graph
    padding = backend.padding
    if (
        align is None
        or pair is not None
        or is_pretokenized
        or (
            padding is not None
            and (
                not isinstance(padding, dict)
                or padding.get("strategy") != "BatchLongest"
                or padding.get("pad_to_multiple_of") is not None
            )
        )
        or backend.truncation is not None
    ):
        raise NotImplementedError(_UNAVAILABLE)
    profile = backend._unigram_alignment_profile
    if profile is None or any(
        any(entry.get(flag) for flag in ("single_word", "lstrip", "rstrip"))
        or (
            entry.get("normalized")
            and (profile != "metaspace_split" or " " in entry["content"])
        )
        for entry in backend.entries
    ):
        raise NotImplementedError(_UNAVAILABLE)
    processor = graph.get("post_processor")
    slots = (0,)
    if processor is not None:
        if processor.get("type") != "TemplateProcessing":
            raise NotImplementedError(_UNAVAILABLE)
        slots = _template_slots(processor, False)
        if slots is None:
            raise NotImplementedError(_UNAVAILABLE)
    if not isinstance(text, str):
        raise TypeError("Tokenicer: expected text as a string")
    result = _AlignedEncoding()
    for slot in slots:
        if isinstance(slot, tuple):
            if special_tokens:
                result.append_boundary(*slot)
            continue
        before = len(result.ids)
        for added, piece, position, word, prefix_origin in _unigram_pieces(
            backend, profile, text
        ):
            if added is not None:
                result.ids.append(added)
                result.tokens.append(piece)
                result.offsets.append((position, position + len(piece)))
                result.word_ids.append(word)
                continue
            try:
                aligned = align(piece)
            except IndexError as error:
                raise ValueError(
                    "Tokenicer: Unigram unknown token missing from the vocabulary"
                ) from error
            for token_id, start, end in aligned:
                token = (
                    piece[start:end]
                    if token_id == model.unknown
                    else model._rows[token_id][0]
                )
                start, end = position + start, position + end
                if prefix_origin is not None:
                    # The prepended marker inherits the first scalar's range.
                    start = max(prefix_origin, start - 1)
                    end = max(prefix_origin + 1, end - 1)
                result.ids.append(token_id)
                result.tokens.append(token)
                result.offsets.append((start, end))
                result.word_ids.append(word)
        count = len(result.ids) - before
        result.sequence_ids.extend(repeat(0, count))
        result.type_ids.extend(repeat(0, count))
        result.special_tokens_mask.extend(repeat(0, count))
    result.attention_mask = [1] * len(result.ids)
    return result


def encode_saved(backend, text, pair, *, special_tokens, is_pretokenized):
    from ._saved_graph import _SavedUnigram

    encode = (
        _encode_saved_unigram
        if isinstance(backend.encode_piece, _SavedUnigram)
        else encode_saved_bytelevel
    )
    return encode(
        backend,
        text,
        pair,
        special_tokens=special_tokens,
        is_pretokenized=is_pretokenized,
    )
