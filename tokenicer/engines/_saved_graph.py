# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

"""Tokenicer's interpreter for checkpoint graphs outside the lean fast paths."""

import json
import math
import operator
import random
from array import array
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache, cached_property, partial
from heapq import heappop, heappush

import pcre

from ._saved_text import (
    BYTE_DECODER,
    BYTE_ENCODER,
    BYTE_PATTERN,
    SPACE,
    _byte_fallback_value,
    _host_has_saved_categories,
    _qwen_unicode_span_qualifies,
    _saved_regex_pattern,
    _wordpiece_surface,
    decoder,
    normalizer,
    pretokenizer,
)
from .wordpiece import WordPieceProcessor


_PIECE_CACHE_LIMIT = 4096
_PIECE_CACHE_MAX_LENGTH = 64


def _id(value):
    number = operator.index(value)
    if not 0 <= number <= 0xFFFFFFFF:
        raise OverflowError("token ID does not fit in an unsigned 32-bit integer")
    return number


def _limit(ids, limit, side):
    if not limit:
        return []
    return ids[-limit:] if side.lower() == "left" else ids[:limit]


@dataclass
class EncodingRow:
    ids: list[int]

    def __len__(self):
        return len(self.ids)

    def truncate(self, limit, *, direction):
        self.ids = _limit(self.ids, limit, direction)


class _PostProcessor:
    def __init__(self, node, vocab):
        kind = node.get("type")
        self.stages = ()
        self.boundary_tokens = None
        self.single = (0,)
        self.pair = (0, 1)
        if kind in (None, "ByteLevel"):
            self.count = 0
            return
        if kind == "Sequence":
            self.stages = tuple(
                _PostProcessor(child, vocab) for child in node["processors"]
            )
            self.count = sum(child.count for child in self.stages)
            return
        if kind in ("BertProcessing", "RobertaProcessing"):
            self.boundary_tokens = (
                node["cls"][1],
                node["sep"][1],
                kind == "RobertaProcessing",
            )
            self.count = 2
            return
        elif kind == "TemplateProcessing":
            self.single = self._template(node["single"], node, vocab)
            self.pair = self._template(node.get("pair", ()), node, vocab)
        else:
            raise ValueError(f"Tokenicer: unsupported saved post-processor {kind!r}")
        self.count = sum(len(slot) for slot in self.single if isinstance(slot, tuple))

    @staticmethod
    def _template(steps, node, vocab):
        slots = []
        for step in steps:
            if "Sequence" in step:
                slots.append(0 if step["Sequence"].get("id", "A") == "A" else 1)
            else:
                token = step["SpecialToken"]["id"]
                saved = node.get("special_tokens", {}).get(token)
                if saved is not None:
                    ids = saved["ids"]
                else:
                    ids = [token if isinstance(token, int) else vocab[token]]
                slots.append(tuple(_id(token_id) for token_id in ids))
        return tuple(slots)

    def num_special_tokens_to_add(self, _pair):
        return self.count

    def _process(self, blocks, add_special_tokens):
        if self.stages:
            for stage in self.stages:
                blocks = stage._process(blocks, add_special_tokens)
            return blocks
        if self.boundary_tokens is not None:
            if not add_special_tokens:
                return blocks
            cls, sep, roberta = self.boundary_tokens
            output = []
            for index, block in enumerate(blocks):
                if index == 0:
                    output.append([cls, *block, sep])
                elif roberta:
                    output.append([sep, *block, sep])
                else:
                    output.append([*block, sep])
            return output
        if len(blocks) > 2:
            if self.single == (0,) and self.pair == (0, 1):
                return blocks
            raise ValueError(
                "Tokenicer: saved post-processor received more than two sequences"
            )
        slots = self.pair if len(blocks) == 2 else self.single
        output = []
        for slot in slots:
            if isinstance(slot, int):
                if slot < len(blocks):
                    output.append(blocks[slot])
            elif add_special_tokens:
                output.append(slot)
        return output

    def process(self, row, *, add_special_tokens=True):
        if not self.stages and self.boundary_tokens is None and self.single == (0,):
            return row
        return EncodingRow(
            [
                token
                for block in self._process([row.ids], add_special_tokens)
                for token in block
            ]
        )


class _BPE:
    def __init__(self, model, vocab):
        self.vocab = vocab
        self.unk = model.get("unk_token")
        self.fuse_unk = model.get("fuse_unk", False)
        self.ignore_merges = model.get("ignore_merges", False)
        self.byte_fallback = model.get("byte_fallback", False)
        self.dropout = model.get("dropout") or 0.0
        self.prefix = model.get("continuing_subword_prefix") or ""
        self.suffix = model.get("end_of_word_suffix") or ""
        self.merges = {}
        for rank, pair in enumerate(model.get("merges", ())):
            left, right = pair.split(" ") if isinstance(pair, str) else pair
            merged = left + right[len(self.prefix) :]
            try:
                self.merges[vocab[left], vocab[right]] = rank, vocab[merged]
            except KeyError as error:
                raise ValueError(
                    f"Tokenicer: BPE merge token missing from vocabulary: {error}"
                ) from error

    def __call__(self, text):
        vocab = self.vocab
        if not text:
            return []
        if self.ignore_merges and text in vocab:
            return [vocab[text]]
        ids = []
        last_unknown = False
        for index, character in enumerate(text):
            piece = (self.prefix + character) if index else character
            if index + 1 == len(text):
                piece += self.suffix
            token = vocab.get(piece)
            if token is not None:
                ids.append(token)
                last_unknown = False
                continue
            if self.byte_fallback:
                encoded = [vocab.get(f"<0x{byte:02X}>") for byte in piece.encode()]
                if None not in encoded:
                    ids.extend(encoded)
                    last_unknown = False
                    continue
            if self.unk is not None:
                if not self.fuse_unk or not last_unknown:
                    try:
                        ids.append(vocab[self.unk])
                    except KeyError as error:
                        raise ValueError(
                            "Tokenicer: BPE unknown token missing from the vocabulary"
                        ) from error
                last_unknown = True
        if len(ids) < 2 or not self.merges or self.dropout == 1:
            return ids
        return self._merge(ids)

    def _merge(self, ids):
        # Heap entries include both original neighbors so stale entries
        # cannot merge a pair after either neighbor was replaced.
        previous = [index - 1 for index in range(len(ids))]
        following = [index + 1 for index in range(len(ids))]
        following[-1] = -1
        heap = []
        skipped = []

        def schedule(left, right):
            merge = self.merges.get((ids[left], ids[right]))
            if merge is not None:
                heappush(heap, (merge[0], left, right, ids[left], ids[right], merge[1]))

        for index in range(len(ids) - 1):
            schedule(index, index + 1)
        while heap:
            entry = heappop(heap)
            _, left, right, old_left, old_right, merged = entry
            if (
                following[left] != right
                or ids[left] != old_left
                or ids[right] != old_right
            ):
                continue
            if self.dropout and random.random() < self.dropout:
                skipped.append(entry)
                continue
            for candidate in skipped:
                heappush(heap, candidate)
            skipped.clear()
            ids[left] = merged
            next_index = following[right]
            following[left] = next_index
            following[right] = -1
            if next_index != -1:
                previous[next_index] = left
                schedule(left, next_index)
            if previous[left] != -1:
                schedule(previous[left], left)
        merged_ids = []
        index = 0
        while index != -1:
            merged_ids.append(ids[index])
            index = following[index]
        return merged_ids


def _native_saved_pair_bpe(graph, bpe):
    pre_tokenizer = graph.get("pre_tokenizer")
    unk_id = bpe.vocab.get(bpe.unk)
    if (
        not bpe.suffix
        or bpe.prefix
        or bpe.dropout
        or bpe.byte_fallback
        or bpe.fuse_unk
        or bpe.ignore_merges
        or unk_id is None
        or (
            pre_tokenizer is not None
            and pre_tokenizer.get("type") != "BertPreTokenizer"
        )
    ):
        return None

    from ._jit import native
    from ._saved_text import _bert_pretokenizer_pattern
    from .config import EngineConfig

    make_pair_bpe = getattr(native(EngineConfig()), "PairBPE", None)
    if make_pair_bpe is None:
        return None

    rules = sorted(
        (rank, left, right, result)
        for (left, right), (rank, result) in bpe.merges.items()
    )
    use_ranks = {}
    for rank, left, right, _ in rules:
        use_ranks.setdefault(left, rank)
        use_ranks.setdefault(right, rank)
    # The saved interpreter rechecks adjacent candidates after each merge.
    # Simultaneous same-pair merges are equivalent only if every new pair has
    # lower priority than the merge that created its operand.
    if any(
        result in use_ranks and use_ranks[result] <= rank
        for rank, _, _, result in rules
    ):
        return None

    # Native symbol zero represents a scalar with no vocabulary entry.
    symbols = {unk_id: 0}
    for token_id in bpe.vocab.values():
        symbols.setdefault(token_id, len(symbols))
    merges = array("I")
    for _, left, right, result in rules:
        merges.extend((symbols[left], symbols[right], symbols[result]))

    suffix_length = len(bpe.suffix)
    scalars = {token for token in bpe.vocab if len(token) == 1}
    scalars.update(
        token[0]
        for token in bpe.vocab
        if len(token) == suffix_length + 1 and token.endswith(bpe.suffix)
    )
    characters = array("I")
    for scalar in sorted(scalars):
        if 0xD800 <= ord(scalar) <= 0xDFFF:
            continue
        interior = symbols[bpe.vocab.get(scalar, unk_id)]
        final = symbols[bpe.vocab.get(scalar + bpe.suffix, unk_id)]
        characters.extend((ord(scalar), interior, final))
    outputs = array("I")
    for token_id in symbols:
        outputs.extend((token_id, token_id))
    pattern = _bert_pretokenizer_pattern() if pre_tokenizer is not None else r"(?s).+"
    try:
        return make_pair_bpe(merges, pattern, characters, outputs)
    except ValueError:
        return None


def _native_bytelevel_bpe(graph, model, vocab):
    # ByteLevel is the final stage, so every produced piece uses the byte
    # alphabet. Earlier stages and the saved added-token rules still run.
    from ..lean import _flatten_bpe_vocabulary, _pre_tokenizer_stages
    from ..local_asset import _QWEN_PRETOKENIZE, _qwen_bytelevel_split
    from ._jit import native
    from .config import EngineConfig
    from .tiktoken import _pack_vocabulary

    if model.get("unk_token") is not None or any(
        model.get(name)
        for name in (
            "byte_fallback",
            "dropout",
            "continuing_subword_prefix",
            "end_of_word_suffix",
        )
    ):
        return None, None
    stages = _pre_tokenizer_stages(graph.get("pre_tokenizer"))
    if (
        not stages
        or stages[-1].get("type") != "ByteLevel"
    ):
        return None, None
    backend = native(EngineConfig())
    if backend is None:
        return None, None
    abi_version = getattr(backend, "abi_version", None)
    native_splits = (
        bytearray()
        if "" not in vocab and hasattr(backend.Encoder, "_validate_bpe_splits")
        else None
    )
    tables = _flatten_bpe_vocabulary(
        vocab,
        model.get("merges", ()),
        validate_saved_merges=True,
        native_splits=native_splits,
    )
    if tables is None:
        return None, None

    bytelevel = stages[-1]
    # These Qwen splits cover the subject and need no Python gap handling.
    # Use the same Unicode category tables as saved pre-tokenization.
    split_pattern = _qwen_bytelevel_split(stages)
    native_scan = split_pattern is not None and BYTE_DECODER.keys() <= vocab.keys()
    ignore_merges = model.get("ignore_merges", False)
    ranks, token_ids = tables
    ranked_count = len(ranks)
    if native_scan and ignore_merges:
        # Only include spellings that ByteLevel can actually emit.
        exact_only = [
            raw
            for raw in token_ids
            if raw not in ranks
            and "".join(BYTE_ENCODER[byte] for byte in raw) in vocab
        ]
        if exact_only:
            if abi_version is not None and abi_version() >= 7:
                ranks.update(dict.fromkeys(exact_only, 0))
            else:
                native_scan = False
    pattern = r"(?!)"
    ascii_pattern = None
    scan = None
    if native_scan:
        host_categories_match = _host_has_saved_categories()
        if ignore_merges or host_categories_match:
            pattern = _saved_regex_pattern(split_pattern)
            scan = "unicode"
            if (
                ignore_merges and not host_categories_match
                and abi_version is not None and abi_version() >= 11
            ):
                ascii_pattern = split_pattern.replace(r"\s", r"\p{White_Space}").replace(
                    r"\S", r"\P{White_Space}"
                )
        else:
            # Qualify Unicode spans against the categories provided by
            # the host before using its exact Qwen splitting pattern.
            pattern = split_pattern.replace(r"\s", r"\p{White_Space}").replace(
                r"\S", r"\P{White_Space}"
            )
            scan = (
                "qwen-system"
                if split_pattern == _QWEN_PRETOKENIZE
                else "qwen-system-marks"
            )
    elif (
        not ignore_merges
        and bytelevel.get("add_prefix_space") is False
        and bytelevel.get("use_regex", True) is True
    ):
        if len(stages) == 1:
            scan = "bytelevel"
            pattern = _saved_regex_pattern(BYTE_PATTERN)
        elif len(stages) == 2 and stages[0] == {
            "type": "Digits",
            "individual_digits": True,
        }:
            scan = "bytelevel"
            # The Digits stage isolates numbers before ByteLevel. A number
            # cannot absorb a space, and whitespace immediately before it is
            # trailing whitespace in the preceding fragment.
            pattern = _saved_regex_pattern(
                BYTE_PATTERN.replace(r" ?\p{N}+", r"\p{N}").replace(
                    r"(?!\S)", r"(?!(?!\p{N})\S)"
                )
            )
    try:
        packed = _pack_vocabulary(*tables)
        if ranked_count != len(ranks):
            packed = (*packed, ranked_count)
    except OverflowError:
        return None, None
    try:
        if ascii_pattern is not None:
            # Keep the saved Unicode splitter for every non-ASCII subject.
            # This also preserves the existing aligned-encoding coverage.
            non_ascii = bytes(16) + b"\xff" * (0x110000 // 8 - 16)
            try:
                encoder = backend.Encoder(
                    ascii_pattern, *packed[:4], ranked_count, pattern, non_ascii
                )
            except (ValueError, OverflowError):
                encoder = backend.Encoder(pattern, *packed)
        else:
            encoder = backend.Encoder(pattern, *packed)
    except (ValueError, OverflowError):
        if scan != "bytelevel" and not (native_scan and ignore_merges):
            return None, None
        try:
            # A host regex limit can reject expanded Unicode category ranges
            # without affecting the native encoder's per-piece capability.
            encoder = backend.Encoder(r"(?!)", *packed)
        except (ValueError, OverflowError):
            return None, None
        scan = None
    if native_splits is not None and not encoder._validate_bpe_splits(
        bytes(native_splits)
    ):
        return None, None
    return encoder, scan


def _native_bytelevel_decoder(pieces):
    from ..lean import _token_bytes

    return _native_piece_decoder(pieces.items(), _token_bytes)


def _decode_skip_bits(ids, vocab_size):
    max_id = max(ids, default=-1)
    if max_id < 0:
        return b""
    # Match the native decoder's dense-table bound. A sparse added ID must
    # not allocate a bitset whose size is unrelated to the vocabulary.
    if max_id >= vocab_size * 16 + 4096:
        return None
    mask = bytearray((max_id + 8) // 8)
    for number in ids:
        if number >= 0:
            mask[number >> 3] |= 1 << (number & 7)
    return bytes(mask)


def _native_piece_decoder(pieces, piece_bytes):
    """Build a native decode table from the effective saved token spellings."""
    from ._jit import native
    from .config import EngineConfig

    backend = native(EngineConfig())
    if backend is None or not pieces:
        return None

    # The encoder's decode table stores distinct IDs even when two pieces
    # decode to identical bytes. Only the reverse encode table deduplicates.
    blob = bytearray()
    offsets = array("I", [0])
    token_ids = array("I")
    try:
        for token_id, piece in pieces:
            token_ids.append(token_id)
            blob.extend(piece_bytes(piece))
            offsets.append(len(blob))
        return backend.Encoder(r"(?!)", blob, offsets, token_ids)
    except (OverflowError, UnicodeEncodeError, ValueError):
        return None


_BPE_END_MARKER = "\0"


def _native_bpe_suffix_decoder(pieces, suffix):
    if not isinstance(suffix, str) or not suffix:
        return None
    for piece in pieces.values():
        if not piece or _BPE_END_MARKER in piece:
            return None
        position = piece.find(suffix)
        if position >= 0 and position != len(piece) - len(suffix):
            return None

    # No valid UTF-8 encoding of a non-NUL scalar contains byte zero. The
    # marker therefore remains distinct even across concatenated spellings.
    return _native_piece_decoder(
        pieces.items(), lambda piece: piece.replace(suffix, _BPE_END_MARKER).encode()
    )


def _byte_fallback_decoder_strip(node):
    stages = node.get("decoders", ())
    if len(stages) == 2 and stages[1] == {"type": "ByteFallback"}:
        metaspace = dict(stages[0])
        metaspace.pop("split", None)  # Only the pre-tokenizer uses split.
        if metaspace == {
            "type": "Metaspace",
            "replacement": "▁",
            "prepend_scheme": "never",
        }:
            return False
    if stages[:3] != [
        {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
        {"type": "ByteFallback"},
        {"type": "Fuse"},
    ] or stages[3:] not in (
        [],
        [{"type": "Strip", "content": " ", "start": 1, "stop": 0}],
    ):
        return None
    return len(stages) == 4


def _native_byte_fallback_decoder(pieces, node):
    strip = _byte_fallback_decoder_strip(node)
    if strip is None:
        return None, False

    def piece_bytes(piece):
        if not piece:
            # Joining across an empty ordinary token can silently turn two
            # malformed byte runs into valid UTF-8.
            raise ValueError("empty ordinary ByteFallback token")
        piece = piece.replace("▁", " ")
        fallback = _byte_fallback_value(piece)
        return piece.encode() if fallback is None else bytes((fallback,))

    decoder = _native_piece_decoder(pieces.items(), piece_bytes)
    return decoder, strip if decoder is not None else False


def _native_wordpiece_decoder(pieces, node):
    prefix = node.get("prefix", "##")
    cleanup = node.get("cleanup", True)
    if not pieces or not isinstance(prefix, str):
        return None, 0
    # Each real ID has a private first-piece ID beyond the original range.
    # This avoids rebuilding or slicing the decoded string to fix its start.
    first_offset = max(pieces) + 1
    if first_offset >= 0x80000000:
        return None, 0
    surfaces = (
        (
            token_id + (first_offset if first else 0),
            _wordpiece_surface(prefix, cleanup, piece, first=first),
        )
        for token_id, piece in pieces.items()
        for first in (False, True)
    )
    return _native_piece_decoder(surfaces, str.encode), first_offset


def _has_byte_level_pre_tokenizer(node):
    if not isinstance(node, dict):
        return False
    kind = node.get("type")
    if kind == "ByteLevel":
        return True
    if kind == "Sequence":
        children = node.get("pretokenizers")
        return isinstance(children, (list, tuple)) and any(
            _has_byte_level_pre_tokenizer(child) for child in children
        )
    return False


def _native_metaspace_decoder(pieces, node):
    from ._jit import native
    from ._native_kernels import _DECODE_ADD_DUMMY_PREFIX, _pack
    from .config import EngineConfig
    from .sentencepiece_model_pb2 import NORMAL

    marker = "▁"
    if node.get("replacement", marker) != marker or not pieces:
        return None
    count = len(pieces)
    if max(pieces) != count - 1:
        return None

    prepend = node.get("prepend_scheme", "always") != "never"
    # Saved Metaspace drops every marker in the first retained piece. The
    # SentencePiece kernel strips only a leading marker, so verify equality
    # for any piece that may appear first.
    if prepend and any(
        marker in piece.removeprefix(marker) for piece in pieces.values()
    ):
        return None

    backend = native(EngineConfig())
    model_type = getattr(backend, "SentencePieceModel", None)
    if model_type is None:
        return None
    try:
        blob, offsets = _pack([pieces[index].encode() for index in range(count)])
        return model_type(
            blob,
            offsets,
            bytes((NORMAL,)) * count,
            array("f", [0.0]) * count,
            model_type=0,
            trainer_unk_id=-1,
            flags=_DECODE_ADD_DUMMY_PREFIX if prepend else 0,
            unk_surface=b"",
        )
    except (OverflowError, ValueError):
        return None


class _PieceTrie:
    def __init__(self, entries):
        self.root = {}
        for piece, value in entries:
            if piece:
                node = self.root
                for char in piece:
                    node = node.setdefault(char, {})
                node.setdefault(None, value)

    def prefix_matches(self, text, start):
        node = self.root
        for index in range(start, len(text)):
            node = node.get(text[index])
            if node is None:
                break
            if None in node:
                yield index + 1, node[None]


class _AddedTokens:
    def __init__(self, entries, normalize):
        literals = {}
        self.adjust_boundaries = False

        def pieces():
            for entry in entries:
                piece = entry["content"]
                if entry.get("normalized"):
                    piece = normalize(piece)
                if piece:
                    if entry.get("single_word") or entry.get("lstrip") or entry.get("rstrip"):
                        self.adjust_boundaries = True
                    # Keep the auxiliary lookup small even for huge vocabularies.
                    if len(literals) <= 64:
                        literals.setdefault(piece, entry)
                    yield piece, entry

        self.trie = _PieceTrie(pieces())
        self.delimited = None
        self.marker_prefixes = ()
        root = self.trie.root
        self.shared_initial = next(iter(root)) if len(root) == 1 else None
        if self.shared_initial and len(literals) <= 64:
            end = next(iter(literals))[-1]
            if all(
                len(piece) <= 128 and piece.endswith(end) and end not in piece[:-1]
                for piece in literals
            ):
                if not self.adjust_boundaries:
                    literals = {piece: entry["id"] for piece, entry in literals.items()}
                self.delimited = end, max(map(len, literals)), literals
                # A common two-character prefix plus a few literal exceptions
                # can rule out whole stretches of markup after the first miss.
                prefix = Counter(piece[:2] for piece in literals).most_common(1)[0][0]
                others = tuple(piece for piece in literals if not piece.startswith(prefix))
                if len(prefix) == 2 and len(others) <= 2:
                    self.marker_prefixes = (prefix, *others)
        self.start_chars = (
            pcre.compile("[" + "".join(map(pcre.escape, root)) + "]")
            if 0 < len(root) <= 64
            else None
        )

    def may_match(self, text):
        # Qwen-style markers all start with '<'. A missing shared initial
        # rules out every literal before running the candidate regex.
        initial = self.shared_initial
        if not self.trie.root:
            return False
        if initial is None:
            return True
        if not str.__contains__(text, initial):
            return False
        return self.prefix_may_match(str.__str__(text))

    def prefix_may_match(self, text):
        prefixes = self.marker_prefixes
        if not prefixes or prefixes[0] in text:
            return True
        for literal in prefixes[1:]:
            if literal in text:
                return True
        return False

    def split(self, text):
        if not self.may_match(text):
            return [(text, None, 0)] if text else []
        return self.split_candidates(text)

    def _trie_matches(self, text):
        literal_end = 0
        candidates = (
            (match.start() for match in self.start_chars.finditer(text))
            if self.start_chars is not None
            else range(len(text))
        )
        for left in candidates:
            if left < literal_end or text[left] not in self.trie.root:
                continue
            match = None
            for match in self.trie.prefix_matches(text, left):
                pass
            if match is None:
                continue
            right, entry = match
            literal_end = right
            yield left, right, entry

    def split_candidates(self, text, *, ids_only=False):
        output = []
        cursor = 0
        if self.delimited and type(text) is str:
            end, limit, literals = self.delimited
            initial = self.shared_initial
            search = 0
            # A literal match fixes both boundaries. Skip the
            # general whitespace, word-boundary and trie dispatch below.
            if not self.adjust_boundaries:
                size = len(text)
                while True:
                    left = text.find(initial, search)
                    if left < 0:
                        if cursor < size:
                            output.append((text[cursor:], None, cursor))
                        return output
                    right = text.find(end, left, left + limit) + 1
                    if not right:
                        search = left + 1
                        continue
                    piece = text[left:right]
                    if (number := literals.get(piece)) is None:
                        search = left + 1
                        continue
                    if left > cursor:
                        output.append((text[cursor:left], None, cursor))
                    output.append((None if ids_only else piece, number, left))
                    if right == size:
                        return output
                    search = cursor = right
            matches = None
        else:
            matches = self._trie_matches(text)
        while True:
            if matches is None:
                # A shared terminator absent from each interior gives one
                # possible end per start. Bound misses by the longest token.
                left = text.find(initial, search)
                if left < 0:
                    break
                right = text.find(end, left, left + limit) + 1
                if not right or (entry := literals.get(text[left:right])) is None:
                    search = left + 1
                    continue
                search = right
            else:
                match = next(matches, None)
                if match is None:
                    break
                left, right, entry = match
            if self.adjust_boundaries:
                # Search boundaries belong to the literal match. Added-token
                # spans can still overlap after expanding trailing whitespace.
                if entry.get("single_word") and (
                    (left and _word_character(text[left - 1]))
                    or (right < len(text) and _word_character(text[right]))
                ):
                    continue
                if entry.get("lstrip"):
                    while left > cursor and text[left - 1] in SPACE:
                        left -= 1
                    left = max(left, cursor)
                if entry.get("rstrip"):
                    while right < len(text) and text[right] in SPACE:
                        right += 1
                if left > right:
                    raise ValueError(
                        "Tokenicer: added-token whitespace flags inverted a span"
                    )
            if left > cursor:
                output.append((text[cursor:left], None, cursor))
            if left < right:
                output.append((None if ids_only else text[left:right], entry["id"], left))
            cursor = right
        if cursor < len(text):
            output.append((text[cursor:], None, cursor))
        return output


class _SavedUnigram:
    def __init__(self, model, vocabulary):
        rows = model["vocab"]
        self.vocabulary = vocabulary
        self.unknown = model.get("unk_id")
        if self.unknown is not None and _id(self.unknown) >= len(rows):
            raise ValueError(
                "Tokenicer: Unigram unknown token ID is outside the vocabulary"
            )
        self.unknown_score = min((score for _, score in rows), default=0) - 10
        self.byte_ids = (
            tuple(vocabulary.get(f"<0x{byte:02X}>") for byte in range(256))
            if model.get("byte_fallback")
            else ()
        )

        self._rows = rows
        self._native = self._make_native(rows)
        self.trie = self._make_trie() if self._native is None else None

    def _make_trie(self):
        return _PieceTrie(
            (piece, (token, self._rows[token][1]))
            for piece, token in self.vocabulary.items()
        )

    def _make_native(self, rows):
        from ._jit import native
        from ._native_kernels import _pack
        from .config import EngineConfig

        engine = native(EngineConfig())
        model_type = getattr(engine, "SavedUnigram", None)
        if model_type is None or not all(
            (type(score) is int and abs(score) <= 2**53)
            or (type(score) is float and math.isfinite(score))
            for _, score in rows
        ):
            return None
        try:
            blob, offsets = _pack([piece.encode("utf-8") for piece, _ in rows])
            scores = array("d", (score for _, score in rows))
            byte_ids = array(
                "i", (-1 if value is None else value for value in self.byte_ids)
            )
            return model_type(
                blob,
                offsets,
                scores,
                -1 if self.unknown is None else self.unknown,
                byte_ids,
            )
        except (ValueError, OverflowError):
            return None

    def __call__(self, text):
        if self._native is not None:
            try:
                return self._native.encode_ids(text.encode("utf-8"))
            except UnicodeEncodeError:
                return self._encode_reference(text, self._make_trie())
            except IndexError as error:
                raise ValueError(
                    "Tokenicer: Unigram unknown token missing from the vocabulary"
                ) from error
        return self._encode_reference(text, self.trie)

    def merged_next(self, pre_tokenizer):
        node = pre_tokenizer or {}
        if (
            node.get("type") != "Split"
            or node.get("behavior") != "MergedWithNext"
            or node.get("invert", False)
            or not hasattr(self._native, "encode_merged_next")
        ):
            return None
        pattern = node.get("pattern") or {}
        delimiter = pattern.get("String")
        if (
            not isinstance(delimiter, str)
            or len(delimiter) != 1
            or not delimiter.isascii()
        ):
            return None
        return partial(self._encode_merged_next, delimiter=ord(delimiter))

    def _encode_merged_next(self, text, *, delimiter):
        if type(text) is not str:
            return None
        try:
            return self._native.encode_merged_next(text, delimiter)
        except UnicodeEncodeError:
            return None
        except IndexError as error:
            raise ValueError(
                "Tokenicer: Unigram unknown token missing from the vocabulary"
            ) from error

    def _encode_reference(self, text, trie):
        # Saved graph scores are double precision. SentencePiece model files
        # store float scores, which can choose a different path near a tie.
        length = len(text)
        starts = [-1] * (length + 1)
        scores = [0.0] * (length + 1)
        ids = [None] * (length + 1)
        for start in range(length):
            single = False
            for end, (token, score) in trie.prefix_matches(text, start):
                candidate = scores[start] + score
                if starts[end] < 0 or candidate > scores[end]:
                    starts[end], scores[end], ids[end] = start, candidate, token
                single |= end == start + 1
            if not single:
                end = start + 1
                candidate = scores[start] + self.unknown_score
                if starts[end] < 0 or candidate > scores[end]:
                    if self.unknown is None:
                        raise ValueError(
                            "Tokenicer: Unigram unknown token missing from the vocabulary"
                        )
                    starts[end], scores[end], ids[end] = start, candidate, self.unknown
        output = []
        end = length
        while end:
            start = starts[end]
            token = ids[end]
            if token == self.unknown:
                while start > 0 and ids[start] == self.unknown:
                    start = starts[start]
                piece = text[start:end]
                if piece in self.vocabulary:
                    output.append(self.vocabulary[piece])
                elif self.byte_ids:
                    byte_ids = [self.byte_ids[byte] for byte in piece.encode()]
                    output.extend(
                        reversed(byte_ids) if None not in byte_ids else (token,)
                    )
                else:
                    output.append(token)
            else:
                output.append(token)
            end = start
        output.reverse()
        return output


@cache
def _word_boundaries():
    from ._saved_unicode16 import ADDITIONAL_WORD_RANGES, CATEGORY_RANGES

    # The general categories and additional property ranges are disjoint.
    boundaries = list(ADDITIONAL_WORD_RANGES)
    for category, ranges in CATEGORY_RANGES.items():
        if category[0] in "LM" or category in ("Nd", "Nl", "Pc"):
            boundaries.extend(ranges)
    return tuple(sorted(boundaries))


def _word_character(character):
    if character.isascii():
        return character.isalnum() or character == "_"
    return bool(bisect_right(_word_boundaries(), ord(character)) & 1)


class SavedGraph:
    def __init__(self, graph, *, apply_batch_defaults):
        self.graph = graph
        model = graph.get("model") or {}
        kind = model.get("type")
        if kind is None:
            if isinstance(model.get("vocab"), list):
                kind = "Unigram"
            elif "merges" in model:
                kind = "BPE"
            elif "continuing_subword_prefix" in model:
                kind = "WordPiece"
            elif "unk_token" in model:
                kind = "WordLevel"
        if kind not in ("BPE", "WordPiece", "WordLevel", "Unigram"):
            raise ValueError(f"Tokenicer: unsupported saved model type {kind!r}")
        self._native_bpe = None
        self._native_pair_bpe = None
        self._native_scan = None
        self._bpe_ignore_merges = False
        self._wordpiece_batch = None
        if kind == "Unigram":
            self.vocab = {entry[0]: index for index, entry in enumerate(model["vocab"])}
            self.encode_piece = _SavedUnigram(model, self.vocab)
        else:
            self.vocab = {
                piece: _id(token_id) for piece, token_id in model["vocab"].items()
            }
            if kind == "BPE":
                self._bpe_ignore_merges = model.get("ignore_merges", False)
                self._native_bpe, self._native_scan = _native_bytelevel_bpe(
                    graph, model, self.vocab
                )
                if self._native_bpe is None:
                    bpe = _BPE(model, self.vocab)
                    self._native_pair_bpe = _native_saved_pair_bpe(graph, bpe)
                    self.encode_piece = (
                        self._native_pair_bpe.encode
                        if self._native_pair_bpe is not None
                        else bpe
                    )
                else:
                    self.encode_piece = self._encode_native_byte_piece
                    self._missing_bytes = bytes(
                        byte for symbol, byte in BYTE_DECODER.items()
                        if symbol not in self.vocab
                    )
            elif kind == "WordLevel":
                self.encode_piece = self._wordlevel(model.get("unk_token", "<unk>"))
            elif kind == "WordPiece":
                wordpiece = WordPieceProcessor(
                    self.vocab,
                    unk_token=model.get("unk_token", "[UNK]"),
                    continuing_subword_prefix=model.get(
                        "continuing_subword_prefix", "##"
                    ),
                    max_input_chars_per_word=model.get("max_input_chars_per_word", 100),
                )
                self.encode_piece = wordpiece._wordpiece_ids
                native_wordpiece = wordpiece._build_native_wordpiece()
                if native_wordpiece is not None:
                    self._wordpiece_batch = partial(
                        wordpiece._wordpieces_ids, native_wordpiece=native_wordpiece
                    )
        self.cache_pieces = not bool(model.get("dropout"))
        pre_tokenizer = graph.get("pre_tokenizer")
        self._unigram_merged_next = (
            self.encode_piece.merged_next(pre_tokenizer) if kind == "Unigram" else None
        )
        # A standalone Replace can normalize the whole segment directly.
        # ByteLevel's saved transform repeats the leading zero-width
        # replacement inserted before the first original character; other
        # pre-tokenizers keep the single leading replacement.
        self.normalize = normalizer(
            graph.get("normalizer"),
            duplicate_empty_prefix=_has_byte_level_pre_tokenizer(pre_tokenizer),
        )
        self.pre_tokenize = pretokenizer(pre_tokenizer)
        self.decode_pieces = decoder(graph.get("decoder"))
        self.entries = [
            dict(entry, id=_id(entry["id"])) for entry in graph.get("added_tokens", ())
        ]
        self._compile_added_tokens()
        self.post_processor = _PostProcessor(
            graph.get("post_processor") or {}, self.vocab
        )
        self.padding = graph.get("padding") if apply_batch_defaults else None
        self.truncation = graph.get("truncation") if apply_batch_defaults else None
        self.apply_batch_defaults = apply_batch_defaults

    def __getstate__(self):
        return self._export_graph(), self.apply_batch_defaults, self.post_processor

    def __setstate__(self, state):
        graph, apply_batch_defaults, processor = state
        self.__init__(graph, apply_batch_defaults=apply_batch_defaults)
        self.post_processor = processor

    def _export_graph(self):
        return dict(self.graph, added_tokens=self.entries)

    def to_str(self):
        graph = self._export_graph()
        if self.post_processor is None:
            graph["post_processor"] = None
        return json.dumps(graph, ensure_ascii=False)

    @cached_property
    def _unigram_alignment_profile(self):
        from ._saved_offsets import _unigram_alignment_profile

        return _unigram_alignment_profile(self.graph)

    def _wordlevel(self, unk):
        def encode(text):
            number = self.vocab.get(text, self.vocab.get(unk))
            if number is None:
                raise ValueError(
                    "WordLevel error: Missing unknown token from the vocabulary"
                )
            return [number]

        return encode

    def _compile_added_tokens(self):
        self._filtered_decode = None
        self._compact_filtered_decode = None
        self.added_ids = {entry["content"]: entry["id"] for entry in self.entries}
        if isinstance(self.encode_piece, _SavedUnigram):
            # Unigram row positions remain valid IDs even for repeated spellings.
            model_pieces = {
                index: piece
                for index, (piece, _) in enumerate(self.graph["model"]["vocab"])
            }
        else:
            model_pieces = {value: piece for piece, value in self.vocab.items()}
        added_pieces = {
            entry["id"]: (
                self.normalize(entry["content"])
                if entry.get("normalized")
                else entry["content"]
            )
            for entry in self.entries
        }
        self._native_decode = (
            self._native_bpe is not None
            and (self.graph.get("decoder") or {}).get("type") == "ByteLevel"
            and all(
                number not in model_pieces or model_pieces[number] == piece
                for number, piece in added_pieces.items()
            )
        )
        self._native_added_pieces = {
            number: piece.encode("ascii") if piece.isascii() else piece
            for number, piece in added_pieces.items()
            if self._native_decode and number not in model_pieces
        }
        # Keep text references for ASCII boundaries so one lookup both
        # qualifies a marker and supplies its decoded text.
        self._ascii_markers = {
            number: added_pieces[number]
            for number, piece in self._native_added_pieces.items()
            if type(piece) is bytes
        }
        self.id_to_piece = model_pieces
        self.id_to_piece.update(added_pieces)
        self._bytelevel_decoder = None
        self._bpe_suffix_decoder = None
        self._fused_unigram_decoder = None
        self._metaspace_unigram_decoder = None
        self._byte_fallback_decoder = None, False
        self._wordpiece_decoder = None, 0
        decoder_node = self.graph.get("decoder") or {}
        decoder_kind = decoder_node.get("type")
        if not self._native_decode and decoder_kind == "ByteLevel":
            self._bytelevel_decoder = _native_bytelevel_decoder(self.id_to_piece)
        elif decoder_kind == "BPEDecoder":
            self._bpe_suffix_decoder = _native_bpe_suffix_decoder(
                self.id_to_piece, decoder_node.get("suffix", "</w>")
            )
        elif decoder_kind == "Sequence":
            self._byte_fallback_decoder = _native_byte_fallback_decoder(
                self.id_to_piece, decoder_node
            )
        elif decoder_kind == "WordPiece":
            self._wordpiece_decoder = _native_wordpiece_decoder(
                self.id_to_piece, decoder_node
            )
        elif isinstance(self.encode_piece, _SavedUnigram):
            if decoder_kind == "Fuse":
                self._fused_unigram_decoder = _native_piece_decoder(
                    self.id_to_piece.items(), str.encode
                )
            elif decoder_kind == "Metaspace":
                self._metaspace_unigram_decoder = _native_metaspace_decoder(
                    self.id_to_piece, decoder_node
                )
        special = {
            entry["content"] for entry in self.entries if entry.get("special", False)
        }
        self.special_ids = {
            index for index, token in self.id_to_piece.items() if token in special
        }
        native_decoder = (
            self._bytelevel_decoder
            or self._fused_unigram_decoder
            or self._byte_fallback_decoder[0]
            or (self._native_bpe if self._native_decode else None)
        )
        # Byte fallback needs strict UTF-8 and its own replacement policy.
        self._compact_decode = (
            getattr(native_decoder, "_try_decode_compact", None)
            if self._byte_fallback_decoder[0] is None
            else None
        )
        self._newline_id = None
        if self._native_added_pieces and self._compact_decode is not None:
            newline = self.vocab.get(BYTE_ENCODER[10])
            if newline is not None and self._compact_decode((newline,)) == "\n":
                self._newline_id = newline
        filtered = getattr(native_decoder, "_try_decode_compact_filtered", None)
        if filtered is not None:
            byte_fallback, strip = self._byte_fallback_decoder
            # Only expose direct filtered decoding when no graph-specific
            # UTF-8 recovery or prefix stripping is needed.
            if byte_fallback is None and not strip:
                self._compact_filtered_decode = filtered
            self._filtered_decode = (
                filtered,
                byte_fallback is not None,
                strip,
                _decode_skip_bits(self.special_ids, len(self.id_to_piece)),
            )
        self.raw_tokens = _AddedTokens(
            (entry for entry in self.entries if not entry.get("normalized")),
            self.normalize,
        )
        self.normalized_tokens = _AddedTokens(
            (entry for entry in self.entries if entry.get("normalized")), self.normalize
        )

        # For complete byte alphabets, ASCII is already normalized in all
        # four Unicode forms. A missing shared initial rules out raw markers.
        self._native_marker_initial = None
        if (
            self._native_scan
            and not self._missing_bytes
            and not self.normalized_tokens.trie.root
            and (self.graph.get("normalizer") or {}).get("type")
            in (None, "NFC", "NFD", "NFKC", "NFKD")
        ):
            self._native_marker_initial = self.raw_tokens.shared_initial
        # Cache only the standalone separator, never a substring of a BPE span.
        self._newline_ids = (
            tuple(self._native_bpe.encode_ordinary("\n"))
            if self._native_marker_initial and self.cache_pieces else None
        )

    def register_special_tokens(self, entries):
        for piece, entry in entries.items():
            token_id = self.token_to_id(piece)
            if token_id is None:
                raise ValueError(
                    f"Tokenicer: special token {piece!r} is missing from the vocabulary"
                )
            self.entries = [
                existing for existing in self.entries if existing["content"] != piece
            ]
            self.entries.append(dict(entry, content=piece, id=token_id, special=True))
        self._compile_added_tokens()

    def token_to_id(self, token):
        return self.added_ids.get(token, self.vocab.get(token))

    def num_special_tokens_to_add(self, pair):
        return (
            self.post_processor.num_special_tokens_to_add(pair)
            if self.post_processor
            else 0
        )

    def _encode_native_byte_piece(self, piece):
        if self._bpe_ignore_merges and (token_id := self.vocab.get(piece)) is not None:
            return [token_id]
        raw = bytes(BYTE_DECODER[char] for char in piece)
        if self._missing_bytes:
            # A saved BPE without an unknown token drops missing symbols
            # before merging, including pairs across the dropped positions.
            raw = raw.translate(None, self._missing_bytes)
        return self._native_bpe.encode_single_piece(raw)

    def _can_encode_native_span(self, text):
        if self._native_scan == "qwen-system":
            return text.isascii() or _qwen_unicode_span_qualifies(text)
        if self._native_scan == "qwen-system-marks":
            return text.isascii() or _qwen_unicode_span_qualifies(
                text, include_marks=True
            )
        if self._native_scan == "ascii":
            return text.isascii()
        if self._native_scan == "unicode":
            return True
        if self._native_scan != "bytelevel":
            return False
        if not self._missing_bytes:
            return True
        # Absent bytes are removed after splitting, so they cannot be
        # removed from the subject passed to native pre-tokenization.
        raw = str.encode(text)
        return len(raw.translate(None, self._missing_bytes)) == len(raw)

    def _content(self, text):
        if type(text) is str:
            initial = self._native_marker_initial
        elif isinstance(text, str):
            initial = None
        else:
            raise TypeError("Tokenicer: text must be a string")
        ascii_text = text.isascii()
        if not ascii_text:
            text.encode()  # Reject lone surrogates before running graph stages.
        if not text:
            return []
        normalized = None
        if initial:
            if initial not in text or not self.raw_tokens.prefix_may_match(text):
                if ascii_text:
                    return self._native_bpe.encode_ordinary(text)
                raw_candidate = False
            else:
                raw_candidate = True
        else:
            raw_candidate = self.raw_tokens.may_match(text)
        if raw_candidate:
            spans = self.raw_tokens.split_candidates(text, ids_only=True)
            # The same ASCII qualification holds after splitting raw markers.
            if initial:
                # One text span can have a leading marker, a trailing marker,
                # or both. A framed turn can also end with a standalone newline.
                count = len(spans)
                body = None
                if count == 2:
                    (left, prefix, _), (right, suffix, _) = spans
                    if prefix is not None or suffix is not None:
                        body = left if prefix is None else right
                elif (
                    count in (3, 4)
                    and spans[1][1] is None
                    and spans[0][1] is not None and spans[2][1] is not None
                    and (count == 3 or (spans[3][0] == "\n" and self._newline_ids is not None))
                ):
                    prefix, body, suffix = spans[0][1], spans[1][0], spans[2][1]
                if body is not None:
                    if not ascii_text:
                        body = self.normalize(body)
                    if ascii_text or self._can_encode_native_span(body):
                        ids = self._native_bpe.encode_ordinary(body)
                        if prefix is not None:
                            ids.insert(0, prefix)
                        if suffix is not None:
                            ids.append(suffix)
                        if count == 4:
                            ids.extend(self._newline_ids)
                        return ids
                    normalized = body
                elif ascii_text and count <= 3:
                    # Remaining layouts include adjacent markers and text
                    # on both sides of a marker.
                    ids = []
                    for raw, raw_id, _ in spans:
                        if raw_id is not None:
                            ids.append(raw_id)
                        elif ids:
                            ids.extend(self._native_bpe.encode_ordinary(raw))
                        else:
                            ids = self._native_bpe.encode_ordinary(raw)
                    return ids
        else:
            # A single native span needs neither split lists nor an ID copy.
            if self._native_scan and not self.normalized_tokens.trie.root:
                normalized = self.normalize(text)
                if not normalized:
                    return []
                if self._can_encode_native_span(normalized):
                    return self._native_bpe.encode_ordinary(normalized)
            spans = [(text, None, 0)]
        ids = []
        first = True
        # Keep warm repeated pieces within this request and retain no text
        # or token lists after the request completes.
        cache = {} if self.cache_pieces else None
        native_spans = self._native_scan and not self.normalized_tokens.trie.root
        # Raw marker splitting preserves ASCII. Qualify once for every span
        # while retaining the request-local cache on longer inputs.
        direct_ascii = ascii_text and initial
        previous = previous_ids = None
        # Reuse alternating chat fragments only when the first few spans
        # contain a repeat. Avoid hashing the whole row for distinct messages.
        span_cache = None
        if native_spans and self.cache_pieces and len(spans) >= 16:
            sample = [
                raw for raw, number, _ in spans[:16]
                if number is None and type(raw) is str and len(raw) <= _PIECE_CACHE_MAX_LENGTH
            ]
            if 1 < len(set(sample)) < len(sample):
                span_cache = {}
        for raw, raw_id, _ in spans:
            if raw_id is not None:
                ids.append(raw_id)
                first = False
                continue
            # Reuse the first normalized text span after a failed native check.
            if direct_ascii:
                content = raw
            else:
                content = normalized if normalized is not None else self.normalize(raw)
            if native_spans and content:
                # Raw markers often separate repeated chat fragments. Only
                # reuse a complete normalized span within this request.
                if content == previous:
                    ids.extend(previous_ids)
                    first = False
                    continue
                if (
                    span_cache is not None
                    and type(content) is str
                    and len(content) <= _PIECE_CACHE_MAX_LENGTH
                    and (cached := span_cache.get(content)) is not None
                ):
                    ids.extend(cached)
                    first = False
                    continue
                if direct_ascii or (normalized is None and self._can_encode_native_span(content)):
                    encoded = self._native_bpe.encode_ordinary(content)
                    if self.cache_pieces and len(content) <= _PIECE_CACHE_MAX_LENGTH:
                        previous, previous_ids = content, encoded
                        if span_cache is not None and len(span_cache) < 8 and type(content) is str:
                            span_cache[content] = encoded
                    ids.extend(encoded)
                    first = False
                    continue
            for part, token_id, _ in self.normalized_tokens.split(content):
                if token_id is not None:
                    ids.append(token_id)
                elif not native_spans and self._can_encode_native_span(part):
                    ids.extend(self._native_bpe.encode_ordinary(part))
                elif self._native_pair_bpe is not None:
                    ids.extend(self.encode_piece(part))
                elif self._wordpiece_batch is not None:
                    ids.extend(self._wordpiece_batch(self.pre_tokenize(part, first)))
                elif (
                    self._unigram_merged_next is not None
                    and (encoded := self._unigram_merged_next(part)) is not None
                ):
                    ids.extend(encoded)
                else:
                    for piece in self.pre_tokenize(part, first):
                        if not piece:
                            continue
                        if cache is None or len(piece) > _PIECE_CACHE_MAX_LENGTH:
                            ids.extend(self.encode_piece(piece))
                            continue
                        encoded = cache.get(piece)
                        if encoded is None:
                            encoded = self.encode_piece(piece)
                            if len(cache) < _PIECE_CACHE_LIMIT:
                                cache[piece] = encoded
                        ids.extend(encoded)
                first = False
            normalized = None
        return ids

    def post_process(self, row, *, add_special_tokens=True):
        if self.post_processor is None:
            return row
        return self.post_processor.process(row, add_special_tokens=add_special_tokens)

    def encode(self, text, *, add_special_tokens=True):
        ids = self._content(text)
        if self.truncation:
            options = self.truncation
            length = options["max_length"]
            if add_special_tokens:
                length -= self.num_special_tokens_to_add(False)
            if length < 0:
                raise ValueError("max_length must fit the tokenizer's special tokens")
            if len(ids) > length:
                if options.get("strategy") == "OnlySecond" and length:
                    raise ValueError("Truncation error: Second sequence not provided")
                ids = _limit(ids, length, options.get("direction", "Right"))
        ids = self.post_process(
            EncodingRow(ids), add_special_tokens=add_special_tokens
        ).ids
        if self.padding:
            options = self.padding
            strategy = options.get("strategy")
            size = (
                strategy.get("Fixed", len(ids))
                if isinstance(strategy, dict)
                else len(ids)
            )
            if multiple := options.get("pad_to_multiple_of"):
                size = (size + multiple - 1) // multiple * multiple
            pad = [options["pad_id"]] * (size - len(ids))
            ids = pad + ids if options.get("direction") == "Left" else ids + pad
        return EncodingRow(ids)

    def _decode_with_added_pieces(self, ids):
        # Decode UTF-8 only after collecting raw bytes. One Unicode scalar can
        # begin in a model piece and end in an added piece or vice versa.
        output = bytearray()
        start = 0
        added = self._native_added_pieces
        for offset, number in enumerate(ids):
            if number in added:
                piece = added[number]
                if isinstance(piece, str):
                    from ..lean import _token_bytes

                    piece = _token_bytes(piece)
                if start < offset:
                    output.extend(self._native_bpe.decode_bytes(ids[start:offset]))
                output.extend(piece)
                start = offset + 1
        if start < len(ids):
            output.extend(self._native_bpe.decode_bytes(ids[start:]))
        return output.decode(errors="replace")

    def _decode_ascii_spans(self, row, added, *, chat_turn=False):
        # Only ASCII boundaries let us decode each model span independently.
        compact = self._compact_decode
        markers = self._ascii_markers
        parts = []
        start = 0
        probe_tail = True
        # A block may split UTF-8. Only use the probe to exclude markers.
        size = len(row)
        # Short chats typically have several boundaries in each block.
        width = 384 if chat_turn and size <= 384 else 64
        # Probe long model prefixes in larger chunks, then switch to small
        # blocks at the first possible marker. Short chats use the whole row.
        skip = 0
        if size > 384:
            while skip + 256 < size and compact(row[skip : skip + 256]) is not None:
                skip += 256
        for base in range(skip, size, width):
            block = row[base : base + width] if size > width else row
            if base + width < size and compact(block) is not None:
                continue
            for offset, number in enumerate(block, base):
                if type(number) is not int:
                    return None
                if number not in added:
                    continue
                if (marker := markers.get(number)) is None:
                    return None
                if start < offset:
                    if start and offset == start + 1 and row[start] == self._newline_id:
                        span = "\n"
                    elif not start and offset > 256 and len(row) - offset < 128:
                        # Keep the long prefix in the snapshot and restore the
                        # short ending before scanning any further markers.
                        ending = row[offset:]
                        del row[offset:]
                        span = compact(row)
                        row.extend(ending)
                    else:
                        span = compact(row[start:offset])
                    if span is None:
                        return None
                    parts.append(span)
                parts.append(marker)
                # Probe only once so repeated markers cannot cause quadratic copying.
                if probe_tail and offset + 1 < len(row):
                    # Defer the one tail probe past a marker-newline-marker boundary.
                    if (
                        chat_turn and not start
                        and type(row[offset + 1]) is int
                        and row[offset + 1] == self._newline_id
                        and offset + 2 < len(row)
                        and type(row[offset + 2]) is int
                        and type(added.get(row[offset + 2])) is bytes
                    ):
                        start = offset + 1
                        continue
                    probe_tail = False
                    if len(row) > 256 and offset < 128:
                        # Reuse the private snapshot for a long suffix. Restore
                        # the prefix before scanning the next ID on a miss.
                        head = row[: offset + 1]
                        del row[: offset + 1]
                        tail = compact(row)
                        if tail is None:
                            row[:0] = head
                    else:
                        tail = compact(row[offset + 1 :])
                    if tail is not None:
                        parts.append(tail)
                        return "".join(parts)
                start = offset + 1
        if not parts:
            return None
        if start < len(row):
            span = compact(row[start:])
            if span is None:
                return None
            parts.append(span)
        return "".join(parts)

    def _extra_decode_skip_bits(self, extra):
        state = self._filtered_decode
        if state is None:
            return None
        if extra.issubset(self.special_ids):
            return state[3]
        return _decode_skip_bits(self.special_ids | extra, len(self.id_to_piece))

    def _try_decode_filtered(self, ids, skip_bits=None):
        state = self._filtered_decode
        if state is None or (type(ids) is not list and type(ids) is not tuple):
            return None
        decoder, strict, strip, graph_skip_bits = state
        if skip_bits is None:
            skip_bits = graph_skip_bits
        if skip_bits is None:
            return None
        try:
            decoded = decoder(ids, skip_bits, strict)
        except UnicodeDecodeError:
            # The saved graph replaces every byte in a malformed fallback run.
            return None
        return decoded.removeprefix(" ") if strip and decoded is not None else decoded

    def _decode_byte_fallback(self, native_decoder, strip, ids, skip, unfiltered):
        if (
            unfiltered
            and type(ids) in (list, tuple)
            and (compact := getattr(native_decoder, "_try_decode_compact_strict", None))
        ):
            try:
                decoded = compact(ids)
            except UnicodeDecodeError:
                return self._decode_saved_pieces(ids, skip)
            if decoded is not None:
                return decoded.removeprefix(" ") if strip else decoded

        selected = [
            number
            for number in map(_id, ids)
            if number in self.id_to_piece
            and (not skip or number not in self.special_ids)
        ]
        try:
            decoded = native_decoder.decode_str(selected, "strict")
        except UnicodeDecodeError:
            # The saved graph replaces every byte in a malformed run. CPython's
            # normal UTF-8 replacement can preserve valid bytes within that run.
            return self.decode_pieces([self.id_to_piece[number] for number in selected])
        return decoded.removeprefix(" ") if strip else decoded

    def _decode_bpe_suffix(self, native_decoder, ids, skip_special_tokens, unfiltered):
        decoded = None
        if (
            unfiltered
            and type(ids) in (list, tuple)
            and (try_decode := getattr(native_decoder, "_try_decode_compact", None))
        ):
            decoded = try_decode(ids)
        if decoded is None:
            selected = [
                number
                for number in map(_id, ids)
                if number in self.id_to_piece
                and (not skip_special_tokens or number not in self.special_ids)
            ]
            decoded = native_decoder.decode_str(selected)
        return decoded.removesuffix(_BPE_END_MARKER).replace(_BPE_END_MARKER, " ")

    def decode(self, ids: Iterable[int], *, skip_special_tokens):
        unfiltered = skip_special_tokens is False or (
            skip_special_tokens is True and not self.special_ids
        )
        if (
            unfiltered
            and self._compact_decode is not None
            and (type(ids) is list or type(ids) is tuple)
        ):
            decoded = self._compact_decode(ids)
            if decoded is not None:
                return decoded
            return self._decode_compact_miss(ids, skip_special_tokens)
        return self._decode_remaining(ids, skip_special_tokens, unfiltered)

    def _decode_compact_miss(self, ids, skip_special_tokens=False):
        # ASCII markers cannot join UTF-8 sequences across either edge.
        # Split one snapshot so concurrent mutations cannot mix rows.
        added = self._native_added_pieces
        if added:
            row = ids.copy() if type(ids) is list else list(ids)
            markers = self._ascii_markers
            prefix = suffix = ""
            if not row:
                return ""
            last = row[-1]
            if type(last) is int and (marker := markers.get(last)) is not None:
                suffix = marker
                del row[-1]
                if not row:
                    return suffix
                decoded = self._compact_decode(row)
                if decoded is not None:
                    return decoded + suffix
            first = row[0]
            if type(first) is int and (marker := markers.get(first)) is not None:
                prefix = marker
                row.pop(0)
                if not row:
                    return prefix + suffix
                # Shared newline IDs hint at a chat ending. Equal but distinct
                # integers take the ordinary retry before the boundary check.
                if last is not self._newline_id:
                    decoded = self._compact_decode(row)
                    if decoded is not None:
                        return prefix + decoded + suffix
            # Chat turns often end in a marker followed by one newline ID.
            # Check that boundary before scanning the entire model prefix.
            if (
                len(row) >= 2
                and type(row[-2]) is int
                and (ending := markers.get(row[-2])) is not None
            ):
                last = row.pop()
                marker = row.pop()
                left = self._compact_decode(row)
                if type(last) is int and last == self._newline_id:
                    if left is None:
                        left = self._decode_ascii_spans(row, added, chat_turn=True)
                    if left is not None:
                        return f"{prefix}{left}{ending}\n{suffix}"
                    return self._decode_remaining(ids, skip_special_tokens, unfiltered=True)
                if left is not None:
                    right = self._compact_decode((last,))
                    if right is not None:
                        return f"{prefix}{left}{ending}{right}{suffix}"
                row.extend((marker, last))
            elif prefix and last is self._newline_id:
                decoded = self._compact_decode(row)
                if decoded is not None:
                    return prefix + decoded + suffix
            decoded = self._decode_ascii_spans(row, added)
            if decoded is not None:
                return prefix + decoded + suffix
            del row
        return self._decode_remaining(ids, skip_special_tokens, unfiltered=True)

    def _decode_remaining(self, ids, skip_special_tokens, unfiltered):
        wordpiece_decoder, first_offset = self._wordpiece_decoder
        piece_decoder = (
            self._bytelevel_decoder or self._fused_unigram_decoder or wordpiece_decoder
        )
        metaspace_decoder = self._metaspace_unigram_decoder
        if self._bpe_suffix_decoder is not None:
            return self._decode_bpe_suffix(
                self._bpe_suffix_decoder, ids, skip_special_tokens, unfiltered
            )
        if not unfiltered and skip_special_tokens is True:
            decoded = self._try_decode_filtered(ids)
            if decoded is not None:
                return decoded
        byte_fallback, strip = self._byte_fallback_decoder
        if byte_fallback is not None:
            return self._decode_byte_fallback(
                byte_fallback, strip, ids, skip_special_tokens, unfiltered
            )
        if unfiltered and metaspace_decoder is not None and type(ids) is list:
            decoded = metaspace_decoder.decode(ids, None)
            if decoded is not None:
                return decoded
        if piece_decoder is not None or metaspace_decoder is not None:
            if wordpiece_decoder is not None:
                skip_bits = None
                if skip_special_tokens and self.special_ids:
                    skip_bits = _decode_skip_bits(
                        self.special_ids, first_offset
                    )
                if (
                    not skip_special_tokens
                    or not self.special_ids
                    or skip_bits is not None
                ):
                    return wordpiece_decoder.decode_wordpiece(
                        ids, first_offset, skip_bits, True
                    )
            selected = [
                number
                for number in map(_id, ids)
                if number in self.id_to_piece
                and (not skip_special_tokens or number not in self.special_ids)
            ]
            if piece_decoder is not None:
                if wordpiece_decoder is not None and selected:
                    selected[0] += first_offset
                return piece_decoder.decode_str(selected)
            decoded = metaspace_decoder.decode(selected, None)
            if decoded is not None:
                return decoded
            ids = selected
            skip_special_tokens = False
        if self._native_decode and type(ids) in (list, tuple):
            # Validate and skip specials exactly once before attempting the
            # native decode. Added and absent IDs still use saved graph rules.
            if skip_special_tokens is not False:
                ids = [
                    number for number in map(_id, ids)
                    if not skip_special_tokens or number not in self.special_ids
                ]
            else:
                ids = [
                    value
                    if type(value) is int and 0 <= value <= 0xFFFFFFFF
                    else _id(value)
                    for value in ids
                ]
            skip_special_tokens = False
            try:
                # Avoid decoding a prefix twice when an added ID interrupts it.
                added = self._native_added_pieces
                if added and not added.keys().isdisjoint(ids):
                    return self._decode_with_added_pieces(ids)
                return self._native_bpe.decode_str(ids)
            except KeyError:
                pass  # An unknown or decode-only model ID needs the graph.
        return self._decode_saved_pieces(ids, skip_special_tokens)

    def _decode_saved_pieces(self, ids, skip_special_tokens):
        tokens = []
        for value in ids:
            index = _id(value)
            if skip_special_tokens and index in self.special_ids:
                continue
            if (piece := self.id_to_piece.get(index)) is not None:
                tokens.append(piece)
        return self.decode_pieces(tokens)
