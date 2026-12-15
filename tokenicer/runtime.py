# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Framework-neutral helpers for tokenizer providers built on Tokenicer.

The helpers in this module are intentionally free of Transformers and
Hugging Face Tokenizers imports.  A downstream provider may pass a duck-typed
Rust tokenizer backend (``to_str``, ``encode``, ``get_vocab_size`` and
``get_added_tokens_decoder``) and receive Tokenicer's verified saved-graph
encoding or native decoding state.
"""

from __future__ import annotations

import json
import sys
from array import array
from functools import partial
from itertools import islice
from threading import Lock
from time import perf_counter
from weakref import WeakKeyDictionary

from .engines._saved_graph import SavedGraph


_MIN_ROW_CHARS = 256
_BUILD_AFTER_ROW_SECONDS = 0.050
_BUILD_AFTER_TOTAL_SECONDS = 0.500
_GRAPH_SPEED_ROWS = 3
_PROBES = (
    "Hello, world!",
    "  spaced 中文 café ⚡ 1234",
    "<|endoftext|>",
)
_UNSET = object()
_MAX_BPE_VOCAB_SIZE = 32_768
_MAX_AMORTIZED_BPE_VOCAB_SIZE = 262_144
_MIN_IDS_TO_BUILD = 128
_DELIMITER_MARKER = "\0"
_MIN_CALIBRATION_ROW_BYTES = 1024
_CALIBRATION_BUILD_AFTER_BYTES = 2 * 1024 * 1024


def _model_kind(backend):
    return type(getattr(backend, "model", None)).__name__


def _decoder_kind(decoder):
    return type(decoder).__name__


def _is_bytelevel_decoder(decoder):
    kind = _decoder_kind(decoder)
    if kind == "ByteLevel":
        return True
    if kind != "Sequence":
        return False
    stages = json.loads(decoder.__getstate__())["decoders"]
    return len(stages) == 1 and stages[0]["type"] == "ByteLevel"


def _supports_compact_decode():
    return (
        sys.implementation.name == "cpython"
        and sys.byteorder == "little"
        and sys.version_info[:2] in {(3, 13), (3, 14)}
    )


def _build_decode_table(pieces, piece_bytes):
    from .engines import EngineConfig
    from .engines._jit import native

    backend = native(EngineConfig())
    encoder = getattr(backend, "Encoder", None)
    if not hasattr(encoder, "decode_small_batch") or not pieces:
        return None

    blob = bytearray()
    offsets = array("I", [0])
    token_ids = array("I")
    try:
        for token_id, piece in pieces.items():
            blob.extend(piece_bytes(piece))
            offsets.append(len(blob))
            token_ids.append(token_id)
        return encoder(r"(?!)", blob, offsets, token_ids)
    except (OverflowError, UnicodeEncodeError, ValueError):
        return None


def _released_bytelevel_decoder(pieces):
    """Build a ByteLevel decoder table without a saved-graph helper."""
    from .lean import _token_bytes

    return _build_decode_table(pieces, _token_bytes)


class _CompactDecode:
    def __init__(self, scalar, batch):
        self.scalar = scalar
        self.batch = batch

    def _try_decode_compact(self, ids):
        if self.scalar is not None and (text := self.scalar(ids)) is not None:
            return text
        decoded = self.batch((ids,))
        return None if decoded is None else decoded[0]


class _ScalarDecode:
    """Adapt Tokenicer's ``Encoder.decode_str`` to the compact decoder protocol.

    CPython 3.12 builds expose the UTF-8 decode entry point but not the inline
    compact/small-batch methods (those need the 3.13 vectorcall API).
    ``decode_str`` returns the same text for the IDs in the decode table and
    raises for an ID outside it, so the adapter validates the container and
    bounds first and reports an unknown ID as "not compact-decodable".
    """

    __slots__ = ("_decode", "_limit")

    def __init__(self, decode, limit):
        self._decode = decode
        self._limit = limit

    def _try_decode_compact(self, ids):
        if type(ids) not in (list, tuple):
            return None
        limit = self._limit
        for token_id in ids:
            if type(token_id) is not int or not 0 <= token_id < limit:
                return None
        try:
            return self._decode(ids)
        except (KeyError, OverflowError, TypeError, ValueError):
            return None


def _native_decoder_builder():
    if sys.implementation.name != "cpython" or sys.byteorder != "little":
        return None
    if _supports_compact_decode():
        try:
            from .engines._saved_graph import _native_bytelevel_decoder as build
        except ImportError:
            build = _released_bytelevel_decoder

        def build_compact(pieces):
            decoder = build(pieces)
            batch = getattr(decoder, "decode_small_batch", None)
            if batch is None:
                return decoder
            return _CompactDecode(getattr(decoder, "_try_decode_compact", None), batch)

        return build_compact
    if sys.version_info[:2] != (3, 12):
        return None
    try:
        from .engines._saved_graph import _native_bytelevel_decoder as build
    except ImportError:
        return None

    def build_scalar(pieces):
        decoder = build(pieces)
        if decoder is None or hasattr(decoder, "_try_decode_compact"):
            return decoder
        decode = getattr(decoder, "decode_str", None)
        if decode is None:
            return None
        limit = getattr(pieces, "size", None)
        if limit is None:
            limit = max(pieces) + 1 if pieces else 0
        return _ScalarDecode(decode, limit)

    return build_scalar


class _DecodeVocabulary:
    """Stream effective ID spellings without copying the Rust vocabulary."""

    def __init__(self, backend, skip_special_tokens):
        self.backend = backend
        self.size = backend.get_vocab_size()
        # Rust retains special spellings even after a descriptor's flag changes.
        self.skipped = (
            {
                backend.id_to_token(token_id)
                for token_id in backend.get_added_tokens_decoder()
                if backend.decode([token_id], skip_special_tokens=True) == ""
            }
            if skip_special_tokens
            else ()
        )

    def __bool__(self):
        return self.size != 0

    def items(self):
        for token_id in range(self.size):
            token = self.backend.id_to_token(token_id)
            if token is not None:
                yield token_id, "" if token in self.skipped else token


class _OwnedDecode:
    build_limit = 1 << 62

    def __init__(self, backend, build_decoder, *, vocabulary_factory=None):
        self.backend = backend
        self.build_decoder = build_decoder
        self._vocabulary_factory = vocabulary_factory
        self.is_bpe = _model_kind(backend) == "BPE"
        self._decoder_keep = _UNSET
        self._decoder_skip = _UNSET
        self._build_locks = {False: Lock(), True: Lock()}
        self.publish_lock = Lock()
        self.released = False
        self._remaining_build_ids = 0

    def get_warm(self, skip_special_tokens):
        return self._decoder_skip if skip_special_tokens else self._decoder_keep

    def _set_warm(self, skip_special_tokens, decode):
        if skip_special_tokens:
            self._decoder_skip = decode
        else:
            self._decoder_keep = decode

    def _capture_decoder(self, skip_special_tokens):
        if _model_kind(self.backend) == "BPE" and _is_bytelevel_decoder(self.backend.decoder):
            factory = self._vocabulary_factory or _DecodeVocabulary
            pieces = factory(self.backend, skip_special_tokens)
            return partial(self._build_compact, pieces)
        return None

    def _build_compact(self, pieces):
        return getattr(self.build_decoder(pieces), "_try_decode_compact", None)

    def get_or_build(self, owner, skip_special_tokens, *, row_size):
        decode = self.get_warm(skip_special_tokens)
        if decode is not _UNSET:
            return decode
        if not _MIN_IDS_TO_BUILD <= row_size <= self.build_limit or self.released:
            return None

        with self._build_locks[skip_special_tokens]:
            decode = self.get_warm(skip_special_tokens)
            if decode is not _UNSET:
                return decode
            with self.publish_lock:
                if self.released or owner._owned_decode is not self or owner._tokenizer is not self.backend:
                    return None
                if self._remaining_build_ids:
                    self._remaining_build_ids = max(0, self._remaining_build_ids - row_size)
                    if self._remaining_build_ids:
                        return None
                # The skip metadata probes the live decoder. Keep it private
                # until these calls finish, then build the table outside the lock.
                build = self._capture_decoder(skip_special_tokens)

            built = build() if build is not None else None

            with self.publish_lock:
                if self.released or owner._owned_decode is not self or owner._tokenizer is not self.backend:
                    return None
                self._set_warm(skip_special_tokens, built)
                return built


def _byte_fallback_descriptor(backend, *, max_bpe_vocab_size=_MAX_BPE_VOCAB_SIZE):
    decoder = backend.decoder
    if _decoder_kind(decoder) != "Sequence":
        return None
    model = _model_kind(backend)
    if model != "Unigram" and (model != "BPE" or backend.get_vocab_size() > max_bpe_vocab_size):
        return None
    node = json.loads(decoder.__getstate__())
    stages = node.get("decoders", ())
    if stages:
        metaspace = dict(stages[0])
        metaspace.pop("split", None)
        if (
            len(stages) == 2
            and metaspace
            == {
                "type": "Metaspace",
                "replacement": "▁",
                "prepend_scheme": "never",
            }
            and stages[1] == {"type": "ByteFallback"}
        ):
            return node
    if stages[:3] == [
        {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
        {"type": "ByteFallback"},
        {"type": "Fuse"},
    ] and stages[3:] in ([], [{"type": "Strip", "content": " ", "start": 1, "stop": 0}]):
        return node
    return None


class _ByteFallbackVocabulary(_DecodeVocabulary):
    def __init__(self, backend):
        super().__init__(backend, False)
        self._skip_spellings = self._get_skip_spellings()
        self.skipped_ids = None if self._skip_spellings is None else set()

    def values(self):
        return (piece for _, piece in super().items())

    def items(self):
        if not self._skip_spellings:
            yield from super().items()
            return
        for token_id, piece in super().items():
            if piece in self._skip_spellings:
                self.skipped_ids.add(token_id)
            yield token_id, piece

    def _get_skip_spellings(self):
        added = self.backend.get_added_tokens_decoder()
        if not added:
            return set()
        # Strip can turn one ordinary metaspace into an empty string.
        # An ordinary non-byte prefix keeps that Strip away from the probe.
        for token_id, piece in islice(super().items(), 1024):
            if piece.startswith("<0x"):
                continue
            prefix = self.backend.decode([token_id], skip_special_tokens=True)
            if prefix:
                # Rust skips by spelling, including other IDs that have no
                # added-token descriptor of their own.
                return {
                    self.backend.id_to_token(added_id)
                    for added_id in added
                    if self.backend.decode([token_id, added_id], skip_special_tokens=True) == prefix
                }
        return None


def _decode_row(decode, strip, ids, *, skip_bits=None):
    try:
        decoded = decode(ids) if skip_bits is None else decode(ids, skip_bits, True)
    except UnicodeDecodeError:
        # Rust replaces a malformed byte run according to the saved decoder.
        return None
    return decoded.removeprefix(" ") if strip and decoded is not None else decoded


class _OwnedByteFallbackDecode(_OwnedDecode):
    def __init__(
        self,
        backend,
        build_decoder,
        build_skip_mask,
        build_limit=1 << 62,
        *,
        descriptor=None,
        build_after_ids=0,
    ):
        super().__init__(backend, build_decoder)
        self.build_limit = build_limit
        self._descriptor = descriptor
        self._remaining_build_ids = build_after_ids
        self._build_locks[True] = self._build_locks[False]
        self._build_skip_mask = build_skip_mask
        self._shared = _UNSET

    def _capture_decoder(self, skip_special_tokens):
        if self._shared is _UNSET:
            descriptor = self._descriptor if self._descriptor is not None else _byte_fallback_descriptor(self.backend)
            if descriptor is None:
                return None
            pieces = _ByteFallbackVocabulary(self.backend)
            return partial(self._build_shared, pieces, descriptor, skip_special_tokens)
        return partial(self._select_decoder, skip_special_tokens)

    def _build_shared(self, pieces, descriptor, skip_special_tokens):
        decoder, strip = self.build_decoder(pieces, descriptor)
        skipped = pieces.skipped_ids
        skip_bits = self._build_skip_mask(skipped, pieces.size) if skipped is not None else None
        self._shared = decoder, strip, skip_bits
        return self._select_decoder(skip_special_tokens)

    def _select_decoder(self, skip_special_tokens):
        decoder, strip, skip_bits = self._shared
        if skip_special_tokens and skip_bits is None:
            return None
        if skip_special_tokens and skip_bits:
            decode = getattr(decoder, "_try_decode_compact_filtered", None)
            if decode is not None:
                return partial(_decode_row, decode, strip, skip_bits=skip_bits)
        elif (decode := getattr(decoder, "_try_decode_compact_strict", None)) is not None:
            return partial(_decode_row, decode, strip)
        return None


def owned_byte_fallback_decode(
    backend,
    *,
    builders=_UNSET,
    max_bpe_vocab_size=_MAX_BPE_VOCAB_SIZE,
    max_amortized_bpe_vocab_size=_MAX_AMORTIZED_BPE_VOCAB_SIZE,
):
    descriptor = _byte_fallback_descriptor(backend, max_bpe_vocab_size=max_amortized_bpe_vocab_size)
    if descriptor is None:
        return None
    if builders is _UNSET:
        from .engines._saved_graph import _decode_skip_bits, _native_byte_fallback_decoder

        builders = (_native_byte_fallback_decoder, _decode_skip_bits)
    if builders is None:
        return None
    size = backend.get_vocab_size() if _model_kind(backend) == "BPE" else 0
    # Avoid building a large table for a handful of requests. Wait until
    # measured decode volume can pay for the vocabulary pass.
    build_after_ids = 2 * size if size > max_bpe_vocab_size else 0
    return _OwnedByteFallbackDecode(
        backend,
        *builders,
        descriptor=descriptor,
        build_after_ids=build_after_ids,
    )


class _OwnedFuseDecode(_OwnedDecode):
    """Decode Unigram Fuse graphs from an immutable native piece table."""

    def __init__(self, backend, build_decoder, build_skip_mask):
        super().__init__(backend, build_decoder)
        self._build_locks[True] = self._build_locks[False]
        self._build_skip_mask = build_skip_mask
        self._shared = _UNSET

    def _capture_decoder(self, skip_special_tokens):
        if self._shared is not _UNSET:
            return partial(self._select_decoder, skip_special_tokens)
        if _decoder_kind(self.backend.decoder) != "Fuse" or _model_kind(self.backend) != "Unigram":
            return None
        pieces = _DecodeVocabulary(self.backend, False)
        # Rust skips by spelling, including other model IDs with the same
        # spelling. Fuse makes an empty ordinary spelling harmless to mask too.
        skipped_spellings = {
            self.backend.id_to_token(token_id)
            for token_id in self.backend.get_added_tokens_decoder()
            if self.backend.decode([token_id], skip_special_tokens=True) == ""
        }
        return partial(self._build_shared, pieces, skipped_spellings, skip_special_tokens)

    def _build_shared(self, pieces, skipped_spellings, skip_special_tokens):
        skipped_ids = []

        def table_pieces():
            for token_id, piece in pieces.items():
                if piece in skipped_spellings:
                    skipped_ids.append(token_id)
                yield token_id, piece

        decoder = self.build_decoder(table_pieces(), str.encode)
        self._shared = decoder, self._build_skip_mask(skipped_ids, pieces.size)
        return self._select_decoder(skip_special_tokens)

    def _select_decoder(self, skip_special_tokens):
        decoder, skip_bits = self._shared
        if skip_special_tokens and skip_bits is None:
            return None
        if skip_special_tokens and skip_bits:
            decode = getattr(decoder, "_try_decode_compact_filtered", None)
            if decode is not None:
                return lambda ids: decode(ids, skip_bits)
            return None
        return getattr(decoder, "_try_decode_compact", None)


def owned_fuse_decode(backend, *, builders=_UNSET):
    """Build native decode state for Unigram graphs with a Fuse decoder."""
    if _decoder_kind(backend.decoder) != "Fuse" or _model_kind(backend) != "Unigram":
        return None
    if builders is _UNSET:
        from .engines._saved_graph import _decode_skip_bits, _native_piece_decoder

        builders = (_native_piece_decoder, _decode_skip_bits)
    if builders is None:
        return None
    return _OwnedFuseDecode(backend, *builders)


class _MarkerVocabulary(_DecodeVocabulary):
    def __init__(self, backend):
        super().__init__(backend, False)
        self.skipped_spellings = ()

    def capture_skipped_spellings(self, strip_first):
        added = self.backend.get_added_tokens_decoder()
        if not added:
            return True
        for token_id, _ in islice(super().items(), 1024):
            probe = self.backend.decode([token_id], skip_special_tokens=True)
            if probe:
                # A delimiter-only spelling can decode to empty at its strip
                # boundary. Put the probe at that boundary instead.
                self.skipped_spellings = set()
                for added_id in added:
                    row = [token_id, added_id] if strip_first else [added_id, token_id]
                    if self.backend.decode(row, skip_special_tokens=True) == probe:
                        self.skipped_spellings.add(self.backend.id_to_token(added_id))
                return True
        return False

    def items(self):
        for token_id, piece in super().items():
            yield token_id, None if piece in self.skipped_spellings else piece


class _OwnedDelimiterDecode(_OwnedDecode):
    def __init__(
        self,
        backend,
        decoder_state,
        delimiter,
        *,
        strip_first=False,
        build_table=None,
    ):
        super().__init__(backend, build_table or _build_decode_table)
        self.decoder_state = decoder_state
        self.delimiter = delimiter
        self.strip_first = strip_first

    def _capture_decoder(self, skip_special_tokens):
        decoder = self.backend.decoder
        if decoder is None or decoder.__getstate__() != self.decoder_state:
            return None
        pieces = _MarkerVocabulary(self.backend)
        if skip_special_tokens and not pieces.capture_skipped_spellings(self.strip_first):
            return None
        return partial(self._build_marker_decoder, pieces)

    def _build_marker_decoder(self, pieces):
        delimiter = self.delimiter

        def piece_bytes(piece):
            if piece is None:
                return b""
            position = piece.find(delimiter)
            boundary = 0 if self.strip_first else len(piece) - len(delimiter)
            if (
                not piece
                or _DELIMITER_MARKER in piece
                or (position >= 0 and (position != boundary or delimiter in piece[position + len(delimiter) :]))
            ):
                # Rust renders these spellings with token-position information
                # that a single boundary marker cannot reconstruct.
                raise ValueError("unsupported delimiter spelling")
            return piece.replace(delimiter, _DELIMITER_MARKER).encode()

        table = self.build_decoder(pieces, piece_bytes)
        batch = getattr(table, "decode_small_batch", None)
        if batch is None:
            return None
        compact = _CompactDecode(getattr(table, "_try_decode_compact", None), batch)

        def decode(ids):
            text = compact._try_decode_compact(ids)
            if text is None:
                return None
            if self.strip_first:
                text = text.removeprefix(_DELIMITER_MARKER)
            else:
                text = text.removesuffix(_DELIMITER_MARKER)
            return text.replace(_DELIMITER_MARKER, " ")

        return decode


def owned_delimiter_decode(
    backend,
    model_type,
    *,
    supports_compact=None,
    build_table=None,
):
    if not (_supports_compact_decode() if supports_compact is None else supports_compact()):
        return None
    decoder = backend.decoder
    model = _model_kind(backend)
    decoder_kind = _decoder_kind(decoder)
    if model == "BPE" and decoder_kind == "BPEDecoder":
        state = decoder.__getstate__()
        suffix = json.loads(state)["suffix"]
        if suffix and _DELIMITER_MARKER not in suffix:
            return _OwnedDelimiterDecode(backend, state, suffix, build_table=build_table)
    if model_type == "xglm" and model == "Unigram" and decoder_kind == "Metaspace":
        state = decoder.__getstate__()
        options = json.loads(state)
        if options.get("replacement") == "▁" and options.get("prepend_scheme") == "always":
            return _OwnedDelimiterDecode(
                backend,
                state,
                "▁",
                strip_first=True,
                build_table=build_table,
            )
    return None


def _build_calibration_encoder(snapshot):
    from .engines._saved_graph import _native_bytelevel_bpe
    from .lean import _pre_tokenizer_stages
    from .local_asset import _qwen_bytelevel_split

    serialized = snapshot()
    if serialized is None:
        return None
    graph = json.loads(serialized)
    post_processor = graph.get("post_processor")
    if (
        graph.get("normalizer") not in (None, {"type": "NFC"})
        or (post_processor is not None and post_processor.get("type") != "ByteLevel")
        or _qwen_bytelevel_split(_pre_tokenizer_stages(graph.get("pre_tokenizer"))) is None
    ):
        return None
    model = graph["model"]
    if model["type"] != "BPE":
        return None
    markers = []
    for entry in graph.get("added_tokens", ()):
        content = entry["content"]
        if content.isascii():
            markers.append(content)
        elif entry.get("normalized"):
            # A non-ASCII spelling can normalize to ASCII, for example K.
            return None
    encoder, scanner = _native_bytelevel_bpe(graph, model, model["vocab"])
    if scanner not in {"unicode", "ascii", "qwen-system", "qwen-system-marks"}:
        return None
    # ASCII input is unchanged by NFC. Any possible added-token match is
    # left to the provider, which implements the full descriptor semantics.
    return encoder.encode_ordinary, tuple(markers)


class OwnedQwenDecode(_OwnedDecode):
    def __init__(
        self,
        backend,
        build_decoder,
        build_after_bytes,
        *,
        calibration_builder=_UNSET,
    ):
        super().__init__(backend, build_decoder)
        self._calibration_lock = Lock()
        self._calibration_encoder = _UNSET
        self._calibration_bytes = 0
        self._build_after_bytes = build_after_bytes
        self._calibration_builder = (
            _build_calibration_encoder if calibration_builder is _UNSET else calibration_builder
        )

    def _calibration_snapshot(self, owner):
        with self.publish_lock:
            if self.released or owner._owned_decode is not self or owner._tokenizer is not self.backend:
                return None
            return self.backend.to_str()

    def encode_calibration(self, owner, text):
        if self.released or owner._tokenizer is not self.backend or owner._owned_decode is not self:
            return None
        if (
            owner.split_special_tokens
            or self.backend.encode_special_tokens
            or self.backend.padding
            or self.backend.truncation
        ):
            return None

        prepared = self._calibration_encoder
        if prepared is _UNSET:
            with self._calibration_lock:
                prepared = self._calibration_encoder
                if prepared is _UNSET:
                    self._calibration_bytes += len(text)
                    if self._calibration_bytes < self._build_after_bytes:
                        return None
                    builder = self._calibration_builder
                    prepared = None if builder is None else builder(lambda: self._calibration_snapshot(owner))
                    with self.publish_lock:
                        if self.released or owner._owned_decode is not self or owner._tokenizer is not self.backend:
                            return None
                        self._calibration_encoder = prepared
        if prepared is None or self.released:
            return None
        encode, markers = prepared
        if any(marker in text for marker in markers):
            return None
        return encode(text)


class _State:
    __slots__ = (
        "lock",
        "graph",
        "backend",
        "vocab_size",
        "added_tokens",
        "disabled",
        "provider_seconds",
        "provider_rows",
        "short_rows",
        "graph_seconds",
        "graph_rows",
        "monitor_graph",
    )

    def __init__(self):
        self.lock = Lock()
        self.graph = None
        self.backend = None
        self.vocab_size = None
        self.added_tokens = None
        self.disabled = False
        self.provider_seconds = 0.0
        self.provider_rows = 0
        self.short_rows = 0
        self.graph_seconds = 0.0
        self.graph_rows = 0
        self.monitor_graph = False


def _retire(state):
    """Drop the snapshot and stop rebuilding this tokenizer's graph."""

    state.graph = None
    state.backend = None
    state.vocab_size = None
    state.added_tokens = None
    state.disabled = True


def _added_token_count(backend):
    """Return the number of registered added tokens, or ``None`` if unavailable."""

    try:
        return len(backend.get_added_tokens_decoder())
    except (AttributeError, TypeError):
        return None


class SavedGraphEncoder:
    """Lazily verify and reuse a saved graph for provider encoding.

    The encoder accepts any fast tokenizer-shaped object with a ``_tokenizer``
    backend exposing ``to_str`` and ``encode``.  Every candidate graph is
    verified against the provider on probes and the triggering row before it
    is used.  A provider vocabulary change or graph failure permanently retires
    the snapshot for that tokenizer.
    """

    def __init__(
        self,
        *,
        min_row_chars=_MIN_ROW_CHARS,
        build_after_row_seconds=_BUILD_AFTER_ROW_SECONDS,
        build_after_total_seconds=_BUILD_AFTER_TOTAL_SECONDS,
        graph_speed_rows=_GRAPH_SPEED_ROWS,
        clock=perf_counter,
        graph_factory=None,
    ):
        self.min_row_chars = min_row_chars
        self.build_after_row_seconds = build_after_row_seconds
        self.build_after_total_seconds = build_after_total_seconds
        self.graph_speed_rows = graph_speed_rows
        self.clock = clock
        self.graph_factory = graph_factory or self._default_graph
        self._cache = WeakKeyDictionary()
        self._cache_lock = Lock()

    @property
    def cache(self):
        return self._cache

    @staticmethod
    def _default_graph(serialized):
        try:
            return SavedGraph(json.loads(serialized), apply_batch_defaults=False)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def supported():
        return SavedGraph is not None

    @staticmethod
    def _backend(tokenizer):
        """Return the Rust tokenizer when its graph can be rebuilt and reused."""

        backend = getattr(tokenizer, "_tokenizer", None)
        if backend is None or not hasattr(backend, "to_str") or not hasattr(backend, "encode"):
            return None
        if getattr(tokenizer, "is_fast", False) is not True:
            return None
        if getattr(tokenizer, "split_special_tokens", False):
            return None
        if getattr(backend, "padding", None) or getattr(backend, "truncation", None):
            return None
        if getattr(backend, "encode_special_tokens", False):
            return None
        return backend

    def _state(self, tokenizer):
        state = self._cache.get(tokenizer)
        if state is None:
            with self._cache_lock:
                state = self._cache.get(tokenizer)
                if state is None:
                    state = _State()
                    self._cache[tokenizer] = state
        return state

    def state(self, tokenizer):
        return self._state(tokenizer)

    def _snapshot_stale(self, state, backend, tokenizer):
        if state.backend is not backend:
            return True
        if state.vocab_size != backend.get_vocab_size(with_added_tokens=True):
            return True
        if getattr(tokenizer, "_retire_saved_graph_on_token_mutation", False):
            # The provider retires the snapshot before a public vocabulary
            # mutation. Avoid rebuilding the added-token table on every row.
            return False
        return state.added_tokens != _added_token_count(backend)

    def _verify(self, graph, backend, text, text_ids, add_special_tokens):
        for probe in _PROBES:
            for specials in (False, True):
                reference = backend.encode(probe, add_special_tokens=specials).ids
                native = list(graph.encode(probe, add_special_tokens=specials).ids)
                if native != reference:
                    return False
        native = list(graph.encode(text, add_special_tokens=add_special_tokens).ids)
        return native == text_ids

    def _build(self, state, backend, text, text_ids, add_special_tokens):
        graph = self.graph_factory(backend.to_str())
        if graph is None:
            state.disabled = True
            return None
        try:
            if not self._verify(graph, backend, text, text_ids, add_special_tokens):
                state.disabled = True
                return None
        except Exception:
            state.disabled = True
            return None
        state.graph = graph
        state.backend = backend
        state.vocab_size = backend.get_vocab_size(with_added_tokens=True)
        state.added_tokens = _added_token_count(backend)
        state.monitor_graph = True
        return graph

    def _graph_for(self, state, backend, tokenizer, text, text_ids, add_special_tokens, elapsed, short):
        with state.lock:
            if state.disabled:
                return None
            if state.graph is not None:
                if self._snapshot_stale(state, backend, tokenizer):
                    _retire(state)
                return state.graph
            state.provider_seconds += elapsed
            state.provider_rows += 1
            if short:
                state.short_rows += 1
                if state.short_rows < 2:
                    return None
            if elapsed < self.build_after_row_seconds and state.provider_seconds < self.build_after_total_seconds:
                return None
            return self._build(state, backend, text, text_ids, add_special_tokens)

    def _encode_ids(self, tokenizer, text, add_special_tokens, min_chars):
        if type(text) is not str or type(add_special_tokens) is not bool:
            return None
        backend = self._backend(tokenizer)
        if backend is None:
            return None

        state = self._state(tokenizer)
        with state.lock:
            if state.disabled:
                return None
            graph = state.graph
            if graph is not None and self._snapshot_stale(state, backend, tokenizer):
                _retire(state)
                graph = None

        if graph is not None:
            with state.lock:
                started = self.clock()
                try:
                    ids = list(graph.encode(text, add_special_tokens=add_special_tokens).ids)
                except Exception:
                    _retire(state)
                    return None
                if state.monitor_graph:
                    state.graph_seconds += self.clock() - started
                    state.graph_rows += 1
                    if state.graph_rows >= self.graph_speed_rows:
                        state.monitor_graph = False
                        provider_seconds = state.provider_seconds / max(1, state.provider_rows)
                        graph_seconds = state.graph_seconds / state.graph_rows
                        if graph_seconds >= provider_seconds:
                            _retire(state)
                            return None
                return ids

        short = len(text) < min_chars
        started = self.clock()
        reference = list(backend.encode(text, add_special_tokens=add_special_tokens).ids)
        elapsed = self.clock() - started
        self._graph_for(state, backend, tokenizer, text, reference, add_special_tokens, elapsed, short)
        return reference

    def calibration_encode_ids(self, tokenizer, text, add_special_tokens):
        return self._encode_ids(tokenizer, text, add_special_tokens, self.min_row_chars)

    def plain_encode_ids(self, tokenizer, text, add_special_tokens=True):
        return self._encode_ids(tokenizer, text, add_special_tokens, 1)

    def retire(self, tokenizer):
        state = self._cache.get(tokenizer)
        if state is None:
            return
        with state.lock:
            if state.graph is not None:
                _retire(state)

    def clear(self):
        self._cache.clear()


def saved_graph_supported():
    """Whether this installation exposes Tokenicer's saved-graph encoder."""

    return SavedGraph is not None


__all__ = [
    "OwnedQwenDecode",
    "SavedGraphEncoder",
    "saved_graph_supported",
    "_BUILD_AFTER_ROW_SECONDS",
    "_BUILD_AFTER_TOTAL_SECONDS",
    "_CALIBRATION_BUILD_AFTER_BYTES",
    "_GRAPH_SPEED_ROWS",
    "_MAX_AMORTIZED_BPE_VOCAB_SIZE",
    "_MAX_BPE_VOCAB_SIZE",
    "_MIN_CALIBRATION_ROW_BYTES",
    "_MIN_ROW_CHARS",
    "_UNSET",
    "_DecodeVocabulary",
    "_OwnedByteFallbackDecode",
    "_OwnedDecode",
    "_OwnedDelimiterDecode",
    "_OwnedFuseDecode",
    "_ScalarDecode",
    "_byte_fallback_descriptor",
    "_build_calibration_encoder",
    "_build_decode_table",
    "_is_bytelevel_decoder",
    "_native_decoder_builder",
    "_released_bytelevel_decoder",
    "_supports_compact_decode",
    "owned_byte_fallback_decode",
    "owned_delimiter_decode",
    "owned_fuse_decode",
]
