# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Load explicitly selected local tokenizer assets."""

import hashlib
import json
import os
import shutil
import tempfile
from array import array
from collections.abc import Sequence
from pathlib import Path

import pcre

from .chat_asset import load_chat_template
from .engines._batch import map_batch


__all__ = [
    "bind_bytelevel_bpe",
    "copy_assets",
    "fast_tokenizer_file",
    "load_chat_template",
    "load_qwen_bpe",
    "load_sentencepiece",
    "load_serialized",
    "load_tiktoken",
    "named_special_tokens",
    "normalize_legacy_metaspace",
    "prepare_serialized_tokenizer_file",
    "serialized_graph_profile",
]

_QWEN_PRETOKENIZE = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_QWEN4_PRETOKENIZE = _QWEN_PRETOKENIZE.replace(
    r"\p{L}+", r"[\p{L}\p{M}]+"
).replace(r"[^\s\p{L}\p{N}]", r"[^\s\p{L}\p{M}\p{N}]")
_QWEN_BPE_TOKENIZER_CLASSES = ("DreamTokenizer", "Qwen2Tokenizer", "Qwen2TokenizerFast")
_SPECIAL_TOKEN_FIELDS = ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token")
_FAST_TOKENIZER_FILE = pcre.compile(r"tokenizer\.(.*)\.json")
_TOKENIZER_COMPATIBILITY_VERSION = (5, 26, 0)


def _qwen_bytelevel_split(stages):
    if len(stages) != 2:
        return None
    split, bytelevel = stages
    pattern = (split.get("pattern") or {}).get("Regex")
    if (
        split.get("type") == "Split"
        and pattern in (_QWEN_PRETOKENIZE, _QWEN4_PRETOKENIZE)
        and split.get("behavior") == "Isolated"
        and not split.get("invert", False)
        and bytelevel.get("type") == "ByteLevel"
        and not bytelevel.get("add_prefix_space", True)
        and not bytelevel.get("use_regex", True)
    ):
        return pattern
    return None


def copy_assets(assets, directory, prefix=None):
    """Copy named tokenizer assets into ``directory`` and return their paths."""
    target = Path(directory)
    saved = []
    for name, source in assets.items():
        if source is None:
            continue
        filename = target / (f"{prefix}-{name}" if prefix else name)
        if Path(source).resolve() != filename.resolve():
            shutil.copyfile(source, filename)
        saved.append(str(filename))
    return tuple(saved)


def normalize_legacy_metaspace(metadata):
    """Translate only legacy boolean-only Metaspace nodes in tokenizer pipelines."""
    def visit(node):
        if not isinstance(node, dict):
            return False
        changed = False
        if node.get("type") == "Metaspace" and "prepend_scheme" not in node and "add_prefix_space" in node:
            prefix = node["add_prefix_space"]
            if not isinstance(prefix, bool):
                raise ValueError("Tokenicer: legacy Metaspace add_prefix_space must be a boolean")
            node["prepend_scheme"] = "always" if prefix else "never"
            del node["add_prefix_space"]
            changed = True
        elif node.get("type") == "Sequence":
            for field in ("pretokenizers", "decoders"):
                for child in node.get(field, []):
                    changed = visit(child) or changed
        return changed

    pre = visit(metadata.get("pre_tokenizer"))
    decoder = visit(metadata.get("decoder"))
    return pre or decoder


def _version_key(value):
    parts = []
    for part in value.split("."):
        digits = "".join(char for char in part if char.isdigit())
        if not digits:
            return None
        parts.append(int(digits))
    return tuple(parts)


def _padded_version(parts, width=3):
    return parts + (0,) * max(0, width - len(parts))


def fast_tokenizer_file(files, *, compatibility=_TOKENIZER_COMPATIBILITY_VERSION):
    """Select the newest compatible versioned tokenizer graph."""
    versions = {}
    for filename in files:
        match = _FAST_TOKENIZER_FILE.search(filename)
        if match is not None:
            versions[match.group(1)] = filename

    selected = "tokenizer.json"
    for version in sorted(versions, key=lambda value: _version_key(value) or ()):
        parts = _version_key(version)
        if parts is None:
            continue
        if _padded_version(parts) > _padded_version(compatibility):
            break
        selected = versions[version]
    return selected


def prepare_serialized_tokenizer_file(source, *, cache_dir=None):
    """Normalize legacy graph metadata and cache the derived graph.

    ``source`` is an already-resolved local ``tokenizer.json`` path.  Return the
    cached path when the graph needed normalization, or ``None`` when it did
    not.  The source file is never modified.
    """
    metadata = json.loads(Path(source).read_bytes())
    if not isinstance(metadata, dict):
        raise ValueError(f"Tokenicer: serialized tokenizer must be an object: {source}")
    if not normalize_legacy_metaspace(metadata):
        return None
    content = json.dumps(
        metadata, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()
    directory = (
        Path(cache_dir) / "tokenicer" / "metaspace-v1"
        if cache_dir is not None
        else Path.home() / ".cache" / "tokenicer" / "metaspace-v1"
    )
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{digest}.json"
    try:
        cached = target.read_bytes()
    except FileNotFoundError:
        cached = None
    if cached == content:
        return str(target)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=directory, prefix=f".{digest}-", delete=False
        ) as stream:
            temporary = stream.name
            stream.write(content)
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)
    return str(target)


def _has_simple_added_tokens(entries):
    return all(
        isinstance(entry, dict)
        and isinstance(entry.get("content"), str)
        and entry["content"].isascii()
        and not any(entry.get(key) for key in ("normalized", "lstrip", "rstrip", "single_word"))
        for entry in entries
    )


def _has_qualified_qwen_graph(graph):
    """Recognize the published Qwen2, Qwen3, Qwen3.5 and Qwen4 graph stages."""
    pre = graph.get("pre_tokenizer") or {}
    decoder = graph.get("decoder") or {}
    processor = graph.get("post_processor") or {}
    entries = graph.get("added_tokens", ())
    if not all(isinstance(node, dict) for node in (pre, decoder, processor)):
        return False
    stages = pre.get("pretokenizers", ())
    if (
        graph.get("version") != "1.0"
        or pre.get("type") != "Sequence"
        or not isinstance(stages, list)
        or len(stages) != 2
        or not all(isinstance(stage, dict) for stage in stages)
        or not isinstance(entries, (list, tuple))
        or decoder.get("type") != "ByteLevel"
        or processor.get("type") not in (None, "ByteLevel")
        or graph.get("normalizer") not in (None, {"type": "NFC"})
        or graph.get("padding") is not None
        or graph.get("truncation") is not None
    ):
        return False
    split, bytelevel = stages
    pattern = split.get("pattern") or {}
    return (
        split.get("type") == "Split"
        and isinstance(pattern, dict)
        and pattern.get("Regex") in (_QWEN_PRETOKENIZE, _QWEN4_PRETOKENIZE)
        and split.get("behavior") == "Isolated"
        and split.get("invert") is False
        and bytelevel.get("type") == "ByteLevel"
        and bytelevel.get("add_prefix_space") is False
        and bytelevel.get("use_regex") is False
        and _has_simple_added_tokens(entries)
    )


def _has_qualified_classic_bytelevel_graph(graph):
    """Recognize the explicit BART/RoBERTa and SmolLM2 graph profiles."""
    pre = graph.get("pre_tokenizer") or {}
    decoder = graph.get("decoder") or {}
    processor = graph.get("post_processor") or {}
    entries = graph.get("added_tokens", ())
    if (
        graph.get("version") != "1.0"
        or not all(isinstance(node, dict) for node in (pre, decoder, processor))
        or not isinstance(entries, (list, tuple))
        or decoder.get("type") != "ByteLevel"
        or any(graph.get(field) is not None for field in ("normalizer", "padding", "truncation"))
    ):
        return False

    roberta = pre.get("type") == "ByteLevel" and processor.get("type") == "RobertaProcessing"
    if roberta:
        bytelevel = pre
        if not all(
            isinstance(processor.get(role), list)
            and len(processor[role]) == 2
            and isinstance(processor[role][0], str)
            and type(processor[role][1]) is int
            for role in ("cls", "sep")
        ):
            return False
    else:
        stages = pre.get("pretokenizers", ())
        if (
            pre.get("type") != "Sequence"
            or processor.get("type") is not None
            or not isinstance(stages, list)
            or len(stages) != 2
            or stages[0] != {"type": "Digits", "individual_digits": True}
            or not isinstance(stages[1], dict)
        ):
            return False
        bytelevel = stages[1]

    return (
        bytelevel.get("type") == "ByteLevel"
        and bytelevel.get("add_prefix_space") is False
        and bytelevel.get("use_regex", True) is True
        and all(
            isinstance(entry, dict)
            and entry.get("special") is True
            and isinstance(entry.get("content"), str)
            and entry["content"].isascii()
            and not entry.get("rstrip")
            and not entry.get("single_word")
            and (not entry.get("normalized") or roberta)
            and (not entry.get("lstrip") or (roberta and entry["content"] == "<mask>"))
            for entry in entries
        )
    )


def serialized_graph_profile(tokenizer_file):
    """Return the qualified native profile for a local tokenizer graph.

    ``"classic_bytelevel"`` requires native pre-tokenization as well as native
    BPE.  ``"qwen"`` requires native BPE.  ``None`` means the graph is outside
    the qualified profiles and keeps the caller's serialized provider.
    """
    path = Path(tokenizer_file)
    if path.name != "tokenizer.json" or not path.is_file():
        return None
    graph = json.loads(path.read_bytes())
    if not isinstance(graph, dict):
        return None
    if _has_qualified_classic_bytelevel_graph(graph):
        return "classic_bytelevel"
    if _has_qualified_qwen_graph(graph):
        return "qwen"
    return None


class _NativeByteLevelBPE:
    def __init__(self, encoder, decoder):
        self._encoder = encoder
        self._decoder = decoder

    def encode_single_piece(self, piece):
        # Latin-1 maps each raw byte to exactly one code point for PairBPE.
        return self._encoder.encode(piece.decode("latin-1"))

    def decode_str(self, ids):
        return self._decoder.decode_str(ids)


def bind_bytelevel_bpe(vocabulary, ranks, byte_decoder):
    """Bind exact pair-ranked encode and ByteLevel decode for legacy assets."""
    try:
        from .engines import EngineConfig
        from .engines._jit import native
    except ImportError:
        return None

    size = len(vocabulary)
    if not size or any(
        type(token_id) is not int or not 0 <= token_id < size
        for token_id in vocabulary.values()
    ):
        return None

    backend = native(EngineConfig())
    pair_bpe = getattr(backend, "PairBPE", None)
    if pair_bpe is None:
        return None
    try:
        merges = array("I")
        for rank, (pair, position) in enumerate(ranks.items()):
            if len(pair) != 2 or position != rank:
                return None
            left, right = pair
            merges.extend(
                (vocabulary[left], vocabulary[right], vocabulary[left + right])
            )

        byte_symbols = {
            byte: vocabulary[char] for char, byte in byte_decoder.items()
        }
        characters = array("I")
        for byte in range(256):
            symbol = byte_symbols[byte]
            characters.extend((byte, symbol, symbol))
        outputs = array(
            "I", (token_id for token_id in range(size) for _ in range(2))
        )

        # Reject spellings outside the byte alphabet, including literal spaces.
        alphabet = dict.fromkeys(range(256), 256)
        alphabet.update({ord(char): byte for char, byte in byte_decoder.items()})
        blob = bytearray()
        offsets = array("I", [0])
        token_ids = array("I")
        for piece, token_id in vocabulary.items():
            blob.extend(piece.translate(alphabet).encode("latin-1"))
            offsets.append(len(blob))
            token_ids.append(token_id)

        # Each subject is already split by the checkpoint's own pattern.
        encoder = pair_bpe(merges, r"(?s:.+)", characters, outputs)
        decoder = backend.Encoder(r"(?!)", blob, offsets, token_ids)
    except (KeyError, OverflowError, ValueError):
        return None
    return _NativeByteLevelBPE(encoder, decoder)


class _SerializedTokenizer:
    _direct_ids = False
    _input_copies = 1
    _input_template = None
    _fixed_special_count = None
    _detached_post_processor = None

    def __init__(self, backend, input_copies=1, input_template=None):
        self._backend = backend
        self._input_copies = input_copies
        self._input_template = input_template

    def _register_special_tokens(self, entries):
        self._backend.register_special_tokens(entries)

    def _detach_post_processor(self):
        self._detached_post_processor = self._backend.post_processor
        self._backend.post_processor = None

    def __setstate__(self, state):
        self.__dict__.update(state)
        template = self._input_template
        if (
            "_detached_post_processor" not in state
            and self._input_copies == 0
            and template is not None
            and None in template
        ):
            self._detach_post_processor()

    def encode(self, text: str, *, special_tokens: bool = True) -> list[int]:
        if self._direct_ids:
            return self._backend._content(text)
        row = self._backend.encode(text, add_special_tokens=special_tokens)
        return self._row_ids(row, special_tokens)

    def encode_with_offsets(
        self,
        text: str | Sequence[str],
        pair: str | Sequence[str] | None = None,
        *,
        special_tokens: bool = True,
        is_pretokenized: bool = False,
    ):
        """Encode a qualified saved graph with character offsets.

        For pre-tokenized input each offset is relative to its source word.
        Raise NotImplementedError if the graph or input needs a different
        alignment pipeline.
        """
        from .engines._saved_offsets import encode_saved

        return encode_saved(
            self._backend,
            text,
            pair,
            special_tokens=special_tokens,
            is_pretokenized=is_pretokenized,
        )

    def _row_ids(self, row, special_tokens: bool) -> list[int]:
        if self._detached_post_processor is not None:
            return self._detached_post_processor.process(
                row, add_special_tokens=special_tokens
            ).ids
        # Older pickles can contain a raw backend and a fixed template.
        if self._fixed_special_count is not None:
            return list(self._input_template) if special_tokens else []
        return row.ids

    def _encode_batch(
        self, texts: list[str], *, special_tokens: bool, threads: int
    ) -> list[list[int]]:
        def encode_row(text):
            return self.encode(text, special_tokens=special_tokens)

        # Automatic parallelism amortizes thread setup on free-threaded Python.
        return map_batch(
            encode_row, texts, threads,
            auto_parallel=all(isinstance(text, str) for text in texts),
        )

    def _extra_decode_skip_bits(self, extra):
        return self._backend._extra_decode_skip_bits(extra)

    def _try_decode_filtered(self, ids, skip_bits):
        return self._backend._try_decode_filtered(ids, skip_bits)

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        return self._backend.decode(ids, skip_special_tokens=skip_special_tokens)

    def _truncation_limit(self, max_length: int) -> int:
        template = self._input_template
        copies = 1 if template is None else template.count(None)
        special_count = self._fixed_special_count
        if special_count is None:
            processor = self._detached_post_processor or self._backend
            special_count = processor.num_special_tokens_to_add(False)
        if template is not None:
            # Honor the graph's reservation and all boundary IDs it emits.
            special_count = max(special_count, len(template) - copies)
        available = max_length - special_count
        if available < 0:
            raise ValueError("max_length must fit the tokenizer's special tokens")
        return available // max(copies, 1)

    def _encode_truncated(
        self, text: str, content_limit: int, side: str, *, only_second: bool = False
    ) -> list[int]:
        row = self._backend.encode(text, add_special_tokens=False)
        # The backend already applies the input slots even with specials off.
        # Keep at most one copy before executing the full post-processor.
        row_length = len(row)
        content_length = row_length // max(self._input_copies, 1)
        if only_second and 0 < content_limit < content_length:
            raise ValueError("Truncation error: Second sequence not provided")
        template = self._input_template
        if template is not None and None not in template:
            return list(template)
        limit = min(content_limit, content_length)
        if row_length > limit:
            row.truncate(limit, direction=side)
        if template is not None:
            # The public result only needs the primary window. Reprocessing a
            # repeated slot would combine the discarded overflow windows.
            content = row.ids
            result = []
            for token in template:
                result.extend(content if token is None else (token,))
            return result
        return self._backend.post_process(row).ids

    def _encode_truncated_batch(
        self,
        texts: list[str],
        content_limit: int,
        side: str,
        *,
        only_second: bool,
        threads: int,
    ) -> list[list[int]]:
        def encode_row(text):
            return self._encode_truncated(
                text, content_limit, side, only_second=only_second
            )

        # Finish each truncated encoding before keeping another full row.
        return map_batch(encode_row, texts, threads, auto_parallel=False)

    def _token_to_id(self, token: str) -> int | None:
        return self._backend.token_to_id(token)


def _load_serialized_graph(
    graph, content=None, *, apply_batch_defaults=True, require_native_bpe=False
):
    from .engines._saved_graph import EncodingRow, SavedGraph

    if not graph and content is not None:
        graph = json.loads(content)
    normalize_legacy_metaspace(graph)
    backend = SavedGraph(graph, apply_batch_defaults=apply_batch_defaults)
    if require_native_bpe and (
        backend._native_bpe is None
        or (not backend._native_decode and backend._bytelevel_decoder is None)
    ):
        raise NotImplementedError("Tokenicer: native BPE is unavailable for this graph")
    copies = 1
    input_template = None
    processor = graph.get("post_processor") or {}
    if not apply_batch_defaults and processor.get("type") in (
        "Sequence",
        "TemplateProcessing",
    ):
        # An outer stage can reset the special-token mask or repeat earlier
        # boundary tokens. Changing the probe ID identifies only input slots.
        first, second = EncodingRow([-1]), EncodingRow([-2])
        copies = len(backend.post_process(first, add_special_tokens=False))
        input_template = tuple(
            left if left == right else None
            for left, right in zip(
                backend.post_process(first).ids,
                backend.post_process(second).ids,
                strict=True,
            )
        )
    tokenizer = _SerializedTokenizer(backend, copies, input_template)
    truncation = graph.get("truncation") or {}
    if copies == 0 and (
        None in input_template or truncation.get("strategy") == "OnlySecond"
    ):
        # With specials disabled no content slots are visible. Separate
        # the processor so truncation can still access the raw encoding.
        tokenizer._detach_post_processor()
    # Identity processors leave both special-token modes unchanged. The
    # content pass already returns a fresh list, so no row wrappers are needed.
    tokenizer._direct_ids = (
        not backend.truncation
        and not backend.padding
        and processor.get("type") in (None, "ByteLevel")
    )
    return tokenizer


def _load_wordpiece_backend(processor, *, added_tokens=None, post_processor=None):
    """Build a serialized BERT pipeline from vocabulary-only checkpoint files."""
    tokens = {
        token: {
            "id": token_id,
            "content": token,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for token, token_id in processor.special_tokens.items()
    }
    if added_tokens is not None:
        tokens.update(added_tokens)
    graph = {
        "version": "1.0",
        "normalizer": {
            "type": "BertNormalizer",
            "clean_text": processor.clean_text,
            "handle_chinese_chars": processor.handle_chinese_chars,
            "strip_accents": bool(processor.strip_accents),
            "lowercase": processor.lowercase,
        },
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "model": {
            "type": "WordPiece",
            "unk_token": processor.unk_token,
            "continuing_subword_prefix": processor.prefix,
            "max_input_chars_per_word": processor.max_input_chars_per_word,
            "vocab": processor.vocab,
        },
        "added_tokens": sorted(tokens.values(), key=lambda entry: entry["id"]),
        "post_processor": post_processor,
        "decoder": {
            "type": "WordPiece",
            "prefix": processor.prefix,
            "cleanup": processor.cleanup,
        },
    }
    backend = _load_serialized_graph(graph, apply_batch_defaults=False)
    for token, entry in tokens.items():
        if backend._token_to_id(token) != entry["id"]:
            raise ValueError(
                f"Tokenicer: added token {token!r} does not occupy ID {entry['id']}"
            )
    return backend


def _load_fast_llama_model(proto, config, *, add_prefix_space, legacy_added=None):
    """Reconstruct a compatible Llama fast pipeline from local files."""
    from .engines.sentencepiece_model_pb2 import CONTROL, UNKNOWN, USER_DEFINED

    vocab = {piece.piece: index for index, piece in enumerate(proto.pieces)}
    merges = []
    for piece in vocab:
        for split in range(1, len(piece)):
            left, right = piece[:split], piece[split:]
            if left in vocab and right in vocab:
                merges.append([left, right])

    def merge_priority(pair):
        left, right = pair
        piece_id = vocab[left + right]
        # Match the fast converter's stable, score-first ordering.
        return (
            -proto.pieces[piece_id].score,
            -len(left),
            -len(right),
            piece_id,
            vocab[left],
            vocab[right],
        )

    merges.sort(key=merge_priority)
    tokens = {
        index: {"content": piece.piece, "special": piece.type != USER_DEFINED}
        for index, piece in enumerate(proto.pieces)
        if piece.type in (CONTROL, UNKNOWN, USER_DEFINED)
    }
    declarations = config.get("added_tokens_decoder")
    for key, entry in (declarations if isinstance(declarations, dict) else {}).items():
        if (
            key.isascii()
            and key.isdecimal()
            and isinstance(entry, dict)
            and isinstance(entry.get("content"), str)
            and entry["content"]
        ):
            tokens[int(key)] = entry
    if legacy_added is not None:
        for token, token_id in legacy_added.items():
            if not token or type(token_id) is not int or token_id < 0:
                raise ValueError("Tokenicer: invalid legacy Llama added token or ID")
            entry = tokens.setdefault(token_id, {"content": token})
            if entry["content"] != token:
                raise ValueError(
                    f"Tokenicer: conflicting legacy Llama added token ID {token_id}"
                )
        token_ids = {entry["content"]: token_id for token_id, entry in tokens.items()}
        special = [config.get(field) for field in _SPECIAL_TOKEN_FIELDS]
        for field in ("additional_special_tokens", "extra_special_tokens"):
            entries = config.get(field)
            if isinstance(entries, dict):
                entries = list(entries.values())
            if isinstance(entries, list):
                special.extend(entries)
        for value in special:
            entry = value if isinstance(value, dict) else {"content": value}
            token = entry.get("content")
            if (
                isinstance(token, str)
                and (token_id := token_ids.get(token, vocab.get(token))) is not None
            ):
                tokens[token_id] = entry | tokens.get(token_id, {}) | {"special": True}

    descriptors = [
        {
            "id": token_id,
            "content": entry["content"],
            "special": entry.get("special", False),
            "normalized": entry.get("normalized", False),
            "single_word": entry.get("single_word", False),
            "lstrip": entry.get("lstrip", False),
            "rstrip": entry.get("rstrip", False),
        }
        for token_id, entry in sorted(tokens.items())
    ]

    decoders = [
        {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
        {"type": "ByteFallback"},
        {"type": "Fuse"},
    ]
    if add_prefix_space:
        decoders.append({"type": "Strip", "content": " ", "start": 1, "stop": 0})
    graph = {
        "version": "1.0",
        "pre_tokenizer": {
            "type": "Metaspace",
            "replacement": "▁",
            "prepend_scheme": "first" if add_prefix_space else "never",
            "split": False,
        },
        "decoder": {"type": "Sequence", "decoders": decoders},
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": merges,
            "unk_token": proto.trainer_spec.unk_piece,
            "fuse_unk": True,
            "byte_fallback": True,
        },
        "added_tokens": descriptors,
    }
    if legacy_added is not None:
        normalizers = [{"type": "Prepend", "prepend": "▁"}] if add_prefix_space else []
        normalizers.append(
            {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
        )
        graph["normalizer"] = {"type": "Sequence", "normalizers": normalizers}
        graph["pre_tokenizer"] = None
    tokenizer = _load_serialized_graph(graph, apply_batch_defaults=False)
    for entry in descriptors:
        token = entry["content"]
        if tokenizer._token_to_id(token) != entry["id"]:
            raise ValueError(
                f"Tokenicer: added token {token!r} does not occupy ID {entry['id']}"
            )
    return tokenizer


def load_serialized(
    tokenizer_file, *, require_native_bpe=False, require_native_pretokenization=False
):
    """Load the exact tokenizer.json graph using only its serialized pipeline.

    Set require_native_bpe to check that the graph has native BPE encoding
    and ByteLevel decoding paths. Graph stages such as normalization and
    added-token matching still follow the saved pipeline. This raises
    NotImplementedError when those native BPE paths are unavailable.
    Set require_native_pretokenization to require native splitting of
    compatible input spans as well.
    """
    path = Path(tokenizer_file)
    if path.name != "tokenizer.json" or not path.is_file():
        raise ValueError("Tokenicer: expected an explicit local tokenizer.json file")
    content = path.read_bytes()
    graph = json.loads(content)
    if not isinstance(graph, dict):
        raise ValueError("Tokenicer: serialized tokenizer must be an object")  # noqa: TRY004
    tokenizer = _load_serialized_graph(
        graph, content, require_native_bpe=require_native_bpe
    )
    if require_native_pretokenization and tokenizer._backend._native_scan is None:
        raise NotImplementedError(
            "Tokenicer: native pre-tokenization is unavailable for this graph"
        )
    return tokenizer


def _local_file(filename):
    path = Path(filename)
    if not path.is_file():
        raise ValueError(f"Tokenicer: expected an explicit local tokenizer file, got {filename!r}")
    return path


def named_special_tokens(config):
    """Return the named special-token spellings declared by a tokenizer config."""
    tokens = [config.get(label) for label in _SPECIAL_TOKEN_FIELDS]
    tokens.extend(config.get("additional_special_tokens") or [])
    return {token["content"] if isinstance(token, dict) else token for token in tokens if token is not None}


_named_special_tokens = named_special_tokens


def load_qwen_bpe(vocab_file, *, merges_file, tokenizer_config_file, require_native_bpe=False):
    """Load explicit Qwen2-compatible BPE assets used by the original Dream releases.

    Set require_native_bpe to raise NotImplementedError when the native BPE
    encoding or ByteLevel decoding path is unavailable.
    """
    vocab = _local_file(vocab_file)
    merges = _local_file(merges_file)
    config_path = _local_file(tokenizer_config_file)
    config = json.loads(config_path.read_bytes())
    if (
        not isinstance(config, dict)
        or config.get("tokenizer_class") not in _QWEN_BPE_TOKENIZER_CLASSES
    ):
        raise ValueError("Tokenicer: expected Qwen2-compatible BPE tokenizer settings")
    dream = config["tokenizer_class"] == "DreamTokenizer"
    has_declarations = "added_tokens_decoder" in config
    declarations = config.get("added_tokens_decoder", {})
    if not isinstance(declarations, dict) or (dream and not has_declarations):
        raise ValueError("Tokenicer: expected Qwen2-compatible BPE added token IDs")
    if not has_declarations:
        legacy_added = config_path.with_name("added_tokens.json")
        if legacy_added.is_file():
            raise ValueError(
                f"Tokenicer: declare the IDs from {legacy_added} in added_tokens_decoder"
            )
    prefix = config.get("add_prefix_space")
    if prefix is None:
        prefix = False
    if (
        any(config.get(field) for field in (
            "add_bos_token", "add_eos_token", "split_special_tokens", "clean_up_tokenization_spaces",
        ))
        or config.get("errors", "replace") != "replace"
        or type(prefix) is not bool or (dream and prefix)
    ):
        raise ValueError("Tokenicer: unsupported Qwen2-compatible BPE tokenizer settings")

    vocabulary = json.loads(vocab.read_bytes())
    pairs = [
        line.split(" ")
        for line in merges.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#version:")
    ]
    named_specials = named_special_tokens(config)
    # Dream omits only named specials during decode. Other marked tokens
    # still match as a single token and round trip literally.
    descriptors = []
    next_id = max(vocabulary.values(), default=-1) + 1
    for token_id, fields in sorted(declarations.items(), key=lambda entry: int(entry[0])):
        token = fields["content"]
        if token in vocabulary:
            actual_id = vocabulary[token]
        else:
            actual_id = next_id
            next_id += 1
        if actual_id != int(token_id):
            raise ValueError(f"Tokenicer: added token {token!r} does not occupy ID {token_id}")
        special = token in named_specials or (not dream and fields.get("special", False))
        descriptors.append({"normalized": not special, **fields, "special": special, "id": actual_id})
    declared = {entry["content"] for entry in descriptors}
    for token in sorted(named_specials - declared):
        if token not in vocabulary:
            raise ValueError(f"Tokenicer: named special token {token!r} is missing from the BPE assets")
        descriptors.append({"content": token, "id": vocabulary[token], "normalized": False, "special": True})
    graph = {
        "model": {"type": "BPE", "vocab": vocabulary, "merges": pairs},
        "added_tokens": descriptors,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": _QWEN_PRETOKENIZE}, "behavior": "Isolated"},
                {"type": "ByteLevel", "add_prefix_space": prefix, "use_regex": False},
            ],
        },
        "decoder": {"type": "ByteLevel"},
    }
    return _load_serialized_graph(graph, require_native_bpe=require_native_bpe)


def load_sentencepiece(model_file, *, add_bos=False, add_eos=False, engine_config=None):
    """Load a local SentencePiece BPE or unigram model using the native engine."""
    path = _local_file(model_file)
    from .engines.config import EngineConfig
    from .engines.sentencepiece import SentencePieceProcessor

    return SentencePieceProcessor(
        model_file=path,
        add_bos=add_bos,
        add_eos=add_eos,
        engine_config=EngineConfig() if engine_config is None else engine_config,
    )


def load_tiktoken(rank_file, *, pattern, special_tokens, expected_hash=None, engine_config=None):
    """Load a local BPE rank file using an explicit pattern and special-token map."""
    path = _local_file(rank_file)
    from .engines.config import EngineConfig
    from .engines.tiktoken import Encoding, load_tiktoken_bpe

    return Encoding(
        path.stem,
        pat_str=pattern,
        mergeable_ranks=load_tiktoken_bpe(path, expected_hash),
        special_tokens=special_tokens,
        engine_config=EngineConfig() if engine_config is None else engine_config,
    )
