# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Load explicitly selected local tokenizer assets."""

import codecs
import json
from collections.abc import Iterator, Sequence
from pathlib import Path

from .chat_asset import load_chat_template
from .engines._batch import map_batch


__all__ = ["load_chat_template", "load_qwen_bpe", "load_sentencepiece", "load_serialized", "load_tiktoken"]

_QWEN_PRETOKENIZE = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_QWEN_BPE_TOKENIZER_CLASSES = ("DreamTokenizer", "Qwen2Tokenizer", "Qwen2TokenizerFast")
_SPECIAL_TOKEN_FIELDS = ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token")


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


# Small batches are faster without handing them off to Rust's worker pool.
_SERIALIZED_BATCH_MIN_ROWS = 64
_SERIALIZED_BATCH_CHUNK_ROWS = 256


class _SerializedTokenizer:
    _input_copies = 1
    _input_template = None
    _fixed_special_count = None
    _detached_post_processor = None

    def __init__(self, backend, input_copies=1, input_template=None):
        self._backend = backend
        self._input_copies = input_copies
        self._input_template = input_template

    def _register_special_tokens(self, entries):
        from tokenizers import AddedToken

        self._backend.add_special_tokens(
            [
                AddedToken(
                    token,
                    single_word=entry.get("single_word", False),
                    lstrip=entry.get("lstrip", False),
                    rstrip=entry.get("rstrip", False),
                    normalized=entry.get("normalized", False),
                    special=True,
                )
                for token, entry in entries.items()
            ]
        )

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
        row = self._backend.encode(text, add_special_tokens=special_tokens)
        return self._row_ids(row, special_tokens)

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

        if (
            threads != 0
            or len(texts) < _SERIALIZED_BATCH_MIN_ROWS
            or not all(isinstance(text, str) for text in texts)
        ):
            # The third-party batch API does not accept a worker limit. Keep
            # explicit worker counts on Tokenicer's ordered scheduler.
            return map_batch(encode_row, texts, threads, auto_parallel=False)

        result = []
        for start in range(0, len(texts), _SERIALIZED_BATCH_CHUNK_ROWS):
            chunk = texts[start : start + _SERIALIZED_BATCH_CHUNK_ROWS]
            try:
                rows = self._backend.encode_batch_fast(
                    chunk, add_special_tokens=special_tokens
                )
            except MemoryError:
                raise
            except Exception:
                # Rust may encounter a later error before an earlier row fails.
                # Replay this chunk to preserve scalar input-order diagnostics.
                result.extend(map(encode_row, chunk))
            else:
                result.extend(self._row_ids(row, special_tokens) for row in rows)
                del rows
        return result

    def decode(
        self, ids: Sequence[int] | Iterator[int], *, skip_special_tokens: bool = False
    ) -> str:
        if isinstance(ids, Iterator):
            ids = tuple(ids)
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


def _load_serialized_graph(graph, content=None, *, apply_batch_defaults=True):
    from tokenizers import Tokenizer, models

    if normalize_legacy_metaspace(graph) or content is None:
        content = json.dumps(graph, ensure_ascii=False).encode("utf-8")
    elif content.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        content = content.decode("utf-32").encode("utf-8")
    elif content.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        content = content.decode("utf-16").encode("utf-8")
    else:
        content = content.removeprefix(codecs.BOM_UTF8)
    backend = Tokenizer.from_buffer(content)
    if not apply_batch_defaults:
        backend.no_padding()
        backend.no_truncation()
    copies = 1
    input_template = None
    processor = graph.get("post_processor") or {}
    if not apply_batch_defaults and processor.get("type") in (
        "Sequence",
        "TemplateProcessing",
    ):
        # An outer stage can reset the special-token mask or repeat earlier
        # boundary tokens. Changing the probe ID identifies only input slots.
        probes = Tokenizer(models.WordLevel({"_": 0, "!": 1}, unk_token="_"))
        first, second = probes.encode("_"), probes.encode("!")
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


def load_serialized(tokenizer_file):
    """Load the exact tokenizer.json graph. Only its serialized pipeline is applied."""
    path = Path(tokenizer_file)
    if path.name != "tokenizer.json" or not path.is_file():
        raise ValueError("Tokenicer: expected an explicit local tokenizer.json file")
    content = path.read_bytes()
    graph = json.loads(content)
    if not isinstance(graph, dict):
        raise ValueError("Tokenicer: serialized tokenizer must be an object")
    return _load_serialized_graph(graph, content)


def _local_file(filename):
    path = Path(filename)
    if not path.is_file():
        raise ValueError(f"Tokenicer: expected an explicit local tokenizer file, got {filename!r}")
    return path


def _named_special_tokens(config):
    tokens = [config.get(label) for label in _SPECIAL_TOKEN_FIELDS]
    tokens.extend(config.get("additional_special_tokens") or [])
    return {token["content"] if isinstance(token, dict) else token for token in tokens if token is not None}


def load_qwen_bpe(vocab_file, *, merges_file, tokenizer_config_file):
    """Load explicit Qwen2-compatible BPE assets used by the original Dream releases."""
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, normalizers, pre_tokenizers
    from tokenizers.models import BPE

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

    backend = Tokenizer(BPE.from_file(str(vocab), str(merges)))
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(_QWEN_PRETOKENIZE), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=prefix, use_regex=False),
    ])
    backend.decoder = decoders.ByteLevel()

    named_specials = _named_special_tokens(config)
    # The Dream reference omits only named specials during decode. Its other
    # marked tokens still round trip literally while remaining single tokens.
    for token_id, fields in sorted(
        declarations.items(), key=lambda entry: int(entry[0])
    ):
        token = fields["content"]
        special = token in named_specials or (not dream and fields.get("special", False))
        entry = AddedToken(**(fields | {"special": special}))
        add = backend.add_special_tokens if special else backend.add_tokens
        add([entry])
        if backend.token_to_id(token) != int(token_id):
            raise ValueError(f"Tokenicer: added token {token!r} does not occupy ID {token_id}")
    declared_pieces = {fields["content"] for fields in declarations.values()}
    for token in sorted(named_specials - declared_pieces):
        if backend.token_to_id(token) is None:
            raise ValueError(f"Tokenicer: named special token {token!r} is missing from the BPE assets")
        backend.add_special_tokens([AddedToken(token, normalized=False, special=True)])
    return _SerializedTokenizer(backend)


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
