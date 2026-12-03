# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Load known legacy vocabulary formats using package-owned tokenizer classes."""

from importlib import import_module

from .util import _tokenizer_file, _tokenizer_metadata


_PROVIDERS = {
    "ctrl": ("legacy_bpe", "CTRLTokenizer", "merges.txt"),
    "blenderbot-small": ("legacy_bpe", "BlenderbotSmallTokenizer", "merges.txt"),
    "biogpt": ("legacy_moses", "BioGptTokenizer", "merges.txt"),
    "xlm": ("legacy_moses", "XLMTokenizer", "merges.txt"),
    "gpt_neox_japanese": ("legacy_japanese", "GPTNeoXJapaneseTokenizer", "emoji.json"),
    "marian": ("legacy_translation", "MarianTokenizer", "source.spm"),
    "plbart": ("legacy_translation", "PLBartTokenizer", "sentencepiece.bpe.model"),
    "prophetnet": ("legacy_prophetnet", "ProphetNetTokenizer", "prophetnet.tokenizer"),
}
_BY_CLASS = {entry[1]: entry for entry in _PROVIDERS.values()}


def load_legacy_tokenizer(path, *, model_config=None, metadata=None, **kwargs):
    config = kwargs.get("config") or model_config
    model_type = getattr(config, "model_type", None)
    if metadata is None:
        metadata = _tokenizer_metadata(path, "tokenizer_config.json", **kwargs)
    auto_map = metadata.get("auto_map") or getattr(config, "auto_map", None)
    if (
        isinstance(auto_map, (list, tuple))
        or isinstance(auto_map, dict)
        and "AutoTokenizer" in auto_map
    ):
        return None
    declared = metadata.get("tokenizer_class") or getattr(
        config, "tokenizer_class", None
    )
    if not declared and model_type is None:
        model_type = _tokenizer_metadata(path, "config.json", **kwargs).get(
            "model_type"
        )
    entry = (
        _BY_CLASS.get(declared)
        if isinstance(declared, str)
        else _PROVIDERS.get(model_type)
    )
    if entry is None:
        return None
    module, name, asset = entry
    serialized = _tokenizer_file(path, "tokenizer.json", **kwargs)
    if serialized:
        return None
    if not serialized and not _tokenizer_file(path, asset, **kwargs):
        return None
    provider = getattr(import_module("." + module, __package__), name)
    values = {
        key: value
        for key, value in kwargs.items()
        if key not in {"config", "trust_remote_code", "code_revision"}
    }
    return provider.from_pretrained(path, **values)
