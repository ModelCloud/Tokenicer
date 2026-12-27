# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Access checkpoint assets through a caller's file and provider policy."""

import json
from pathlib import Path


CHAT_TEMPLATE_DIR = "additional_chat_templates"
CHAT_TEMPLATE_FILE = "chat_template.jinja"

_services = {}


def bind_asset_services(**services):
    """Register the consuming application's artifact and provider resolvers."""
    _services.update(services)


def compatibility_library():
    return _services.get("compatibility_library", "tokenicer")


def compatibility_version():
    version = _services.get("compatibility_version")
    return "5.26.0" if version is None else version()


def _local_asset(src, filename, subfolder=None):
    root = Path(src)
    if not root.is_dir():
        return None
    root = root.resolve()
    file = (root / (subfolder or "") / filename).resolve()
    if not file.is_relative_to(root):
        raise ValueError(f"Tokenizer asset escapes its checkpoint directory: {filename}")
    return str(file) if file.is_file() else None


def cached_file(src, filename, **kwargs):
    service = _services.get("cached_file")
    if service is not None:
        return service(src, filename, **kwargs)
    return _local_asset(src, filename, kwargs.get("subfolder"))


def snapshot_download(src, **kwargs):
    service = _services.get("snapshot_download")
    if service is None:
        raise ValueError("Remote tokenizer assets require a checkpoint resolver")
    return service(src, **kwargs)


def tokenizer_file(src, filename, **kwargs):
    service = _services.get("tokenizer_file")
    if service is not None:
        return service(src, filename, **kwargs)
    return cached_file(src, filename, **kwargs)


def resolve_revision(src, revision=None, **kwargs):
    service = _services.get("resolve_revision")
    return revision if service is None else service(src, revision, **kwargs)


def has_file(src, filename, **kwargs):
    service = _services.get("has_file")
    return bool(cached_file(src, filename, **kwargs)) if service is None else service(src, filename, **kwargs)


def list_repo_templates(src, **kwargs):
    service = _services.get("list_repo_templates")
    if service is not None:
        return service(src, **kwargs)
    directory = Path(src) / (kwargs.get("subfolder") or "") / CHAT_TEMPLATE_DIR
    if not directory.is_dir():
        return []
    return [file.stem for file in sorted(directory.glob("*.jinja")) if file.is_file()]


def read_gguf_metadata(*args, **kwargs):
    service = _services.get("read_gguf_metadata")
    if service is None:
        raise ValueError("GGUF tokenizer metadata requires a checkpoint reader")
    return service(*args, **kwargs)


def read_model_config_metadata(src, **kwargs):
    service = _services.get("read_model_config_metadata")
    if service is not None:
        return service(src, **kwargs)
    file = tokenizer_file(src, "config.json", **kwargs)
    if file is None:
        return None
    with open(file, encoding="utf-8") as stream:
        return json.load(stream)


def get_class_from_dynamic_module(*args, **kwargs):
    service = _services.get("get_class_from_dynamic_module")
    if service is None:
        raise ValueError("Custom tokenizer code requires a caller-provided module loader")
    return service(*args, **kwargs)
