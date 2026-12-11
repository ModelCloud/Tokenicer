# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Render local chat templates with Tokenicer's own engine.

The engine in :mod:`tokenicer.chat_template` covers the Jinja2 subset that the
chat templates of gptqmodel's model families use.  A template outside that
subset raises :class:`Unsupported`.
"""

from functools import lru_cache
from pathlib import Path
from stat import S_ISREG

from .chat_template import Template, TemplateError, Unsupported


_MAX_TEMPLATE_BYTES = 1 << 20
_MAX_CACHED_INLINE_CHARS = 1 << 16
_MAX_COMPILER_SOURCE_CHARS = 1 << 14
_MAX_COMPILER_SOURCE_BYTES = 4 * _MAX_COMPILER_SOURCE_CHARS

__all__ = [
    "TemplateError",
    "Unsupported",
    "compile_chat_template",
    "load_chat_template",
]


class _ChatTemplate:
    def __init__(self, template):
        self._template = template

    def render(
        self,
        messages,
        *,
        add_generation_prompt=False,
        tools=None,
        documents=None,
        **variables,
    ):
        """Render a conversation and optional template variables as a prompt string."""
        if type(messages) not in (list, tuple) or any(
            type(message) is not dict for message in messages
        ):
            raise TypeError("Tokenicer expects a conversation of message dictionaries")
        return self._template.render(
            {
                "messages": messages,
                "add_generation_prompt": add_generation_prompt,
                "tools": tools,
                "documents": documents,
                **variables,
            }
        )


def compile_chat_template(source):
    """Compile an inline Jinja-syntax checkpoint template."""
    if type(source) is not str or not source:
        raise ValueError("Tokenicer: chat template must be a non-empty string")
    try:
        return _ChatTemplate(Template(source))
    except Unsupported as exc:
        raise Unsupported(
            "Tokenicer: this chat template uses a construct outside the "
            "supported subset"
        ) from exc


def load_chat_template(template_file):
    """Compile an explicit local .jinja template for repeated text rendering."""
    path = Path(template_file)
    if path.suffix != ".jinja" or not path.is_file():
        raise ValueError(
            "Tokenicer: expected an explicit local .jinja chat template file"
        )
    return compile_chat_template(_read_template_source(path))


def _read_template_source(path):
    with path.open("rb") as handle:
        source = handle.read(_MAX_TEMPLATE_BYTES + 1)
    if len(source) > _MAX_TEMPLATE_BYTES:
        raise ValueError("Tokenicer: chat template source exceeds 1 MiB")
    return source.decode("utf-8")


# Retain at most 16 compiled sources across tokenizers, with no tokenizer or
# render context in a key. The renderer builds a fresh context for each call.
@lru_cache(maxsize=16)
def _cached_checkpoint_template(source_or_path, file_version=None):
    if file_version is None:
        return compile_chat_template(source_or_path)
    return load_chat_template(source_or_path)


def _checkpoint_template_path(source, directory):
    if source.endswith(".jinja") and not any(
        tag in source for tag in ("{{", "{%", "{#")
    ):
        path = directory / source
        info = path.stat()
        if not S_ISREG(info.st_mode):
            raise ValueError(
                f"Tokenicer: expected a regular chat template file: {path}"
            )
        return path, info
    return None, None


def _template_file_version(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


@lru_cache(maxsize=16)
def _cached_checkpoint_source(path, _file_version):
    return _read_template_source(path)


def _checkpoint_source(source, directory):
    path, info = _checkpoint_template_path(source, directory)
    if path is None:
        return source
    # A UTF-8 character uses at most four bytes. Larger files can only use
    # the tokenizer's own formatter, which caches the compiled template.
    if info.st_size > _MAX_COMPILER_SOURCE_BYTES:
        return None
    return _cached_checkpoint_source(path, _template_file_version(info))


def _checkpoint_template(source, directory):
    path, info = _checkpoint_template_path(source, directory)
    if path is not None:
        return _cached_checkpoint_template(path, _template_file_version(info))
    if type(source) is not str or len(source) > _MAX_CACHED_INLINE_CHARS:
        return compile_chat_template(source)
    return _cached_checkpoint_template(source)
