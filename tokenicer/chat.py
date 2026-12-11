# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

"""Render a chat template through any tokenizer that exposes one."""

from functools import lru_cache
from inspect import Parameter, signature
from types import MethodType

import pcre

from .chat_template import Unsupported


_LOOKUP = pcre.compile(r"\.\s*([A-Za-z_][A-Za-z_0-9]*)")
_PLAIN_FIELDS = {"role", "content", "index", "index0", "first", "last", "length"}
_RESERVED = pcre.compile(
    r"\b(?:true|false|none|True|False|None)\b|{%[- ]*\s*for\s+(?:and|or|not|is|if|else|for|in)\b"
)


@lru_cache(maxsize=64)
def _compile(_identity, compiler, source):
    # Keep the compiler alive in the cache key and do not retain declines.
    template = compiler(source)
    if template is None:
        raise Unsupported("compiler declined the template")
    return template


def _try_compile(compiler, source):
    try:
        hash(compiler)
    except TypeError:
        identity = None
    else:
        # Attribute lookup recreates a Python bound method each time.
        identity = (
            (id(compiler.__self__), id(compiler.__func__))
            if type(compiler) is MethodType
            else id(compiler)
        )
    try:
        if identity is None:
            return compiler(source)
        return _compile(identity, compiler, source)
    except (Unsupported, ValueError):
        return None


def _plain_text(tokenizer, conversation, compiler, options):
    load_source = getattr(tokenizer, "_chat_template_source", None)
    source = (
        load_source()
        if load_source is not None
        else getattr(tokenizer, "chat_template", None)
    )
    if (
        type(source) is not str
        or len(source) > 16384
        or source != source.lstrip()
        or any(char.isspace() and char not in " \t" for char in source)
        or _RESERVED.search(source)
        or any(name not in _PLAIN_FIELDS for name in _LOOKUP.findall(source))
        or type(conversation) not in (tuple, list)
        or not conversation
        or any(
            type(message) is not dict
            or message.keys() != {"role", "content"}
            or any(type(value) is not str for value in message.values())
            for message in conversation
        )
    ):
        return None
    template = _try_compile(compiler, source)
    if template is None:
        return None
    if load_source is not None:
        context = {
            "tools": None,
            "documents": None,
            **tokenizer._chat_template_variables(),
        }
        conversation = list(conversation)
    else:
        context = {}
    try:
        return template.render(
            messages=conversation,
            add_generation_prompt=options.get("add_generation_prompt", False),
            **context,
        )
    except (KeyError, TypeError, Unsupported, ValueError):
        return None


def _accepts_keyword(method, key):
    try:
        parameter = signature(method).parameters.get(key)
    except (TypeError, ValueError):
        return False
    return parameter is not None and parameter.kind in (
        Parameter.POSITIONAL_OR_KEYWORD,
        Parameter.KEYWORD_ONLY,
    )


def render_chat(tokenizer, conversation, *, compile=None, **options):
    """Render a conversation with the tokenizer's own chat template.

    ``compile`` is an optional ``source -> template`` callable that may render
    a simple single-line template without the tokenizer's Jinja environment.
    Requests with options beyond ``add_generation_prompt`` and templates
    outside that fast path go through ``tokenizer.apply_chat_template``.
    """
    apply = getattr(tokenizer, "apply_chat_template", None)
    if apply is None:
        raise TypeError("render_chat expects an object with apply_chat_template()")
    if compile is not None and options.keys() <= {"add_generation_prompt"}:
        rendered = _plain_text(tokenizer, conversation, compile, options)
        if rendered is not None:
            return rendered
    if getattr(tokenizer, "_chat_template_source", None) is None and _accepts_keyword(
        apply, "tokenize"
    ):
        options["tokenize"] = False
    return apply(conversation, **options)


def encode_chat(
    tokenizer,
    conversation,
    *,
    compile=None,
    special_tokens: bool = True,
    **options,
):
    """Render a conversation and encode the resulting prompt.

    ``render_chat`` returns the prompt text; this composes it with
    ``tokenizer.encode`` for the common inference path.
    """
    prompt = render_chat(tokenizer, conversation, compile=compile, **options)
    encode = tokenizer.encode
    if (
        getattr(tokenizer, "_chat_template_source", None) is None
        and _accepts_keyword(encode, "add_special_tokens")
        and not _accepts_keyword(encode, "special_tokens")
    ):
        return encode(prompt, add_special_tokens=special_tokens)
    return encode(prompt, special_tokens=special_tokens)


__all__ = ["encode_chat", "render_chat"]
