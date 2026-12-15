# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0

"""Render a chat template through any tokenizer that exposes one."""

from functools import lru_cache
from inspect import Parameter, signature
from types import MethodType

import pcre

from .chat_asset import _MAX_COMPILER_SOURCE_CHARS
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


def _plain_text(tokenizer, conversation, compiler, options, eligibility=None):
    if eligibility is not None and not eligibility(tokenizer, options):
        return None
    load_source = getattr(tokenizer, "_chat_template_source", None)
    source = (
        load_source()
        if load_source is not None
        else getattr(tokenizer, "chat_template", None)
    )
    if (
        type(source) is not str
        or len(source) > _MAX_COMPILER_SOURCE_CHARS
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


def _call_keywords(method):
    try:
        parameters = signature(method).parameters.values()
    except (TypeError, ValueError):
        return set(), False
    names = {
        parameter.name
        for parameter in parameters
        if parameter.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
    }
    variadic = any(parameter.kind is Parameter.VAR_KEYWORD for parameter in parameters)
    return names, variadic


def render_chat_result(
    tokenizer,
    conversation,
    *,
    compile=None,
    compile_template=None,
    eligibility=None,
    **options,
):
    """Return the tokenizer's chat-template result without forcing text.

    Provider integrations use this when a tokenizer can return a structured
    batch instead of a string.  ``eligibility(tokenizer, options)`` may veto
    the simple-template fast path while leaving the tokenizer's own
    ``apply_chat_template`` authoritative.
    """
    if compile_template is not None:
        if compile is not None:
            raise TypeError("render_chat() received both compile and compile_template")
        compile = compile_template
    apply = getattr(tokenizer, "apply_chat_template", None)
    if apply is None:
        raise TypeError("render_chat expects an object with apply_chat_template()")
    text_result = options.get("tokenize") is False or (
        "tokenize" not in options
        and getattr(tokenizer, "_chat_template_source", None) is not None
    )
    if (
        compile is not None
        and text_result
        and options.keys() <= {"add_generation_prompt", "tokenize"}
    ):
        rendered = _plain_text(
            tokenizer, conversation, compile, options, eligibility=eligibility
        )
        if isinstance(rendered, str):
            return rendered
    return apply(conversation, **options)


def render_chat(tokenizer, conversation, *, compile=None, compile_template=None, **options):
    """Render a conversation with the tokenizer's own chat template.

    ``compile`` is an optional ``source -> template`` callable that may render
    a simple single-line template without the tokenizer's Jinja environment.
    ``compile_template`` is an alias kept for provider integrations.
    Requests with options beyond ``add_generation_prompt`` and templates
    outside that fast path go through ``tokenizer.apply_chat_template``.
    """
    if getattr(tokenizer, "_chat_template_source", None) is None:
        apply = getattr(tokenizer, "apply_chat_template", None)
        if apply is not None:
            names, variadic = _call_keywords(apply)
            if "tokenize" in names or variadic:
                options["tokenize"] = False
    rendered = render_chat_result(
        tokenizer,
        conversation,
        compile=compile,
        compile_template=compile_template,
        **options,
    )
    if not isinstance(rendered, str):
        raise TypeError("apply_chat_template() must return prompt text")
    return rendered


def encode_chat(
    tokenizer,
    conversation,
    *,
    compile=None,
    compile_template=None,
    special_tokens: bool = True,
    **options,
):
    """Render a conversation and encode the resulting prompt.

    ``render_chat`` returns the prompt text; this composes it with
    ``tokenizer.encode`` for the common inference path.
    """
    prompt = render_chat(
        tokenizer,
        conversation,
        compile=compile,
        compile_template=compile_template,
        **options,
    )
    encode = tokenizer.encode
    if getattr(tokenizer, "_chat_template_source", None) is None:
        names, variadic = _call_keywords(encode)
        if "special_tokens" not in names and (
            "add_special_tokens" in names or variadic
        ):
            return encode(prompt, add_special_tokens=special_tokens)
    return encode(prompt, special_tokens=special_tokens)


__all__ = ["encode_chat", "render_chat", "render_chat_result"]
