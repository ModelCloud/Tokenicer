# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Render local chat templates with Tokenicer's own engine.

The engine in :mod:`tokenicer.chat_template` covers the Jinja2 subset that the
chat templates of gptqmodel's model families use.  A template outside that
subset raises :class:`Unsupported`; when the optional ``chat`` extra is
installed, such a template falls back to a full Jinja2 environment.
"""

from pathlib import Path

from .chat_template import Template, TemplateError, Unsupported

_MAX_TEMPLATE_BYTES = 1 << 20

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


def _jinja_environment():
    """Build the optional full-Jinja2 fallback environment."""
    import json
    import re
    from datetime import datetime
    from importlib.metadata import version

    from jinja2 import TemplateError as JinjaTemplateError
    from jinja2 import nodes
    from jinja2.ext import Extension, loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from jinja2.utils import Namespace

    release = re.fullmatch(
        r"(\d+)\.(\d+)\.(\d+)(?:\.post\d+)?(?:\+.*)?", version("Jinja2")
    )
    if release is None or tuple(map(int, release.groups())) < (3, 1, 6):
        raise ImportError("Tokenicer chat templates require Jinja2>=3.1.6")

    class Generation(Extension):
        tags = {"generation"}  # noqa: RUF012 - Jinja2 extension protocol

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return nodes.CallBlock(
                self.call_method("render_body"), [], [], body
            ).set_lineno(lineno)

        def render_body(self, caller):
            return caller()

    def namespace(*args, **fields):
        return Namespace(**dict(*args, **fields))

    def raise_exception(message=""):
        raise JinjaTemplateError(message)

    def tojson(
        value, ensure_ascii=False, indent=None, separators=None, sort_keys=False
    ):
        return json.dumps(
            value,
            ensure_ascii=ensure_ascii,
            indent=indent,
            separators=separators,
            sort_keys=sort_keys,
        )

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[Generation, loopcontrols]
    )
    env.globals.update(
        namespace=namespace,
        raise_exception=raise_exception,
        strftime_now=lambda fmt: datetime.now().strftime(fmt),
    )
    env.filters["tojson"] = tojson
    return env


def compile_chat_template(source):
    """Compile an inline Jinja-syntax checkpoint template."""
    if type(source) is not str or not source:
        raise ValueError("Tokenicer: chat template must be a non-empty string")
    try:
        return _ChatTemplate(Template(source))
    except Unsupported:
        pass
    try:
        environment = _jinja_environment()
    except ImportError as exc:
        raise Unsupported(
            "Tokenicer: this chat template uses a construct outside the native "
            "subset; install Tokenicer with the chat extra for the Jinja2 fallback"
        ) from exc
    return _ChatTemplate(environment.from_string(source))


def load_chat_template(template_file):
    """Compile an explicit local .jinja template for repeated text rendering."""
    path = Path(template_file)
    if path.suffix != ".jinja" or not path.is_file():
        raise ValueError(
            "Tokenicer: expected an explicit local .jinja chat template file"
        )
    with path.open("rb") as handle:
        source = handle.read(_MAX_TEMPLATE_BYTES + 1)
    if len(source) > _MAX_TEMPLATE_BYTES:
        raise ValueError("Tokenicer: chat template source exceeds 1 MiB")
    return compile_chat_template(source.decode("utf-8"))
