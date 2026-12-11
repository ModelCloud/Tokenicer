# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Adapt local chat templates to the DataShoal renderer."""

from pathlib import Path

_MAX_TEMPLATE_BYTES = 1 << 20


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
            messages=messages,
            add_generation_prompt=add_generation_prompt,
            tools=tools,
            documents=documents,
            **variables,
        )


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


def compile_chat_template(source):
    """Compile an inline Jinja-syntax checkpoint template through DataShoal."""
    if type(source) is not str or not source:
        raise ValueError("Tokenicer: chat template must be a non-empty string")
    try:
        from datashoal.chat_templates import ChatTemplate
    except ImportError as exc:
        raise ImportError(
            "Install Tokenicer with the chat extra to render local chat templates"
        ) from exc
    return _ChatTemplate(ChatTemplate(source))
