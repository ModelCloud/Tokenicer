# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare the chat-template engine to Jinja2 across a local model corpus.

Skipped unless a model directory is available.  Set ``TOKENICER_MODEL_DIR`` to
point at a directory of checkpoints; the default is ``/monster/data/model``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tokenicer.chat_template import Template, TemplateError, Unsupported

_MODEL_DIR = Path(os.environ.get("TOKENICER_MODEL_DIR", "/monster/data/model"))


def _templates():
    if not _MODEL_DIR.is_dir():
        return {}
    found = {}
    for config in sorted(_MODEL_DIR.glob("*/tokenizer_config.json")):
        try:
            data = json.loads(config.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        template = data.get("chat_template")
        if isinstance(template, str) and template.strip():
            found.setdefault(template, config.parent.name)
    return found


_TEMPLATES = _templates()


@pytest.mark.skipif(not _TEMPLATES, reason="no local model corpus")
def test_engine_matches_jinja2_on_model_templates(monkeypatch):
    jinja2 = pytest.importorskip("jinja2")
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from jinja2.utils import Namespace

    from tokenicer import chat_template as engine

    fixed = lambda fmt: "FIXED"
    monkeypatch.setitem(engine._BUILTINS, "strftime_now", fixed)

    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    environment.globals["namespace"] = lambda *a, **k: Namespace(**dict(*a, **k))
    environment.globals["raise_exception"] = lambda message="": (_ for _ in ()).throw(
        TemplateError(message)
    )
    environment.globals["strftime_now"] = fixed
    environment.filters["tojson"] = lambda value, **kw: json.dumps(
        value, ensure_ascii=False, **kw
    )
    contexts = [
        {
            "messages": [{"role": "user", "content": "Hello"}],
            "add_generation_prompt": True,
        },
        {
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
                {"role": "user", "content": "How are you?"},
            ],
            "add_generation_prompt": False,
        },
    ]
    checked = 0
    for source, model in _TEMPLATES.items():
        try:
            reference = environment.from_string(source)
        except jinja2.TemplateSyntaxError:
            continue
        for context in contexts:
            try:
                expected = reference.render(context)
            except Exception:  # noqa: BLE001, S112 - reference-only template
                continue
            try:
                actual = Template(source).render(context)
            except Unsupported:
                continue
            assert actual == expected, model
            checked += 1
    assert checked > 0
