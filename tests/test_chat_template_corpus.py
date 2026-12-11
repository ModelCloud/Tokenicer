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
    for checkpoint in sorted(_MODEL_DIR.iterdir()):
        if not checkpoint.is_dir():
            continue
        standalone = checkpoint / "chat_template.jinja"
        try:
            if standalone.is_file():
                template = standalone.read_bytes().decode("utf-8")
            else:
                config = checkpoint / "tokenizer_config.json"
                data = json.loads(config.read_text(encoding="utf-8"))
                template = data.get("chat_template") if isinstance(data, dict) else None
        except (OSError, ValueError):
            continue
        if isinstance(template, str) and template.strip():
            found.setdefault(template, checkpoint.name)
    return found


def test_corpus_discovers_standalone_templates(tmp_path, monkeypatch):
    standalone = tmp_path / "standalone"
    standalone.mkdir()
    (standalone / "chat_template.jinja").write_text("first", encoding="utf-8")
    override = tmp_path / "override"
    override.mkdir()
    (override / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "inline"}), encoding="utf-8"
    )
    (override / "chat_template.jinja").write_text("second", encoding="utf-8")
    monkeypatch.setitem(globals(), "_MODEL_DIR", tmp_path)
    assert _templates() == {"first": "standalone", "second": "override"}


_TEMPLATES = _templates()


@pytest.mark.skipif(not _TEMPLATES, reason="no local model corpus")
def test_engine_matches_jinja2_on_model_templates(monkeypatch):
    jinja2 = pytest.importorskip("jinja2")
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from jinja2.utils import Namespace

    from tokenicer import chat_template as engine

    def fixed(fmt):
        return "FIXED"

    monkeypatch.setitem(engine._BUILTINS, "strftime_now", fixed)

    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    environment.globals["namespace"] = lambda *a, **k: Namespace(**dict(*a, **k))
    environment.globals["raise_exception"] = lambda message="": (_ for _ in ()).throw(
        TemplateError(message)
    )
    environment.globals["strftime_now"] = fixed
    def tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(
            value,
            ensure_ascii=ensure_ascii,
            indent=indent,
            separators=separators,
            sort_keys=sort_keys,
        )

    environment.filters["tojson"] = tojson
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
        {
            "messages": [{"role": "user", "content": "Find 東京."}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "search",
                        "description": "Look up a place",
                        "parameters": {
                            "type": "object",
                            "properties": {"name": {"type": "string"}},
                        },
                    },
                },
            ],
            "add_generation_prompt": True,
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
