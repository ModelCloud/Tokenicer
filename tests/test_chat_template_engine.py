# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""The chat-template engine matches the reference renderer byte for byte.

The golden strings below were produced by a Jinja2 environment configured the
way chat templates are rendered in production: ``trim_blocks=True``,
``lstrip_blocks=True``, the ``generation`` tag, ``namespace()``,
``raise_exception``, and ``tojson``.
"""

from __future__ import annotations

import pytest

from tokenicer.chat_template import Template, TemplateError, Unsupported

_CASES = [
    (
        "for/if/loop",
        (
            "{% for m in messages %}{% if m.role == 'user' %}"
            "{{ loop.index }}:{{ m.content }}{% endif %}{% endfor %}"
        ),
        {
            "messages": [
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": "b"},
                {"role": "user", "content": "c"},
            ]
        },
        "1:a3:c",
    ),
    (
        "namespace",
        (
            "{% set ns = namespace(n=0) %}{% for x in items %}"
            "{% set ns.n = ns.n + 1 %}{% endfor %}{{ ns.n }}"
        ),
        {"items": [1, 2, 3]},
        "3",
    ),
    (
        "macro",
        (
            "{% macro tag(a, b='B') %}<{{ a }}|{{ b }}>{% endmacro %}"
            "{{ tag('x') }}{{ tag('y','Z') }}"
        ),
        {},
        "<x|B><y|Z>",
    ),
    (
        "filtered for",
        "{% for x in items if x > 1 %}{{ x }}{% endfor %}",
        {"items": [1, 2, 3]},
        "23",
    ),
    (
        "slice+cond",
        "{{ messages[1:] | length }} {{ 'yes' if flag else 'no' }}",
        {"messages": ["a", "b", "c"], "flag": True},
        "2 yes",
    ),
    ("tojson", "{{ tools | tojson }}", {"tools": {"a": 1}}, '{"a": 1}'),
    (
        "items",
        "{% for k, v in d | items %}{{ k }}={{ v }};{% endfor %}",
        {"d": {"a": 1, "b": 2}},
        "a=1;b=2;",
    ),
    (
        "break",
        "{% for x in items %}{% if x == 2 %}{% break %}{% endif %}{{ x }}{% endfor %}",
        {"items": [1, 2, 3]},
        "1",
    ),
    (
        "selectattr",
        (
            "{% for u in users | selectattr('role','equalto','user') %}"
            "{{ u.name }}{% endfor %}"
        ),
        {
            "users": [
                {"role": "user", "name": "a"},
                {"role": "system", "name": "b"},
            ]
        },
        "a",
    ),
    ("ws control", "{%- if true %}\n\n  A  \n{%- endif %}\nB", {}, "\n  AB"),
    ("defined", "{{ x is defined }} {{ y is none }}", {"x": 1, "y": None}, "True True"),
    ("concat", "{{ 'a' ~ 1 ~ none }}", {}, "a1None"),
    ("default", "{{ missing | default('d') }}", {}, "d"),
    ("in", "{{ 'a' in ['a','b'] }} {{ 2 not in [1] }}", {}, "True True"),
    ("gen", "{% generation %}{{ 'g' }}{% endgeneration %}", {}, "g"),
]


@pytest.mark.parametrize(
    "name,source,context,expected",
    _CASES,
    ids=[case[0] for case in _CASES],
)
def test_engine_matches_reference(name, source, context, expected):
    assert Template(source).render(context) == expected


def test_unsupported_tag_raises():
    with pytest.raises(Unsupported):
        Template("{% include 'other.jinja' %}")


def test_unknown_filter_raises():
    with pytest.raises(Unsupported):
        Template("{{ x | no_such_filter }}")


def test_undefined_in_arithmetic_raises():
    with pytest.raises(TemplateError):
        Template("{{ 'a' + missing }}").render({})


def test_raise_exception():
    with pytest.raises(TemplateError, match="boom"):
        Template("{{ raise_exception('boom') }}").render({})
