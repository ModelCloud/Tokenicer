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


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("A{# note -#}  B", "AB"),
        ("A{# note #}-  B", "A-  B"),
        ("A{# note +#}\nB", "A\nB"),
        (r"{{ 'é\u0020\u4f60\U0001f44b' }}", "é 你👋"),
        (r"{{ '\x41\101\b\f\v' }}", "AA\x08\x0c\x0b"),
        ('{{ "a" "b" }}', "ab"),
        ("{{ 'a' \"b\" 'c' }}", "abc"),
        ('{{ "a" "b"|upper }}', "AB"),
        ("{{ -2|string }}", "-2"),
        ("{{ 2 ** 3 ** 2 }} {{ 2 ** (3 ** 2) }}", "64 512"),
        ("{{ 1 < 2 < 2 }} {{ 1 < 2 <= 3 }}", "False True"),
        ("{{ 2 < 1 < raise_exception('must short circuit') }}", "False"),
        ("{% for a in [1] %}{% continue %}{% else %}empty{% endfor %}", "empty"),
        ("{% for a in [1] %}{% break %}{% else %}empty{% endfor %}", "empty"),
        (
            "{% for a in [] %}{% else %}{% set x='b' %}{% endfor %}{{ x|default('c') }}",
            "c",
        ),
        ("{% macro m(a) %}{{ a }}:{{ varargs[0] }}{% endmacro %}{{ m(1,2) }}", "1:2"),
        ("{% macro m(a) %}{{ a }}:{{ kwargs.x }}{% endmacro %}{{ m(a=1,x=2) }}", "1:2"),
    ],
)
def test_template_expression_and_scope_regressions(source, expected):
    assert Template(source).render() == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("A\n  {%+ if true %}\nB{% endif %}\nC", "A\n  BC"),
        ("A\n  {% if true +%}\nB{% endif %}\nC", "A\n\nBC"),
        ("A\n  {#+ comment #}\nB", "A\n  B"),
        ("A\n  {#+ comment +#}\nB", "A\n  \nB"),
        ("A\n  {#-#}\n  B", "A  B"),
        ("A\n  {#+#}\n  B", "A\n    B"),
        ("A\n  {#--#}\n  B", "AB"),
        ("{{+ 'X' }}|{{ +2 }}", "X|2"),
    ],
)
def test_template_whitespace_modifiers(source, expected):
    assert Template(source).render() == expected


def test_adjacent_string_literals_in_call_arguments():
    from tokenicer.chat_template import parse

    source = (
        "{% macro show(value) %}{{ value }}{% endmacro %}"
        '{{ show("chatml v5: unsupported role. " '
        '"Put reasoning into reasoning_content instead.") }}'
    )
    assert Template(source).render() == (
        "chatml v5: unsupported role. Put reasoning into reasoning_content instead."
    )
    assert parse('{{ "hidden " "payload" }}') == [("out", ("const", "hidden payload"))]


@pytest.mark.parametrize("arguments", ["1, 2", "1, x=2", "1, a=2"])
def test_macro_rejects_unexpected_arguments(arguments):
    with pytest.raises(TypeError):
        Template(
            "{% macro m(a) %}{{ a }}{% endmacro %}{{ m(" + arguments + ") }}"
        ).render()


def test_macros_resolve_names_in_their_defining_scope():
    source = (
        "{% set label='initial' %}"
        "{% macro show(name=label) %}{{ label }}:{{ name }}{% endmacro %}"
        "{% set label='outer' %}"
        "{% for label in ['inner'] %}{{ show() }}{% endfor %}"
    )
    assert Template(source).render() == "outer:outer"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            (
                "{% macro m(a=b, b='fallback') %}{{ a|default('missing') }}:{{ b }}"
                "{% endmacro %}{{ m(b='passed') }}"
            ),
            "passed:passed",
        ),
        (
            (
                "{% set b='outer' %}{% macro m(a=b, b='fallback') %}"
                "{{ a|default('missing') }}:{{ b }}{% endmacro %}{{ m() }}"
            ),
            "missing:fallback",
        ),
        (
            "{% macro m(a='fallback', b=a) %}{{ a }}:{{ b }}{% endmacro %}{{ m() }}",
            "fallback:fallback",
        ),
        (
            (
                "{% macro m(a='fallback') %}{{ a|default('missing') }}{% endmacro %}"
                "{{ m(missing) }}"
            ),
            "missing",
        ),
        (
            (
                "{% macro m(a=kwargs.label) %}{{ a }}|{{ kwargs.label }}{% endmacro %}"
                "{{ m(label='x') }}"
            ),
            "x|x",
        ),
        (
            (
                "{% macro m(a=varargs is defined) %}{{ a }}|{{ varargs|length }}"
                "{% endmacro %}{{ m() }}"
            ),
            "True|0",
        ),
    ],
)
def test_macro_default_bindings(source, expected):
    assert Template(source).render() == expected


def test_empty_namespace_is_truthy_and_keeps_aliases():
    source = (
        "{% set ns=namespace() %}{{ 'ready' if ns else 'empty' }}"
        "{% set alias=ns %}{% set alias.value=3 %}:{{ ns.value }}"
    )
    assert Template(source).render() == "ready:3"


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
        "loop-depth",
        "{% for x in items %}{{ loop.depth }}:{{ loop.depth0 }}={{ x }};{% endfor %}",
        {"items": ["a", "b"]},
        "1:0=a;1:0=b;",
    ),
    (
        "nested-loop-depth",
        (
            "{% for x in items %}{{ loop.depth0 }}{{ x }}:"
            "{% for y in [1, 2] %}{{ loop.depth }}:{{ loop.depth0 }}={{ y }};{% endfor %}"
            "{% endfor %}"
        ),
        {"items": ["a", "b"]},
        "0a:1:0=1;1:0=2;0b:1:0=1;1:0=2;",
    ),
    (
        "loop-bracket-access",
        (
            "{% for x in items %}{{ loop['index'] }}:{{ loop['depth0'] }}="
            "{{ x }}({{ loop['previtem']|default('none') }});{% endfor %}"
        ),
        {"items": ["a", "b"]},
        "1:0=a(none);2:0=b(a);",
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
        "tojson-explicit-unicode",
        "{% for tool in tools %}{{ tool | tojson(ensure_ascii=False) }}{% endfor %}",
        {"tools": [{"name": "café_日本語"}]},
        '{"name": "café_日本語"}',
    ),
    (
        "tojson-ascii",
        "{{ tool | tojson(ensure_ascii=True, separators=(',', ':'), sort_keys=True) }}",
        {"tool": {"name": "café", "label": "🧑"}},
        r'{"label":"\ud83e\uddd1","name":"caf\u00e9"}',
    ),
    (
        "tojson-positional-indent",
        "{{ tool | tojson(2) }}",
        {"tool": {"name": "café"}},
        '{\n  "name": "café"\n}',
    ),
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


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("{{ users|map(attribute='o.n')|join(',') }}", "yes,no"),
        ("{{ users|selectattr('o.n')|list|length }}", "2"),
        ("{{ users|join(',', attribute='o.n') }}", "yes,no"),
        ("{{ ['hi', 'HELLO']|map('replace', 'h', 'H')|join(',') }}", "Hi,HELLO"),
        (
            "{{ [{'lower': 'a'}, {}]|map(attribute='lower', default='?')|join(',') }}",
            "a,?",
        ),
        ("{{ {'x':1,'y':2}|first }} {{ {'x':1,'y':2}|last }}", "x y"),
        ("""{{ "<a&'"|escape }}""", "&lt;a&amp;&#39;"),
        ("{{ value|indent(2, true, true) }}", "  a\n  \n  b"),
        ("{{ value|indent(2) }}", "a\n\n  b"),
        ("{{ ['A','a','b']|unique|list|join(',') }}", "A,b"),
        ("{{ ['A','a']|unique(case_sensitive=true)|list|join(',') }}", "A,a"),
        ("{{ 'abc'|reverse }}", "cba"),
        ("{{ ' 1.5 '|int }}", "1"),
        ("{{ missing|items|list|length }}", "0"),
        ("{{ d.items is mapping }} {{ d['items'] is mapping }}", "False True"),
        ("{{ [1,true,false,0]|reject('integer')|list }}", "[True, False]"),
        ("{{ users|sort(attribute='o.n')|join(',', attribute='o.n') }}", "no,yes"),
        ("{{ ['a','B','b','A']|sort|join(',') }}", "a,A,B,b"),
        ("a\r\nb\r\n", "a\nb"),
    ],
)
def test_template_filter_reference_parity(source, expected):
    assert (
        Template(source).render(
            users=[{"o": {"n": "yes"}}, {"o": {"n": "no"}}],
            value="a\n\nb",
            d={"items": {}},
        )
        == expected
    )


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("content{{ missing|join(', ', attribute='name') }}", "content"),
        ("{{ ['x','y']|join(1) }}", "x1y"),
        ("{{ [{'name':'x'},{'name':'y'}]|join(d=',', attribute='name') }}", "x,y"),
        ("{{ ['x','y']|join(separator=',') }}", "x,y"),
        ("{{ ['x','y']|join(d=missing) }}", "xy"),
    ],
)
def test_join_filter_delimiters_and_missing_input(source, expected):
    assert Template(source).render() == expected


def test_join_filter_rejects_a_null_input():
    with pytest.raises(TypeError):
        Template("{{ none|join }}").render()


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("{{ {'Zoo':1,'apple':2}|dictsort }}", "[('apple', 2), ('Zoo', 1)]"),
        ("{{ {'ä':1,'Ä':2,'z':3}|dictsort }}", "[('z', 3), ('ä', 1), ('Ä', 2)]"),
        (
            "{{ {'Zoo':1,'apple':2}|dictsort(case_sensitive=true) }}",
            "[('Zoo', 1), ('apple', 2)]",
        ),
        (
            "{{ {'a':'Zoo','b':'apple'}|dictsort(by='value') }}",
            "[('b', 'apple'), ('a', 'Zoo')]",
        ),
        (
            "{{ {'a':'Zoo','b':'apple'}|dictsort(false, 'value', true) }}",
            "[('a', 'Zoo'), ('b', 'apple')]",
        ),
        ("{{ {}|dictsort }}", "[]"),
    ],
)
def test_dictsort_reference_parity(source, expected):
    assert Template(source).render() == expected


def test_dictsort_rejects_invalid_sort_field():
    with pytest.raises(TemplateError) as error:
        Template("{{ {}|dictsort(by='name') }}").render()
    assert "sort by key or value" in str(error.value)


@pytest.mark.parametrize("value", [None, {"label": 1}])
def test_dictsort_rejects_equal_unorderable_values(value):
    template = Template("{{ data|dictsort(by='value') }}")
    with pytest.raises(TypeError):
        template.render(data={"first": value, "second": value})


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


class _Evil:
    """An object whose dunders must never be reached by a template."""

    def __str__(self):
        raise AssertionError("__str__ reached")

    def __repr__(self):
        raise AssertionError("__repr__ reached")

    def __getitem__(self, key):
        raise AssertionError("__getitem__ reached")

    def __add__(self, other):
        raise AssertionError("__add__ reached")

    def __sub__(self, other):
        raise AssertionError("__sub__ reached")

    def __iter__(self):
        raise AssertionError("__iter__ reached")


def test_non_json_context_is_never_called():
    # A nested non-JSON object that is never rendered is harmless.
    assert Template("{{ 'ok' }}").render({"unused": _Evil()}) == "ok"
    # Rendering it raises before ``__str__`` can run.
    with pytest.raises(TypeError):
        Template("{{ x }}").render({"x": _Evil()})
    # Indexing it yields undefined rather than invoking ``__getitem__``.
    assert Template("{{ x['a'] }}").render({"x": _Evil()}) == ""
    # Arithmetic is rejected rather than dispatching to a dunder.
    for source in ("{{ x - 1 }}", "{{ x * 2 }}", "{{ x + 1 }}"):
        with pytest.raises(TemplateError):
            Template(source).render({"x": _Evil()})
    # Rendering a container that holds a non-JSON object raises before
    # ``str(list)`` can call its ``__repr__``.
    with pytest.raises(TypeError):
        Template("{{ x }}").render({"x": [_Evil()]})


def test_top_level_context_must_be_json_like():
    with pytest.raises(TypeError):
        Template("{{ 'x' }}").render(_Evil())


def test_attribute_set_copies_caller_data():
    context = {"ns": {"n": 0}}
    Template("{% set ns.n = 1 %}{{ ns.n }}").render(context)
    assert context == {"ns": {"n": 0}}


@pytest.mark.parametrize("field", ["items", "keys", "values", "get"])
def test_namespace_fields_are_not_mapping_methods(field):
    source = "{% set ns = namespace(" + field + "=['x']) %}"
    source += "{% set ns." + field + " = ['x', 'y'] %}{{ ns." + field + "|length }}"
    assert Template(source).render() == "2"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("{{ '<a>'|safe|escape }}", "<a>"),
        ("{{ '<a>'|escape|escape }}", "&lt;a&gt;"),
        ("{% set html = '<a>'|escape %}{{ html|string|e }}", "&lt;a&gt;"),
    ],
)
def test_escape_preserves_safe_text_marker(source, expected):
    assert Template(source).render() == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("{{ 2.5|round }}", "2.0"),
        ("{{ 2.55|round(1, 'ceil') }}", "2.6"),
        ("{{ -2.55|round(1, 'floor') }}", "-2.6"),
        ("{{ missing|list }}", "[]"),
        ("{{ missing|reverse|list }}", "[]"),
        ("{{ missing|sum }}", "0"),
        ("{{ missing|min|default('empty') }}", "empty"),
        ("{{ []|max|default('empty') }}", "empty"),
        ("{{ ['a','Z']|min }} {{ ['a','Z']|max }}", "a Z"),
        ("{{ ['a','Z']|min(case_sensitive=true) }}", "Z"),
        ("{{ [{'n': 2},{'n': 3}]|sum(attribute='n', start=4) }}", "9"),
        ("{{ ([{'n': 2},{'n': 3}]|max(attribute='n')).n }}", "3"),
        ("{{ [1,2,3]|sum(start=4) }}", "10"),
        ("{{ namespace({'label':'X'}).label }}", "X"),
        ("{{ namespace({'label':'X'}, label='Y').label }}", "Y"),
        ("{{ {'a': 2} is sequence }}", "True"),
        ("{{ range(3) is sequence }}", "True"),
        ("{{ true is number }} {{ true is integer }}", "True False"),
        (
            "{% for x in missing %}{{ x }}{% else %}empty{% endfor %}",
            "empty",
        ),
    ],
)
def test_chat_collection_and_value_parity(source, expected):
    assert Template(source).render() == expected


@pytest.mark.parametrize("source_value", ["none", "3"])
def test_chat_loop_rejects_defined_noniterable_source(source_value):
    source = "{% for x in " + source_value + " %}{{ x }}{% else %}empty{% endfor %}"
    with pytest.raises(TypeError):
        Template(source).render()


@pytest.mark.parametrize(
    ("items", "error"),
    [("[['a']]", ValueError), ("[['a','b','c']]", ValueError), ("[3]", TypeError)],
)
def test_chat_loop_tuple_targets_require_matching_row_shape(items, error):
    source = "{% for a,b in " + items + " %}{{ a }}-{{ b }}{% endfor %}"
    with pytest.raises(error):
        Template(source).render()


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("{{ 1 ~ 2 + 'x' }}", "12x"),
        ("{{ 1 < 2 is odd }}", "False"),
        ("{{ 2 is odd|string }}", "False"),
        ("{{ 2|string is string }}", "True"),
        ("{{ 1 + 2 is odd }}", "1"),
        ("{{ 1 + true }} {{ 2 ** true }} {{ 'x' * true }}", "2 2 x"),
        ("{{ (1,2) }} {{ () }} {{ (1,2) + (3,) }}", "(1, 2) () (1, 2, 3)"),
        ("{{ [1,2] == (1,2) }}", "False"),
        ("{{ 'label' if false }}", ""),
        ("{{ ('label' if false)|default('fallback') }}", "fallback"),
        ("{{ 'label' if true }}", "label"),
        (
            "{% macro body() %}inner{% endmacro %}"
            "{% macro wrap() %}{{ caller() }}{% endmacro %}"
            "{{ wrap(caller=body) }}",
            "inner",
        ),
        (
            "{% macro body() %}inner{% endmacro %}"
            "{% macro wrap(a='default') %}{{ a }}:{{ caller() }}:{{ kwargs|length }}"
            "{% endmacro %}{{ wrap(caller=body, x=1) }}",
            "default:inner:1",
        ),
        (
            "{% macro wrap() %}{{ caller|default('none') }}{% endmacro %}{{ wrap() }}",
            "none",
        ),
        ('{{ "don\'t stop;réSUMÉ[ßword"|title }}', "Don't Stop;résumé[SSword"),
    ],
)
def test_chat_expression_reference_parity(source, expected):
    assert Template(source).render() == expected


def test_chat_tuple_context_preserves_type_when_assignments_copy_data():
    source = "{% set ns = namespace() %}{% set ns.name = 'hello' %}{{ pair }}"
    assert Template(source).render(pair=("a", "b")) == "('a', 'b')"


def test_chat_addition_evaluates_later_terms_only_after_earlier_additions():
    with pytest.raises(TemplateError, match="unsupported operands"):
        Template("{{ 'label' + 1 + raise_exception('late') }}").render()
    with pytest.raises(TemplateError, match="unsupported operands"):
        Template("{{ (1,2) + [3] }}").render()
    assert Template("{{ 'a' + 'b' + 'c' + label }}").render(label="d") == "abcd"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("\u00a0{% if true %}a{% endif %}", "a"),
        ("before\n\u2003{# comment #}after", "before\nafter"),
        ("before\u00a0{% if true %}a{% endif %}", "before\u00a0a"),
        ("\u00a0{%+ if true %}a{% endif %}", "\u00a0a"),
        ("\u00a0{{ 'a' }}", "\u00a0a"),
    ],
)
def test_chat_lstrip_blocks_uses_unicode_indentation(source, expected):
    assert Template(source).render() == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("{{ 'text'|replace(missing, '') }}", "text"),
        ("{{ 'room 21'|replace(21, 23) }}", "room 23"),
        ("{{ 'a a'|replace('a', 'b', none) }}", "b b"),
        ("{{ 'a a'|replace('a', missing, 1) }}", " a"),
    ],
)
def test_chat_replace_coerces_values_like_jinja(source, expected):
    assert Template(source).render() == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("{{ ['é','到'].0 }}", "é"),
        ("{{ [['é','到']].0.1 }}", "到"),
        ("{{ items.0.label }}", "é"),
        ("{{ {'0':'string key'}.0|default('none') }}", "none"),
        ("{{ range(5)[2] }} {{ range(5)[-2] }} {{ range(5).2 }}", "2 3 2"),
        ("{{ items|map(attribute='names.١')|join(',') }}", "Ω,Σ"),
        ("{{ items|map(attribute='names.0')|join(',') }}", "é,ί"),
        ("{{ [{'names':[1,2]},{'names':[1,5]}]|sum(attribute='names.١') }}", "7"),
        (
            "{{ [{'names':[1,2]},{'names':[0,5]}]"
            "|sort(attribute='names.٠')|map(attribute='names.١')|join }}",
            "52",
        ),
        ("{{ {'a':1}['items']()|list }}", "[('a', 1)]"),
        ("{{ {'items':'key'}['items'] }}", "key"),
        ("{{ '…é…'|trim('…') }} {{ '…θ…'|trim(chars='…') }}", "é θ"),
    ],
)
def test_chat_numeric_indices_and_unicode_filter_selectors(source, expected):
    items = [{"label": "é", "names": ["é", "Ω"]}, {"label": "θ", "names": ["ί", "Σ"]}]
    assert Template(source).render(items=items) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("{{ '<é>'|safe|upper|escape }}", "<É>"),
        ("{{ '<É>'|safe|lower|escape }}", "<é>"),
        ("{{ '<é>'|safe|capitalize|escape }}", "<é>"),
        ("{{ ' <é> '|safe|trim|escape }}", "<é>"),
        ("{{ '<é>'|safe|reverse|escape }}", ">é<"),
        ("{{ '<é>\\na'|safe|indent(2)|escape }}", "<é>\n  a"),
        ("{{ '<é>'|upper|escape }}", "&lt;É&gt;"),
    ],
)
def test_chat_text_filters_preserve_safe_input_when_jinja_does(source, expected):
    assert Template(source).render() == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("{{ ('<a>'|safe)[0]|e }}", "<"),
        ("{{ ('<a>'|safe)[1:]|e }}", "a>"),
        ("{{ ('<a>'|safe).0|e }}", "<"),
        ("{{ (('<i>'|safe) + '<b>')|e }}", "<i>&lt;b&gt;"),
        ("{{ ('<b>' + ('<i>'|safe))|e }}", "&lt;b&gt;<i>"),
        (
            "{{ ('<a>' + '<b>' + ('<i>'|safe) + '<c>')|e }}",
            "&lt;a&gt;&lt;b&gt;<i>&lt;c&gt;",
        ),
        ("{{ (('<i>'|safe) * 2)|e }}", "<i><i>"),
        ("{{ (2 * ('<i>'|safe))|e }}", "<i><i>"),
        ("{{ (('<i>'|safe) + ('<b>'|safe))|e }}", "<i><b>"),
        ("{{ (('<i>'|safe) ~ '<b>')|e }}", "&lt;i&gt;&lt;b&gt;"),
    ],
)
def test_chat_safe_text_operators(source, expected):
    assert Template(source).render() == expected


def test_chat_namespace_is_an_attribute_container():
    source = (
        "{% set ns = namespace(label='東京') %}"
        "{{ ns is mapping }}|{{ ns is iterable }}|{{ ns is sequence }}|{{ ns.label }}|"
        "{{ {} is mapping }}|{{ [] is iterable }}"
    )
    assert Template(source).render() == "False|False|False|東京|True|True"


@pytest.mark.parametrize(
    "expression",
    [
        "[1, none]|select('lt', 2)",
        "[1, none]|reject('ge', 2)",
        "[1, none]|map('abs')",
        "[1, [2]]|unique",
        "[{'n':1}, {'n':none}]|selectattr('n', 'lt', 2)|map(attribute='n')",
    ],
)
def test_chat_first_consumes_one_filtered_result(expression):
    assert Template("{{ " + expression + "|first }}").render() == "1"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("{{ true is sameas true }}", "True"),
        ("{{ true is sameas(true) }}", "True"),
        ("{{ 15 is divisibleby 3 }}", "True"),
        ("{{ 13 is divisibleby 3 + 2 }}", "2"),
        ("{{ 15 is divisibleby options.divisor and true }}", "True"),
        ("{{ none is not sameas options.divisor }}", "True"),
        ("{{ 1 is in [1, 2] }}", "True"),
    ],
)
def test_chat_tests_accept_unparenthesized_argument(source, expected):
    assert Template(source).render(options={"divisor": 3}) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("{{ (' <b> '|safe).strip()|e }}", "<b>"),
        ("{{ ('α<b>'|safe).lstrip('α')|e }}", "<b>"),
        ("{{ ('<b>α'|safe).rstrip('α')|e }}", "<b>"),
        ("{{ ('<İ>'|safe).lower()|e }}", "<i̇>"),
        ("{{ ('é <a>'|safe).upper()|e }}", "É <A>"),
        ("{{ ('é <a>'|safe).title()|e }}", "É <A>"),
        ("{{ ('é <a>'|safe).capitalize()|e }}", "É <a>"),
        ("{{ ('<i> <b>'|safe).split(maxsplit=1)|first|e }}", "<i>"),
        ("{{ ('<i>α<b>'|safe).rsplit(sep='α')|last|e }}", "<b>"),
        ("{{ ('<'|safe).join(['a','<b>'])|e }}", "a<&lt;b&gt;"),
        ("{{ ('<'|safe).join(['<i>'|safe,'é <b>'])|e }}", "<i><é &lt;b&gt;"),
        ("{{ ('<a>{name}'|safe).replace('{name}','<b>')|e }}", "<a>&lt;b&gt;"),
        ("{{ ('<a>xx'|safe).replace('x','<b>'|safe,1)|e }}", "<a><b>x"),
        ("{{ ('<a>'|e).replace('a', 'é &').upper()|e }}", "&LT;É &AMP;&GT;"),
        ("{{ ('<'|safe).join(['a','<b>'])|length }}", "11"),
        ("{{ ('<a>'|safe).find('a') }} {{ ('<a>'|safe).startswith('<') }}", "1 True"),
        ("{{ ('<a>'|safe)|replace('a','<b>')|e }}", "&lt;&lt;b&gt;&gt;"),
        ("{{ ['a','<b>']|join('<'|safe)|e }}", "a&lt;&lt;b&gt;"),
    ],
)
def test_chat_safe_text_methods(source, expected):
    assert Template(source).render() == expected


# DeepSeek V4.1 Flash (1017 and 1214) builds tool schemas with
# `dict(schema.d, **{k: v})`; the parser used to reject the `**`.
_KWARGS_UNPACK_TEMPLATE = (
    "{%- set schema = namespace(d={}) -%}"
    '{%- for k, v in fn.items() if k != "namespace" -%}'
    "{%- set schema.d = dict(schema.d, **{k: v}) -%}"
    "{%- endfor -%}"
    "{{ schema.d|tojson }}"
)


@pytest.mark.parametrize(
    ("source", "context"),
    [
        (_KWARGS_UNPACK_TEMPLATE, {"fn": {"name": "f", "namespace": "x", "type": "t"}}),
        ("{{ dict(**{'a': 1})|tojson }}", {}),
        ("{{ dict(a=1, **m)|dictsort }}", {"m": {"b": 2}}),
        ("{{ dict(**m,)|dictsort }}", {"m": {"b": 2}}),
        ("{{ dict(**{})|length }}", {}),
        (
            "{% macro f(a, b=2) %}{{ a }}-{{ b }}{% endmacro %}{{ f(**m) }}",
            {"m": {"a": 1}},
        ),
        (
            "{% macro f(a) %}{{ a }}:{{ kwargs.x }}{% endmacro %}{{ f(**m) }}",
            {"m": {"a": 1, "x": 3}},
        ),
        ("{{ 'a-b'.split(**m) }}", {"m": {"sep": "-"}}),
    ],
)
def test_call_keyword_unpacking_matches_jinja(source, context):
    jinja2 = pytest.importorskip("jinja2")
    reference = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"]).from_string(
        source
    )
    assert Template(source).render(context) == reference.render(**context)


@pytest.mark.parametrize(
    ("source", "context"),
    [
        ("{{ dict(a=1, **m) }}", {"m": {"a": 2}}),
        ("{{ dict(**m) }}", {"m": ["a"]}),
        ("{{ dict(**m) }}", {"m": "ab"}),
        ("{{ dict(**m) }}", {}),
        ("{% set ns = namespace(a=1) %}{{ dict(**ns) }}", {}),
    ],
)
def test_call_keyword_unpacking_rejects_invalid_operands(source, context):
    with pytest.raises((TypeError, TemplateError)):
        Template(source).render(context)


def test_call_keyword_unpacking_rejects_non_string_keys():
    with pytest.raises(TypeError):
        Template("{{ dict(**{1: 2}) }}").render({})


@pytest.mark.parametrize(
    "source",
    [
        "{{ dict(**a, b=1) }}",
        "{{ dict(**a, c) }}",
        "{{ dict(**a, **b) }}",
        "{{ x|default(**m) }}",
        "{{ x is divisibleby(**m) }}",
    ],
)
def test_keyword_unpacking_outside_a_trailing_call_argument_is_unsupported(source):
    with pytest.raises(Unsupported):
        Template(source)


def test_keyword_unpacking_cannot_call_context_values():
    # Unpacking only supplies arguments; the call target rules are unchanged.
    with pytest.raises(TemplateError, match="`f`, which is not callable"):
        Template("{{ f(**m) }}").render({"f": {"x": 1}, "m": {"a": 1}})


def test_keyword_unpacking_operand_is_visible_to_ast_walkers():
    from tokenicer.chat_template import parse

    def nodes(node):
        pending = [node]
        while pending:
            current = pending.pop()
            if isinstance(current, list):
                pending.extend(current)
            elif isinstance(current, tuple):
                yield current
                pending.extend(
                    child for child in current[1:] if isinstance(child, (tuple, list))
                )

    # A walker that follows only tuple and list children (as checkpoint
    # security scanners do) must still reach strings inside the operand.
    tree = parse("{{ dict(**{'k': 'hidden payload'}) }}")
    assert any(node == ("const", "hidden payload") for node in nodes(tree))


@pytest.mark.parametrize(
    ("source", "reason", "line", "column"),
    [
        ("ok\n{{ x|nope }}", "unsupported filter 'nope'", 2, 6),
        ("{% if x %}\n  {{ a ** }}\n{% endif %}", "unexpected token", 2, 11),
        ("{{ 'abc }}", "unterminated string", 1, 11),
        ("a\r\nb {{ x ? }}", "unexpected character '?'", 2, 8),
        ("{% if x %}never closed", "expected", 1, 23),
    ],
)
def test_unsupported_reports_reason_and_location(source, reason, line, column):
    with pytest.raises(Unsupported) as caught:
        Template(source)
    error = caught.value
    assert reason in error.reason
    assert (error.line, error.column) == (line, column)
    message = str(error)
    assert f"(line {line}, column {column})" in message
    assert error.source_line in message
    # The caret sits under the reported column.
    caret = message.splitlines()[-1]
    assert caret.index("^") - 2 == column - 1


def test_unsupported_without_a_template_keeps_its_plain_message():
    assert str(Unsupported("plain reason")) == "plain reason"


def test_not_callable_error_names_the_target_and_the_rule():
    with pytest.raises(TemplateError) as caught:
        Template("{{ messages[0].content() }}").render(
            {"messages": [{"content": "hi"}]}
        )
    message = str(caught.value)
    assert "`messages[0].content`" in message
    assert "raise_exception" in message and "macros" in message
