# Chat-template engine

`tokenicer.chat_template` renders the Jinja2-syntax chat templates that model
checkpoints ship in `tokenizer_config.json`. It is not a general Jinja2
implementation; it covers the subset the chat templates of gptqmodel's model
families actually use, and raises `Unsupported` for anything else so the
caller can fall back.

## Why it exists

Chat templates are untrusted input: they arrive inside a model repository and
run before the model does. A full Jinja2 environment is a large dependency
(~14k lines) that exposes a broad attribute surface. This engine is a small,
auditable renderer with a hard boundary:

- No `eval` or `exec`. The template compiles to closures over the parsed tree.
- Attribute access is limited to mapping keys, the `loop` object, and a
  whitelist of string and dict methods.
- A call may only target an engine builtin (`namespace`, `range`, `dict`,
  `list`, `raise_exception`, `strftime_now`), a bound whitelisted method, or a
  template macro. A callable supplied in the context is never invoked.
- The context must be JSON-like data. The top level is checked on entry and
  nested values are checked as they are accessed, so a non-JSON object can
  never be rendered or have a method invoked. Rendering one raises
  `TypeError`; indexing one yields undefined.

## Supported subset

| Construct | Notes |
| --- | --- |
| `{{ expr }}` | names, attributes, items, slices, calls, literals. A call may end with one `**mapping` argument, as in `dict(d, **{k: v})`. |
| `{% if %} / {% elif %} / {% else %}` | |
| `{% for %}` | tuple targets, `{% else %}`, filtered form, `break`/`continue`. An undefined source is empty. Defined noniterable values raise `TypeError`. Tuple targets require a value for each name. |
| `{% set %}` | plain names and `namespace` attributes |
| `{% macro %}` | positional and keyword arguments, defaults, lexical scope, and the implicit `caller` keyword |
| `{% generation %}` | renders its body |
| `{# comment #}` | |
| whitespace control | opening `+` and `-`, closing `-`, closing `+` for blocks and comments, `trim_blocks`, `lstrip_blocks` |

Quoted strings support Jinja escape sequences, including hexadecimal, octal,
and Unicode character escapes. Adjacent string literals concatenate with no
separator, as in Jinja2, including inside call arguments, filters, and
conditions. With `lstrip_blocks`, leading Unicode whitespace before a block or
comment is indentation. The opening `+` modifier preserves it.

Operators: `or`, `and`, `not`, comparisons, `in` / `not in`, `is` tests, `~`,
`+ - * / // % **`, conditional expressions. A conditional without `else`
returns undefined when its condition is false. Tuple literals preserve their
type for rendering, comparison, and concatenation. Numeric dotted access
such as `messages.0.content` selects the same item as an integer bracket
index. Missing bracket keys can use the same attribute whitelist as dot
access. Tests and filters bind
before binary operators, and `~` binds between addition and multiplication.
Boolean values work as integer operands in arithmetic and sequence repetition.

Filters: `tojson`, `default`, `trim`, `length`, `string`, `safe`, `upper`,
`lower`, `title`, `capitalize`, `replace`, `join`, `first`, `last`, `list`,
`int`, `float`, `abs`, `round`, `sum`, `min`, `max`, `reverse`, `sort`,
`unique`, `items`, `dictsort`, `indent`, `selectattr`, `rejectattr`, `select`,
`reject`, `map`.

`dictsort` sorts case-insensitively by default and accepts `case_sensitive`,
`by` (`"key"` or `"value"`), and `reverse`.

`round` accepts `precision` and `method` (`common`, `ceil`, or `floor`).
`sum` accepts an `attribute` and a `start` value. `min` and `max` accept
`case_sensitive` and `attribute`, and return undefined for empty input.
`namespace` accepts a mapping followed by keyword overrides.
`replace` converts both replacement arguments to text, including an empty
string for undefined values. A replacement count of `none` is unlimited.
`trim` accepts an optional `chars` argument. The `trim`, `upper`,
`lower`, `capitalize`, string `reverse`, and `indent` filters preserve
safe text. Indexing, slicing, and repetition also preserve the marker.
Addition escapes an ordinary string operand when the other operand is safe.
`strip`, `lstrip`, `rstrip`, `split`, `rsplit`, `upper`, `lower`, `title`,
and `capitalize` methods also preserve safe text. Calling `join` or
`replace` on safe text escapes the ordinary strings added by the method.
Dotted filter selectors interpret Unicode decimal components as numeric
indices. Selection, rejection, mapping, and uniqueness filters yield
items on demand. Use `list` to collect all their results.

Tests: `defined`, `undefined`, `none`, `string`, `number`, `integer`, `float`,
`boolean`, `mapping`, `sequence`, `iterable`, `callable`, `true`, `false`,
`divisibleby`, `sameas`, `in`, `eq`, `ne`, `lt`, `le`, `gt`, `ge`, `lower`,
`upper`, `odd`, `even`. Tests with an argument accept both forms, such as
`a is sameas b` and `a is sameas(b)`. The `mapping` and `iterable` tests
classify JSON objects independently of template-created namespaces.

## Accuracy

The engine is validated against Jinja2 configured the way chat templates are
rendered in production (`trim_blocks=True`, `lstrip_blocks=True`, the
`generation` tag, `namespace()`, `raise_exception`, `tojson`).

On a local corpus of 116 distinct chat templates covering 259 checkpoints, 115
render byte-for-byte identically to Jinja2. The remaining template is a
one-line `{% include 'chat_template.jinja' %}` stub that Jinja2 cannot render
either without a loader.

`tests/test_chat_template_corpus.py` runs that comparison when a model
directory is present; `tests/test_chat_template_engine.py` pins one golden
case per construct so CI covers the subset without the corpus.

## Performance

Compilation (parsing) is roughly 10x faster than Jinja2 even with Jinja2's
compiled optimizer: the parser is a direct recursive-descent pass, while
Jinja2 builds and compiles a Python module. Rendering is faster than Jinja2 on
the full corpus (about 1.4x aggregate), because the engine specializes the hot
paths (constant keys, constant comparisons, `and`/`or`, `is defined`, and
left-associative string concatenation) instead of dispatching every node
through a generic operator table.

The engine never uses `eval` or `exec`, so a template cannot become Python
code. That is why compilation is cheap: there is no code-generation step.

```bash
python benchmarks/chat_template.py /path/to/model/dir
```

## Unsupported templates

`compile_chat_template` raises `Unsupported` when a template uses a construct
outside the subset. There is no Jinja2 fallback: Jinja2 is not a dependency of
Tokenicer.

`tojson` leaves Unicode characters unescaped unless the template passes
`ensure_ascii=True`. It accepts this keyword alongside indentation, separators,
and key sorting.

The chat benchmark and Jinja corpus test prefer a checkpoint’s standalone `chat_template.jinja` over an inline template in `tokenizer_config.json`. The corpus comparison uses Jinja2 as a test dependency.

An explicit compiler passed to `render_chat` or `encode_chat` can decline a
template by raising `Unsupported`. The helper then uses the tokenizer's own
formatter. Explicit compilers for local checkpoints receive the same
conversation shape, special tokens, and default `tools` and `documents`
values as the checkpoint formatter. External formatters with a `tokenize`
parameter or variadic keyword arguments receive `tokenize=False`. A
non-text compiler result selects the tokenizer formatter, which must
return prompt text. External encoders receive `add_special_tokens` when
declared or accepted through variadic keywords. An explicitly declared
`special_tokens` parameter takes precedence.

The explicit compiler cache retains successful compiled templates by callable
identity. A declined compilation can be retried on a later request. For
standalone template files up to 64 KiB, the source cache keeps at most 16
versions keyed by file metadata. Larger UTF-8 files already exceed the explicit
compiler's 16,384-character limit, so they go directly to the checkpoint
formatter. Replacing a file invalidates the source on the next render.

## Rejection reasons

A rejected template always says why. `Unsupported` carries `reason`, the
1-based `line` and `column` of the offending construct, and that
`source_line`. Its message shows all three with a caret under the column:

```text
unsupported filter 'shout' (line 2, column 16)
    {{ m.content|shout }}
                 ^
```

`line`, `column`, and `source_line` are `None` for an `Unsupported` raised
outside parsing. A render-time `TemplateError` for a call names the rejected
target and the rule: only the builtins, whitelisted string and mapping
methods, and template macros can be called.

## Keyword unpacking

`f(a, k=v, **mapping)` follows Jinja and Python. The `**` argument must be
last and appear once. It is rejected in filters and tests. At render time the
operand must be a JSON object (a template `namespace` is rejected), every key
must be a string, and a key that repeats an explicit keyword raises
`TypeError`. Unpacking only supplies arguments: the call-target rules are
unchanged, so it cannot call anything an explicit keyword could not.

In the AST a call is `("call", target, args, kwargs, unpack)`, where `unpack`
is a list of the `**` operand expressions. Keeping them in a list means a
static checker that walks tuple and list children reaches every string inside
the operand.
