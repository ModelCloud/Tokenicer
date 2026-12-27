# SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
# SPDX-License-Identifier: Apache-2.0
"""A dependency-free renderer for the Jinja2 subset chat templates use.

This is not a general Jinja2 implementation.  It supports the constructs that
the chat templates of gptqmodel's model families use: ``{{ }}`` expressions,
``{% if %}``, ``{% for %}`` (including the filtered form), ``{% set %}``,
``{% macro %}``, ``{% generation %}``, ``namespace()``, the ``loop`` object,
slicing, conditional expressions, and a fixed set of filters and tests.

Anything outside that set raises :class:`Unsupported` so the caller can fall
back to a full Jinja2 environment.  Attribute access is restricted to mapping
keys, the ``loop`` object, and a whitelist of string and dict methods, so a
template cannot reach arbitrary Python.
"""

from __future__ import annotations

import json
from datetime import datetime
from html import escape as html_escape
from math import ceil, floor
from weakref import WeakSet


class Unsupported(Exception):
    """The template uses a construct outside the supported subset.

    ``reason`` says what was rejected. When the error comes from parsing a
    template, ``line`` and ``column`` (1-based) and ``source_line`` locate
    the offending construct; they are ``None`` otherwise.
    """

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason
        self.line = None
        self.column = None
        self.source_line = None

    def _locate(self, source, offset):
        if self.line is None:
            offset = max(0, min(offset, len(source)))
            self.line = source.count("\n", 0, offset) + 1
            line_start = source.rfind("\n", 0, offset) + 1
            line_end = source.find("\n", offset)
            self.column = offset - line_start + 1
            self.source_line = source[
                line_start : line_end if line_end >= 0 else len(source)
            ]
        return self

    def __str__(self):
        if self.line is None:
            return self.reason
        excerpt = self.source_line
        column = self.column
        if len(excerpt) > 160:
            # Keep long template lines readable around the error column.
            begin = max(0, column - 81)
            excerpt = excerpt[begin : begin + 160]
            column -= begin
        return (
            f"{self.reason} (line {self.line}, column {self.column})\n"
            f"  {excerpt}\n  {' ' * (column - 1)}^"
        )


class TemplateError(Exception):
    """Rendering failed (``raise_exception``, bad operand, ...)."""


class _Undefined:
    __slots__ = ()

    def __bool__(self):
        return False

    def __iter__(self):
        return iter(())

    def __repr__(self):
        return "Undefined"


UNDEFINED = _Undefined()


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


class _Loop:
    """The ``loop`` object exposed inside a ``{% for %}`` body."""

    __slots__ = ("depth", "index0", "items", "length")

    def __init__(self, items, depth=1):
        self.items = items
        self.index0 = 0
        self.length = len(items)
        self.depth = depth

    def get(self, name):
        index0 = self.index0
        if name == "index0":
            return index0
        if name == "index":
            return index0 + 1
        if name == "revindex0":
            return self.length - index0 - 1
        if name == "revindex":
            return self.length - index0
        if name == "first":
            return index0 == 0
        if name == "last":
            return index0 == self.length - 1
        if name == "length":
            return self.length
        if name == "depth":
            return self.depth
        if name == "depth0":
            return self.depth - 1
        if name == "previtem":
            return self.items[index0 - 1] if index0 > 0 else UNDEFINED
        if name == "nextitem":
            if index0 + 1 < self.length:
                return self.items[index0 + 1]
            return UNDEFINED
        return UNDEFINED


_MACRO_DEFINITIONS = object()


class _Macro:
    __slots__ = (
        "__weakref__",
        "body",
        "captures",
        "defaults",
        "name",
        "params",
        "scope",
    )

    def __init__(self, name, params, defaults, body, captures, scope):
        self.name = name
        self.params = params
        self.defaults = defaults
        self.body = body
        self.captures = captures
        self.scope = scope

    def invoke(self, args, kwargs):
        frame = dict(self.scope)
        extra_args = tuple(args[len(self.params) :])
        if extra_args and "varargs" not in self.captures:
            raise TypeError(
                f"macro {self.name!r} takes no more than {len(self.params)} arguments"
            )
        extra_kwargs = dict(kwargs)
        for param in self.params[len(args) :]:
            extra_kwargs.pop(param, None)
        if "caller" in self.captures:
            frame["caller"] = extra_kwargs.pop("caller", UNDEFINED)
        if extra_kwargs and "kwargs" not in self.captures:
            raise TypeError(
                f"macro {self.name!r} received unexpected keyword arguments"
            )
        pending_defaults = []
        for index, param in enumerate(self.params):
            if index < len(args):
                frame[param] = args[index]
            elif param in kwargs:
                frame[param] = kwargs[param]
            else:
                frame[param] = UNDEFINED
                default = self.defaults[index]
                if default is not None:
                    pending_defaults.append((param, default))
        if "varargs" in self.captures:
            frame["varargs"] = extra_args
        if "kwargs" in self.captures:
            frame["kwargs"] = extra_kwargs
        for param, default in pending_defaults:
            frame[param] = default(frame)
        out = []
        _run_block(self.body, frame, out)
        return "".join(out)

    def __call__(self, *args, **kwargs):
        return self.invoke(args, kwargs)


class _BoundMethod:
    __slots__ = ("name", "obj")

    def __init__(self, obj, name):
        self.obj = obj
        self.name = name

    def __call__(self, *args, **kwargs):
        obj, name = self.obj, self.name
        if type(obj) is not _SafeText:
            return getattr(obj, name)(*args, **kwargs)
        if name == "join":
            return obj._join_escaped(*args, **kwargs)
        if name == "replace":
            return obj._replace_escaped(*args, **kwargs)
        result = getattr(obj, name)(*args, **kwargs)
        if name in ("split", "rsplit"):
            return [_SafeText(item) for item in result]
        if name in (
            "strip",
            "lstrip",
            "rstrip",
            "lower",
            "upper",
            "title",
            "capitalize",
        ):
            return _SafeText(result)
        return result


class _Namespace(dict):
    """Internal template state with attribute names owned by the template."""

    def __bool__(self):
        return True


class _SafeText(str):
    """Internal text already marked safe or escaped by a filter."""

    def __getitem__(self, key):
        return _SafeText(super().__getitem__(key))

    def _join_escaped(self, items, /):
        return _SafeText(str.join(self, map(_filter_escape, items)))

    def _replace_escaped(self, old, new, count=-1, /):
        return _SafeText(str.replace(self, old, _filter_escape(new), count))


_STRING_METHODS = frozenset(
    {
        "strip",
        "lstrip",
        "rstrip",
        "startswith",
        "endswith",
        "split",
        "rsplit",
        "replace",
        "lower",
        "upper",
        "title",
        "capitalize",
        "join",
        "find",
        "count",
        "format",
    }
)
_MAPPING_METHODS = frozenset({"items", "keys", "values", "get"})
_SEQUENCE_METHODS = frozenset({"index", "count"})


def _to_text(value):
    if value is UNDEFINED:
        return ""
    kind = type(value)
    if kind in (str, _SafeText):
        return value
    if value is None or kind in (bool, int, float):
        return str(value)
    if kind in (list, tuple, dict):
        _check_json(value)
        return str(value)
    raise TypeError("Tokenicer chat templates accept only JSON-like data")


def _check_json(value):
    """Raise ``TypeError`` if ``value`` contains a non-JSON object."""
    stack = [value]
    while stack:
        current = stack.pop()
        kind = type(current)
        if current is None or kind in (str, _SafeText, bool, int, float):
            continue
        if kind in (list, tuple):
            stack.extend(current)
            continue
        if kind is dict:
            for key, item in current.items():
                if type(key) is not str:
                    raise TypeError(
                        "Tokenicer chat templates accept only JSON-like data"
                    )
                stack.append(item)
            continue
        raise TypeError("Tokenicer chat templates accept only JSON-like data")


def _truthy(value):
    if value is UNDEFINED:
        return False
    return bool(value)


def _get_attr(obj, name):
    if obj is UNDEFINED:
        return UNDEFINED
    if isinstance(obj, _Loop):
        return obj.get(name)
    if type(obj) is _Namespace:
        return obj.get(name, UNDEFINED)
    if isinstance(obj, dict):
        if name in _MAPPING_METHODS:
            return _BoundMethod(obj, name)
        return obj.get(name, UNDEFINED)
    if isinstance(obj, str):
        if name in _STRING_METHODS:
            return _BoundMethod(obj, name)
        return UNDEFINED
    if isinstance(obj, (list, tuple)):
        if name in _SEQUENCE_METHODS:
            return _BoundMethod(obj, name)
        return UNDEFINED
    return UNDEFINED


def _get_item(obj, key):
    if obj is UNDEFINED:
        return UNDEFINED
    kind = type(obj)
    if kind is _Loop and type(key) in (str, _SafeText):
        return obj.get(key)
    if kind not in (dict, _Namespace, list, tuple, str, _SafeText, range):
        return UNDEFINED
    try:
        return obj[key]
    except (KeyError, IndexError, TypeError):
        if type(key) in (str, _SafeText):
            return _get_attr(obj, key)
        return UNDEFINED


_OPS = (
    "==",
    "!=",
    "<=",
    ">=",
    "//",
    "**",
    "=",
    "<",
    ">",
    "+",
    "-",
    "*",
    "/",
    "%",
    "~",
    "|",
    ".",
    ",",
    ":",
    "(",
    ")",
    "[",
    "]",
    "{",
    "}",
)


def _lex(source):
    source = source.replace("\r\n", "\n").replace("\r", "\n").removesuffix("\n")
    pos = 0
    try:
        tokens = []
        offsets = []  # source offset of each token, for error locations
        pos = 0
        mark = 0
        size = len(source)
        strip_next = False
        while pos < size:
            start = pos
            while pos < size:
                if source[pos] == "{" and pos + 1 < size and source[pos + 1] in "{%#":
                    break
                pos += 1
            end = pos
            block_tag = pos + 1 < size and source[pos + 1] in "%#"
            opening_modifier = source[pos + 2 : pos + 3]
            if strip_next:
                while start < end and source[start].isspace():
                    start += 1
                strip_next = False
            if opening_modifier == "-":
                while end > start and source[end - 1].isspace():
                    end -= 1
            elif block_tag and opening_modifier != "+":
                scan = end
                while (
                    scan > start
                    and source[scan - 1] != "\n"
                    and source[scan - 1].isspace()
                ):
                    scan -= 1
                if scan > start:
                    # ``lstrip_blocks`` removes indentation after a newline.
                    if source[scan - 1] == "\n":
                        end = scan
                elif start == 0 or source[start - 1] == "\n":
                    # The whole text run is spaces/tabs and it starts a line.
                    end = scan
            if end > start:
                mark = start
                tokens.append(("text", source[start:end]))
                offsets.append(mark)
            if pos >= size:
                break
            kind = source[pos + 1]
            mark = pos
            pos += 2
            if opening_modifier in ("-", "+"):
                pos += 1
            if kind == "#":
                close = source.find("#}", pos)
                if close < 0:
                    raise Unsupported("unterminated comment")
                modifier = source[close - 1] if close > pos else ""
                pos = close + 2
                if modifier == "-":
                    strip_next = True
                elif modifier != "+" and source.startswith("\n", pos):
                    pos += 1
                continue
            tokens.append(("vopen",) if kind == "{" else ("bopen",))
            offsets.append(mark)
            depth = 0
            while True:
                while pos < size and source[pos].isspace():
                    pos += 1
                mark = pos
                if pos >= size:
                    raise Unsupported("unterminated tag")
                if depth == 0 and source.startswith("-}}", pos):
                    tokens.append(("vclose",))
                    offsets.append(mark)
                    pos += 3
                    strip_next = True
                    break
                if depth == 0 and source.startswith(("-%}", "+%}"), pos):
                    tokens.append(("bclose",))
                    offsets.append(mark)
                    strip_next = source[pos] == "-"
                    pos += 3
                    break
                if depth == 0 and source.startswith("}}", pos):
                    tokens.append(("vclose",))
                    offsets.append(mark)
                    pos += 2
                    break
                if depth == 0 and source.startswith("%}", pos):
                    tokens.append(("bclose",))
                    offsets.append(mark)
                    pos += 2
                    if source.startswith("\r\n", pos):
                        pos += 2
                    elif source.startswith("\n", pos):
                        pos += 1
                    break
                char = source[pos]
                if char in "'\"":
                    quote = char
                    pos += 1
                    begin = pos
                    while pos < size and source[pos] != quote:
                        pos += 2 if source[pos] == "\\" else 1
                    if pos >= size:
                        raise Unsupported("unterminated string")
                    literal = source[begin:pos]
                    pos += 1
                    if "\\" in literal:
                        try:
                            literal = literal.encode(
                                "ascii", "backslashreplace"
                            ).decode("unicode-escape")
                        except UnicodeError as error:
                            raise Unsupported("invalid string escape") from error
                    tokens.append(("str", literal))
                    offsets.append(mark)
                    continue
                if char.isdigit():
                    begin = pos
                    dotted_index = tokens[-1] == ("op", ".")
                    while pos < size and source[pos].isdigit():
                        pos += 1
                    if dotted_index and not source[begin:pos].isascii():
                        raise Unsupported("expected ASCII digits for a dotted index")
                    is_float = (
                        not dotted_index
                        and pos + 1 < size
                        and source[pos] == "."
                        and source[pos + 1].isdigit()
                    )
                    if is_float:
                        pos += 1
                        while pos < size and source[pos].isdigit():
                            pos += 1
                        tokens.append(("float", float(source[begin:pos])))
                        offsets.append(mark)
                    else:
                        tokens.append(("int", int(source[begin:pos])))
                        offsets.append(mark)
                    continue
                if char.isalpha() or char == "_":
                    begin = pos
                    while pos < size and (source[pos].isalnum() or source[pos] == "_"):
                        pos += 1
                    tokens.append(("name", source[begin:pos]))
                    offsets.append(mark)
                    continue
                matched = False
                for op in _OPS:
                    if source.startswith(op, pos):
                        tokens.append(("op", op))
                        offsets.append(mark)
                        pos += len(op)
                        if op == "{":
                            depth += 1
                        elif op == "}":
                            depth -= 1
                        matched = True
                        break
                if not matched:
                    raise Unsupported(f"unexpected character {char!r}")
        mark = pos
        tokens.append(("eof",))
        offsets.append(mark)
        return tokens, offsets
    except Unsupported as error:
        raise error._locate(source, pos)


_PREC = {
    "or": 1,
    "and": 2,
    "==": 4,
    "!=": 4,
    "<": 4,
    ">": 4,
    "<=": 4,
    ">=": 4,
    "in": 4,
    "not in": 4,
    "+": 5,
    "-": 5,
    "~": 6,
    "*": 7,
    "/": 7,
    "//": 7,
    "%": 7,
    "**": 8,
}

_CONSTANTS = {"true": True, "True": True, "false": False, "False": False}


_COMPARISONS = frozenset(("==", "!=", "<", "<=", ">", ">=", "in", "not in"))


class _Parser:
    def __init__(self, tokens, offsets=None):
        self.tokens = tokens
        self.offsets = offsets or [0] * len(tokens)
        self.pos = 0
        self.no_conditional = False

    def peek(self, offset=0):
        index = self.pos + offset
        if index >= len(self.tokens):
            index = len(self.tokens) - 1
        return self.tokens[index]

    def accept(self, kind, value=None):
        token = self.peek()
        if token[0] != kind:
            return False
        if value is not None and token[1] != value:
            return False
        self.pos += 1
        return True

    def expect(self, kind, value=None):
        if not self.accept(kind, value):
            raise Unsupported(f"expected {value or kind}, got {self.peek()!r}")

    def expression(self):
        node = self.binary(0)
        if not self.no_conditional and self.accept("name", "if"):
            condition = self.binary(0)
            otherwise = (
                self.expression()
                if self.accept("name", "else")
                else ("const", UNDEFINED)
            )
            return ("cond", condition, node, otherwise)
        return node

    def operator(self):
        token = self.peek()
        if token[0] == "op" and token[1] in _PREC:
            return token[1]
        if token[0] == "name":
            if token[1] in ("or", "and", "in"):
                return token[1]
            if token[1] == "not" and self.peek(1) == ("name", "in"):
                return "not in"
        return None

    def binary(self, min_prec):
        if self.peek() == ("name", "not"):
            self.pos += 1
            left = ("not", self.binary(3))
        else:
            left = self.unary()
        while True:
            op = self.operator()
            if op is None:
                break
            prec = _PREC[op]
            if prec < min_prec:
                break
            self.pos += 2 if op == "not in" else 1
            right = self.binary(prec + 1)
            if op in _COMPARISONS and self.operator() in _COMPARISONS:
                comparisons = [(op, right)]
                while (next_op := self.operator()) in _COMPARISONS:
                    self.pos += 2 if next_op == "not in" else 1
                    comparisons.append((next_op, self.binary(prec + 1)))
                left = ("compare_chain", left, comparisons)
            else:
                left = ("bin", op, left, right)
        return left

    def unary(self, with_filters=True):
        token = self.peek()
        if token[0] == "op" and token[1] in ("-", "+"):
            self.pos += 1
            node = ("un", token[1], self.unary(with_filters=False))
        else:
            node = self.postfix()
        return self.filtered(node) if with_filters else node

    def filtered(self, node):
        while True:
            if self.accept("name", "is"):
                negated = self.accept("name", "not")
                name = self.peek()
                if name[0] != "name":
                    raise Unsupported("expected test name after 'is'")
                if name[1] not in _TESTS:
                    raise Unsupported(f"unsupported test {name[1]!r}")
                self.pos += 1
                args = []
                argument = self.peek()
                if argument == ("op", "("):
                    args, _ = self.arguments()
                elif name[1] in _TESTS_WITH_ARGUMENT and (
                    argument[0] in ("str", "int", "float")
                    or argument in (("op", "["), ("op", "{"))
                    or (
                        argument[0] == "name"
                        and argument[1] not in ("and", "or", "not", "if", "else", "is")
                    )
                ):
                    args.append(self.postfix())
                node = ("test", node, name[1], args, negated)
                continue
            if not self.accept("op", "|"):
                return node
            token = self.peek()
            if token[0] != "name":
                raise Unsupported("expected filter name")
            if token[1] not in _FILTERS:
                raise Unsupported(f"unsupported filter {token[1]!r}")
            self.pos += 1
            args = []
            kwargs = {}
            if self.peek() == ("op", "("):
                args, kwargs = self.arguments()
            node = ("filter", node, token[1], args, kwargs)

    def postfix(self):
        node = self.primary()
        while True:
            if self.accept("op", "."):
                token = self.peek()
                if token[0] == "name":
                    node = ("attr", node, token[1])
                elif token[0] == "int":
                    node = ("item", node, ("const", token[1]))
                else:
                    raise Unsupported("expected attribute name or integer index")
                self.pos += 1
                continue
            if self.accept("op", "["):
                node = self.subscript(node)
                continue
            if self.peek() == ("op", "("):
                unpack = []
                args, kwargs = self.arguments(unpack=unpack)
                # The `**` operands stay in a list so AST walkers that visit
                # tuple and list children still inspect them.
                node = ("call", node, args, kwargs, unpack)
                continue
            return node

    def subscript(self, node):
        first = None
        if self.peek() != ("op", ":"):
            first = self.expression()
        if self.accept("op", "]"):
            return ("item", node, first)
        self.expect("op", ":")
        stop = None
        if self.peek() != ("op", ":") and self.peek() != ("op", "]"):
            stop = self.expression()
        step = None
        if self.accept("op", ":") and self.peek() != ("op", "]"):
            step = self.expression()
        self.expect("op", "]")
        return ("slice", node, first, stop, step)

    def primary(self):
        token = self.peek()
        if token[0] == "name":
            self.pos += 1
            if token[1] in _CONSTANTS:
                return ("const", _CONSTANTS[token[1]])
            if token[1] in ("none", "None"):
                return ("const", None)
            return ("name", token[1])
        if token[0] == "str":
            parts = []
            while self.peek()[0] == "str":
                parts.append(self.peek()[1])
                self.pos += 1
            return ("const", "".join(parts))
        if token[0] == "int":
            self.pos += 1
            return ("const", token[1])
        if token[0] == "float":
            self.pos += 1
            return ("const", token[1])
        if self.accept("op", "("):
            if self.accept("op", ")"):
                return ("tuple", [])
            first = self.expression()
            if self.accept("op", ","):
                items = [first]
                if not self.accept("op", ")"):
                    while True:
                        items.append(self.expression())
                        if self.accept("op", ","):
                            if self.accept("op", ")"):
                                break
                            continue
                        self.expect("op", ")")
                        break
                return ("tuple", items)
            self.expect("op", ")")
            return first
        if self.accept("op", "["):
            items = []
            if not self.accept("op", "]"):
                while True:
                    items.append(self.expression())
                    if self.accept("op", ","):
                        if self.accept("op", "]"):
                            break
                        continue
                    self.expect("op", "]")
                    break
            return ("list", items)
        if self.accept("op", "{"):
            pairs = []
            if not self.accept("op", "}"):
                while True:
                    key = self.expression()
                    self.expect("op", ":")
                    pairs.append((key, self.expression()))
                    if self.accept("op", ","):
                        if self.accept("op", "}"):
                            break
                        continue
                    self.expect("op", "}")
                    break
            return ("dict", pairs)
        raise Unsupported(f"unexpected token {token!r}")

    def arguments(self, unpack=None):
        """Parse a parenthesized argument list.

        A call passes ``unpack`` to accept one trailing ``**mapping``
        argument, as Jinja does; the operand is appended to that list.
        Filters and tests leave it ``None`` and keep rejecting ``**``.
        """
        self.expect("op", "(")
        args = []
        kwargs = {}
        if self.accept("op", ")"):
            return args, kwargs
        while True:
            token = self.peek()
            if token == ("op", "**"):
                if unpack is None:
                    raise Unsupported("keyword unpacking is only supported in calls")
                self.pos += 1
                unpack.append(self.expression())
                self.accept("op", ",")
                self.expect("op", ")")
                return args, kwargs
            if (
                token[0] == "name"
                and self.peek(1)[0] == "op"
                and self.peek(1)[1] == "="
            ):
                self.pos += 2
                kwargs[token[1]] = self.expression()
            else:
                args.append(self.expression())
            if self.accept("op", ","):
                if self.accept("op", ")"):
                    return args, kwargs
                continue
            self.expect("op", ")")
            return args, kwargs

    def block(self, stop):
        nodes = []
        while True:
            token = self.peek()
            if token[0] == "eof":
                if stop:
                    raise Unsupported(f"unexpected end of template, expected {stop}")
                return nodes
            if token[0] == "text":
                self.pos += 1
                nodes.append(("text", token[1]))
                continue
            if token[0] == "vopen":
                self.pos += 1
                value = self.expression()
                self.expect("vclose")
                nodes.append(("out", value))
                continue
            if token[0] == "bopen":
                name = self.peek(1)
                if name[0] != "name":
                    raise Unsupported("expected block name")
                if name[1] in stop:
                    return nodes
                self.pos += 2
                nodes.append(self.statement(name[1]))
                continue
            raise Unsupported(f"unexpected token {token!r}")

    def statement(self, name):
        if name == "if":
            return self.parse_if()
        if name == "for":
            return self.parse_for()
        if name == "set":
            return self.parse_set()
        if name == "macro":
            return self.parse_macro()
        if name == "generation":
            self.expect("bclose")
            body = self.block({"endgeneration"})
            self.expect("bopen")
            self.expect("name", "endgeneration")
            self.expect("bclose")
            return ("gen", body)
        if name == "break":
            self.expect("bclose")
            return ("break",)
        if name == "continue":
            self.expect("bclose")
            return ("continue",)
        raise Unsupported(f"unsupported tag {name!r}")

    def parse_if(self):
        condition = self.expression()
        self.expect("bclose")
        body = self.block({"elif", "else", "endif"})
        otherwise = []
        token = self.peek()
        tag = self.peek(1) if token[0] == "bopen" else None
        if tag is not None and tag[1] == "elif":
            self.pos += 2
            otherwise = [self.parse_if()]
        elif tag is not None and tag[1] == "else":
            self.pos += 2
            self.expect("bclose")
            otherwise = self.block({"endif"})
            self.expect("bopen")
            self.expect("name", "endif")
            self.expect("bclose")
        else:
            self.expect("bopen")
            self.expect("name", "endif")
            self.expect("bclose")
        return ("if", condition, body, otherwise)

    def parse_for(self):
        variables = []
        while True:
            token = self.peek()
            if token[0] != "name":
                raise Unsupported("expected loop variable")
            self.pos += 1
            variables.append(token[1])
            if self.accept("op", ","):
                continue
            break
        self.expect("name", "in")
        saved = self.no_conditional
        self.no_conditional = True
        iterable = self.expression()
        self.no_conditional = saved
        filter_ = None
        if self.accept("name", "if"):
            filter_ = self.expression()
        if self.accept("name", "recursive"):
            raise Unsupported("recursive loops")
        self.expect("bclose")
        body = self.block({"else", "endfor"})
        otherwise = []
        token = self.peek()
        tag = self.peek(1) if token[0] == "bopen" else None
        if tag is not None and tag[1] == "else":
            self.pos += 2
            self.expect("bclose")
            otherwise = self.block({"endfor"})
        self.expect("bopen")
        self.expect("name", "endfor")
        self.expect("bclose")
        return ("for", variables, iterable, filter_, body, otherwise)

    def parse_set(self):
        token = self.peek()
        if token[0] != "name":
            raise Unsupported("expected assignment target")
        self.pos += 1
        target = ("name", token[1])
        while self.accept("op", "."):
            name = self.peek()
            if name[0] != "name":
                raise Unsupported("expected attribute name")
            self.pos += 1
            target = ("attr", target, name[1])
        self.expect("op", "=")
        value = self.expression()
        self.expect("bclose")
        return ("set", target, value)

    def parse_macro(self):
        name = self.peek()
        if name[0] != "name":
            raise Unsupported("expected macro name")
        self.pos += 1
        self.expect("op", "(")
        params = []
        defaults = []
        if not self.accept("op", ")"):
            while True:
                param = self.peek()
                if param[0] != "name":
                    raise Unsupported("expected parameter name")
                self.pos += 1
                params.append(param[1])
                if self.accept("op", "="):
                    defaults.append(self.expression())
                else:
                    defaults.append(None)
                if self.accept("op", ","):
                    if self.accept("op", ")"):
                        break
                    continue
                self.expect("op", ")")
                break
        self.expect("bclose")
        body = self.block({"endmacro"})
        self.expect("bopen")
        self.expect("name", "endmacro")
        self.expect("bclose")
        return ("macro", name[1], params, defaults, body)


def _filter_tojson(
    value, indent=None, separators=None, sort_keys=False, *, ensure_ascii=False
):
    return json.dumps(
        value,
        ensure_ascii=ensure_ascii,
        indent=indent,
        separators=separators,
        sort_keys=sort_keys,
    )


def _filter_default(value, default="", boolean=False):
    if value is UNDEFINED or (boolean and not _truthy(value)):
        return default
    return value


def _filter_int(value, default=0, base=10):
    try:
        return int(value, base) if isinstance(value, str) else int(value)
    except (TypeError, ValueError, OverflowError):
        try:
            return int(float(value))
        except (TypeError, ValueError, OverflowError):
            return default


def _filter_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _attribute_path(attribute):
    if attribute is None:
        return ()
    if isinstance(attribute, str):
        return tuple(
            int(part) if part.isdigit() else part for part in attribute.split(".")
        )
    return (attribute,)


def _attribute_value(value, path, default=UNDEFINED):
    for part in path:
        item = _get_item(value, part)
        value = default if item is UNDEFINED else item
    return value


def _filter_selected(value, test, args, kwargs, *, attribute=None, reject=False):
    if not _truthy(value):
        return
    function = _truthy if test is None else _TESTS.get(test)
    if function is None:
        raise Unsupported(f"unsupported test {test!r}")
    path = _attribute_path(attribute)
    for item in value:
        if bool(function(_attribute_value(item, path), *args, **kwargs)) != reject:
            yield item


def _filter_select(value, test=None, *args, **kwargs):
    return _filter_selected(value, test, args, kwargs)


def _filter_selectattr(value, attribute, test=None, *args, **kwargs):
    return _filter_selected(value, test, args, kwargs, attribute=attribute)


def _filter_rejectattr(value, attribute, test=None, *args, **kwargs):
    return _filter_selected(value, test, args, kwargs, attribute=attribute, reject=True)


def _filter_reject(value, test=None, *args, **kwargs):
    return _filter_selected(value, test, args, kwargs, reject=True)


def _filter_map(value, *args, **kwargs):
    if not _truthy(value):
        return
    if not args and "attribute" in kwargs:
        path = _attribute_path(kwargs.pop("attribute"))
        default = kwargs.pop("default", None)
        if kwargs:
            raise TypeError("unexpected keyword in attribute map")
        fallback = UNDEFINED if default is None else default
        yield from (_attribute_value(item, path, fallback) for item in value)
        return
    if not args:
        raise TypeError("map expects a filter name or an attribute")
    name, *arguments = args
    function = _FILTERS.get(name)
    if function is None:
        raise Unsupported(f"unsupported filter {name!r}")
    if arguments or kwargs:
        yield from (function(item, *arguments, **kwargs) for item in value)
    else:
        yield from map(function, value)


_JOIN_DELIMITER_UNSET = object()


def _filter_join(
    value, d=_JOIN_DELIMITER_UNSET, attribute=None, *, separator=_JOIN_DELIMITER_UNSET
):
    if d is _JOIN_DELIMITER_UNSET:
        d = "" if separator is _JOIN_DELIMITER_UNSET else separator
    elif separator is not _JOIN_DELIMITER_UNSET:
        raise TypeError("join received both d and separator")
    if value is UNDEFINED:
        value = ()
    path = _attribute_path(attribute)
    return _to_text(d).join(_to_text(_attribute_value(item, path)) for item in value)


def _filter_sort(value, reverse=False, case_sensitive=False, attribute=None):
    attributes = attribute.split(",") if isinstance(attribute, str) else [attribute]
    paths = tuple(_attribute_path(entry) for entry in attributes)

    def key(item):
        values = (_attribute_value(item, path) for path in paths)
        return tuple(
            value.lower() if not case_sensitive and isinstance(value, str) else value
            for value in values
        )

    return sorted(value, key=key, reverse=reverse)


def _filter_dictsort(value, case_sensitive=False, by="key", reverse=False):
    if by == "key":
        position = 0
    elif by == "value":
        position = 1
    else:
        raise TemplateError("dictsort can only sort by key or value")

    def key(pair):
        field = pair[position]
        return field.lower() if not case_sensitive and isinstance(field, str) else field

    return sorted(value.items(), key=key, reverse=reverse)


def _filter_unique(value, case_sensitive=False, attribute=None):
    path = _attribute_path(attribute)
    seen = set()
    for item in value:
        key = _attribute_value(item, path)
        if not case_sensitive and isinstance(key, str):
            key = key.lower()
        if key not in seen:
            seen.add(key)
            yield item


def _filter_replace(value, old, new, count=None):
    return _to_text(value).replace(
        _to_text(old), _to_text(new), -1 if count is None else count
    )


def _filter_title(value):
    text = _to_text(value)
    pieces = []
    start = 0
    for index, char in enumerate(text):
        if char.isspace() or char in "-({[<":
            if start < index:
                pieces.append(text[start].upper() + text[start + 1 : index].lower())
            pieces.append(char)
            start = index + 1
    pieces.append(text[start : start + 1].upper() + text[start + 1 :].lower())
    return "".join(pieces)


def _filter_round(value, precision=0, method="common"):
    if method == "common":
        return round(value, precision)
    if method not in ("ceil", "floor"):
        raise TemplateError("round method must be common, ceil, or floor")
    factor = 10**precision
    operation = ceil if method == "ceil" else floor
    return operation(value * factor) / factor


def _filter_sum(value, attribute=None, start=0):
    if attribute is not None:
        path = _attribute_path(attribute)
        value = (_attribute_value(item, path) for item in value)
    return sum(value, start)


def _filter_extreme(operation, value, case_sensitive=False, attribute=None):
    path = _attribute_path(attribute)

    def key(item):
        field = _attribute_value(item, path)
        return field.lower() if not case_sensitive and isinstance(field, str) else field

    return operation(value, key=key, default=UNDEFINED)


def _preserve_safe_text(value, result):
    return _SafeText(result) if type(value) is _SafeText else result


def _filter_transform_text(value, transform, *args):
    text = _to_text(value)
    return _preserve_safe_text(text, transform(text, *args))


def _filter_reverse(value):
    if isinstance(value, str):
        return _preserve_safe_text(value, value[::-1])
    try:
        return list(reversed(value))
    except TypeError:
        items = list(value)
        items.reverse()
        return items


def _filter_escape(value):
    if type(value) is _SafeText:
        return value
    return _SafeText(
        html_escape(_to_text(value))
        .replace("&quot;", "&#34;")
        .replace("&#x27;", "&#39;")
    )


def _filter_indent(value, width=4, first=False, blank=False):
    indentation = width if isinstance(width, str) else " " * width
    text = _to_text(value)
    lines = (text + "\n").splitlines()
    result = "\n".join(
        indentation + line
        if (index or first) and (line or blank or not index)
        else line
        for index, line in enumerate(lines)
    )
    return _preserve_safe_text(text, result)


_FILTERS = {
    "tojson": _filter_tojson,
    "default": _filter_default,
    "d": _filter_default,
    "trim": lambda value, chars=None: _filter_transform_text(value, str.strip, chars),
    "length": lambda value: 0 if value is UNDEFINED else len(value),
    "count": lambda value: 0 if value is UNDEFINED else len(value),
    "string": _to_text,
    "safe": lambda value: _SafeText(_to_text(value)),
    "e": _filter_escape,
    "escape": _filter_escape,
    "upper": lambda value: _filter_transform_text(value, str.upper),
    "lower": lambda value: _filter_transform_text(value, str.lower),
    "title": _filter_title,
    "capitalize": lambda value: _filter_transform_text(value, str.capitalize),
    "replace": _filter_replace,
    "join": _filter_join,
    "first": lambda value: (
        next(iter(value), UNDEFINED) if _truthy(value) else UNDEFINED
    ),
    "last": lambda value: (
        next(reversed(value), UNDEFINED) if _truthy(value) else UNDEFINED
    ),
    "list": lambda value: list(value),
    "int": _filter_int,
    "float": _filter_float,
    "abs": abs,
    "round": _filter_round,
    "sum": _filter_sum,
    "min": lambda value, case_sensitive=False, attribute=None: _filter_extreme(
        min, value, case_sensitive, attribute
    ),
    "max": lambda value, case_sensitive=False, attribute=None: _filter_extreme(
        max, value, case_sensitive, attribute
    ),
    "reverse": _filter_reverse,
    "sort": _filter_sort,
    "unique": _filter_unique,
    "items": lambda value: [] if value is UNDEFINED else list(value.items()),
    "dictsort": _filter_dictsort,
    "indent": _filter_indent,
    "selectattr": _filter_selectattr,
    "rejectattr": _filter_rejectattr,
    "select": _filter_select,
    "reject": _filter_reject,
    "map": _filter_map,
}


def _is_number(value):
    return isinstance(value, (int, float))


def _is_sequence(value):
    return type(value) in (dict, list, tuple, str, _SafeText, range, _Undefined)


_TESTS = {
    "defined": lambda value: value is not UNDEFINED,
    "undefined": lambda value: value is UNDEFINED,
    "none": lambda value: value is None,
    "string": lambda value: isinstance(value, str),
    "number": _is_number,
    "integer": lambda value: isinstance(value, int) and not isinstance(value, bool),
    "float": lambda value: isinstance(value, float),
    "boolean": lambda value: isinstance(value, bool),
    "mapping": lambda value: isinstance(value, dict) and type(value) is not _Namespace,
    "sequence": _is_sequence,
    "iterable": lambda value: (
        type(value) is not _Namespace and hasattr(value, "__iter__")
    ),
    "callable": callable,
    "true": lambda value: value is True,
    "false": lambda value: value is False,
    "divisibleby": lambda value, other: value % other == 0,
    "sameas": lambda value, other: value is other,
    "in": lambda value, sequence: value in sequence,
    "eq": lambda value, other: value == other,
    "equalto": lambda value, other: value == other,
    "ne": lambda value, other: value != other,
    "lt": lambda value, other: value < other,
    "le": lambda value, other: value <= other,
    "gt": lambda value, other: value > other,
    "ge": lambda value, other: value >= other,
    "lower": lambda value: isinstance(value, str) and value.islower(),
    "upper": lambda value: isinstance(value, str) and value.isupper(),
    "odd": lambda value: value % 2 == 1,
    "even": lambda value: value % 2 == 0,
}

_TESTS_WITH_ARGUMENT = frozenset(
    {"divisibleby", "sameas", "in", "eq", "equalto", "ne", "lt", "le", "gt", "ge"}
)


def _namespace(*args, **fields):
    return _Namespace(*args, **fields)


def _raise_exception(message=""):
    raise TemplateError(message)


def _strftime_now(fmt="%Y-%m-%d"):
    return datetime.now().strftime(fmt)


_BUILTINS = {
    "namespace": _namespace,
    "range": range,
    "dict": dict,
    "list": list,
    "raise_exception": _raise_exception,
    "strftime_now": _strftime_now,
}

_CALLABLE_BUILTINS = frozenset(_BUILTINS.values())


_SCALARS = (str, bool, int, float)
_CONTAINERS = (dict, list, tuple)


def _template_data(value, copy=True):
    """Accept a JSON-like context.

    The top level is checked here; nested values are checked as they are
    accessed by ``_get_attr``/``_get_item``/``_to_text``.  That keeps the same
    safety boundary (a non-JSON object can never be called or have a method
    invoked) without walking the whole context on every render.
    """
    kind = type(value)
    if value is None or kind in _SCALARS:
        return value
    if kind in _CONTAINERS:
        if copy:
            if kind is dict:
                return {key: _template_data(item, True) for key, item in value.items()}
            return kind(_template_data(item, True) for item in value)
        return value
    raise TypeError("Tokenicer chat templates accept only JSON-like data")


def _run_block(steps, frame, out):
    if len(steps) == 1:
        steps[0](frame, out)
        return
    for step in steps:
        step(frame, out)


def _binary(op, left, right):
    if op == "~":
        return _to_text(left) + _to_text(right)
    if op == "in":
        try:
            return left in right
        except TypeError:
            return False
    if op == "not in":
        try:
            return left not in right
        except TypeError:
            return True
    if left is UNDEFINED or right is UNDEFINED:
        if op in ("==", "!=", "<", ">", "<=", ">="):
            if op == "==":
                return left is right
            if op == "!=":
                return left is not right
            return False
        raise TemplateError("undefined value used in an expression")
    if op == "+":
        if isinstance(left, str) and isinstance(right, str):
            if type(left) is _SafeText or type(right) is _SafeText:
                return _SafeText(_filter_escape(left) + _filter_escape(right))
            return left + right
        if type(left) in (list, tuple) and type(left) is type(right):
            return left + right
        if _is_number(left) and _is_number(right):
            return left + right
        raise TemplateError("unsupported operands for '+'")
    if op == "-":
        if not (_is_number(left) and _is_number(right)):
            raise TemplateError("unsupported operands for '-'")
        return left - right
    if op == "*":
        if _is_number(left) and _is_number(right):
            return left * right
        if isinstance(left, (str, list, tuple)) and isinstance(right, int):
            return _preserve_safe_text(left, left * right)
        if isinstance(left, int) and isinstance(right, (str, list, tuple)):
            return _preserve_safe_text(right, left * right)
        raise TemplateError("unsupported operands for '*'")
    if op == "/":
        if not (_is_number(left) and _is_number(right)):
            raise TemplateError("unsupported operands for '/'")
        return left / right
    if op == "//":
        if not (_is_number(left) and _is_number(right)):
            raise TemplateError("unsupported operands for '//'")
        return left // right
    if op == "%":
        if not (_is_number(left) and _is_number(right)):
            raise TemplateError("unsupported operands for '%'")
        return left % right
    if op == "**":
        if not (_is_number(left) and _is_number(right)):
            raise TemplateError("unsupported operands for '**'")
        return left**right
    if op == "==":
        return left == right
    if op == "!=":
        return left != right
    if op == "<":
        return left < right
    if op == ">":
        return left > right
    if op == "<=":
        return left <= right
    if op == ">=":
        return left >= right
    raise Unsupported(f"unsupported operator {op!r}")


def _unpack_keywords(named, mapping):
    """Merge a ``**mapping`` call argument the way Jinja and Python do.

    Only plain template data (a dict, not the internal namespace type)
    with string keys can be unpacked. Repeating an explicit keyword raises.
    Unpacking gives the target nothing an explicit keyword could not.
    """
    if not isinstance(mapping, dict) or isinstance(mapping, _Namespace):
        raise TypeError("argument after ** must be a mapping")
    for key, value in mapping.items():
        if type(key) is not str:
            raise TypeError("keywords must be strings")
        if key in named:
            raise TypeError(f"got multiple values for keyword argument {key!r}")
        named[key] = value


def _describe(expr):
    """Spell a call target expression for an error message."""
    kind = expr[0]
    if kind == "name":
        return expr[1]
    if kind == "attr":
        return f"{_describe(expr[1])}.{expr[2]}"
    if kind == "item" and expr[2][0] == "const":
        return f"{_describe(expr[1])}[{expr[2][1]!r}]"
    if kind == "call":
        return f"{_describe(expr[1])}(...)"
    return "an expression"


def _invoke(target, args, kwargs, label=None):
    if isinstance(target, _Macro):
        return target.invoke(args, kwargs)
    if isinstance(target, _BoundMethod):
        return target(*args, **kwargs)
    if (
        _is_hashable(target)
        and target in _CALLABLE_BUILTINS
        or any(target is candidate for candidate in _BUILTINS.values())
    ):
        return target(*args, **kwargs)
    what = f"`{label}`" if label else "a value"
    raise TemplateError(
        f"template called {what}, which is not callable: only the builtins "
        f"{', '.join(sorted(_BUILTINS))}, whitelisted string and mapping "
        "methods, and template macros can be called"
    )


def _is_hashable(value):
    try:
        hash(value)
    except TypeError:
        return False
    return True


def _compile_expr(expr):
    kind = expr[0]
    if kind == "const":
        value = expr[1]
        return lambda frame: value
    if kind == "name":
        name = expr[1]
        return lambda frame: frame.get(name, UNDEFINED)
    if kind == "compare_chain":
        first = _compile_expr(expr[1])
        comparisons = [(op, _compile_expr(right)) for op, right in expr[2]]

        def compare_chain(frame):
            left = first(frame)
            for op, right in comparisons:
                value = right(frame)
                if not _binary(op, left, value):
                    return False
                left = value
            return True

        return compare_chain
    if kind == "attr":
        if expr[1][0] == "name":
            base = expr[1][1]
            name = expr[2]
            return lambda frame: _get_attr(frame.get(base, UNDEFINED), name)
        obj = _compile_expr(expr[1])
        name = expr[2]
        return lambda frame: _get_attr(obj(frame), name)
    if kind == "item":
        if expr[2][0] == "const":
            key = expr[2][1]
            if expr[1][0] == "name":
                base = expr[1][1]
                return lambda frame: _get_item(frame.get(base, UNDEFINED), key)
            obj = _compile_expr(expr[1])
            return lambda frame: _get_item(obj(frame), key)
        obj = _compile_expr(expr[1])
        key = _compile_expr(expr[2])
        return lambda frame: _get_item(obj(frame), key(frame))
    if kind == "slice":
        obj = _compile_expr(expr[1])
        start = _compile_expr(expr[2]) if expr[2] is not None else None
        stop = _compile_expr(expr[3]) if expr[3] is not None else None
        step = _compile_expr(expr[4]) if expr[4] is not None else None

        def run_slice(frame):
            value = obj(frame)
            if value is UNDEFINED:
                return UNDEFINED
            try:
                return value[
                    slice(
                        start(frame) if start is not None else None,
                        stop(frame) if stop is not None else None,
                        step(frame) if step is not None else None,
                    )
                ]
            except (TypeError, KeyError):
                return UNDEFINED

        return run_slice
    if kind == "call":
        function = _compile_expr(expr[1])
        args = [_compile_expr(item) for item in expr[2]]
        keywords = {key: _compile_expr(value) for key, value in expr[3].items()}
        unpacked = [_compile_expr(item) for item in expr[4]]
        label = _describe(expr[1])

        def run_call(frame):
            target = function(frame)
            values = [arg(frame) for arg in args]
            named = {key: value(frame) for key, value in keywords.items()}
            for item in unpacked:
                _unpack_keywords(named, item(frame))
            return _invoke(target, values, named, label)

        return run_call
    if kind == "filter":
        value = _compile_expr(expr[1])
        function = _FILTERS[expr[2]]
        args = [_compile_expr(item) for item in expr[3]]
        keywords = {key: _compile_expr(item) for key, item in expr[4].items()}

        def run_filter(frame):
            return function(
                value(frame),
                *[arg(frame) for arg in args],
                **{key: item(frame) for key, item in keywords.items()},
            )

        return run_filter
    if kind == "test":
        value = _compile_expr(expr[1])
        test_name = expr[2]
        function = _TESTS[test_name]
        args = [_compile_expr(item) for item in expr[3]]
        negated = expr[4]
        if not args:
            if test_name == "defined":
                if negated:
                    return lambda frame: value(frame) is UNDEFINED
                return lambda frame: value(frame) is not UNDEFINED
            if test_name == "undefined":
                if negated:
                    return lambda frame: value(frame) is not UNDEFINED
                return lambda frame: value(frame) is UNDEFINED
            if test_name == "none":
                if negated:
                    return lambda frame: value(frame) is not None
                return lambda frame: value(frame) is None
            if negated:
                return lambda frame: not function(value(frame))
            return lambda frame: function(value(frame))

        def run_test(frame):
            result = function(value(frame), *[arg(frame) for arg in args])
            return (not result) if negated else result

        return run_test
    if kind == "bin":
        op = expr[1]
        left = _compile_expr(expr[2])
        right = _compile_expr(expr[3])
        if op == "and":

            def run_and(frame):
                a = left(frame)
                if a is not UNDEFINED and a:
                    return right(frame)
                return a

            return run_and
        if op == "or":

            def run_or(frame):
                a = left(frame)
                if a is not UNDEFINED and a:
                    return a
                return right(frame)

            return run_or
        if op == "==":
            if expr[3][0] == "const" and expr[3][1] is not UNDEFINED:
                const = expr[3][1]
                return lambda frame: left(frame) == const

            def run_eq(frame):
                a = left(frame)
                b = right(frame)
                if a is UNDEFINED or b is UNDEFINED:
                    return a is b
                return a == b

            return run_eq
        if op == "!=":
            if expr[3][0] == "const" and expr[3][1] is not UNDEFINED:
                const = expr[3][1]
                return lambda frame: left(frame) != const

            def run_ne(frame):
                a = left(frame)
                b = right(frame)
                if a is UNDEFINED or b is UNDEFINED:
                    return a is not b
                return a != b

            return run_ne
        if op == "~":
            return lambda frame: _to_text(left(frame)) + _to_text(right(frame))
        if op == "+":
            if expr[2][0] == "const" and type(expr[2][1]) is str:
                const = expr[2][1]

                def run_add_const(frame):
                    b = right(frame)
                    if type(b) is str:
                        return const + b
                    return _binary("+", const, b)

                return run_add_const
            # Flatten a left-associative string-concatenation chain so it costs
            # one closure call and one join instead of one call per ``+``.
            operands = []
            node = expr
            while node[0] == "bin" and node[1] == "+":
                operands.append(node[3])
                node = node[2]
            operands.append(node)
            if len(operands) > 2:
                operands.reverse()
                parts = [_compile_expr(item) for item in operands]

                def run_concat(frame, parts=parts):
                    remaining = iter(parts)
                    result = next(remaining)(frame)
                    if type(result) is str:
                        strings = [result]
                        for part in remaining:
                            value = part(frame)
                            if type(value) is not str:
                                result = _binary("+", "".join(strings), value)
                                break
                            strings.append(value)
                        else:
                            return "".join(strings)
                    for part in remaining:
                        result = _binary("+", result, part(frame))
                    return result

                return run_concat

            def run_add(frame):
                a = left(frame)
                b = right(frame)
                if type(a) is str and type(b) is str:
                    return a + b
                return _binary("+", a, b)

            return run_add
        return lambda frame: _binary(op, left(frame), right(frame))
    if kind == "un":
        operand = _compile_expr(expr[2])
        if expr[1] == "-":
            return lambda frame: -operand(frame)
        return lambda frame: +operand(frame)
    if kind == "not":
        operand = _compile_expr(expr[1])
        return lambda frame: not _truthy(operand(frame))
    if kind == "list":
        items = [_compile_expr(item) for item in expr[1]]
        return lambda frame: [item(frame) for item in items]
    if kind == "tuple":
        items = [_compile_expr(item) for item in expr[1]]
        return lambda frame: tuple(item(frame) for item in items)
    if kind == "dict":
        pairs = [(_compile_expr(key), _compile_expr(value)) for key, value in expr[1]]
        return lambda frame: {key(frame): value(frame) for key, value in pairs}
    if kind == "cond":
        condition = _compile_expr(expr[1])
        then = _compile_expr(expr[2])
        otherwise = _compile_expr(expr[3])

        def run_cond(frame):
            if _truthy(condition(frame)):
                return then(frame)
            return otherwise(frame)

        return run_cond
    raise Unsupported(f"unsupported expression {kind!r}")


def _bind(frame, variables, item):
    if len(variables) == 1:
        frame[variables[0]] = item
        return
    frame.update(zip(variables, item, strict=True))


def _raise_break(frame, out):
    raise _Break()


def _raise_continue(frame, out):
    raise _Continue()


def _compile_set(node):
    target = node[1]
    value = _compile_expr(node[2])
    if target[0] == "name":
        name = target[1]

        def run_set(frame, out, name=name, value=value):
            frame[name] = value(frame)

        return run_set
    container = _compile_expr(target[1])
    attribute = target[2]

    def run_set_attr(frame, out, container=container, attribute=attribute, value=value):
        mapping = container(frame)
        if not isinstance(mapping, dict):
            raise TemplateError("cannot assign to a non-mapping attribute")
        mapping[attribute] = value(frame)

    return run_set_attr


def _compile_for(node):
    variables = node[1]
    iterable = _compile_expr(node[2])
    filter_ = _compile_expr(node[3]) if node[3] is not None else None
    body = _compile_block(node[4])
    otherwise = _compile_block(node[5])

    def run_for(frame, out):
        items = iterable(frame)
        if not isinstance(items, (list, tuple)):
            items = list(items)
        if filter_ is not None:
            kept = []
            for item in items:
                inner = dict(frame)
                _bind(inner, variables, item)
                if _truthy(filter_(inner)):
                    kept.append(item)
            items = kept
        loop = _Loop(items)
        completed_iteration = False
        for index, item in enumerate(items):
            loop.index0 = index
            inner = dict(frame)
            inner["loop"] = loop
            _bind(inner, variables, item)
            try:
                _run_block(body, inner, out)
            except _Continue:
                continue
            except _Break:
                break
            completed_iteration = True
        if otherwise and not completed_iteration:
            _run_block(otherwise, dict(frame), out)

    return run_for


def _macro_captures(nodes, params):
    captures = set()
    pending = list(nodes)
    while pending:
        node = pending.pop()
        if type(node) is tuple and len(node) == 2 and node[0] == "name":
            if node[1] in ("varargs", "kwargs", "caller"):
                captures.add(node[1])
        elif type(node) is tuple and node and node[0] == "macro":
            continue
        elif type(node) in (list, tuple):
            pending.extend(node)
        elif type(node) is dict:
            pending.extend(node.values())
    return captures.difference(params)


def _mutates_context(nodes):
    for node in nodes:
        kind = node[0]
        if kind == "set" and node[1][0] == "attr":
            return True
        if kind == "if":
            if _mutates_context(node[2]) or _mutates_context(node[3]):
                return True
        elif kind == "for":
            if _mutates_context(node[4]) or _mutates_context(node[5]):
                return True
        elif kind == "macro":
            if _mutates_context(node[4]):
                return True
        elif kind == "gen" and _mutates_context(node[1]):
            return True
    return False


def _compile_block(nodes):
    steps = []
    for node in nodes:
        kind = node[0]
        if kind == "text":
            text = node[1]
            steps.append(lambda frame, out, text=text: out.append(text))
        elif kind == "out":
            value = _compile_expr(node[1])
            steps.append(
                lambda frame, out, value=value: out.append(_to_text(value(frame)))
            )
        elif kind == "if":
            # Flatten an ``elif`` chain into one closure so a long chain does not
            # recurse through nested ``run_if`` calls.
            branches = []
            current = node
            while True:
                branches.append((_compile_expr(current[1]), _compile_block(current[2])))
                otherwise = current[3]
                if len(otherwise) == 1 and otherwise[0][0] == "if":
                    current = otherwise[0]
                    continue
                break
            fallback = _compile_block(otherwise)

            def run_if(frame, out, branches=branches, fallback=fallback):
                for condition, body in branches:
                    result = condition(frame)
                    if result is not UNDEFINED and result:
                        if len(body) == 1:
                            body[0](frame, out)
                        else:
                            _run_block(body, frame, out)
                        return
                if fallback:
                    if len(fallback) == 1:
                        fallback[0](frame, out)
                    else:
                        _run_block(fallback, frame, out)

            steps.append(run_if)
        elif kind == "for":
            steps.append(_compile_for(node))
        elif kind == "set":
            steps.append(_compile_set(node))
        elif kind == "macro":
            name = node[1]
            params = node[2]
            defaults = [
                _compile_expr(item) if item is not None else None for item in node[3]
            ]
            body = _compile_block(node[4])
            captures = _macro_captures(node[4], params)

            def run_macro(
                frame,
                out,
                name=name,
                params=params,
                defaults=defaults,
                body=body,
                captures=captures,
            ):
                macro = _Macro(name, params, defaults, body, captures, frame)
                frame[name] = macro
                frame[_MACRO_DEFINITIONS].add(macro)

            steps.append(run_macro)
        elif kind == "gen":
            body = _compile_block(node[1])
            steps.append(lambda frame, out, body=body: _run_block(body, frame, out))
        elif kind == "break":
            steps.append(_raise_break)
        elif kind == "continue":
            steps.append(_raise_continue)
        else:
            raise Unsupported(f"unsupported node {kind!r}")
    return steps


def parse(source):
    """Parse a chat template into its AST without compiling it.

    The AST is a tuple tree.  It is exposed so a caller can inspect a template
    statically, for example at a checkpoint trust boundary, without rendering
    it.
    """
    if type(source) is not str:
        raise TypeError("template source must be str")
    tokens, offsets = _lex(source)
    parser = _Parser(tokens, offsets)
    try:
        nodes = parser.block(set())
        if parser.peek()[0] != "eof":
            raise Unsupported("unexpected trailing tokens")
    except Unsupported as error:
        normalized = source.replace("\r\n", "\n").replace("\r", "\n")
        raise error._locate(normalized, offsets[min(parser.pos, len(offsets) - 1)])
    return nodes


def renderer_fingerprint():
    """Return a stable digest of this renderer's source for cache keys."""
    import hashlib
    from pathlib import Path

    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class Template:
    """A compiled chat template.  Immutable after construction."""

    __slots__ = ("copies", "steps")

    def __init__(self, source):
        nodes = parse(source)
        self.steps = _compile_block(nodes)
        # A template can only mutate caller data through ``{% set x.attr = ... %}``.
        # Copy the context only in that case; otherwise validate it in place.
        self.copies = _mutates_context(nodes)

    def render(self, context=None, **variables):
        frame = dict(_BUILTINS)
        if context:
            frame.update(_template_data(context, self.copies))
        if variables:
            frame.update(_template_data(variables, self.copies))
        macros = frame[_MACRO_DEFINITIONS] = WeakSet()
        out = []
        try:
            _run_block(self.steps, frame, out)
        finally:
            # A defining scope can contain its own macro. Break those cycles
            # at the end of the render, including when evaluation raises.
            for macro in macros:
                macro.scope = None
        return "".join(out)


__all__ = ["Template", "TemplateError", "Unsupported", "parse", "renderer_fingerprint"]
