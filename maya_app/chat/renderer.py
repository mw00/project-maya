# SPDX-License-Identifier: MIT
"""Clean-room Jinja2-compatible chat template renderer with pure-Python fallback.

Uses `jinja2` (`ImmutableSandboxedEnvironment`) when installed, and ships a self-contained
pure-Python fallback engine supporting variables, filters (`tojson`, `trim`, `lower`,
`upper`, `capitalize`, `length`, `join`, `default`, `string`, `int`, `float`, `items`,
`safe`), globals (`strftime_now`, `raise_exception`, `range`, `namespace`), comments,
whitespace control, `if`/`elif`/`else`, `for` (with `loop.*`, `break`, `continue`),
`set`, and `generation` blocks.
"""
from __future__ import annotations

import datetime
import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

try:
    import jinja2
    from jinja2 import ext as _jinja_ext
    from jinja2 import nodes as _jinja_nodes
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    HAS_JINJA2 = True
except ImportError:  # pragma: no cover
    jinja2 = None  # type: ignore[assignment]
    _jinja_ext = None  # type: ignore[assignment]
    _jinja_nodes = None  # type: ignore[assignment]
    ImmutableSandboxedEnvironment = None  # type: ignore[assignment]
    HAS_JINJA2 = False


class TemplateRenderError(ValueError):
    """Raised when a chat template calls raise_exception(...) or fails to render."""


def tojson_filter(
    value: Any,
    *,
    ensure_ascii: bool = False,
    sort_keys: bool = False,
    separators: tuple[str, str] | None = None,
    indent: int | None = None,
) -> str:
    """Serialize value to JSON matching HuggingFace chat template `tojson` conventions."""
    kwargs: dict[str, Any] = {
        "ensure_ascii": ensure_ascii,
        "sort_keys": sort_keys,
        "indent": indent,
    }
    if separators is not None:
        kwargs["separators"] = tuple(separators)
    return json.dumps(value, **kwargs)


def strftime_now(fmt: str, *, _clock: Callable[[], datetime.datetime] | None = None) -> str:
    """Format the current local date/time using `fmt`."""
    now = _clock() if _clock is not None else datetime.datetime.now()
    return now.strftime(fmt)


def _raise_exception(message: str) -> None:
    raise TemplateRenderError(str(message))


def _items_filter(value: Any) -> Any:
    if isinstance(value, Mapping):
        return value.items()
    return ()


if HAS_JINJA2:

    class _GenerationBlockExtension(_jinja_ext.Extension):
        """Pass-through `{% generation %}...{% endgeneration %}` extension for HF chat templates."""

        tags = {"generation"}

        def parse(self, parser: Any) -> Any:
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return _jinja_nodes.Scope(body, lineno=lineno)


# ---------------------------------------------------------------------------
# Pure-Python Jinja2-subset fallback renderer (zero external dependencies)
# ---------------------------------------------------------------------------

class _UndefinedType:
    """Sentinel representing an undefined template variable."""

    def __bool__(self) -> bool:
        return False

    def __str__(self) -> str:
        return ""

    def __repr__(self) -> str:
        return "Undefined"


_UNDEFINED = _UndefinedType()


class _Namespace:
    """Minimal Jinja2 `namespace(...)` mutable attribute container."""

    def __init__(self, **kwargs: Any) -> None:
        self.__dict__.update(kwargs)


class _LoopBreak(Exception):
    pass


class _LoopContinue(Exception):
    pass


@dataclass
class _LoopContext:
    index0: int
    length: int
    previtem: Any = _UNDEFINED
    nextitem: Any = _UNDEFINED

    @property
    def index(self) -> int:
        return self.index0 + 1

    @property
    def first(self) -> bool:
        return self.index0 == 0

    @property
    def last(self) -> bool:
        return self.index0 == self.length - 1


_TAG_RE = re.compile(r"(\{\{-?.*?-?\}\}|\{%-?.*?-?%\}|\{#-?.*?-?#\})", re.DOTALL)


def _tokenize_template(source: str) -> list[tuple[str, str]]:
    """Split template source into ('text' | 'expr' | 'stmt', payload) applying trim markers."""
    raw_tokens: list[tuple[str, str, bool, bool]] = []
    pos = 0
    for match in _TAG_RE.finditer(source):
        start, end = match.span()
        if start > pos:
            raw_tokens.append(("text", source[pos:start], False, False))
        tok = match.group(0)
        if tok.startswith("{#"):
            trim_l = tok.startswith("{#-")
            trim_r = tok.endswith("-#}")
            raw_tokens.append(("comment", "", trim_l, trim_r))
        elif tok.startswith("{{"):
            trim_l = tok.startswith("{{-")
            trim_r = tok.endswith("-}}")
            inner = tok[3 if trim_l else 2 : -3 if trim_r else -2].strip()
            raw_tokens.append(("expr", inner, trim_l, trim_r))
        else:
            trim_l = tok.startswith("{%-")
            trim_r = tok.endswith("-%}")
            inner = tok[3 if trim_l else 2 : -3 if trim_r else -2].strip()
            raw_tokens.append(("stmt", inner, trim_l, trim_r))
        pos = end
    if pos < len(source):
        raw_tokens.append(("text", source[pos:], False, False))

    # Apply whitespace trim markers (-}} / {%- / trim_blocks / lstrip_blocks).
    texts = [list(t) for t in raw_tokens]
    for idx, (kind, _body, trim_l, trim_r) in enumerate(raw_tokens):
        if kind == "text":
            continue
        if trim_l and idx > 0 and texts[idx - 1][0] == "text":
            texts[idx - 1][1] = texts[idx - 1][1].rstrip(" \t\r\n")
        elif kind in ("stmt", "comment") and idx > 0 and texts[idx - 1][0] == "text":
            # lstrip_blocks: strip spaces/tabs after last newline before a block tag.
            prev_text = texts[idx - 1][1]
            nl = prev_text.rfind("\n")
            tail = prev_text[nl + 1 :]
            if tail and all(ch in " \t" for ch in tail):
                texts[idx - 1][1] = prev_text[: nl + 1]
        if trim_r and idx + 1 < len(texts) and texts[idx + 1][0] == "text":
            texts[idx + 1][1] = texts[idx + 1][1].lstrip(" \t\r\n")
        elif kind in ("stmt", "comment") and idx + 1 < len(texts) and texts[idx + 1][0] == "text":
            # trim_blocks: strip a single leading newline after a block tag.
            nxt = texts[idx + 1][1]
            if nxt.startswith("\r\n"):
                texts[idx + 1][1] = nxt[2:]
            elif nxt.startswith("\n"):
                texts[idx + 1][1] = nxt[1:]

    return [(k, b) for k, b, _, _ in texts if k != "comment" and (k != "text" or b)]


# --- Expression Lexer & Recursive-Descent Parser ---

_EXPR_TOK_RE = re.compile(
    r"""
    (?P<WS>\s+)
    | (?P<STR>'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")
    | (?P<NUM>\d+(?:\.\d+)?)
    | (?P<OP>==|!=|<=|>=|//|\*\*|[+\-*/%~|.,:()\[\]{}=<>])
    | (?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)
    """,
    re.VERBOSE | re.DOTALL,
)


def _lex_expr(expr: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    n = len(expr)
    while pos < n:
        m = _EXPR_TOK_RE.match(expr, pos)
        if m is None:
            raise TemplateRenderError(f"Unexpected token in template expression at {expr[pos:pos + 20]!r}")
        kind = m.lastgroup
        val = m.group(0)
        pos = m.end()
        if kind == "WS":
            continue
        assert kind is not None
        tokens.append((kind, val))
    tokens.append(("EOF", ""))
    return tokens


def _unescape_string(lit: str) -> str:
    quote = lit[0]
    inner = lit[1:-1]
    out: list[str] = []
    i = 0
    n = len(inner)
    esc_map = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", "'": "'", '"': '"', "0": "\0"}
    while i < n:
        ch = inner[i]
        if ch == "\\" and i + 1 < n:
            nxt = inner[i + 1]
            if nxt in esc_map:
                out.append(esc_map[nxt])
                i += 2
                continue
            if nxt == "u" and i + 5 < n:
                out.append(chr(int(inner[i + 2 : i + 6], 16)))
                i += 6
                continue
            out.append(nxt)
            i += 2
            continue
        if ch == quote:
            break
        out.append(ch)
        i += 1
    return "".join(out)


class _ExprEvaluator:
    """Safe recursive-descent evaluator for Jinja2-subset expressions."""

    def __init__(self, tokens: list[tuple[str, str]], env: dict[str, Any], filters: dict[str, Callable[..., Any]]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.env = env
        self.filters = filters

    def peek(self, offset: int = 0) -> tuple[str, str]:
        idx = self.pos + offset
        return self.tokens[idx] if idx < len(self.tokens) else ("EOF", "")

    def advance(self) -> tuple[str, str]:
        tok = self.peek()
        self.pos += 1
        return tok

    def match_val(self, kind: str, val: str) -> bool:
        k, v = self.peek()
        if k == kind and v == val:
            self.pos += 1
            return True
        return False

    def parse(self) -> Any:
        val = self.parse_ternary()
        if self.peek()[0] != "EOF":
            raise TemplateRenderError(f"Trailing tokens in expression: {self.peek()!r}")
        return val

    def parse_ternary(self) -> Any:
        val = self.parse_or()
        if self.match_val("IDENT", "if"):
            cond = self.parse_or()
            else_val: Any = ""
            if self.match_val("IDENT", "else"):
                else_val = self.parse_ternary()
            return val if self._truthy(cond) else else_val
        return val

    def parse_or(self) -> Any:
        left = self.parse_and()
        while self.match_val("IDENT", "or"):
            right = self.parse_and()
            left = left if self._truthy(left) else right
        return left

    def parse_and(self) -> Any:
        left = self.parse_not()
        while self.match_val("IDENT", "and"):
            right = self.parse_not()
            left = right if self._truthy(left) else left
        return left

    def parse_not(self) -> Any:
        if self.match_val("IDENT", "not"):
            return not self._truthy(self.parse_not())
        return self.parse_compare()

    def parse_compare(self) -> Any:
        left = self.parse_concat()
        while True:
            k, v = self.peek()
            if k == "OP" and v in ("==", "!=", "<", "<=", ">", ">="):
                self.advance()
                right = self.parse_concat()
                if v == "==":
                    left = left == right
                elif v == "!=":
                    left = left != right
                elif v == "<":
                    left = left < right
                elif v == "<=":
                    left = left <= right
                elif v == ">":
                    left = left > right
                else:
                    left = left >= right
            elif k == "IDENT" and v == "in":
                self.advance()
                right = self.parse_concat()
                left = (left in right) if right is not _UNDEFINED and right is not None else False
            elif k == "IDENT" and v == "not" and self.peek(1) == ("IDENT", "in"):
                self.advance()
                self.advance()
                right = self.parse_concat()
                left = (left not in right) if right is not _UNDEFINED and right is not None else True
            elif k == "IDENT" and v == "is":
                self.advance()
                neg = self.match_val("IDENT", "not")
                _, test_name = self.advance()
                res = self._eval_test(left, test_name)
                left = (not res) if neg else res
            else:
                break
        return left

    def _eval_test(self, value: Any, name: str) -> bool:
        if name == "defined":
            return value is not _UNDEFINED
        if name == "undefined":
            return value is _UNDEFINED
        if name == "none":
            return value is None
        if name == "true":
            return value is True
        if name == "false":
            return value is False
        if name == "string":
            return isinstance(value, str)
        if name == "number":
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        if name == "mapping":
            return isinstance(value, Mapping)
        if name == "iterable":
            if value is _UNDEFINED or value is None:
                return False
            try:
                iter(value)
                return True
            except TypeError:
                return False
        raise TemplateRenderError(f"Unsupported template test: {name!r}")

    def parse_concat(self) -> Any:
        left = self.parse_add()
        while self.match_val("OP", "~"):
            right = self.parse_add()
            left = ("" if left is _UNDEFINED else str(left)) + ("" if right is _UNDEFINED else str(right))
        return left

    def parse_add(self) -> Any:
        left = self.parse_mul()
        while True:
            if self.match_val("OP", "+"):
                right = self.parse_mul()
                left = left + right
            elif self.match_val("OP", "-"):
                right = self.parse_mul()
                left = left - right
            else:
                break
        return left

    def parse_mul(self) -> Any:
        left = self.parse_unary()
        while True:
            if self.match_val("OP", "*"):
                left = left * self.parse_unary()
            elif self.match_val("OP", "/"):
                left = left / self.parse_unary()
            elif self.match_val("OP", "//"):
                left = left // self.parse_unary()
            elif self.match_val("OP", "%"):
                left = left % self.parse_unary()
            else:
                break
        return left

    def parse_unary(self) -> Any:
        if self.match_val("OP", "-"):
            return -self.parse_unary()
        if self.match_val("OP", "+"):
            return +self.parse_unary()
        return self.parse_filter()

    def parse_filter(self) -> Any:
        val = self.parse_postfix()
        while self.match_val("OP", "|"):
            _, fname = self.advance()
            args: list[Any] = []
            kwargs: dict[str, Any] = {}
            if self.match_val("OP", "("):
                args, kwargs = self._parse_call_args()
            fn = self.filters.get(fname)
            if fn is None:
                raise TemplateRenderError(f"Unknown template filter: {fname!r}")
            val = fn(val, *args, **kwargs)
        return val

    def parse_postfix(self) -> Any:
        val = self.parse_primary()
        while True:
            if self.match_val("OP", "."):
                k, attr = self.advance()
                if k == "NUM":
                    val = val[int(attr)]
                elif val is _UNDEFINED or val is None:
                    val = _UNDEFINED
                elif isinstance(val, Mapping):
                    if attr in val:
                        val = val[attr]
                    elif hasattr(val, attr):
                        val = getattr(val, attr)
                    else:
                        val = _UNDEFINED
                else:
                    val = getattr(val, attr, _UNDEFINED)
            elif self.match_val("OP", "["):
                idx = self.parse_ternary()
                if not self.match_val("OP", "]"):
                    raise TemplateRenderError("Expected ']' in subscript expression")
                if val is _UNDEFINED or val is None:
                    val = _UNDEFINED
                elif isinstance(val, Mapping):
                    val = val.get(idx, _UNDEFINED)
                else:
                    try:
                        val = val[idx]
                    except (IndexError, KeyError, TypeError):
                        val = _UNDEFINED
            elif self.match_val("OP", "("):
                args, kwargs = self._parse_call_args()
                if not callable(val):
                    raise TemplateRenderError(f"Template value is not callable: {val!r}")
                val = val(*args, **kwargs)
            else:
                break
        return val

    def _parse_call_args(self) -> tuple[list[Any], dict[str, Any]]:
        args: list[Any] = []
        kwargs: dict[str, Any] = {}
        if self.match_val("OP", ")"):
            return args, kwargs
        while True:
            if self.peek()[0] == "IDENT" and self.peek(1) == ("OP", "="):
                _, key = self.advance()
                self.advance()  # '='
                kwargs[key] = self.parse_ternary()
            else:
                args.append(self.parse_ternary())
            if self.match_val("OP", ","):
                if self.peek() == ("OP", ")"):
                    self.advance()
                    break
                continue
            if not self.match_val("OP", ")"):
                raise TemplateRenderError(f"Expected ')' in call arguments, got {self.peek()!r}")
            break
        return args, kwargs

    def parse_primary(self) -> Any:
        k, v = self.peek()
        if k == "STR":
            self.advance()
            return _unescape_string(v)
        if k == "NUM":
            self.advance()
            return float(v) if "." in v else int(v)
        if k == "IDENT":
            self.advance()
            if v in ("true", "True"):
                return True
            if v in ("false", "False"):
                return False
            if v in ("none", "None"):
                return None
            return self.env.get(v, _UNDEFINED)
        if self.match_val("OP", "("):
            if self.match_val("OP", ")"):
                return ()
            first = self.parse_ternary()
            if self.match_val("OP", ","):
                items = [first]
                if not self.match_val("OP", ")"):
                    while True:
                        items.append(self.parse_ternary())
                        if self.match_val("OP", ","):
                            if self.match_val("OP", ")"):
                                break
                            continue
                        if not self.match_val("OP", ")"):
                            raise TemplateRenderError("Expected ')' closing tuple")
                        break
                return tuple(items)
            if not self.match_val("OP", ")"):
                raise TemplateRenderError("Expected ')' closing group")
            return first
        if self.match_val("OP", "["):
            items = []
            if not self.match_val("OP", "]"):
                while True:
                    items.append(self.parse_ternary())
                    if self.match_val("OP", ","):
                        if self.match_val("OP", "]"):
                            break
                        continue
                    if not self.match_val("OP", "]"):
                        raise TemplateRenderError("Expected ']' closing list")
                    break
            return items
        if self.match_val("OP", "{"):
            mapping: dict[Any, Any] = {}
            if not self.match_val("OP", "}"):
                while True:
                    key = self.parse_ternary()
                    if not self.match_val("OP", ":"):
                        raise TemplateRenderError("Expected ':' in dict literal")
                    mapping[key] = self.parse_ternary()
                    if self.match_val("OP", ","):
                        if self.match_val("OP", "}"):
                            break
                        continue
                    if not self.match_val("OP", "}"):
                        raise TemplateRenderError("Expected '}' closing dict")
                    break
            return mapping
        raise TemplateRenderError(f"Unexpected expression token: {(k, v)!r}")

    @staticmethod
    def _truthy(val: Any) -> bool:
        return False if val is _UNDEFINED else bool(val)


class PurePythonTemplate:
    """Self-contained pure-Python fallback template renderer for basic Jinja2 chat templates."""

    def __init__(self, source: str, *, clock: Callable[[], datetime.datetime] | None = None) -> None:
        self.source = source
        self._clock = clock
        self._tokens = _tokenize_template(source)
        self._ast, end_pos = self._parse_block(0, stop_tags=frozenset())
        if end_pos != len(self._tokens):
            raise TemplateRenderError("Unbalanced block structure in template")

    def _parse_block(self, idx: int, stop_tags: frozenset[str]) -> tuple[list[tuple[Any, ...]], int]:
        nodes: list[tuple[Any, ...]] = []
        n = len(self._tokens)
        while idx < n:
            kind, body = self._tokens[idx]
            if kind == "text":
                nodes.append(("text", body))
                idx += 1
            elif kind == "expr":
                nodes.append(("expr", body))
                idx += 1
            else:
                head = body.split(None, 1)[0] if body else ""
                if head in stop_tags:
                    return nodes, idx
                if head == "if":
                    cond = body[2:].strip()
                    idx += 1
                    branches: list[tuple[str | None, list[tuple[Any, ...]]]] = []
                    branch_nodes, idx = self._parse_block(idx, frozenset({"elif", "else", "endif"}))
                    branches.append((cond, branch_nodes))
                    while idx < n and self._tokens[idx][0] == "stmt":
                        sbody = self._tokens[idx][1]
                        shead = sbody.split(None, 1)[0]
                        if shead == "elif":
                            idx += 1
                            b_nodes, idx = self._parse_block(idx, frozenset({"elif", "else", "endif"}))
                            branches.append((sbody[4:].strip(), b_nodes))
                        elif shead == "else":
                            idx += 1
                            b_nodes, idx = self._parse_block(idx, frozenset({"endif"}))
                            branches.append((None, b_nodes))
                        elif shead == "endif":
                            idx += 1
                            break
                        else:
                            raise TemplateRenderError(f"Unexpected statement {sbody!r} inside if")
                    nodes.append(("if", branches))
                elif head == "for":
                    spec = body[3:].strip()
                    m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)?)\s+in\s+(.+)$", spec, re.DOTALL)
                    if not m:
                        raise TemplateRenderError(f"Malformed for statement: {body!r}")
                    targets = [t.strip() for t in m.group(1).split(",")]
                    iter_expr = m.group(2).strip()
                    idx += 1
                    loop_body, idx = self._parse_block(idx, frozenset({"endfor"}))
                    if idx >= n or self._tokens[idx][1] != "endfor":
                        raise TemplateRenderError("Missing endfor")
                    idx += 1
                    nodes.append(("for", targets, iter_expr, loop_body))
                elif head == "set":
                    rest = body[3:].strip()
                    eq = rest.find("=")
                    if eq < 0:
                        raise TemplateRenderError(f"Malformed set statement: {body!r}")
                    nodes.append(("set", rest[:eq].strip(), rest[eq + 1 :].strip()))
                    idx += 1
                elif head == "generation":
                    idx += 1
                    gen_body, idx = self._parse_block(idx, frozenset({"endgeneration"}))
                    if idx >= n or self._tokens[idx][1] != "endgeneration":
                        raise TemplateRenderError("Missing endgeneration")
                    idx += 1
                    nodes.extend(gen_body)
                elif head in ("break", "continue"):
                    nodes.append((head,))
                    idx += 1
                else:
                    raise TemplateRenderError(f"Unsupported statement in fallback renderer: {body!r}")
        return nodes, idx

    def _build_filters(self) -> dict[str, Callable[..., Any]]:
        return {
            "tojson": tojson_filter,
            "trim": lambda v: "" if v is _UNDEFINED or v is None else str(v).strip(),
            "lower": lambda v: str(v).lower(),
            "upper": lambda v: str(v).upper(),
            "capitalize": lambda v: str(v).capitalize(),
            "length": lambda v: 0 if v is _UNDEFINED or v is None else len(v),
            "string": lambda v: "" if v is _UNDEFINED else str(v),
            "int": lambda v: int(v),
            "float": lambda v: float(v),
            "list": lambda v: list(v),
            "safe": lambda v: v,
            "items": _items_filter,
            "default": lambda v, d="", b=False: d if (v is _UNDEFINED or (b and not v)) else v,
            "join": lambda v, sep="": str(sep).join(str(x) for x in v),
            "dictsort": lambda v, case_sensitive=False: sorted(
                v.items(), key=lambda kv: kv[0] if case_sensitive else str(kv[0]).lower()
            ),
        }

    def _eval(self, expr: str, env: dict[str, Any], filters: dict[str, Callable[..., Any]]) -> Any:
        return _ExprEvaluator(_lex_expr(expr), env, filters).parse()

    def _exec(
        self,
        nodes: list[tuple[Any, ...]],
        env: dict[str, Any],
        filters: dict[str, Callable[..., Any]],
        out: list[str],
    ) -> None:
        for node in nodes:
            op = node[0]
            if op == "text":
                out.append(node[1])
            elif op == "expr":
                val = self._eval(node[1], env, filters)
                if val is not None and val is not _UNDEFINED:
                    out.append(str(val))
            elif op == "set":
                lhs, rhs = node[1], node[2]
                val = self._eval(rhs, env, filters)
                if "." in lhs:
                    obj_name, attr = lhs.split(".", 1)
                    obj = env.get(obj_name)
                    if obj is None or obj is _UNDEFINED:
                        raise TemplateRenderError(f"Cannot set attribute on undefined {obj_name!r}")
                    setattr(obj, attr, val)
                else:
                    env[lhs] = val
            elif op == "if":
                for cond, branch in node[1]:
                    if cond is None or _ExprEvaluator._truthy(self._eval(cond, env, filters)):
                        self._exec(branch, env, filters, out)
                        break
            elif op == "for":
                targets, iter_expr, body = node[1], node[2], node[3]
                seq = list(self._eval(iter_expr, env, filters) or ())
                total = len(seq)
                saved = {t: env.get(t, _UNDEFINED) for t in targets}
                saved_loop = env.get("loop", _UNDEFINED)
                try:
                    for i, item in enumerate(seq):
                        env["loop"] = _LoopContext(
                            index0=i,
                            length=total,
                            previtem=seq[i - 1] if i > 0 else _UNDEFINED,
                            nextitem=seq[i + 1] if i + 1 < total else _UNDEFINED,
                        )
                        if len(targets) == 1:
                            env[targets[0]] = item
                        else:
                            for t, v in zip(targets, item):
                                env[t] = v
                        try:
                            self._exec(body, env, filters, out)
                        except _LoopContinue:
                            continue
                        except _LoopBreak:
                            break
                finally:
                    for t, old in saved.items():
                        if old is _UNDEFINED:
                            env.pop(t, None)
                        else:
                            env[t] = old
                    if saved_loop is _UNDEFINED:
                        env.pop("loop", None)
                    else:
                        env["loop"] = saved_loop
            elif op == "break":
                raise _LoopBreak()
            elif op == "continue":
                raise _LoopContinue()

    def render(self, **context: Any) -> str:
        env: dict[str, Any] = {
            "raise_exception": _raise_exception,
            "strftime_now": lambda fmt: strftime_now(fmt, _clock=self._clock),
            "range": range,
            "len": len,
            "namespace": _Namespace,
        }
        env.update(context)
        filters = self._build_filters()
        out: list[str] = []
        self._exec(self._ast, env, filters, out)
        return "".join(out)


class ChatTemplateRenderer:
    """Jinja2-compatible chat template renderer with automatic pure-Python fallback."""

    def __init__(
        self,
        source: str,
        *,
        force_fallback: bool = False,
        clock: Callable[[], datetime.datetime] | None = None,
    ) -> None:
        self.source = source
        self.clock = clock
        self.using_jinja2 = bool(HAS_JINJA2 and not force_fallback)
        self._jinja_tpl: Any = None
        self._fallback_tpl: PurePythonTemplate | None = None

        if self.using_jinja2:
            env = ImmutableSandboxedEnvironment(
                trim_blocks=True,
                lstrip_blocks=True,
                extensions=["jinja2.ext.loopcontrols", _GenerationBlockExtension],
            )
            env.filters["tojson"] = tojson_filter
            env.filters["items"] = _items_filter
            env.globals["raise_exception"] = _raise_exception
            env.globals["strftime_now"] = lambda fmt: strftime_now(fmt, _clock=self.clock)
            self._jinja_tpl = env.from_string(source)
        else:
            self._fallback_tpl = PurePythonTemplate(source, clock=clock)

    def render(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        bos_token: str = "",
        eos_token: str = "",
        **kwargs: Any,
    ) -> str:
        ctx: dict[str, Any] = {
            "messages": list(messages),
            "tools": list(tools) if tools is not None else None,
            "documents": None,
            "add_generation_prompt": bool(add_generation_prompt),
            "bos_token": bos_token,
            "eos_token": eos_token,
        }
        ctx.update(kwargs)
        if self.using_jinja2:
            try:
                return str(self._jinja_tpl.render(**ctx))
            except TemplateRenderError:
                raise
            except Exception as exc:
                raise TemplateRenderError(str(exc)) from exc
        assert self._fallback_tpl is not None
        return self._fallback_tpl.render(**ctx)
