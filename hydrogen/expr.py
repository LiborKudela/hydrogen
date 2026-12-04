"""Restricted expressions for specs: Python syntax, evaluated without ``eval``.

Spec values such as a material law ``"0.27 + 3.1e-4*(T - 273.15)"``, a weak
form term ``"m.k * inner(grad(f.T), grad(v.T)) * dx()"`` or a surface
predicate ``"isclose(x[0], 0.0)"`` are parsed with :mod:`ast` and evaluated by
walking a whitelist of node types:

* numbers and strings, names, tuples / lists;
* ``+ - * / ** %``, unary ``+ -``, comparisons, ``and`` / ``or`` / ``not``
  (element-wise: ``&``, ``|``, ``~``, so they also work on arrays);
* ``a if c else b`` is NOT allowed (use ``conditional(...)`` in UFL);
* attribute access ``obj.name`` where ``name`` does not start with ``_``;
* subscripts with a constant index (``x[0]``);
* calls -- only of objects the caller marks callable (a whitelisted function
  namespace plus whatever context objects are passed in, e.g. measures).

Nothing else parses: no lambdas, comprehensions, imports, assignments,
starred arguments or dunder access.  Errors are `ExprError` with the
expression and the offending piece.
"""

from __future__ import annotations

import ast
import functools
import operator

__all__ = ["ExprError", "parse", "names_used", "evaluate", "Expr"]


class ExprError(ValueError):
    """A spec expression that does not parse, uses something not allowed, or
    refers to an unknown name."""


_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_CMP = {
    ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
    ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne,
}
_ALLOWED = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp, ast.Call,
    ast.Name, ast.Load, ast.Attribute, ast.Constant, ast.Subscript, ast.Tuple,
    ast.List, ast.keyword, ast.And, ast.Or, ast.Not,
) + tuple(_BINOPS) + tuple(_UNARY) + tuple(_CMP)


@functools.lru_cache(maxsize=4096)
def parse(text: str) -> ast.Expression:
    """Parse and check ``text``; cached."""
    if not isinstance(text, str):
        raise ExprError(f"expression must be a string, got {type(text).__name__}")
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as exc:
        raise ExprError(f"{text!r}: syntax error ({exc.msg})") from None
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise ExprError(f"{text!r}: {type(node).__name__} is not allowed in "
                            "spec expressions")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ExprError(f"{text!r}: attribute {node.attr!r} is not allowed")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ExprError(f"{text!r}: name {node.id!r} is not allowed")
        if isinstance(node, ast.Constant) and not isinstance(
                node.value, (int, float, complex, str, bool)) and node.value is not None:
            raise ExprError(f"{text!r}: constant {node.value!r} is not allowed")
        if isinstance(node, ast.Call):
            if any(isinstance(a, ast.Starred) for a in node.args) or \
                    any(k.arg is None for k in node.keywords):
                raise ExprError(f"{text!r}: *args / **kwargs are not allowed")
    return tree


def names_used(text: str) -> set:
    """Top-level names referenced by ``text`` (``f.T`` -> ``f``)."""
    return {n.id for n in ast.walk(parse(text)) if isinstance(n, ast.Name)}


class _Eval:
    def __init__(self, text, env, callable_ok):
        self.text = text
        self.env = env
        self.callable_ok = callable_ok

    def err(self, msg):
        return ExprError(f"{self.text!r}: {msg}")

    def __call__(self, node):
        m = getattr(self, "_" + type(node).__name__)
        return m(node)

    def _Expression(self, n):
        return self(n.body)

    def _Constant(self, n):
        return n.value

    def _Name(self, n):
        try:
            return self.env[n.id]
        except KeyError:
            avail = ", ".join(sorted(k for k in self.env if not k.startswith("_")))
            raise self.err(f"unknown name {n.id!r} (available: {avail})") from None

    def _Attribute(self, n):
        obj = self(n.value)
        try:
            return getattr(obj, n.attr)
        except AttributeError:
            raise self.err(f"{n.attr!r} is not defined on {ast.unparse(n.value)}") from None

    def _Subscript(self, n):
        obj = self(n.value)
        idx = self(n.slice)
        return obj[idx]

    def _Tuple(self, n):
        return tuple(self(e) for e in n.elts)

    def _List(self, n):
        return [self(e) for e in n.elts]

    def _BinOp(self, n):
        return _BINOPS[type(n.op)](self(n.left), self(n.right))

    def _UnaryOp(self, n):
        v = self(n.operand)
        if isinstance(n.op, ast.Not):
            return ~v if not isinstance(v, bool) else (not v)
        return _UNARY[type(n.op)](v)

    def _Compare(self, n):
        left = self(n.left)
        out = None
        for op, comp in zip(n.ops, n.comparators):
            right = self(comp)
            r = _CMP[type(op)](left, right)
            out = r if out is None else (out & r)
            left = right
        return out

    def _BoolOp(self, n):
        vals = [self(v) for v in n.values]
        op = operator.and_ if isinstance(n.op, ast.And) else operator.or_
        return functools.reduce(op, vals)

    def _Call(self, n):
        fn = self(n.func)
        if not self.callable_ok(fn):
            raise self.err(f"{ast.unparse(n.func)} cannot be called here")
        args = [self(a) for a in n.args]
        kwargs = {k.arg: self(k.value) for k in n.keywords}
        return fn(*args, **kwargs)


#: evaluation errors reported as `ExprError` (others propagate unchanged)
_USER_ERRORS = (TypeError, ValueError, ArithmeticError, AttributeError, KeyError,
                IndexError, NameError, LookupError)


def _default_callable_ok(fn):
    return callable(fn)


def evaluate(text: str, env: dict, callable_ok=None):
    """Evaluate ``text`` with names from ``env``.  ``callable_ok(obj)`` decides
    which objects may be called (default: anything callable that ``env``
    exposes -- the caller controls ``env``)."""
    tree = parse(text)
    try:
        return _Eval(text, env, callable_ok or _default_callable_ok)(tree)
    except ExprError:
        raise
    except _USER_ERRORS as exc:     # report with the expression; anything else
        raise ExprError(f"{text!r}: {type(exc).__name__}: {exc}") from exc
        # (e.g. a library's internal control-flow exception) propagates


class Expr:
    """A parsed expression bound to nothing yet: ``Expr(text)(env)``."""

    __slots__ = ("text",)

    def __init__(self, text: str):
        parse(text)
        self.text = text

    @property
    def names(self) -> set:
        return names_used(self.text)

    def __call__(self, env: dict, callable_ok=None):
        return evaluate(self.text, env, callable_ok)

    def __repr__(self):
        return f"Expr({self.text!r})"
