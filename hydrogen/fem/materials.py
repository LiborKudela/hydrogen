"""Materials as plain Python classes whose properties are UFL expressions.

A material property is either a class attribute (a constant) or a method that
returns a UFL expression.  Method arguments are bound **by name** from the FEM
context, so a property may depend on any subset of the fields, time and space:

    class Sand(Material):
        rho = 1650.0
        def k(self, T):        return 0.27 + 3.1e-4 * (T - 273.15)
        def cp(self, T):       return 750.0 + 0.42 * (T - 273.15)

    class Aging(Material):
        def k(self, T, t):     return 0.035 * (1 + 1e-6 * t)       # time
        def q(self, x):        return 1e3 * x[0]                     # space

Names that bind: every field name (``T``, ``phi``, ...), ``t`` (time), ``x``
(spatial coordinate) and any hydrogen-side parameter/input name of the model.

Inside ``declare_residual`` the per-region assignment is hidden behind a
`MaterialView` ``m``: ``m.k(T)`` is the piecewise expression
``sum(chi_region * k_region(...))``; positional arguments override the first
parameters of each material's method, the rest bind by name.  Properties may
also be used without a call (``m.rho * ...``) -- that is ``m.rho()``.

Enthalpy ``H(T) = int_{T_ref}^T cp dT`` is derived automatically (via SymPy) when
a material defines ``cp`` but not ``H``; it is what ``D(m.H(T))`` integrates, the
energy-conserving form of ``rho*cp*dT/dt`` for temperature-dependent ``cp``.
"""

from __future__ import annotations

import inspect

import sympy as sp
import ufl

__all__ = ["Material", "MaterialView"]

T_REF_DEFAULT = 293.15


class Material:
    """Base class; subclass and add constants / methods (see module doc)."""

    #: reference temperature of the auto-derived enthalpy ``H``
    T_ref = T_REF_DEFAULT

    def __init__(self, **constants):
        for k, v in constants.items():
            setattr(self, k, v)

    def has(self, prop: str) -> bool:
        if prop == "H":
            return hasattr(self, "H") or hasattr(self, "cp")
        return hasattr(self, prop)

    def __repr__(self):
        return f"{type(self).__name__}()"


def _bind(fn, positional, context, *, owner, prop):
    sig = inspect.signature(fn)
    params = [p for p in sig.parameters.values()
              if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    kwargs = {}
    for i, p in enumerate(params):
        if i < len(positional):
            kwargs[p.name] = positional[i]
        elif p.name in context:
            kwargs[p.name] = context[p.name]
        elif p.default is not p.empty:
            continue
        else:
            raise TypeError(
                f"{type(owner).__name__}.{prop}(): cannot bind argument {p.name!r}; "
                f"available names: {sorted(context)}")
    return fn(**kwargs)


# --- SymPy <-> UFL bridge (for the auto-derived enthalpy) ------------------ #
_SP2UFL = {
    sp.exp: ufl.exp, sp.log: ufl.ln, sp.sqrt: ufl.sqrt, sp.sin: ufl.sin,
    sp.cos: ufl.cos, sp.tan: ufl.tan, sp.tanh: ufl.tanh, sp.atan: ufl.atan,
    sp.sinh: ufl.sinh, sp.cosh: ufl.cosh, sp.erf: ufl.erf,
}


def sympy_to_ufl(expr, mapping: dict):
    """Translate a SymPy expression to UFL; ``mapping`` maps Symbols -> UFL."""
    if expr in mapping:
        return mapping[expr]
    if expr.is_Number:
        return float(expr)
    if expr.is_Add:
        out = sympy_to_ufl(expr.args[0], mapping)
        for a in expr.args[1:]:
            out = out + sympy_to_ufl(a, mapping)
        return out
    if expr.is_Mul:
        out = sympy_to_ufl(expr.args[0], mapping)
        for a in expr.args[1:]:
            out = out * sympy_to_ufl(a, mapping)
        return out
    if expr.is_Pow:
        b, e = expr.args
        return sympy_to_ufl(b, mapping) ** sympy_to_ufl(e, mapping)
    f = _SP2UFL.get(expr.func)
    if f is not None:
        return f(*[sympy_to_ufl(a, mapping) for a in expr.args])
    raise NotImplementedError(f"cannot translate {expr.func} to UFL")


def _enthalpy_expr(mat: Material, T_ufl, context):
    """``H = int_{T_ref}^T cp(T') dT'`` via SymPy (cp must be SymPy-traceable)."""
    cp = getattr(mat, "cp")
    if not callable(cp):
        return float(cp) * (T_ufl - mat.T_ref)
    Ts = sp.Symbol("T_", real=True)
    sig = inspect.signature(cp)
    names = [p for p in sig.parameters]
    if names != ["T"] and names[:1] != ["T"]:
        raise TypeError(
            f"{type(mat).__name__}: cannot auto-derive H from cp{tuple(names)}; "
            "cp must depend on T only, or define H(self, T) yourself")
    try:
        cp_sym = sp.sympify(cp(Ts))
    except Exception as exc:  # noqa: BLE001
        raise TypeError(
            f"{type(mat).__name__}: cp(T) is not SymPy-traceable ({exc}); define "
            "H(self, T) explicitly") from exc
    s = sp.Symbol("s_", real=True)
    H_sym = sp.integrate(cp_sym.subs(Ts, s), (s, mat.T_ref, Ts))
    return sympy_to_ufl(sp.expand(H_sym), {Ts: T_ufl})


class _Prop:
    """``m.<prop>``: callable, and usable directly as a UFL operand (== call())."""

    __slots__ = ("_view", "_name")

    def __init__(self, view, name):
        self._view, self._name = view, name

    def __call__(self, *positional):
        return self._view._evaluate(self._name, positional)

    def _e(self):
        return self()

    # arithmetic delegation so `m.rho * x` works without calling
    def __mul__(self, o):      return self._e() * o
    def __rmul__(self, o):     return o * self._e()
    def __add__(self, o):      return self._e() + o
    def __radd__(self, o):     return o + self._e()
    def __sub__(self, o):      return self._e() - o
    def __rsub__(self, o):     return o - self._e()
    def __truediv__(self, o):  return self._e() / o
    def __rtruediv__(self, o): return o / self._e()
    def __pow__(self, o):      return self._e() ** o
    def __neg__(self):         return -self._e()


class MaterialView:
    """Piecewise view over ``{region: Material}`` used inside the residual."""

    def __init__(self, assignments: dict, indicators: dict, context: dict):
        # assignments: region name -> Material; indicators: region -> DG0 Function
        self._assign = assignments
        self._chi = indicators
        self._ctx = context

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return _Prop(self, name)

    def _single(self, mat, name, positional):
        if name == "H" and not hasattr(mat, "H"):
            if not hasattr(mat, "cp"):
                return None
            T = positional[0] if positional else self._ctx.get("T")
            if T is None:
                raise TypeError("H needs the temperature: call m.H(T)")
            return _enthalpy_expr(mat, T, self._ctx)
        if not hasattr(mat, name):
            return None
        attr = getattr(mat, name)
        if callable(attr):
            return _bind(attr, positional, self._ctx, owner=mat, prop=name)
        return float(attr)

    def _evaluate(self, name, positional):
        terms = []
        for region, mat in self._assign.items():
            val = self._single(mat, name, positional)
            if val is None:
                continue
            terms.append(self._chi[region] * val)
        if not terms:
            raise AttributeError(f"no material defines property {name!r} "
                                 f"(materials: {self._assign})")
        out = terms[0]
        for t in terms[1:]:
            out = out + t
        return out
