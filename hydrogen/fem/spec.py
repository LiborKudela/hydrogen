"""FEM blocks described as data (the ``"fem"`` section of a system spec).

`SpecFEM(spec)` is a `FEMModel` whose declarations -- mesh, regions,
materials, fields, residual, Dirichlet BCs, interfaces, outputs, parameters,
inputs and solver options -- all come from a plain dict (JSON on disk); see
``docs/spec_format.md``.  Material laws, weak-form terms, BC values, outputs
and mesh predicates are restricted expressions (`hydrogen.expr`), never
``eval``.  `validate_fem_spec` reports every problem with its spec path
before anything is built; `SpecFEM.to_spec()` returns the spec back.
"""

from __future__ import annotations

import copy
import inspect
import math

import numpy as np
import sympy as sp
import ufl

from ..expr import ExprError, evaluate, names_used, parse
from .interfaces import Average, Distributed, Input, Integral, LocalFlux, Mean, UniformFlux
from .materials import Material, _Prop
from .mesh import FEMMesh
from .model import FEMModel, Field, PointProbe, _NamedMeasure
from .options import OPTIONS, validate_options
from .partition import AlongPath, ByFunction, ByTags, Whole

__all__ = ["SpecFEM", "validate_fem_spec", "FEMSpecError", "UFL_FUNCTIONS"]

SPEC_KEYS = ("options", "domain", "parameters", "inputs", "materials", "fields",
             "residual", "dirichlet", "interfaces", "outputs", "description",
             "integration_factor")


class FEMSpecError(ValueError):
    """A FEM spec that does not validate; ``errors`` lists every problem with
    its spec path."""

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("invalid FEM spec:\n  " + "\n  ".join(self.errors))


# --------------------------------------------------------------------------
# function namespaces
# --------------------------------------------------------------------------
UFL_FUNCTIONS = {
    "grad": ufl.grad, "div": ufl.div, "curl": ufl.curl, "inner": ufl.inner,
    "dot": ufl.dot, "outer": ufl.outer, "jump": ufl.jump, "avg": ufl.avg,
    "sqrt": ufl.sqrt, "exp": ufl.exp, "ln": ufl.ln, "sin": ufl.sin, "cos": ufl.cos,
    "tan": ufl.tan, "tanh": ufl.tanh, "atan": ufl.atan, "erf": ufl.erf,
    "abs": abs, "conditional": ufl.conditional, "lt": ufl.lt, "gt": ufl.gt,
    "le": ufl.le, "ge": ufl.ge, "max_value": ufl.max_value,
    "min_value": ufl.min_value, "Identity": ufl.Identity, "sym": ufl.sym,
    "tr": ufl.tr, "as_vector": ufl.as_vector, "nabla_grad": ufl.nabla_grad,
    "nabla_div": ufl.nabla_div, "pi": math.pi,
}
#: material laws used with SymPy arguments (auto-derived enthalpy H = int cp dT)
SYMPY_FUNCTIONS = {
    "sqrt": sp.sqrt, "exp": sp.exp, "ln": sp.log, "sin": sp.sin, "cos": sp.cos,
    "tan": sp.tan, "tanh": sp.tanh, "atan": sp.atan, "erf": sp.erf, "abs": sp.Abs,
    "pi": sp.pi,
}
NUMPY_FUNCTIONS = {
    "isclose": np.isclose, "sqrt": np.sqrt, "exp": np.exp, "abs": np.abs,
    "sin": np.sin, "cos": np.cos, "minimum": np.minimum, "maximum": np.maximum,
    "where": np.where, "hypot": np.hypot, "arctan2": np.arctan2, "pi": math.pi,
    "floor": np.floor, "clip": np.clip, "logical_and": np.logical_and,
    "logical_or": np.logical_or, "logical_not": np.logical_not,
    "near": lambda a, b, tol=1e-8: np.abs(a - b) <= tol,
}
_HELPERS = ("weak_dirichlet", "two_point_flux", "upwind_flux", "cell_centres")
_CHANNELS = {"Average": Average, "Mean": Mean, "Integral": Integral,
             "LocalFlux": LocalFlux, "Input": Input, "UniformFlux": UniformFlux,
             "Distributed": Distributed}


def _ok_ids(*objs):
    return {id(o) for o in objs}


def _func_ok(allowed_ids):
    def ok(fn):
        return (id(fn) in allowed_ids or isinstance(fn, (_Prop, _NamedMeasure, ufl.Measure))
                or getattr(fn, "_spec_allowed", False))
    return ok


_UFL_IDS = _ok_ids(*UFL_FUNCTIONS.values())
_NP_IDS = _ok_ids(*NUMPY_FUNCTIONS.values())
_SP_IDS = _ok_ids(*SYMPY_FUNCTIONS.values()) | _ok_ids(*UFL_FUNCTIONS.values())


def _allowed(fn):
    """Mark ``fn`` callable from spec expressions (wrapped: bound methods
    cannot carry attributes)."""
    def call(*args, **kw):
        return fn(*args, **kw)
    call._spec_allowed = True
    call.__name__ = getattr(fn, "__name__", "fn")
    return call


def _with_signature(fn, names):
    fn.__signature__ = inspect.Signature(
        [inspect.Parameter(n, inspect.Parameter.POSITIONAL_OR_KEYWORD) for n in names])
    return fn


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------
def _expr_ok(text, where, errors):
    try:
        parse(text)
        return True
    except ExprError as exc:
        errors.append(f"{where}: {exc}")
        return False


def validate_fem_spec(spec: dict, where: str = "fem") -> list[str]:
    """Every problem with ``spec`` (empty list: valid).  Checks structure,
    types, option values, expression syntax and cross references between
    sections; mesh-dependent checks (named regions of a loaded mesh) happen at
    build time."""
    e = []
    if not isinstance(spec, dict):
        return [f"{where}: must be an object"]
    for k in spec:
        if k not in SPEC_KEYS:
            e.append(f"{where}.{k}: unknown section; known: {list(SPEC_KEYS)}")
    e += validate_options(spec.get("options", {}), f"{where}.options")

    dom = spec.get("domain")
    surfaces, regions = set(), set()
    if not isinstance(dom, dict) or not isinstance(dom.get("mesh"), dict):
        e.append(f"{where}.domain.mesh: required (kind box / interval / file / gmsh)")
    else:
        m = dom["mesh"]
        kind = m.get("kind")
        need = {"box": ("p0", "p1", "n"), "interval": ("x0", "x1", "n"),
                "file": ("path",), "gmsh": ("plugin", "path")}
        if kind not in need:
            e.append(f"{where}.domain.mesh.kind: {kind!r} is not one of {list(need)}")
        else:
            for key in need[kind]:
                if key not in m:
                    e.append(f"{where}.domain.mesh.{key}: required for kind {kind!r}")
        for sec, store in (("regions", regions), ("surfaces", surfaces)):
            for name, pred in (dom.get(sec) or {}).items():
                store.add(name)
                text = pred.get("expr") if isinstance(pred, dict) else pred
                if text is not None and not (isinstance(text, str)
                                             and _expr_ok(text, f"{where}.domain.{sec}.{name}", e)):
                    if not isinstance(text, str):
                        e.append(f"{where}.domain.{sec}.{name}: predicate must be an "
                                 "expression string")
        for g, members in (dom.get("groups") or {}).items():
            if not isinstance(members, list):
                e.append(f"{where}.domain.groups.{g}: must be a list of names")
        if kind in ("file", "gmsh"):
            surfaces = regions = None        # names come with the mesh: checked at build

    params = set((spec.get("parameters") or {}))
    inputs = set((spec.get("inputs") or {}))
    for sec in ("parameters", "inputs"):
        for name, p in (spec.get(sec) or {}).items():
            if not isinstance(p, dict) or "value" not in p:
                e.append(f"{where}.{sec}.{name}: needs {{'value': ...}}")
            elif not isinstance(p["value"], (int, float)):
                e.append(f"{where}.{sec}.{name}.value: must be a number")

    fields = spec.get("fields")
    if not isinstance(fields, dict) or not fields:
        e.append(f"{where}.fields: at least one field is required")
        fields = {}
    for name, f in fields.items():
        if not isinstance(f, dict):
            e.append(f"{where}.fields.{name}: must be an object")
            continue
        el = f.get("element", ["Lagrange", 1])
        if not (isinstance(el, list) and len(el) >= 2 and isinstance(el[0], str)
                and isinstance(el[1], int)):
            e.append(f"{where}.fields.{name}.element: expected [family, degree] or "
                     f"[family, degree, shape], got {el!r}")
        if f.get("region") is not None and regions is not None and f["region"] not in regions:
            e.append(f"{where}.fields.{name}.region: unknown region {f['region']!r}")
        ini = f.get("initial", 0.0)
        if isinstance(ini, str) and ini not in params:
            _expr_ok(ini, f"{where}.fields.{name}.initial", e)
        for k in f:
            if k not in ("element", "dynamic", "initial", "region", "atol"):
                e.append(f"{where}.fields.{name}.{k}: unknown key")

    for region, props in (spec.get("materials") or {}).items():
        if regions is not None and region != "all" and region not in regions:
            e.append(f"{where}.materials.{region}: unknown region")
        if not isinstance(props, dict):
            e.append(f"{where}.materials.{region}: must be an object")
            continue
        if "plugin" in props:
            continue
        for k, v in props.items():
            if isinstance(v, str):
                _expr_ok(v, f"{where}.materials.{region}.{k}", e)
            elif not isinstance(v, (int, float)):
                e.append(f"{where}.materials.{region}.{k}: number or expression")

    factor = spec.get("integration_factor")
    if isinstance(factor, str):
        _expr_ok(factor, f"{where}.integration_factor", e)
    elif factor is not None and not isinstance(factor, (int, float)):
        e.append(f"{where}.integration_factor: number or expression of x")

    res = spec.get("residual")
    if not isinstance(res, list) or not res:
        e.append(f"{where}.residual: a non-empty list of terms is required")
        res = []
    seen = set()
    for i, term in enumerate(res):
        w = f"{where}.residual[{i}]"
        if not isinstance(term, dict) or "expr" not in term:
            e.append(f"{w}: needs {{'name': ..., 'expr': ...}}")
            continue
        nm = term.get("name", f"term{i}")
        if nm in seen:
            e.append(f"{w}.name: duplicate term name {nm!r}")
        seen.add(nm)
        _expr_ok(term["expr"], f"{w}.expr", e)

    for i, bc in enumerate(spec.get("dirichlet") or []):
        w = f"{where}.dirichlet[{i}]"
        if not isinstance(bc, dict) or not {"field", "surface", "value"} <= set(bc):
            e.append(f"{w}: needs field, surface, value")
            continue
        if bc["field"] not in fields:
            e.append(f"{w}.field: unknown field {bc['field']!r}")
        if surfaces is not None and bc["surface"] not in surfaces:
            e.append(f"{w}.surface: unknown surface {bc['surface']!r}")
        if isinstance(bc["value"], str):
            _expr_ok(bc["value"], f"{w}.value", e)

    for name, I in (spec.get("interfaces") or {}).items():
        w = f"{where}.interfaces.{name}"
        if not isinstance(I, dict) or I.get("kind") not in ("bundle", "interface"):
            e.append(f"{w}.kind: 'bundle' or 'interface'")
            continue
        if surfaces is not None and I.get("surface") not in surfaces:
            e.append(f"{w}.surface: unknown surface {I.get('surface')!r}")
        if I["kind"] == "interface":
            for ch, c in (I.get("channels") or {}).items():
                if not isinstance(c, dict) or c.get("channel") not in _CHANNELS:
                    e.append(f"{w}.channels.{ch}: 'channel' must be one of {list(_CHANNELS)}")
                    continue
                for key in ("expr", "q", "w"):
                    if isinstance(c.get(key), str):
                        _expr_ok(c[key], f"{w}.channels.{ch}.{key}", e)
                fld = c.get("field")
                if fld is not None and fld not in fields:
                    e.append(f"{w}.channels.{ch}.field: unknown field {fld!r}")

    for name, out in (spec.get("outputs") or {}).items():
        w = f"{where}.outputs.{name}"
        if isinstance(out, str):
            _expr_ok(out, w, e)
        elif isinstance(out, dict) and "probe" in out:
            _expr_ok(out["probe"], f"{w}.probe", e)
            if not (isinstance(out.get("at"), list) and all(isinstance(c, (int, float))
                                                           for c in out["at"])):
                e.append(f"{w}.at: point coordinates required")
        else:
            e.append(f"{w}: an expression or {{'probe': ..., 'at': [...]}}")
    return e


# --------------------------------------------------------------------------
# the model
# --------------------------------------------------------------------------
class SpecFEM(FEMModel):
    """A FEM block built from a spec dict (see module doc)."""

    def __init__(self, spec: dict, **option_overrides):
        errors = validate_fem_spec(spec)
        if errors:
            raise FEMSpecError(errors)
        self._spec = copy.deepcopy(spec)
        opts = dict(spec.get("options") or {})
        opts.update(option_overrides)
        bad = validate_options(opts)
        if bad:
            raise FEMSpecError(bad)
        self._field_order = list(spec["fields"])
        super().__init__(**opts)

    # -- round trip ---------------------------------------------------------
    def to_spec(self) -> dict:
        return copy.deepcopy(self._spec)

    # -- helpers ------------------------------------------------------------
    def _np_env(self, x):
        return dict(NUMPY_FUNCTIONS, x=x)

    def _predicate(self, text):
        def pred(x):
            return np.asarray(evaluate(text, self._np_env(x), _func_ok(_NP_IDS)), dtype=bool)
        return pred

    def _helpers(self):
        if not hasattr(self, "_helper_ns"):
            ns = type("ModelHelpers", (), {})()
            for h in _HELPERS:
                setattr(ns, h, _allowed(getattr(self, h)))
            self._helper_ns = ns
        return self._helper_ns

    # -- declarations ---------------------------------------------------------
    def declare_mesh(self, comm):
        dom = self._spec["domain"]
        m = dom["mesh"]
        kind = m["kind"]
        if kind == "box":
            fm = FEMMesh.box(comm, tuple(m["p0"]), tuple(m["p1"]), tuple(m["n"]),
                             **({"cell": m["cell"]} if "cell" in m else {}))
        elif kind == "interval":
            fm = FEMMesh.interval(comm, float(m["x0"]), float(m["x1"]), int(m["n"]))
        elif kind == "file":
            fm = FEMMesh.load(m["path"], comm)
        else:
            from ..plugins import lookup
            build = lookup(m["plugin"], kind="mesh")
            fm = FEMMesh.from_gmsh(build, m["path"], comm, kwargs=m.get("args") or {})
        for name, pred in (dom.get("regions") or {}).items():
            fm.tag_region(name, self._predicate(pred))
        for name, pred in (dom.get("surfaces") or {}).items():
            if isinstance(pred, dict):
                fm.tag_surface(name, self._predicate(pred["expr"]),
                               boundary_only=not pred.get("interior", False))
            else:
                fm.tag_surface(name, self._predicate(pred))
        missing = []
        for f in self._spec["fields"].values():
            r = f.get("region")
            if r is not None and r not in fm.regions and r not in getattr(fm, "groups", {}):
                missing.append(f"field region {r!r}")
        if missing:
            raise FEMSpecError([f"fem.domain: the mesh has no {m}" for m in missing])
        return fm

    def declare_regions(self):
        return dict(self._spec["domain"].get("groups") or {})

    def declare_components(self):
        for name, p in (self._spec.get("parameters") or {}).items():
            self.add_parameter(name, float(p["value"]), p.get("unit"), p.get("description"))
        for name, p in (self._spec.get("inputs") or {}).items():
            self.add_input(name, float(p["value"]), p.get("unit"),
                           require_connection=p.get("require_connection", True))
        for name, I in (self._spec.get("interfaces") or {}).items():
            part = self._partition(I.get("partition"))
            if I["kind"] == "bundle":
                kw = {k: I[k] for k in ("n", "field", "T_init", "Q_atol") if k in I}
                self.add_interface_bundle(name, I["surface"], partition=part, **kw)
            else:
                chans = {ch: self._channel(c) for ch, c in I["channels"].items()}
                kw = {k: I[k] for k in ("n", "initial", "depth", "axisymmetric",
                                        "cross_section", "flow_orientation", "atol") if k in I}
                port = I.get("port", "auto")
                if port != "auto":
                    from .. import ports as _ports
                    port = getattr(_ports, port)
                self.add_interface(name, I["surface"], chans, partition=part, port=port, **kw)

    def _partition(self, p):
        if p is None:
            return None
        kind = p.get("kind")
        if kind == "whole":
            return Whole()
        if kind == "along":
            return AlongPath(np.asarray(p["path"], dtype=float), int(p["n"]))
        if kind == "tags":
            return ByTags(list(p["surfaces"]))
        if kind == "function":
            text = p["expr"]
            return ByFunction(int(p["n"]), lambda x: np.asarray(
                evaluate(text, self._np_env(x), _func_ok(_NP_IDS)), dtype=np.int64))
        raise FEMSpecError([f"partition kind {kind!r}: whole / along / tags / function"])

    def _hook_fn(self, text, avail):
        """A callable for an interface hook bound by argument name (`_bind_hook`)."""
        names = [n for n in ("f", "v", "m", "p", "x", "n", "model", "u", "dx", "ds")
                 if n in names_used(text)]

        def fn(**kw):
            env = dict(UFL_FUNCTIONS, **kw)
            if "model" in env:
                env["model"] = self._helpers()
            return evaluate(text, env, _func_ok(_UFL_IDS))
        return _with_signature(fn, names)

    def _channel(self, c):
        cls = _CHANNELS[c["channel"]]
        if cls is Average or cls is UniformFlux:
            return cls(c["field"])
        if cls is Input:
            return cls()
        if cls in (Mean, Integral):
            return cls(self._hook_fn(c["expr"], None))
        if cls is LocalFlux:
            return cls(c["field"], self._hook_fn(c["q"], None))
        return cls(c["field"], self._hook_fn(c["w"], None))

    def declare_materials(self):
        from ..plugins import lookup
        out = {}
        for region, props in (self._spec.get("materials") or {}).items():
            if "plugin" in props:
                cls = lookup(props["plugin"], kind="material")
                out[region] = cls(**(props.get("params") or {}))
                continue
            consts = {k: float(v) for k, v in props.items() if isinstance(v, (int, float))}
            mat = Material(**consts)
            for k, v in props.items():
                if isinstance(v, str):
                    setattr(mat, k, self._material_law(region, k, v, consts))
            out[region] = mat
        return out

    def _material_law(self, region, prop, text, consts):
        fields = self._field_order
        params = list((self._spec.get("parameters") or {})) + list(self._spec.get("inputs") or {})
        used = names_used(text)
        order = [n for n in fields if n in used]
        order += [n for n in ("t", "x") if n in used]
        order += [n for n in params if n in used and n not in consts]
        known = set(UFL_FUNCTIONS) | set(consts) | set(order)
        unknown = used - known
        if unknown:
            raise FEMSpecError([f"fem.materials.{region}.{prop}: unknown name(s) "
                                f"{sorted(unknown)} (fields {fields}, parameters {params}, "
                                f"constants {sorted(consts)}, t, x)"])

        def law(*args, **kw):
            vals = dict(zip(order, args))
            vals.update(kw)
            symbolic = any(isinstance(a, sp.Basic) for a in vals.values())
            env = dict(SYMPY_FUNCTIONS if symbolic else UFL_FUNCTIONS)
            env.update(consts)
            env.update(vals)
            return evaluate(text, env, _func_ok(_SP_IDS if symbolic else _UFL_IDS))
        return _with_signature(law, order)

    def declare_fields(self):
        out = {}
        params = self._spec.get("parameters") or {}
        for name, f in self._spec["fields"].items():
            el = f.get("element", ["Lagrange", 1])
            element = (el[0], el[1]) if len(el) == 2 else (el[0], el[1], tuple(el[2]))
            ini = f.get("initial", 0.0)
            if isinstance(ini, str) and ini not in params:
                text = ini
                ini = (lambda t: (lambda x: np.broadcast_to(
                    np.asarray(evaluate(t, self._np_env(x), _func_ok(_NP_IDS)), dtype=float),
                    x.shape[1:]).copy()))(text)
            out[name] = Field(element, dynamic=f.get("dynamic", True), initial=ini,
                              region=f.get("region"), atol=f.get("atol", 1e-6))
        return out

    def declare_integration_factor(self, x):
        w = self._spec.get("integration_factor")
        if isinstance(w, str):
            w = evaluate(w, dict(UFL_FUNCTIONS, x=x), _func_ok(_UFL_IDS))
        return w

    def declare_residual(self, f, v, m, D, dx, ds, dS, p, x, n, t):
        env = dict(UFL_FUNCTIONS, f=f, v=v, m=m, D=_allowed(D), dx=dx, ds=ds, dS=dS,
                   p=p, x=x, n=n, t=t, model=self._helpers())
        ok = _func_ok(_UFL_IDS)
        F = None
        self._residual_terms = {}
        for i, term in enumerate(self._spec["residual"]):
            val = evaluate(term["expr"], env, ok)
            self._residual_terms[term.get("name", f"term{i}")] = val
            F = val if F is None else F + val
        return F

    def declare_dirichlet(self, p, x):
        out = []
        for bc in self._spec.get("dirichlet") or []:
            val = bc["value"]
            if isinstance(val, str):
                if "x" in names_used(val):
                    text = val
                    val = (lambda t: (lambda X: np.broadcast_to(
                        np.asarray(evaluate(t, dict(NUMPY_FUNCTIONS, x=X,
                                                    p=self._param_values()),
                                            _func_ok(_NP_IDS)), dtype=float),
                        X.shape[1:]).copy()))(text)
                else:
                    val = evaluate(val, dict(UFL_FUNCTIONS, p=p), _func_ok(_UFL_IDS))
            out.append((bc["field"], bc["surface"], val))
        return out

    def _param_values(self):
        vals = {k: float(v["value"]) for k, v in (self._spec.get("parameters") or {}).items()}
        return type("P", (), vals)()

    def declare_outputs(self, f, m, dx, ds, dS, p, x, n):
        env = dict(UFL_FUNCTIONS, f=f, m=m, dx=dx, ds=ds, dS=dS, p=p, x=x, n=n,
                   model=self._helpers())
        ok = _func_ok(_UFL_IDS)
        out = {}
        for name, o in (self._spec.get("outputs") or {}).items():
            if isinstance(o, str):
                out[name] = evaluate(o, env, ok)
            else:
                out[name] = PointProbe(evaluate(o["probe"], env, ok), tuple(o["at"]),
                                       component=o.get("component"))
        return out


def option_names():
    return list(OPTIONS)
