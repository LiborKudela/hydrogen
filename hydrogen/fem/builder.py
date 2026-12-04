"""Python builder for FEM specs.

A thin, chainable front end that produces exactly the data of a FEM spec
(``docs/spec_format.md``), so a model written in Python saves to JSON and
loads back unchanged::

    b = (FEMBuilder()
         .box((0, 0, 0), (1.0, 0.1, 0.1), (20, 1, 1))
         .surface("hot", "isclose(x[0], 0.0)").surface("cold", "isclose(x[0], 1.0)")
         .parameter("T_hot", 400.0, "K")
         .material("all", k=15.0, rho=7900.0, cp=500.0)
         .field("T", initial=300.0)
         .term("storage", "m.rho * m.cp * D(f.T) * v.T * dx()")
         .term("conduction", "m.k * inner(grad(f.T), grad(v.T)) * dx()")
         .dirichlet("T", "hot", "p.T_hot")
         .bundle("cold_side", "cold", T_init=300.0)
         .output("T_cold_avg", "(f.T / 0.01) * ds('cold')"))
    model = b.build()          # a SpecFEM
    data = b.spec()            # plain dict (JSON-able)

Templates (phase F3) fill a builder; the user or agent then overrides any
entry.  Nothing here evaluates expressions -- validation and building happen
in `hydrogen.fem.spec`.
"""

from __future__ import annotations

import copy

__all__ = ["FEMBuilder"]


def _num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v


class FEMBuilder:
    def __init__(self, spec: dict | None = None):
        self._s = copy.deepcopy(spec) if spec else {}

    # -- output -------------------------------------------------------------
    def spec(self) -> dict:
        return copy.deepcopy(self._s)

    def validate(self) -> list[str]:
        from .spec import validate_fem_spec
        return validate_fem_spec(self._s)

    def build(self, **option_overrides):
        from .spec import SpecFEM
        return SpecFEM(self._s, **option_overrides)

    # -- domain ---------------------------------------------------------------
    def _dom(self):
        return self._s.setdefault("domain", {})

    def box(self, p0, p1, n, cell=None):
        m = {"kind": "box", "p0": list(p0), "p1": list(p1), "n": list(n)}
        if cell:
            m["cell"] = cell
        self._dom()["mesh"] = m
        return self

    def interval(self, x0, x1, n):
        self._dom()["mesh"] = {"kind": "interval", "x0": _num(x0), "x1": _num(x1), "n": int(n)}
        return self

    def mesh_file(self, path):
        self._dom()["mesh"] = {"kind": "file", "path": str(path)}
        return self

    def gmsh(self, plugin, path, **args):
        self._dom()["mesh"] = {"kind": "gmsh", "plugin": plugin, "path": str(path),
                               "args": args}
        return self

    def region(self, name, predicate):
        self._dom().setdefault("regions", {})[name] = predicate
        return self

    def surface(self, name, predicate, interior=False):
        self._dom().setdefault("surfaces", {})[name] = (
            {"expr": predicate, "interior": True} if interior else predicate)
        return self

    def group(self, name, members):
        self._dom().setdefault("groups", {})[name] = list(members)
        return self

    # -- model data -----------------------------------------------------------
    def parameter(self, name, value, unit=None, description=None):
        p = {"value": _num(value)}
        if unit:
            p["unit"] = unit
        if description:
            p["description"] = description
        self._s.setdefault("parameters", {})[name] = p
        return self

    def input(self, name, value=0.0, unit=None, require_connection=True):
        p = {"value": _num(value)}
        if unit:
            p["unit"] = unit
        if not require_connection:
            p["require_connection"] = False
        self._s.setdefault("inputs", {})[name] = p
        return self

    def material(self, region="all", plugin=None, params=None, **props):
        if plugin is not None:
            entry = {"plugin": plugin}
            if params:
                entry["params"] = dict(params)
        else:
            entry = {k: _num(v) for k, v in props.items()}
        self._s.setdefault("materials", {})[region] = entry
        return self

    def field(self, name, element=("Lagrange", 1), *, dynamic=True, initial=0.0,
              region=None, atol=None):
        f = {"element": [element[0], element[1]] + ([list(element[2])] if len(element) > 2 else [])}
        if not dynamic:
            f["dynamic"] = False
        f["initial"] = _num(initial)
        if region is not None:
            f["region"] = region
        if atol is not None:
            f["atol"] = float(atol)
        self._s.setdefault("fields", {})[name] = f
        return self

    def term(self, name, expr):
        terms = self._s.setdefault("residual", [])
        for t in terms:
            if t["name"] == name:
                t["expr"] = expr
                return self
        terms.append({"name": name, "expr": expr})
        return self

    def dirichlet(self, field, surface, value):
        self._s.setdefault("dirichlet", []).append(
            {"field": field, "surface": surface, "value": _num(value)})
        return self

    def bundle(self, name, surface, **kw):
        self._s.setdefault("interfaces", {})[name] = {"kind": "bundle", "surface": surface,
                                                      **{k: _num(v) for k, v in kw.items()}}
        return self

    def interface(self, name, surface, channels: dict, **kw):
        self._s.setdefault("interfaces", {})[name] = {
            "kind": "interface", "surface": surface,
            "channels": copy.deepcopy(channels), **kw}
        return self

    def output(self, name, expr=None, *, probe=None, at=None, component=None):
        if probe is not None:
            o = {"probe": probe, "at": [float(c) for c in at]}
            if component is not None:
                o["component"] = int(component)
        else:
            o = expr
        self._s.setdefault("outputs", {})[name] = o
        return self

    def options(self, **opts):
        self._s.setdefault("options", {}).update(opts)
        return self
