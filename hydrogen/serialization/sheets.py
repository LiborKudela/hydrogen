"""Reusable sheets: composites defined once and placed many times.

A spec may carry a top-level ``sheets`` table::

    "sheets": {
      "cooling_loop": {
        "parameters": {"D": {"value": 0.02, "unit": "m"},
                       "A": {"value": "pi * D**2 / 4"}},        # derived
        "ports": {"inlet": "pipe.inlet", "outlet": "pipe.outlet"},
        "components": {"pipe": {"type": "Pipe", "medium": "water",
                                "params": {"D": "$D", "L": 5.0}}},
        "connections": [...], "nets": [...], "variables": {...}
      }
    }

and place it with ``{"type": "sheet:cooling_loop", "params": {"D": 0.03}}``.

`expand_sheets` turns every placement into an ordinary inline composite
(``"type": "Model"``) before validation and building: parameters are resolved
(instance overrides, then derived values evaluated as restricted expressions
of the others, cycles reported) and substituted -- a string equal to
``"$name"`` becomes the number, ``$name`` inside a longer string (an
expression, e.g. in a FEM spec) becomes its literal value.  Each expanded
composite keeps ``"__sheet__": {"name", "params"}`` so the UI can show which
sheet a block came from.  Sheets may place other sheets; recursion is
reported.  Global nets are collected on the way (paths made absolute) and
returned to the root.
"""

from __future__ import annotations

import copy
import math
import re

from ..expr import ExprError, evaluate, names_used

__all__ = ["expand_sheets", "SHEET_PREFIX"]

SHEET_PREFIX = "sheet:"
_REF = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")
_FUNCS = {"pi": math.pi, "sqrt": math.sqrt, "exp": math.exp, "log": math.log,
          "sin": math.sin, "cos": math.cos, "min": min, "max": max, "abs": abs}


def _resolve_params(defs: dict, given: dict, where: str, errors: list) -> dict:
    raw = {}
    for name, d in (defs or {}).items():
        raw[name] = d.get("value") if isinstance(d, dict) else d
    for name, v in (given or {}).items():
        if name not in raw:
            errors.append(f"{where}.params.{name}: the sheet has no parameter {name!r} "
                          f"(parameters: {sorted(raw)})")
            continue
        raw[name] = v
    vals = {}
    pending = dict(raw)
    while pending:
        progressed = False
        for name, v in list(pending.items()):
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                vals[name] = v
                del pending[name]
                progressed = True
                continue
            if not isinstance(v, str):
                errors.append(f"{where}: parameter {name!r} must be a number or an "
                              f"expression, got {v!r}")
                del pending[name]
                continue
            text = v.replace("$", "")
            try:
                deps = names_used(text) - set(_FUNCS)
            except ExprError as exc:
                errors.append(f"{where}: parameter {name!r}: {exc}")
                del pending[name]
                continue
            unknown = deps - set(raw)
            if unknown:
                errors.append(f"{where}: parameter {name!r} = {v!r} uses unknown "
                              f"name(s) {sorted(unknown)}")
                del pending[name]
                continue
            if deps <= set(vals):
                try:
                    vals[name] = float(evaluate(text, dict(_FUNCS, **vals)))
                except ExprError as exc:
                    errors.append(f"{where}: parameter {name!r}: {exc}")
                del pending[name]
                progressed = True
        if not progressed:
            errors.append(f"{where}: circular parameter definitions: {sorted(pending)}")
            break
    return vals


def _substitute(obj, params: dict, where: str, errors: list):
    if isinstance(obj, dict):
        return {k: _substitute(v, params, where, errors) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_substitute(v, params, where, errors) for v in obj]
    if isinstance(obj, str) and "$" in obj:
        m = _REF.fullmatch(obj)
        if m:
            name = m.group(1)
            if name not in params:
                errors.append(f"{where}: {obj!r} refers to no sheet parameter "
                              f"(parameters: {sorted(params)})")
                return obj
            return params[name]

        def rep(mm):
            name = mm.group(1)
            if name not in params:
                errors.append(f"{where}: {obj!r} refers to unknown sheet parameter "
                              f"{name!r}")
                return mm.group(0)
            return repr(float(params[name]))
        return _REF.sub(rep, obj)
    return obj


def expand_sheets(spec: dict, errors: list) -> tuple[dict, list]:
    """``(expanded spec, global nets)``; problems appended to ``errors``."""
    sheets = spec.get("sheets") or {}
    global_nets = []

    def walk_composite(cspec, path, where, stack):
        out = dict(cspec)
        nets = []
        for net in cspec.get("nets", []) or []:
            if isinstance(net, dict) and net.get("scope") == "global":
                global_nets.append({**net, "ports": [
                    (f"{path}." if path else "") + p for p in net.get("ports", [])],
                    "where": f"{where}.nets"})
            else:
                nets.append(net)
        if "nets" in cspec:
            out["nets"] = nets
        comps = {}
        for name, child in (cspec.get("components") or {}).items():
            cpath = f"{path}.{name}" if path else name
            comps[name] = walk_component(child, cpath, f"{where}.{name}", stack)
        if "components" in cspec:
            out["components"] = comps
        return out

    def walk_component(cspec, path, where, stack):
        if not isinstance(cspec, dict):
            return cspec
        ctype = cspec.get("type", "")
        if isinstance(ctype, str) and ctype.startswith(SHEET_PREFIX):
            name = ctype[len(SHEET_PREFIX):]
            sdef = sheets.get(name)
            if sdef is None:
                errors.append(f"{where}: unknown sheet {name!r} (sheets: {sorted(sheets)})")
                return cspec
            if name in stack:
                errors.append(f"{where}: sheet {name!r} places itself "
                              f"({' -> '.join(stack + [name])})")
                return cspec
            params = _resolve_params(sdef.get("parameters"), cspec.get("params"),
                                     where, errors)
            body = {k: copy.deepcopy(sdef[k]) for k in
                    ("components", "connections", "nets", "variables") if k in sdef}
            body = _substitute(body, params, f"{where} (sheet {name!r})", errors)
            out = {"type": "Model", **body}
            if sdef.get("ports"):
                out["exposed_ports"] = dict(sdef["ports"])
            if "medium" in cspec:
                out["medium"] = cspec["medium"]
            out["__sheet__"] = {"name": name, "params": params}
            return walk_composite(out, path, where, stack + [name])
        if ctype == "Model":
            return walk_composite(cspec, path, where, stack)
        return cspec

    for name, sdef in sheets.items():
        if not isinstance(sdef, dict):
            errors.append(f"sheets.{name}: must be an object")
    root = walk_composite(spec, "", "<root>", [])
    root.pop("sheets", None)
    return root, global_nets
