"""Fused template kernels: one numba loop over a template's instances.

The numba templates of `Model._jit_vectorised_templates` are written in
NumPy style -- each CSE line is a whole-array operation over the template's
instances, so a template of a few hundred lines allocates a few hundred
temporaries, and its outputs are then copied out and scattered into the
residual and the Jacobian values by fancy indexing.  A *fused* kernel is the
same straight-line code turned inside out:

    for c in range(n_inst):
        <placeholders read from the value vector by index>
        <the CSE lines on scalars>
        r[eqr[c]] = <residual>
        jv[G[k, c]] = <Jacobian entry k>          (k = 1 .. n_out-1)

so everything of one instance stays in registers, nothing is allocated and
the results land in place.  Two more savings come with it:

* a *residual-only* twin (dead code after the residual dropped) for the
  kept-Jacobian Newton iterations, which so far ran the full numba template
  and threw the Jacobian entries away;
* the property-table calls of one point -- ``rho(p, h)``, ``drho/dp(p, h)``,
  ``drho/dh(p, h)`` ... -- become one `_KS6` call returning all six
  components, so the table search and the patch are done once per point.

The kernels evaluate the identical floating-point expressions in the
identical order, so the residual and Jacobian values are bit-identical to
the array templates (`tests/test_fused.py`).  All fused kernels of a model
are written to ``<lambda cache>/fused/``, one generated module per template
(named by the hash of its text and of this file, so models sharing a
template share its compiled code), compiled with numba's disk cache.

*Power rewrite* (``HYDROGEN_FUSED_POW``, default on): ``b ** -1``, ``-2``,
``+-0.5``, ``-1.5``, ``-2.5`` become division / ``sqrt`` helpers (a ``pow``
costs ~18 ns, these ~3 ns; compiled with numpy's error model, so ``b = 0``
gives inf as ``pow`` does).  Changes results by rounding only, so with it
on the kernels no longer match the array templates bit for bit.

*Lookup inlining* (``Model.instantiate(numba_inline=...)``, `INLINE_MODES`):
which table lookups numba copies into every call site (``inline="always"``)
and which stay plain calls.  Inlining at numba's IR level deep-copies the
helper per call site, most of a first (cold-cache) build.  N=1000 front:
cold instantiate 22.6 s ("all", default) / 16.9 s ("value") / 14.0 s
("none"), run 2.55 / 2.69 / 2.82 s; warm instantiate 3 s for all three;
results bit-identical.

*Parallel compile* (`compile_parallel`): with a thread budget above one
(`hydrogen.parallel`, the UI's thread setting), the kernels numba's disk
cache lacks are compiled in that many worker processes
(`hydrogen._fused_worker`; numba compiles under the GIL) before the model
loads them from the cache.  N=1000 front, new kernels: instantiate
17.3 s (1) / 12.3 s (2) / 9.3 s (4) / 8.4 s (6 workers).

``HYDROGEN_FUSED=0`` keeps the array templates.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import inspect
import math
import os
import re
import sys

import numpy as np

__all__ = ["enabled", "kernel_sources", "build_module", "jac_map"]


def enabled() -> bool:
    return os.environ.get("HYDROGEN_FUSED", "1").strip().lower() not in (
        "0", "false", "off", "no")


# --------------------------------------------------------------------------- #
# scalar helpers the generated kernels import (inlined by numba)
# --------------------------------------------------------------------------- #
def _where_py(c, a, b):
    return a if c else b


def _tab_point_py(pk, hk, x, y, A, lim):
    """All six components ``(f, f_p, f_h, f_pp, f_ph, f_hh)`` of a table
    surface at one point -- the per-element body of
    `tabulated._tab_kernel_py`, operation for operation (same rounding)."""
    p_min, p_max, h_min, h_max = lim[0], lim[1], lim[2], lim[3]
    positive = lim[4] != 0.0
    log_p = lim[5] != 0.0
    nx2 = x.shape[0] - 2
    ny2 = y.shape[0] - 2
    pc = min(max(pk, p_min), p_max)
    hc = min(max(hk, h_min), h_max)
    xc = math.log(pc) if log_p else pc
    # cell of (xc, hc): direct index on a uniform grid (lim[6:10]), then
    # corrected against the stored nodes, so it is exactly the clipped
    # `searchsorted(x, xc) - 1` (binary search otherwise, or for NaN)
    if lim[7] != 0.0 and xc == xc:
        i = int((xc - lim[6]) * lim[7])
        if i < 0:
            i = 0
        elif i > nx2:
            i = nx2
        while i > 0 and xc <= x[i]:
            i -= 1
        while i < nx2 and xc > x[i + 1]:
            i += 1
    else:
        i = _CELL_SEARCH(x, xc)
    if lim[9] != 0.0 and hc == hc:
        j = int((hc - lim[8]) * lim[9])
        if j < 0:
            j = 0
        elif j > ny2:
            j = ny2
        while j > 0 and hc <= y[j]:
            j -= 1
        while j < ny2 and hc > y[j + 1]:
            j += 1
    else:
        j = _CELL_SEARCH(y, hc)
    hx = x[i + 1] - x[i]
    hy = y[j + 1] - y[j]
    u = (xc - x[i]) / hx
    v = (hc - y[j]) / hy
    s0 = s1 = s2 = s3 = 0.0
    d0 = d1 = d2 = d3 = 0.0
    e0 = e1 = e2 = e3 = 0.0
    for m in range(4):
        a0 = A[i, j, m, 0]
        a1 = A[i, j, m, 1]
        a2 = A[i, j, m, 2]
        a3 = A[i, j, m, 3]
        sv = ((a3 * v + a2) * v + a1) * v + a0
        sdv = (3.0 * a3 * v + 2.0 * a2) * v + a1
        sddv = 6.0 * a3 * v + 2.0 * a2
        if m == 0:
            s0, d0, e0 = sv, sdv, sddv
        elif m == 1:
            s1, d1, e1 = sv, sdv, sddv
        elif m == 2:
            s2, d2, e2 = sv, sdv, sddv
        else:
            s3, d3, e3 = sv, sdv, sddv
    f = ((s3 * u + s2) * u + s1) * u + s0
    fx = ((3.0 * s3 * u + 2.0 * s2) * u + s1) / hx
    fxx = (6.0 * s3 * u + 2.0 * s2) / (hx * hx)
    fy = (((d3 * u + d2) * u + d1) * u + d0) / hy
    fxy = ((3.0 * d3 * u + 2.0 * d2) * u + d1) / (hx * hy)
    fyy = (((e3 * u + e2) * u + e1) * u + e0) / (hy * hy)
    if log_p:
        ip = 1.0 / pc
        fpp = (fxx - fx) * ip * ip
        fp = fx * ip
        fph = fxy * ip
    else:
        fp, fpp, fph = fx, fxx, fxy
    dp = pk - pc
    dh = hk - hc
    if dp != 0.0 or dh != 0.0:
        # outside the window (rare): a call, never inlined
        return _TAB_EXTEND(f, fp, fy, fpp, fph, fyy, dp, dh, positive)
    return f, fp, fy, fpp, fph, fyy


# The lookups' rare paths, compiled as plain calls (never inlined): every
# inlined lookup would otherwise carry a copy of them, and numba types and
# lowers each copy anew (most of a first build).  Same operations, so the
# results are bit-identical to the inline forms.
def _cell_search_py(x, xc):
    """Cell of ``xc`` on a non-uniform axis (or NaN): the clipped
    ``searchsorted(x, xc) - 1``."""
    n2 = x.shape[0] - 2
    i = np.searchsorted(x, xc) - 1
    if i < 0:
        i = 0
    elif i > n2:
        i = n2
    return i


def _tab_extend_py(f, fp, fy, fpp, fph, fyy, dp, dh, positive):
    """C^1 extension of a lookup by ``(dp, dh)`` past the window edge:
    exponential for positive properties, linear otherwise."""
    if positive:
        uarg = (fp * dp + fy * dh) / f
        if uarg > 40.0:
            uarg = 40.0
        elif uarg < -40.0:
            uarg = -40.0
        g = math.exp(uarg)
        f *= g
        fp *= g
        fy *= g
        fpp *= g
        fph *= g
        fyy *= g
    else:
        f = f + fp * dp + fy * dh
    return f, fp, fy, fpp, fph, fyy


_CELL_SEARCH = None
_TAB_EXTEND = None


_TAB_POINT = None       # the compiled `_tab_point_py`, inlined
_TAB_POINT_CALL = None  # ... as a plain call (`_tab_value_py`'s rare outside path)


def _tab_value_py(pk, hk, x, y, A, lim):
    """The value component of `_tab_point_py` alone: inside the window the
    same operations on the value rows only; outside it (the C^1 extension
    needs the derivatives) the full point.  Bit-identical to
    ``_tab_point_py(...)[0]``."""
    p_min, p_max, h_min, h_max = lim[0], lim[1], lim[2], lim[3]
    pc = min(max(pk, p_min), p_max)
    hc = min(max(hk, h_min), h_max)
    if pk - pc != 0.0 or hk - hc != 0.0:
        # a call, never inlined: copying the large point lookup into every
        # inlined value lookup doubled the first compile
        return _TAB_POINT_CALL(pk, hk, x, y, A, lim)[0]
    log_p = lim[5] != 0.0
    nx2 = x.shape[0] - 2
    ny2 = y.shape[0] - 2
    xc = math.log(pc) if log_p else pc
    # cell of (xc, hc): direct index on a uniform grid (lim[6:10]), then
    # corrected against the stored nodes, so it is exactly the clipped
    # `searchsorted(x, xc) - 1` (binary search otherwise, or for NaN)
    if lim[7] != 0.0 and xc == xc:
        i = int((xc - lim[6]) * lim[7])
        if i < 0:
            i = 0
        elif i > nx2:
            i = nx2
        while i > 0 and xc <= x[i]:
            i -= 1
        while i < nx2 and xc > x[i + 1]:
            i += 1
    else:
        i = _CELL_SEARCH(x, xc)
    if lim[9] != 0.0 and hc == hc:
        j = int((hc - lim[8]) * lim[9])
        if j < 0:
            j = 0
        elif j > ny2:
            j = ny2
        while j > 0 and hc <= y[j]:
            j -= 1
        while j < ny2 and hc > y[j + 1]:
            j += 1
    else:
        j = _CELL_SEARCH(y, hc)
    hx = x[i + 1] - x[i]
    hy = y[j + 1] - y[j]
    u = (xc - x[i]) / hx
    v = (hc - y[j]) / hy
    s0 = ((A[i, j, 0, 3] * v + A[i, j, 0, 2]) * v + A[i, j, 0, 1]) * v + A[i, j, 0, 0]
    s1 = ((A[i, j, 1, 3] * v + A[i, j, 1, 2]) * v + A[i, j, 1, 1]) * v + A[i, j, 1, 0]
    s2 = ((A[i, j, 2, 3] * v + A[i, j, 2, 2]) * v + A[i, j, 2, 1]) * v + A[i, j, 2, 0]
    s3 = ((A[i, j, 3, 3] * v + A[i, j, 3, 2]) * v + A[i, j, 3, 1]) * v + A[i, j, 3, 0]
    return ((s3 * u + s2) * u + s1) * u + s0


_HELPERS = None


def helpers():
    """``{"_where": ..., "_tab_point": ...}``: the numba-compiled helpers
    (built on first use; the generated modules import them from here)."""
    global _HELPERS
    if _HELPERS is None:
        from numba import njit
        global _TAB_POINT, _TAB_POINT_CALL, _CELL_SEARCH, _TAB_EXTEND
        # the plain-call pieces first: the lookups resolve them as globals
        _CELL_SEARCH = njit(cache=True, nogil=True)(_cell_search_py)
        _TAB_EXTEND = njit(cache=True, nogil=True)(_tab_extend_py)
        _TAB_POINT = njit(cache=True, nogil=True, inline="always")(_tab_point_py)
        _TAB_POINT_CALL = njit(cache=True, nogil=True)(_tab_point_py)
        _HELPERS = {
            "_where": njit(cache=True, nogil=True, inline="always")(_where_py),
            "_tab_point": _TAB_POINT,
            "_tab_value": njit(cache=True, nogil=True, inline="always")(_tab_value_py),
            # the same lookups left to LLVM (`numba_inline`)
            "_tab_point_call": _TAB_POINT_CALL,
            "_tab_value_call": njit(cache=True, nogil=True)(_tab_value_py),
        }
        for name in _POW_FORMS.values():
            _HELPERS[name] = njit(cache=True, nogil=True, error_model="numpy")(
                globals()[name + "_py"])
    return _HELPERS


def __getattr__(name):            # `from hydrogen.fused import _where, _tab_point`
    if name in ("_where", "_tab_point", "_tab_value", "_tab_point_call", "_tab_value_call") \
            or name in _POW_FORMS.values():
        return helpers()[name]
    raise AttributeError(name)


# --------------------------------------------------------------------------- #
# source generation
# --------------------------------------------------------------------------- #
def _loads(node):
    return {n.id for n in ast.walk(node)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def pow_rewrite_enabled() -> bool:
    return os.environ.get("HYDROGEN_FUSED_POW", "1").strip().lower() not in (
        "0", "false", "off", "no")


# b ** e -> division / sqrt helpers (numpy error model: b = 0 gives inf,
# as pow does, not ZeroDivisionError; numba inlines them)
def _pw_m1_py(b):
    return 1.0 / b


def _pw_m2_py(b):
    return 1.0 / (b * b)


def _pw_h_py(b):
    return math.sqrt(b)


def _pw_mh_py(b):
    return 1.0 / math.sqrt(b)


def _pw_m15_py(b):
    return 1.0 / (b * math.sqrt(b))


def _pw_m25_py(b):
    return 1.0 / (b * b * math.sqrt(b))


_POW_FORMS = {-1.0: "_pw_m1", -2.0: "_pw_m2", 0.5: "_pw_h", -0.5: "_pw_mh",
              -1.5: "_pw_m15", -2.5: "_pw_m25"}


class _PowRewrite(ast.NodeTransformer):
    """``name ** c`` with ``c`` in `_POW_FORMS` -> the helper call."""

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if not (isinstance(node.op, ast.Pow) and isinstance(node.left, ast.Name)):
            return node
        e = node.right
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub) \
                and isinstance(e.operand, ast.Constant):
            val = e.operand.value
            val = -val if isinstance(val, (int, float)) and not isinstance(val, bool) else None
        elif isinstance(e, ast.Constant):
            val = e.value
        else:
            return node
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            return node
        form = _POW_FORMS.get(float(val))
        if form is None:
            return node
        return ast.Call(ast.Name(form, ast.Load()), [node.left], [])


class _Unsupported(ValueError):
    """The template source is not the straight-line shape expected."""


def _parse(src):
    tree = ast.parse(src)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise _Unsupported("not a single function")
    fdef = tree.body[0]
    *assigns, ret = fdef.body
    if (not isinstance(ret, ast.Return)
            or not isinstance(ret.value, (ast.List, ast.Tuple))
            or not ret.value.elts):
        raise _Unsupported("no tuple return")
    for a in assigns:
        if not (isinstance(a, ast.Assign) and len(a.targets) == 1
                and isinstance(a.targets[0], ast.Name)):
            raise _Unsupported("not straight-line assignments")
    return fdef, assigns, list(ret.value.elts)


def _calls_in(node, call_names):
    """The table calls in ``node``, outermost first."""
    return [n for n in ast.walk(node) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name) and n.func.id in call_names]


def _kernel(name, src, call_names, mode):
    """Source of one fused kernel and the free names it reads.

    ``mode``:

    * ``"full"`` -- ``name(_c0, _c1, _vals, _idx, _eqr, _r, _G, _jv,
      <tables>)``: residual and Jacobian entries of instances ``_c0`` to
      ``_c1 - 1`` (every instance writes only its own rows / entries, so
      ranges can run on different threads, `hydrogen.parallel`);
    * ``"res"`` -- ``name(_c0, _c1, _vals, _idx, _eqr, _r, <tables>)``: the
      residual;
    * ``"probe"`` -- ``name(_vals, _idx, _box, <tables>)``: the (p, h) box
      of every table call the residual makes (``_box[g] = p_min, p_max,
      h_min, h_max`` of table group ``g``; finite points with p > 0 only,
      as `TabulatedMedium._probe_note`), computing only what those
      arguments need.
    """
    fdef, assigns, outs = _parse(src)
    args = [a.arg for a in fdef.args.args]
    ph = [a for a in args if not a.startswith("_tab")]
    tabs = [a for a in args if a.startswith("_tab")]
    probe_only = {}                      # assign index -> statement probed, not kept
    if mode in ("res", "probe"):
        need = _loads(outs[0])
        keep = []
        for a in reversed(assigns):
            if a.targets[0].id in need:
                keep.append(a)
                need |= _loads(a.value)
        assigns = keep[::-1]
        outs = outs[:1]
    if mode == "probe":
        # keep what the call arguments need; a statement whose value is not
        # needed only has its calls probed
        need = set()
        for c in _calls_in(outs[0], call_names):
            for arg in c.args[:2]:
                need |= _loads(arg)
        keep = []
        for i in range(len(assigns) - 1, -1, -1):
            a = assigns[i]
            if a.targets[0].id in need:
                keep.append(a)
                need |= _loads(a.value)
            else:
                calls = _calls_in(a.value, call_names)
                if calls:
                    probe_only[len(keep)] = a
                    keep.append(None)
                    for c in calls:
                        for arg in c.args[:2]:
                            need |= _loads(arg)
        keep = keep[::-1]
        n = len(keep)
        probe_only = {n - 1 - k: v for k, v in probe_only.items()}
        assigns = keep

    # names read, BEFORE the table calls are grouped (their arguments move
    # into the `_tab_point` lines)
    used = set()
    for i, a in enumerate(assigns):
        if a is not None:
            used |= _loads(a.value)
        else:
            for c in _calls_in(probe_only[i].value, call_names):
                for arg in c.args[:2]:
                    used |= _loads(arg)
    for o in outs:
        if mode == "probe":
            for c in _calls_in(o, call_names):
                for arg in c.args[:2]:
                    used |= _loads(arg)
        else:
            used |= _loads(o)
    defined = set(args) | {a.targets[0].id for a in assigns if a is not None}
    free = used - defined - set(call_names) - {"where"}
    # one `_tab_point` per distinct (table, p, h); components from its tuple
    seen: dict = {}
    boxed: set = set()
    pre: dict = {}

    def _check(node):
        if (len(node.args) != 7 or not isinstance(node.args[6], ast.Constant)
                or node.keywords or not isinstance(node.args[2], ast.Name)):
            raise _Unsupported("unexpected table call")

    def _box_lines(at, node, key):
        if mode != "probe" or key in boxed:
            return
        boxed.add(key)
        g = node.args[2].id[len("_tab"):].split("_", 1)[0]
        p, h = ast.unparse(node.args[0]), ast.unparse(node.args[1])
        lines = pre.setdefault(at, [])
        lines += [f"_pp = {p}", f"_hh = {h}",
                  "if _pp > 0.0 and math.isfinite(_pp) and math.isfinite(_hh):"]
        for q, (op, v) in enumerate((("<", "_pp"), (">", "_pp"), ("<", "_hh"), (">", "_hh"))):
            lines += [f"    if {v} {op} _box[{g}, {q}]:", f"        _box[{g}, {q}] = {v}"]

    class _Group(ast.NodeTransformer):
        def __init__(self, at):
            self.at = at

        def visit_Call(self, node):
            self.generic_visit(node)
            if isinstance(node.func, ast.Name) and node.func.id in call_names:
                _check(node)
                key = ast.unparse(ast.Tuple(node.args[:6], ast.Load()))
                _box_lines(self.at, node, key)
                if key not in seen:
                    k = len(seen)
                    seen[key] = k
                    pre.setdefault(self.at, []).append(
                        ", ".join(f"_t{k}_{q}" for q in range(6))
                        + f" = _tab_point({key[1:-1]})")
                return ast.Name(f"_t{seen[key]}_{int(node.args[6].value)}", ast.Load())
            if isinstance(node.func, ast.Name) and node.func.id == "where":
                node.func = ast.Name("_where", ast.Load())
            return node

    def _probe_calls(at, node):
        """Probe the table calls of ``node`` without computing their values
        (arguments that themselves hold table calls are evaluated)."""
        for c in _calls_in(node, call_names):
            _check(c)
        top = []
        for c in _calls_in(node, call_names):
            if not any(c is not t and any(c is d for d in ast.walk(t)) for t in top):
                top.append(c)
        for c in top:
            c.args[:2] = [_Group(at).visit(arg) for arg in c.args[:2]]
            _box_lines(at, c, ast.unparse(ast.Tuple(c.args[:6], ast.Load())))

    powr = _PowRewrite().visit if pow_rewrite_enabled() else (lambda n: n)
    out_stmts = []
    for i, a in enumerate(assigns):
        if a is None:
            _probe_calls(i, probe_only[i].value)
            out_stmts.append(None)
        else:
            out_stmts.append(powr(_Group(i).visit(a)))
    if mode == "probe":
        _probe_calls(len(assigns), outs[0])
        outs = []
    else:
        outs = [powr(_Group(len(assigns)).visit(o)) for o in outs]

    # a lookup whose derivatives nothing reads computes the value only
    text = "\n".join([ast.unparse(a) for a in out_stmts if a is not None]
                     + [ast.unparse(o) for o in outs]
                     + [line for lines in pre.values() for line in lines
                        if not line.startswith("_t")])
    for k in range(len(seen)):
        if not any(re.search(rf"\b_t{k}_{q}\b", text) for q in range(1, 6)):
            head = ", ".join(f"_t{k}_{q}" for q in range(6)) + " = _tab_point("
            for lines in pre.values():
                for n, line in enumerate(lines):
                    if line.startswith(head):
                        lines[n] = f"_t{k}_0 = _tab_value(" + line[len(head):]

    I = "        "
    body = [f"{I}{p} = _vals[_idx[{k}, _c]]" for k, p in enumerate(ph) if p in used]
    for i, a in enumerate(out_stmts):
        body += [I + line for line in pre.get(i, [])]
        if a is not None:
            body.append(I + ast.unparse(a))
    body += [I + line for line in pre.get(len(out_stmts), [])]
    if outs:
        body.append(f"{I}_r[_eqr[_c]] = {ast.unparse(outs[0])}")
    for k in range(1, len(outs)):
        body.append(f"{I}_g = _G[{k}, _c]")
        body.append(f"{I}if _g >= 0:")
        body.append(f"{I}    _jv[_g] = {ast.unparse(outs[k])}")
    if not body:
        body.append(f"{I}pass")
    sig = {"full": ["_c0", "_c1", "_vals", "_idx", "_eqr", "_r", "_G", "_jv"],
           "res": ["_c0", "_c1", "_vals", "_idx", "_eqr", "_r"],
           "probe": ["_vals", "_idx", "_box"]}[mode] + tabs
    loop = "range(_idx.shape[1])" if mode == "probe" else "range(_c0, _c1)"
    text = ("@njit(cache=True, nogil=True)\n"
            f"def {name}({', '.join(sig)}):\n"
            f"    for _c in {loop}:\n" + "\n".join(body) + "\n")
    return text, free


#: ``numba_inline`` modes: the table lookups numba inlines into the kernels
#: (the others are calls LLVM may inline itself)
INLINE_MODES = {"value": ("_tab_value",), "all": ("_tab_value", "_tab_point"), "none": ()}
INLINE_DEFAULT = "all"


def check_inline(mode):
    """``mode`` (None -> `INLINE_DEFAULT`), or ValueError."""
    mode = INLINE_DEFAULT if mode is None else str(mode)
    if mode not in INLINE_MODES:
        raise ValueError(f"numba_inline must be one of {sorted(INLINE_MODES)}, got {mode!r}")
    return mode


def _apply_inline(text, mode):
    for fn in ("_tab_value", "_tab_point"):
        if fn not in INLINE_MODES[mode]:
            text = re.sub(rf"\b{fn}\(", f"{fn}_call(", text)
    return text


def kernel_sources(tid, src, call_names, inline=None, numpy_division=False):
    """``(full, residual, probe, free names)``: the sources of template
    ``tid``'s fused kernels, from its numba template source
    (`Model._numba_export`).  ``inline``: an `INLINE_MODES` key (None: the
    default).  ``numpy_division``: ``x / 0`` gives inf or NaN, as in the
    numpy template, instead of raising.  Raises ValueError when the source
    does not have the expected shape."""
    inline = check_inline(inline)
    call_names = set(call_names)
    full, f1 = _kernel(f"fused_full_{tid}", src, call_names, "full")
    res, f2 = _kernel(f"fused_res_{tid}", src, call_names, "res")
    probe, f3 = _kernel(f"fused_probe_{tid}", src, call_names, "probe")
    srcs = [_apply_inline(full, inline), _apply_inline(res, inline), probe]
    if numpy_division:
        srcs = [t.replace("@njit(cache=True, nogil=True)",
                          '@njit(cache=True, nogil=True, error_model="numpy")', 1) for t in srcs]
    return *srcs, f1 | f2 | f3


def _free_name_line(name):
    if name in ("numpy", "math"):
        return ""
    if name in ("nan", "inf", "pi", "e"):
        return f"{name} = {repr(float(getattr(np, name)))}" if name != "nan" \
            else "nan = float('nan')"
    if hasattr(np, name):
        return f"from numpy import {name}"
    raise _Unsupported(f"free name {name!r}")


def _import_kernel_file(text, folder):
    """Write ``text`` as ``<folder>/fz_<hash>.py`` (once: numba's cache keys
    on the file's mtime) and import it; the hash covers the text, this file
    and the numba version, so a change to any of them compiles anew."""
    import numba
    global _ME_DIGEST
    if _ME_DIGEST is None:
        with open(__file__) as fh:
            _ME_DIGEST = hashlib.sha1((fh.read() + numba.__version__).encode()).hexdigest()
    digest = hashlib.sha1((text + _ME_DIGEST).encode()).hexdigest()[:20]
    path = os.path.join(folder, f"fz_{digest}.py")
    if not os.path.exists(path):
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "w") as fh:
            fh.write(text)
        os.replace(tmp, path)
    modname = f"_hydrogen_fused_{digest}"
    mod = sys.modules.get(modname)
    if mod is None:
        spec = importlib.util.spec_from_file_location(modname, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[modname] = mod             # numba's cache re-imports it by name
        try:
            spec.loader.exec_module(mod)
        except Exception:
            sys.modules.pop(modname, None)
            raise
    return mod


_ME_DIGEST = None


def build_module(parts, cache_dir):
    """Write the generated kernels ``parts`` (``{tid: (full, res, probe,
    free)}``) under ``<cache_dir>/fused/`` and import them.  Returns a
    namespace with the kernels as attributes ``fused_full_<tid>``,
    ``fused_res_<tid>``, ``fused_probe_<tid>``.

    One file per template, its kernels named without the template id, so
    the file -- and numba's compiled code next to it -- depends on the
    template alone: another model with the same template (the same
    component, any size, any parameter values) loads it from the cache and
    only new templates compile."""
    import types
    folder = os.path.join(str(cache_dir), "fused")
    os.makedirs(folder, exist_ok=True)
    ns = types.SimpleNamespace()
    for tid in sorted(parts):
        *srcs, free = parts[tid]
        head = ["import math", "import numpy", "from numba import njit",
                "from hydrogen.fused import _where, _tab_point, _tab_value, "
                "_tab_point_call, _tab_value_call, " + ", ".join(_POW_FORMS.values())]
        head += sorted(line for line in map(_free_name_line, free) if line)
        body = "\n\n".join(
            src.replace(f"def fused_{kind}_{tid}(", f"def fused_{kind}(", 1)
            for kind, src in zip(("full", "res", "probe"), srcs))
        mod = _import_kernel_file("\n".join(head) + "\n\n\n" + body, folder)
        for kind in ("full", "res", "probe"):
            setattr(ns, f"fused_{kind}_{tid}", getattr(mod, f"fused_{kind}"))
    return ns


def is_cached(disp, sig):
    """Does numba's disk cache hold ``disp`` compiled for the argument types
    ``sig``?  (False when it cannot tell.)"""
    try:
        cache = disp._cache
        key = cache._index_key(tuple(sig), disp.targetctx.codegen())
        return key in cache._cache_file._load_index()
    except Exception:                              # noqa: BLE001 - "compile it"
        return False


def _compile_cost(disp):
    """Rough relative compile time of a generated kernel: its length plus
    its inlined table lookups (most of a kernel's compile)."""
    try:
        src = inspect.getsource(disp.py_func)
    except (OSError, TypeError):
        return 1.0
    return (1.0 + src.count("\n") / 40.0 + 4.0 * src.count("_tab_point(")
            + 3.0 * src.count("_tab_value("))


def compile_parallel(kernels, workers, timeout=900.0):
    """Compile ``kernels`` (``[(dispatcher, argument types)]``, generated
    kernels of `build_module`) that numba's disk cache does not hold yet,
    in up to ``workers`` processes (`hydrogen._fused_worker`); the caller's
    first calls then load them from the cache.  numba compiles under the
    GIL, so threads would not help.  Returns the number of kernels sent;
    never raises -- what a worker could not compile, the caller compiles
    on its first call as before."""
    todo = [(d, tuple(sig)) for d, sig in kernels if not is_cached(d, sig)]
    workers = min(int(workers), len(todo))
    if workers < 2:
        return 0
    import pickle
    import subprocess
    import tempfile
    # largest first onto the least loaded worker
    load = [0.0] * workers
    parts = [[] for _ in range(workers)]
    for cost, d, sig in sorted(((_compile_cost(d), d, sig) for d, sig in todo),
                               key=lambda t: -t[0]):
        k = load.index(min(load))
        load[k] += cost
        modname = d.py_func.__module__
        parts[k].append((sys.modules[modname].__file__, modname, d.py_func.__name__, sig))
    here = os.path.dirname(os.path.abspath(__file__))
    worker = os.path.join(here, "_fused_worker.py")
    # the cache this process reads (numba fixes it at import, the
    # environment may have changed since)
    import numba
    env = dict(os.environ)
    env.pop("NUMBA_CACHE_DIR", None)
    if numba.config.CACHE_DIR:
        env["NUMBA_CACHE_DIR"] = str(numba.config.CACHE_DIR)
    procs = []
    with tempfile.TemporaryDirectory(prefix="hydrogen_fz_") as tmp:
        try:
            for k, part in enumerate(parts):
                job = os.path.join(tmp, f"job{k}.pkl")
                with open(job, "wb") as fh:
                    pickle.dump(here, fh)
                    pickle.dump(part, fh)
                # -P: the script's folder (this package) stays off sys.path
                procs.append(subprocess.Popen(
                    [sys.executable, "-P", worker, job],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, env=env))
            for proc in procs:
                proc.wait(timeout=timeout)
        except Exception:                          # noqa: BLE001 - serial fallback
            pass
        finally:
            for proc in procs:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
    return len(todo)


def jac_map(n_out, n_inst, jout, jcol, jg):
    """``G[k, c]``: the Jacobian-value slot of output ``k`` of instance
    ``c`` (-1: not stored), from a plan's ``(jout, jcol, jg)`` scatter."""
    G = np.full((int(n_out), int(n_inst)), -1, dtype=np.int64)
    if len(jg):
        G[np.asarray(jout), np.asarray(jcol)] = np.asarray(jg, dtype=np.int64)
    return G


def cache_hits(fn):
    """True when numba loaded ``fn``'s compiled code from the disk cache."""
    stats = getattr(fn, "stats", None)
    return sum(getattr(stats, "cache_hits", {}).values()) > 0


def source_of(fn):
    return getattr(fn, "__hydrogen_source__", None) or inspect.getsource(fn)
