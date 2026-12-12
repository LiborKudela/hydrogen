"""Equations as *(shape, symbol tuple)* pairs during instantiate.

A shape is an equation with its symbols replaced by placeholders
``_jac_ph_0 .. _jac_ph_{n-1}`` (first-occurrence order); an equation instance
is the shape id plus the tuple of real symbols that fill the placeholders.
The N cells of a segmented pipe, or the M copies of a component, then share a
handful of shapes, and the reduction passes of `Model.instantiate` work on
shapes once and on symbol tuples per instance:

* substituting ``x -> expr`` into an equation is a dictionary lookup keyed by
  (shape, shapes of the substituted pieces, coincidence pattern of the
  resulting symbols); only the first instance of each key builds SymPy;
* linear classification, duplicate signatures, derivatives and solved forms
  are computed per shape (and pivot slot) and reused for every instance.

No SymPy tree is built per instance; trees are materialised only where a
stage needs one (substitutions handed to the raw-variable reconstruction, and
FEM rows inspected by external blocks).

Reducers here mirror `Model.remove_trivial_equations`,
`remove_duplicate_equations`, `remove_linear_block_equations` and
`remove_output_only_equations` (kept as the SymPy reference path, selected
with ``HYDROGEN_SHAPED=0``).
"""

from __future__ import annotations

import contextvars
from collections.abc import Mapping

import sympy as sp

#: store active while `Model.collect_equations` runs in shaped mode
ACTIVE_STORE = contextvars.ContextVar("hydrogen_shape_store", default=None)


class Pre(tuple):
    """An equation already in shaped form ``(sid, symbols)``, emitted by a
    component's `declare_equations` while a store is active."""
    __slots__ = ()


def free_of(eq):
    """Free symbols of a SymPy equation or a `Pre`."""
    return set(eq[1]) if type(eq) is Pre else eq.free_symbols


class CellTemplate:
    """Equations of one cell, renamed per cell.  Components with N identical
    cells build the cell once and call `rename(mapping)` per cell: with a
    store active this yields pre-shaped rows (no SymPy work per cell),
    otherwise a structural leaf swap under ``evaluate(False)``."""

    def __init__(self, eqs):
        self.eqs = list(eqs)
        self.store = ACTIVE_STORE.get()
        self.shaped = ([self.store.shape(e) for e in self.eqs]
                       if self.store is not None else None)

    def rename(self, mapping):
        if self.store is None:
            with sp.evaluate(False):
                return [eq.xreplace(mapping) for eq in self.eqs]
        store = self.store
        apply = store.apply
        ren = {}
        exprs = {}
        for k, v in mapping.items():
            if isinstance(v, sp.Symbol):
                ren[k] = v
            else:                                  # an expression, e.g. (z_i + z_j)/2
                exprs[k] = store.shape(v)
        get = ren.get
        return [Pre(apply(sid, tuple([get(x, x) for x in lt]), exprs))
                for sid, lt in self.shaped]

_PH: list = []
_PH_INDEX: dict = {}
_Q: list = []
_Q_INDEX: dict = {}
_C: list = []


def ph(k):
    """Placeholder ``k`` -- the same symbols the template lambdify uses."""
    while len(_PH) <= k:
        s = sp.Symbol(f"_jac_ph_{len(_PH)}", real=True)
        _PH_INDEX[s] = len(_PH)
        _PH.append(s)
    return _PH[k]


def _q(k):
    while len(_Q) <= k:
        s = sp.Symbol(f"_shp_q_{len(_Q)}", real=True)
        _Q_INDEX[s] = len(_Q)
        _Q.append(s)
    return _Q[k]


def _c(k):
    """Rank symbols: their names sort in rank order (zero padded), so an
    expression over them is ordered by SymPy exactly like the same
    expression over real symbols with the same relative name order."""
    while len(_C) <= k:
        _C.append(sp.Symbol(f"_shp_c_{len(_C):07d}", real=True))
    return _C[k]


class ShapeStore:
    """Registry of equation shapes plus per-shape analysis caches."""

    def __init__(self):
        self.T = []          # sid -> template expression over ph(0..n-1)
        self.n = []          # sid -> number of placeholders
        self._key = {}       # structural token key -> sid
        self._tpl = {}       # template expression -> sid
        self._memo = {}      # composition key -> (sid, index tuple)
        self.cache = {}      # per-shape analyses (classification, splits, ...)

    # -- shapes -------------------------------------------------------------
    def shape(self, eq):
        """``(sid, symbols)`` of a SymPy expression (or a `Pre`)."""
        if type(eq) is Pre:
            return eq[0], eq[1]
        if not isinstance(eq, sp.Basic):
            eq = sp.sympify(eq)
        sym_order = []
        sym_to_idx = {}
        tokens = []
        tok = tokens.append
        stack = [eq]
        Symbol = sp.Symbol
        while stack:
            node = stack.pop()
            if isinstance(node, Symbol):
                i = sym_to_idx.get(node)
                if i is None:
                    i = sym_to_idx[node] = len(sym_order)
                    sym_order.append(node)
                tok(i)
                continue
            if node.is_Number:
                # tagged: a bare number must not equal a symbol's index
                # (Integer(0) == 0 would give `x = 0` the key of `x = y`)
                tok((type(node), node))
                continue
            args = node.args
            tok((type(node), len(args)))
            stack.extend(reversed(args))
        key = tuple(tokens)
        sid = self._key.get(key)
        if sid is None:
            T = (eq.xreplace({s: ph(k) for k, s in enumerate(sym_order)})
                 if sym_order else eq)
            sid = self._tpl.get(T)
            if sid is None:
                sid = len(self.T)
                self.T.append(T)
                self.n.append(len(sym_order))
                self._tpl[T] = sid
            self._key[key] = sid
        return sid, tuple(sym_order)

    def expr(self, sid, tup):
        """Materialise one instance as a SymPy expression."""
        T = self.T[sid]
        if not tup:
            return T
        return T.xreplace({ph(k): s for k, s in enumerate(tup)})

    def is_number(self, sid):
        return self.n[sid] == 0 and self.T[sid].is_Number

    # -- composition --------------------------------------------------------
    def apply(self, sid, tup, subs=None):
        """Instance ``(sid, tup)`` with ``subs`` (symbol -> ``(sid, tup)``)
        substituted; also merges repeated symbols in ``tup``."""
        hit = False
        if subs:
            for s in tup:
                if s in subs:
                    hit = True
                    break
        if not hit and len(set(tup)) == len(tup):
            return sid, tup
        flat = []
        spec = []
        for s in tup:
            r = subs.get(s) if hit else None
            if r is None:
                spec.append(-1)
                flat.append(s)
            else:
                spec.append(r[0])
                flat.extend(r[1])
        U = []
        pos = {}
        P = []
        for s in flat:
            j = pos.get(s)
            if j is None:
                j = pos[s] = len(U)
                U.append(s)
            P.append(j)
        key = (sid, tuple(spec), tuple(P))
        res = self._memo.get(key)
        if res is None:
            pieces = {}
            at = 0
            for k, rs in enumerate(spec):
                if rs == -1:
                    pieces[ph(k)] = _q(P[at])
                    at += 1
                else:
                    m = self.n[rs]
                    R = self.T[rs]
                    pieces[ph(k)] = (R.xreplace({ph(j): _q(P[at + j]) for j in range(m)})
                                     if m else R)
                    at += m
            E = self.T[sid].xreplace(pieces)
            nsid, qs = self.shape(E)
            res = (nsid, tuple(_Q_INDEX[q] for q in qs))
            self._memo[key] = res
        nsid, idx = res
        return nsid, tuple(U[i] for i in idx)

    def rename(self, sid, tup, mapping):
        """Rename symbols (``mapping``: symbol -> symbol, ``None`` keeps)."""
        new = []
        for s in tup:
            m = mapping.get(s)
            new.append(s if m is None else m)
        return self.apply(sid, tuple(new))

    def solved(self, key, c0, coeffs, kp, slots):
        """Shape of ``-(c0 + sum_{k != kp} c_k ph_k) / c_kp`` (memoised by
        ``key``) as ``(sid, slot indices)``."""
        res = self.cache.get(key)
        if res is None:
            rest = -c0
            for k in slots:
                if k == kp:
                    continue
                rest = rest - coeffs[k] * ph(k)
            sol = rest / coeffs[kp]
            rsid, rph = self.shape(sol)
            res = (rsid, tuple(_PH_INDEX[p] for p in rph))
            self.cache[key] = res
        return res

    def classify(self, sid, mask, classify_linear):
        """`Model._classify_linear` of a shape, coefficients keyed by slot
        (zero coefficients dropped).  ``mask``: which slots are parameters
        (parameter-coefficient mode) or ``None``."""
        key = ("lin", sid, mask)
        if key in self.cache:
            return self.cache[key]
        pset = None if mask is None else {ph(k) for k, m in enumerate(mask) if m}
        res = classify_linear(self.T[sid], pset)
        if res is not None:
            c0, coeffs = res
            res = (c0, {_PH_INDEX[s]: c for s, c in coeffs.items() if c != 0})
        self.cache[key] = res
        return res


class LazySubs(Mapping):
    """``symbol -> SymPy expression`` view of shaped substitutions
    (``symbol -> (sid, symbols)``): each expression is materialised on first
    access.  Holds only the shape templates (not the whole store), so the
    store's caches can be released after instantiate."""

    def __init__(self, store, shaped):
        self._d = dict(shaped)
        self._T = store.T

    def __getitem__(self, k):
        v = self._d[k]
        if type(v) is tuple:
            sid, tup = v
            T = self._T[sid]
            v = T.xreplace({ph(i): s for i, s in enumerate(tup)}) if tup else T
            self._d[k] = v
        return v

    def __iter__(self):
        return iter(self._d)

    def __len__(self):
        return len(self._d)

    def __contains__(self, k):
        return k in self._d

    def __reduce__(self):
        return (dict, (dict(self.items()),))


class LazyEquations:
    """Read-only sequence view that materialises instances on access."""

    def __init__(self, store, eqs):
        self._store = store
        self._eqs = eqs

    def __len__(self):
        return len(self._eqs)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self._store.expr(*e) for e in self._eqs[i]]
        return self._store.expr(*self._eqs[i])

    def __iter__(self):
        for e in self._eqs:
            yield self._store.expr(*e)


# ---------------------------------------------------------------------------
# substitution maps (symbol -> (sid, tup))
# ---------------------------------------------------------------------------
def close_substitutions(store, subs):
    """Shaped `Model._close_substitutions`: every value afterwards only
    references symbols that are not keys."""
    keys = set(subs)
    cache = {}
    visiting = set()

    def deps_of(v):
        return [s for s in v[1] if s in keys]

    def resolve(root):
        stack = [(root, False)]
        while stack:
            k, expanded = stack.pop()
            if k in cache:
                continue
            v = subs[k]
            deps = deps_of(v)
            if expanded:
                visiting.discard(k)
                cache[k] = store.apply(v[0], v[1], {d: cache[d] for d in deps}) \
                    if deps else v
                continue
            todo = [d for d in deps if d not in cache]
            if not todo:
                cache[k] = store.apply(v[0], v[1], {d: cache[d] for d in deps}) \
                    if deps else v
                continue
            if k in visiting:
                raise ValueError(f"Cycle in trivial-equation substitutions involving {k}")
            visiting.add(k)
            stack.append((k, True))
            for d in todo:
                if d in visiting:
                    raise ValueError(f"Cycle in trivial-equation substitutions involving {d}")
                stack.append((d, False))
        return cache[root]

    for k in list(subs):
        subs[k] = resolve(k)
    return subs


def apply_to_equations(store, eqs, subs, drop=()):
    keys = subs.keys()
    out = []
    for i, e in enumerate(eqs):
        if i in drop:
            continue
        if keys.isdisjoint(e[1]):
            out.append(e)
        else:
            out.append(store.apply(e[0], e[1], subs))
    return out


def compose_into(store, improve, pass_subs):
    """``improve[k] := improve[k] with pass_subs`` for all keys, then merge."""
    keys = pass_subs.keys()
    for k, v in improve.items():
        if not keys.isdisjoint(v[1]):
            improve[k] = store.apply(v[0], v[1], pass_subs)
    improve.update(pass_subs)


def _mirror(store, sol, current_to_prev):
    return store.rename(sol[0], sol[1], current_to_prev)


# ---------------------------------------------------------------------------
# reducers
# ---------------------------------------------------------------------------
def remove_trivial(model, store, eqs, var_symbols, allow_param_coeffs=False):
    from .model import Model
    var_symbols_list = list(var_symbols)
    var_set = set(var_symbols_list)
    raw_var_set = set(model.raw_var_symbols)
    diff_state_set = model._differential_state_symbols()
    current_to_prev = {v.symbol: v.prev_symbol for v in model.raw_vars_references}
    param_set = set(model.raw_param_symbols) if allow_param_coeffs else None
    dynamic = model._dynamic_param_symbols() if allow_param_coeffs else set()
    subs = {}
    new = []
    removed = set()
    print("Identifying trivial equations (structural, shaped)")
    for e in eqs:
        sid, tup = e
        mask = None if param_set is None else tuple(s in param_set for s in tup)
        cl = store.classify(sid, mask, Model._classify_linear)
        if cl is None:
            new.append(e)
            continue
        c0, coeffs = cl
        if allow_param_coeffs:
            if not (len(coeffs) == 2
                    or (len(coeffs) == 1 and getattr(c0, "free_symbols", set()))):
                new.append(e)
                continue
        elif len(coeffs) != 2:
            new.append(e)
            continue
        cands = [k for k in coeffs
                 if tup[k] in raw_var_set and tup[k] in var_set
                 and tup[k] not in removed and tup[k] not in diff_state_set]
        if allow_param_coeffs:
            cands = [k for k in cands
                     if getattr(coeffs[k], "is_Number", False) and coeffs[k] != 0]
        if not cands:
            new.append(e)
            continue
        k1 = min(cands, key=lambda k: tup[k].name)
        rsid, slots = store.solved(("triv", sid, mask, k1), c0, coeffs, k1, list(coeffs))
        sol = (rsid, tuple(tup[j] for j in slots))
        if allow_param_coeffs and not dynamic.isdisjoint(sol[1]):
            new.append(e)
            continue
        v1 = tup[k1]
        subs[v1] = sol
        removed.add(v1)
        p = current_to_prev.get(v1)
        if p is not None:
            subs[p] = _mirror(store, sol, current_to_prev)
            removed.add(p)
    if subs:
        print(f"Closing {len(subs)} substitutions")
        close_substitutions(store, subs)
        keys = subs.keys()
        n_app = sum(1 for e in new if not keys.isdisjoint(e[1]))
        new = apply_to_equations(store, new, subs)
        print(f"Applying substitutions to {n_app}/{len(new)} equations "
              f"(skipped {len(new) - n_app} disjoint)")
    else:
        print("No substitutions applied")
    return new, [v for v in var_symbols_list if v not in removed], subs


def _split(store, sid, k):
    key = ("split", sid, k)
    if key in store.cache:
        return store.cache[key]
    T = store.T[sid]
    p = ph(k)
    res = None
    coeff = T.coeff(p, 1)
    if coeff != 0 and p not in coeff.free_symbols:
        rest = T - coeff * p
        if p not in rest.free_symbols:
            res = (coeff, rest)
    store.cache[key] = res
    return res


def _dup_signature(store, sid, k, ranks, split):
    """``(coeff, rest)`` over rank symbols, sign-canonical (as the SymPy
    path does on the real expressions; rank symbols keep SymPy's ordering)."""
    key = ("dsig", sid, k, ranks)
    res = store.cache.get(key)
    if res is None:
        coeff, rest = split
        others = [j for j in range(store.n[sid]) if j != k]
        cm = {ph(j): _c(r) for j, r in zip(others, ranks)}
        coeff = coeff.xreplace(cm)
        rest = rest.xreplace(cm)
        try:
            if coeff.could_extract_minus_sign():
                coeff, rest = -coeff, -rest
        except AttributeError:
            if coeff < 0:
                coeff, rest = -coeff, -rest
        res = (coeff, rest)
        store.cache[key] = res
    return res


def _dup_candidates(store, eqs, eligible):
    """``{equation index: [(pivot symbol, signature), ...]}`` for
    `remove_duplicates`, pivots in slot order.  A pivot is an eligible symbol
    whose equation shares its other symbols with at least one more
    (equation, eligible symbol) pair and whose shape splits linearly in it;
    the signature is the sign-canonical ``(coeff, rest)`` over the other
    symbols ranked by name, plus those symbols (as integer ids) in name order.

    Computed per shape with arrays: symbols are numbered, the "other
    symbols" set of a pair is keyed by a 64-bit hash sum (a collision can
    only add a candidate; candidates still match on their exact signature),
    and name ranks come from one global sort."""
    import numpy as np
    sym_id = {}
    syms = []
    groups = {}
    for idx, (sid, tup) in enumerate(eqs):
        ids = []
        for x in tup:
            i = sym_id.get(x)
            if i is None:
                i = sym_id[x] = len(syms)
                syms.append(x)
            ids.append(i)
        g = groups.get(sid)
        if g is None:
            g = groups[sid] = ([], [])
        g[0].append(idx)
        g[1].append(ids)
    if not syms:
        return {}
    n_sym = len(syms)
    elig = np.fromiter((x in eligible for x in syms), dtype=bool, count=n_sym)
    rnd = np.random.default_rng(0x5EED).integers(
        0, np.iinfo(np.uint64).max, size=n_sym, dtype=np.uint64, endpoint=True)
    nrank = np.empty(n_sym, dtype=np.int64)
    nrank[sorted(range(n_sym), key=lambda i: syms[i].name)] = np.arange(n_sym)

    mats = {}
    all_keys = []
    for sid, (rows, ids) in groups.items():
        n = store.n[sid]
        if n == 0:
            continue
        M = np.asarray(ids, dtype=np.int64).reshape(len(rows), n)
        H = rnd[M]
        with np.errstate(over="ignore"):
            K = H.sum(axis=1, dtype=np.uint64)[:, None] - H
        E = elig[M]
        mats[sid] = (np.asarray(rows, dtype=np.int64), M, K, E)
        all_keys.append(K[E])
    if not all_keys:
        return {}
    uk, uc = np.unique(np.concatenate(all_keys), return_counts=True)

    out = {}
    for sid, (rows, M, K, E) in mats.items():
        n = M.shape[1]
        for k in range(n):
            sel = E[:, k]
            if not sel.any():
                continue
            kk = K[sel, k]
            pos = np.searchsorted(uk, kk)
            sel_idx = np.flatnonzero(sel)[uc[np.minimum(pos, uk.size - 1)] >= 2]
            if sel_idx.size == 0:
                continue
            sp_ = _split(store, sid, k)
            if sp_ is None:
                continue
            others = np.array([j for j in range(n) if j != k], dtype=np.int64)
            Mk = M[sel_idx]
            if others.size:
                order = np.argsort(nrank[Mk[:, others]], axis=1, kind="stable")
                inv = np.argsort(order, axis=1, kind="stable")
                urank, which = np.unique(inv, axis=0, return_inverse=True)
                which = which.reshape(-1)
                dsigs = [_dup_signature(store, sid, k, tuple(r.tolist()), sp_)
                         for r in urank]
                sorted_ids = np.take_along_axis(Mk[:, others], order, axis=1).tolist()
            else:
                which = np.zeros(sel_idx.size, dtype=np.int64)
                dsigs = [_dup_signature(store, sid, k, (), sp_)]
                sorted_ids = [[] for _ in range(sel_idx.size)]
            pivots = Mk[:, k].tolist()
            for r, eq_i in enumerate(rows[sel_idx].tolist()):
                lst = out.get(eq_i)
                if lst is None:
                    lst = out[eq_i] = []
                lst.append((syms[pivots[r]],
                            (dsigs[which[r]], tuple(sorted_ids[r]))))
    return out


def remove_duplicates(model, store, eqs, var_symbols):
    raw_var_set = set(model.raw_var_symbols)
    var_set = set(var_symbols)
    diff_state_set = model._differential_state_symbols()
    current_to_prev = {v.symbol: v.prev_symbol for v in model.raw_vars_references}
    signatures = {}
    dsubs = {}
    drop = set()
    removed = set()
    eligible = raw_var_set & var_set

    print("Identifying duplicate equations (structural, shaped)")
    cands_of = _dup_candidates(store, eqs, eligible)
    for idx in sorted(cands_of):
        cands = [(var, sig) for var, sig in cands_of[idx] if var not in removed]
        if not cands:
            continue
        matched = False
        for var, sig in cands:
            existing = signatures.get(sig)
            if existing is None:
                continue
            keeper, keeper_idx = existing
            if keeper is var:
                if idx != keeper_idx:
                    drop.add(idx)
                    matched = True
                    break
                continue
            if keeper in removed:
                continue
            if var in diff_state_set:
                if keeper in diff_state_set:
                    continue
                dsubs[keeper] = var
                removed.add(keeper)
                vp, kp = current_to_prev.get(var), current_to_prev.get(keeper)
                if vp is not None and kp is not None:
                    dsubs[kp] = vp
                    removed.add(kp)
                signatures[sig] = (var, idx)
                drop.add(keeper_idx)
                matched = True
                break
            dsubs[var] = keeper
            removed.add(var)
            vp, kp = current_to_prev.get(var), current_to_prev.get(keeper)
            if vp is not None and kp is not None:
                dsubs[vp] = kp
                removed.add(vp)
            drop.add(idx)
            matched = True
            break
        if matched:
            continue
        for var, sig in cands:
            if sig not in signatures:
                signatures[sig] = (var, idx)

    if not dsubs and not drop:
        print("No duplicate equations found")
        return eqs, var_symbols, {}
    print(f"Identified {len(drop)} duplicate equation(s) / {len(dsubs)} substitution(s)")
    subs = {k: store.shape(v) for k, v in dsubs.items()}
    close_substitutions(store, subs)
    new = apply_to_equations(store, eqs, subs, drop)
    return new, [s for s in var_symbols if s not in subs], subs


def _lb_max_terms():
    import os
    return int(os.environ.get("HYDROGEN_LB_MAX_TERMS", "8"))


def remove_linear_block(model, store, eqs, var_symbols, allow_param_coeffs=False):
    from .model import Model
    raw_var_set = set(model.raw_var_symbols)
    var_set = set(var_symbols)
    diff_state_set = model._differential_state_symbols()
    current_to_prev = {v.symbol: v.prev_symbol for v in model.raw_vars_references}
    param_set = set(model.raw_param_symbols) if allow_param_coeffs else None
    dynamic = model._dynamic_param_symbols() if allow_param_coeffs else set()

    def mask_of(tup):
        return None if param_set is None else tuple(s in param_set for s in tup)

    var_usage = {}
    cands = []
    for idx, (sid, tup) in enumerate(eqs):
        for s in tup:
            if s in var_set:
                var_usage[s] = var_usage.get(s, 0) + 1
        res = store.classify(sid, mask_of(tup), Model._classify_linear)
        if res is None:
            continue
        n_surv = sum(1 for k in res[1] if tup[k] in raw_var_set and tup[k] in var_set)
        if n_surv >= 3:
            cands.append(idx)
    if not cands:
        print("No multi-var linear equations found")
        return eqs, var_symbols, {}
    print(f"Linear-block: {len(cands)} candidate equation(s) (>=3 surviving vars)")

    state = {idx: eqs[idx] for idx in cands}
    # candidate equations by the variables they contain, so a pivot visits
    # only the equations it occurs in (scanning every candidate per pivot
    # made this pass quadratic in the model size).  Entries may go stale
    # (a substitution removed the symbol); the membership test below skips
    # them.  Substitutions add the solution's symbols to the map.
    occ = {}
    for idx in cands:
        for s in state[idx][1]:
            if s in var_set:
                occ.setdefault(s, set()).add(idx)
    subs = {}
    drop = set()
    removed = set()
    for idx in cands:
        sid, tup = state[idx]
        mask = mask_of(tup)
        res = store.classify(sid, mask, Model._classify_linear)
        if res is None:
            continue
        c0, coeffs = res
        live = [k for k in coeffs
                if tup[k] in raw_var_set and tup[k] in var_set and tup[k] not in removed]
        if len(live) < 2:
            continue
        pool = [k for k in live if tup[k] not in diff_state_set]
        if not pool:
            continue
        kp = min(pool, key=lambda k: (var_usage.get(tup[k], 0), tup[k].name))
        if getattr(coeffs[kp], "free_symbols", None):
            continue
        # every other term of the equation (not only surviving variables)
        rsid, slots = store.solved(("lb", sid, mask, kp), c0, coeffs, kp, list(coeffs))
        if len(slots) > _lb_max_terms():
            continue            # growth guard (see `Model.remove_linear_block_equations`)
        sol = (rsid, tuple(tup[j] for j in slots))
        if allow_param_coeffs and not dynamic.isdisjoint(sol[1]):
            continue
        pivot = tup[kp]
        subs[pivot] = sol
        removed.add(pivot)
        drop.add(idx)
        pp = current_to_prev.get(pivot)
        if pp is not None:
            subs[pp] = _mirror(store, sol, current_to_prev)
            removed.add(pp)
        psub = {pivot: sol}
        # ascending, the order of the former scan over `cands`
        for other in sorted(occ.pop(pivot, ())):
            if other in drop or other == idx:
                continue
            e = state[other]
            if pivot in e[1]:
                state[other] = e = store.apply(e[0], e[1], psub)
                for s in e[1]:
                    if s in var_set:
                        occ.setdefault(s, set()).add(other)
    if not subs:
        print("No linear-block pivots picked")
        return eqs, var_symbols, {}
    print(f"Linear-block: {len(drop)} equation(s) dropped, {len(subs)} substitution(s)")
    close_substitutions(store, subs)
    new = apply_to_equations(store, eqs, subs, drop)
    return new, [s for s in var_symbols if s not in subs], subs


def _has_ext_output(expr):
    return expr.has(sp.Function) and any(
        getattr(type(a), "_hydrogen_ext_output", False) for a in expr.atoms(sp.Function))


def _has_side_effect_call(expr):
    """An external-block call that may not be deferred (a nested FEM output
    re-solves its field): such a row stays in the Newton system."""
    return expr.has(sp.Function) and any(
        getattr(type(a), "_hydrogen_ext_fn", False)
        and not getattr(type(a), "_hydrogen_ext_output", False)
        for a in expr.atoms(sp.Function))


def remove_output_only(model, store, eqs, var_symbols, mode="fem"):
    if not mode:
        return eqs, var_symbols, {}
    if mode not in ("fem", "all"):
        raise ValueError("eliminate_output_only must be 'fem', 'all' or False")
    current_to_prev = {v.symbol: v.prev_symbol for v in model.raw_vars_references}
    candidates = set(var_symbols) & set(model.raw_var_symbols)
    candidates -= model._differential_state_symbols()
    candidates -= model._ext_input_symbols()
    occ = {}
    for i, (_, tup) in enumerate(eqs):
        for s in tup:
            occ.setdefault(s, []).append(i)

    def ext_shape(sid):
        key = ("ext", sid)
        if key not in store.cache:
            store.cache[key] = _has_ext_output(store.T[sid])
        return store.cache[key]

    ext_rows = None
    if mode == "fem":
        ext_rows = {i for i, (sid, _) in enumerate(eqs) if ext_shape(sid)}
        if not ext_rows:
            return eqs, var_symbols, {}
        keep = set()
        for i in ext_rows:
            keep.update(eqs[i][1])
        candidates &= keep

    drop, subs = set(), {}
    changed = True
    while changed:
        changed = False
        for v in sorted(candidates, key=lambda z: z.name):
            live = [i for i in occ.get(v, ()) if i not in drop]
            if len(live) != 1:
                continue
            if ext_rows is not None and live[0] not in ext_rows:
                continue
            pv = current_to_prev.get(v)
            if pv is not None and any(i not in drop for i in occ.get(pv, ())):
                continue
            sid, tup = eqs[live[0]]
            k = tup.index(v)
            key = ("oo", sid, k)
            res = store.cache.get(key, False)
            if res is False:
                T = store.T[sid]
                p = ph(k)
                a = sp.diff(T, p)
                res = None
                if a.is_Number and a != 0 and not _has_side_effect_call(T):
                    rest = T.xreplace({p: sp.S.Zero})
                    if p not in rest.free_symbols:
                        sol = -rest / a
                        rsid, rph = store.shape(sol)
                        res = (rsid, tuple(_PH_INDEX[q] for q in rph), _has_ext_output(sol))
                store.cache[key] = res
            if res is None:
                continue
            rsid, slots, ext = res
            if mode == "fem" and not ext:
                continue
            subs[v] = (rsid, tuple(tup[j] for j in slots))
            drop.add(live[0])
            candidates.discard(v)
            changed = True
    if not subs:
        return eqs, var_symbols, {}
    close_substitutions(store, subs)
    removed = set(subs)
    removed |= {current_to_prev[v] for v in subs if v in current_to_prev}
    new = [e for i, e in enumerate(eqs) if i not in drop]
    return new, [s for s in var_symbols if s not in removed], subs
