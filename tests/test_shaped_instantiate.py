"""Shaped instantiate (`hydrogen.shaped`, the default) against the per-equation
SymPy reference path (``HYDROGEN_SHAPED=0``): same unknowns, same residuals
and Jacobian, for models that exercise every reduction pass -- connections,
trivial, duplicate, linear-block (also with parameter coefficients) and
segmented pipes whose cells are emitted pre-shaped."""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest
import sympy as sp

from hydrogen.model import Model, Parameter, Variable


class _Reducers(Model):
    """Small system that triggers each reducer:

    * ``a - 2 b`` (trivial), ``a + b + c + d - 4`` (linear block),
    * ``m - rho(p) w1`` and ``m - rho(p) w2`` (duplicate: ``w2 := w1``),
    * ``p + k q`` with a Parameter ``k`` (parameter-coefficient elimination).
    """

    def declare_components(self):
        for n, v in dict(a=1.0, b=0.5, c=0.2, d=0.1, m=1.0, w1=0.3, w2=0.4,
                         p=2.0, q=1.0).items():
            self.add_component(n, Variable(v))
        self.add_component("k", Parameter(3.0))

    def declare_equations(self):
        s = {n: self[n].symbol for n in ("a", "b", "c", "d", "m", "w1", "w2", "p", "q")}
        k = self["k"].symbol
        rho = 1.2 + sp.exp(-s["p"] / 5)
        return [s["a"] - 2 * s["b"],
                s["a"] + s["b"] + s["c"] + s["d"] - 4,
                s["c"] * s["d"] - 0.02 + s["c"] ** 2,
                s["m"] - rho * s["w1"],
                s["m"] - rho * s["w2"],
                s["m"] - 1.5,
                s["p"] + k * s["q"],
                s["q"] ** 3 - s["p"] - 7.0]


def _build_tree():
    from hydrogen import CoolPropMedium
    from tutorials.pipe_tree import TreeSystem
    return TreeSystem(CoolPropMedium("Air", disable_warnings=True), N=2, K=2, M=3)


def _instantiate(make, shaped, monkeypatch, tmp_path, **kw):
    monkeypatch.setenv("HYDROGEN_SHAPED", "1" if shaped else "0")
    m = make()
    mods = getattr(getattr(m, "medium", None), "modules", None)
    with contextlib.redirect_stdout(io.StringIO()):
        m.instantiate(aditional_modules=mods, lambda_cache_dir=tmp_path / "lam", **kw)
    names = [s.name for s in m.improved_vars]
    if hasattr(m, "medium"):              # pipe tree: a physical state first
        from tutorials.pipe_tree import _bernoulli_warm_start
        with contextlib.redirect_stdout(io.StringIO()):
            w = _bernoulli_warm_start(m)
            for var in m.active_vars_references:
                full = getattr(var, "full_name", "")
                if full.endswith(".m_dot_in") or full.endswith(".m_dot_out") \
                        or ".m_dot_out_" in full:
                    var.value = w / (m.K ** full.count(".child_"))
            m.initialise(relaxation=0.5, max_iter=400)
    x = m.values[:m.n_v].copy() * (1.0 + 1e-3 * np.arange(m.n_v) / max(m.n_v, 1))
    r = np.asarray(m.eval_residuals(x.copy()), dtype=float).ravel()
    J = m.eval_jacobian(x.copy())
    J = np.asarray(J.toarray() if hasattr(J, "toarray") else J, dtype=float)
    return names, r, J


@pytest.mark.parametrize("make,kw", [
    (_Reducers, {}),
    (_Reducers, {"eliminate_param_linear": True}),
    (_build_tree, {"max_remove_trival_passes": 4}),
], ids=["reducers", "reducers-param", "pipe-tree"])
def test_shaped_matches_sympy_path(make, kw, monkeypatch, tmp_path):
    n0, r0, J0 = _instantiate(make, False, monkeypatch, tmp_path, **kw)
    n1, r1, J1 = _instantiate(make, True, monkeypatch, tmp_path, **kw)
    assert n1 == n0
    np.testing.assert_allclose(r1, r0, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(J1, J0, rtol=1e-12, atol=1e-14)


def test_reducers_fire(monkeypatch, tmp_path):
    """The reducer model really exercises the passes (shaped path)."""
    names, _, _ = _instantiate(_Reducers, True, monkeypatch, tmp_path,
                               eliminate_param_linear=True)
    assert len(names) < 9
    assert not ({"_Reducers.w1", "_Reducers.w2"} <= set(names))     # dedup


class _LinearBlockWithParam(Model):
    """``a + b + c - P = 0`` is linear in three variables plus a Parameter
    term: the linear-block pivot must keep ``P`` (it used to be dropped,
    giving ``a = -(b + c)``)."""

    def declare_components(self):
        for n, v in dict(a=0.0, b=1.0, c=1.0).items():
            self.add_component(n, Variable(v))
        self.add_component("P", Parameter(10.0))

    def declare_equations(self):
        a, b, c = (self[n].symbol for n in ("a", "b", "c"))
        P = self["P"].symbol
        return [a + b + c - P, b ** 2 - 4.0, c ** 3 - 27.0]


@pytest.mark.parametrize("shaped", [False, True])
def test_linear_block_keeps_parameter_terms(shaped, monkeypatch, tmp_path):
    monkeypatch.setenv("HYDROGEN_SHAPED", "1" if shaped else "0")
    m = _LinearBlockWithParam()
    with contextlib.redirect_stdout(io.StringIO()):
        m.instantiate(lambda_cache_dir=tmp_path / "lam")
        m.initialise(tol=1e-12, max_iter=50)
    assert "_LinearBlockWithParam.a" not in {s.name for s in m.improved_vars}
    b, c = m.state_value("b"), m.state_value("c")
    assert b == pytest.approx(2.0) and c == pytest.approx(3.0)
    assert m.state_value(".a") == pytest.approx(10.0 - b - c)


class _Drop(Model):
    """``x = a - b`` with ``a`` / ``b`` possibly the same shared Parameter
    (then the template is ``x = 0``)."""

    _cache_key_params = ("a", "b")

    def __init__(self, a, b):
        self.a, self.b = a, b
        super().__init__()

    def declare_components(self):
        self.add_component("x", Variable(0.0))
        self.add_component("a", Parameter(self.a))
        self.add_component("b", Parameter(self.b))

    def declare_equations(self):
        return [self["x"].symbol - (self["a"].symbol - self["b"].symbol)]


class _DropRig(Model):
    def declare_components(self):
        self.add_component("p", Parameter(5.0))
        self.add_component("q", Parameter(2.0))
        p, q = self["p"], self["q"]
        # first two instances share one Parameter for both ends (x = 0 template)
        self.add_component("d0", _Drop(p, p))
        self.add_component("d1", _Drop(q, q))
        # then distinct Parameters: must NOT replay the cancelled template
        self.add_component("d2", _Drop(p, q))
        self.add_component("d3", _Drop(q, p))


@pytest.mark.parametrize("shaped", [False, True])
def test_cache_keys_on_parameter_sharing_pattern(shaped, monkeypatch, tmp_path):
    monkeypatch.setenv("HYDROGEN_SHAPED", "1" if shaped else "0")
    m = _DropRig()
    with contextlib.redirect_stdout(io.StringIO()):
        m.instantiate(lambda_cache_dir=tmp_path / "lam")
        m.initialise(tol=1e-12, max_iter=20)
    assert m.state_value("d0.x") == pytest.approx(0.0, abs=1e-12)
    assert m.state_value("d1.x") == pytest.approx(0.0, abs=1e-12)
    assert m.state_value("d2.x") == pytest.approx(3.0)
    assert m.state_value("d3.x") == pytest.approx(-3.0)
