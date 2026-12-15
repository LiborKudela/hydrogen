"""Strategy ``kencarp4`` (`hydrogen.kencarp`)."""
import numpy as np
import pytest

from hydrogen import DifferentialVariable, Model, Variable, kencarp
from hydrogen import model as _model
from hydrogen.model import Input

LOOSE = {"name": "kencarp4", "tol_local": 1e12, "atol": 1.0}     # fixed steps


def _ready(m):
    m.instantiate(max_remove_trival_passes=2)
    m.initialise()
    return m


def _value(m, name):
    i = next(i for i, v in enumerate(m.active_vars_references) if v is m[name])
    return float(m.get_vars_values()[i])


class _Decay(Model):
    def __init__(self, lam):
        self.lam = lam
        super().__init__()

    def declare_components(self):
        self.add_component("y", DifferentialVariable(1.0, None))

    def declare_equations(self):
        return [self["der_y"].symbol + self.lam * self["y"].symbol]


class _Nonlinear(Model):
    """y' = -y^2 + cos(t) + sin(t)^2 through an algebraic z = y^2; y = sin t."""

    def declare_components(self):
        self.add_component("y", DifferentialVariable(0.0, None))
        self.add_component("z", Variable(0.0, None))
        self.add_component("u", Input(lambda t: np.cos(t) + np.sin(t) ** 2, None))

    def declare_equations(self):
        y, z = self["y"].symbol, self["z"].symbol
        return [self["der_y"].symbol + z - self["u"].symbol,
                z * (1 + 0.1 * z) - y ** 2 * (1 + 0.1 * y ** 2)]


def test_coefficients_satisfy_the_order_conditions():
    s = 6
    A = np.zeros((s, s))
    for i, row in enumerate(kencarp.A, start=1):
        A[i, :len(row)] = row
        A[i, i] = kencarp.GAMMA
    b, c = A[-1], A.sum(axis=1)
    np.testing.assert_allclose(c, [0, 1 / 2, 83 / 250, 31 / 50, 17 / 20, 1], atol=1e-13)

    def third(w):
        return [w.sum() - 1, w @ c - 1 / 2, w @ c ** 2 - 1 / 3, w @ A @ c - 1 / 6]

    fourth = [b @ c ** 3 - 1 / 4, (b * c) @ A @ c - 1 / 8,
              b @ A @ c ** 2 - 1 / 12, b @ A @ A @ c - 1 / 24]
    np.testing.assert_allclose(third(b) + fourth, 0.0, atol=1e-13)
    np.testing.assert_allclose(third(np.array(kencarp.B_HAT)), 0.0, atol=1e-13)


def test_fourth_order_on_a_nonlinear_dae(monkeypatch):
    monkeypatch.setattr(kencarp, "KAPPA", 1e-24)
    errs = []
    for n in (8, 16, 32):
        m = _ready(_Nonlinear())
        # the exact first slope: the Euler estimate of it is first order
        hist = kencarp._history(m, 0.0, m.get_vars_values().copy())
        hist.f = np.ones(1)
        e = 0.0
        for _ in range(n):
            m.solve_adaptive_step(3.2 / n, strategy=LOOSE, tol=1e-12)
            m.next_step()
            e = max(e, abs(_value(m, "y") - np.sin(m.get_t_value())))
        errs.append(e)
    rates = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert rates.min() > 3.5, (errs, rates)


def test_l_stable():
    m = _ready(_Decay(1e6))
    m.solve_adaptive_step(1.0, strategy=LOOSE)
    assert abs(_value(m, "y")) < 1e-3


def test_error_follows_the_tolerance_with_few_iterations():
    errs = []
    for tol in (1e-3, 1e-5):
        m = _ready(_Nonlinear())
        out = m.run(strategy={"name": "kencarp4", "tol_local": tol, "atol": 1.0},
                    stop_time=10.0, dt_start=0.01, dt_max=2.0, max_steps=500)
        assert out["stop_reason"] == "stop_time"
        errs.append(abs(_value(m, "y") - np.sin(10.0)))
        assert m.kencarp_stats["fallbacks"] == 0
        st = m.newton_stats
        assert st["iterations"] <= 3.5 * st["solves"]
    assert errs[0] < 2e-2 and errs[1] < 1e-4


def test_restores_crank_nicolson_and_reports():
    m = _ready(_Decay(1.0))
    dt, info = m.solve_adaptive_step(0.05, strategy="kencarp4")
    assert info["strategy"] == "kencarp4" and info["metric"] <= 1e-4
    assert info["n_iters"] > 0 and m.get_t_value() == pytest.approx(dt)
    base = 2 * m.n_v + m.n_p
    np.testing.assert_allclose(m.values[base + 3:base + 7], _model._CN_COEFFS)


def test_rejects_and_retries():
    m = _ready(_Nonlinear())
    dt, info = m.solve_adaptive_step(
        1.5, strategy={"name": "kencarp4", "tol_local": 1e-8, "atol": 1.0})
    assert info["rejections"] >= 1 and dt < 1.5
    assert abs(_value(m, "y") - np.sin(dt)) < 1e-7


def test_fallback_solves_the_stage_with_full_newton(monkeypatch):
    """With the short iteration switched off every stage takes the fallback,
    and the result is the same."""
    ys = []
    for n_iter in (kencarp.MAX_ITER, 0):
        monkeypatch.setattr(kencarp, "MAX_ITER", n_iter)
        m = _ready(_Nonlinear())
        m.run(strategy={"name": "kencarp4", "tol_local": 1e-6, "atol": 1.0},
              stop_time=1.0, dt_start=0.01, dt_max=0.5, max_steps=200)
        ys.append(_value(m, "y"))
    assert m.kencarp_stats["fallbacks"] > 0
    assert ys[0] == pytest.approx(ys[1], abs=1e-6)
    assert ys[1] == pytest.approx(np.sin(1.0), abs=1e-5)


def test_history_is_dropped_when_the_state_is_edited():
    """The carried slope must not survive a restart from another state."""
    m = _ready(_Decay(1.0))
    strat = {"name": "kencarp4", "tol_local": 1e-8, "atol": 1.0}
    m.run(strategy=strat, stop_time=1.0, dt_start=0.01, dt_max=0.5)
    x = m.get_vars_values().copy()
    m.set_vars_values(3.0 * x)
    m.set_prev_vars_values(3.0 * x)
    m.run(strategy=strat, stop_time=2.0, dt_start=0.01, dt_max=0.5)
    assert _value(m, "y") == pytest.approx(3.0 * np.exp(-2.0), rel=1e-6)


def test_needs_a_differential_state():
    class Alg(Model):
        def declare_components(self):
            self.add_component("z", Variable(1.0, None))
            self.add_component("u", Input(lambda t: t, None))

        def declare_equations(self):
            return [self["z"].symbol ** 3 + self["z"].symbol - self["u"].symbol]

    with pytest.raises(ValueError, match="DifferentialVariable"):
        _ready(Alg()).solve_adaptive_step(0.1, strategy="kencarp4")


@pytest.mark.parametrize("name", ["rober", "hires", "pollu", "orego", "vdpol",
                                  "chemakzo", "transamp"])
def test_stiff_test_set(name):
    from benchmarks.zoo.core import run_problem
    r = run_problem(name, "quick", "kencarp4")
    assert r["status"] == "ok", r["reason"]
    assert r["digits"] >= 2.5, r


def test_ui_passes_the_tolerances():
    from hydrogen.ui.simulate import default_sim_options, run_kwargs
    opts = default_sim_options()
    opts["simulate"].update(strategy="kencarp4", tol_local=1e-4, atol=0.5)
    assert run_kwargs(opts)["strategy"] == {
        "name": "kencarp4", "tol_local": 1e-4, "atol": 0.5}
