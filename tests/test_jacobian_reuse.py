"""Adaptive Jacobian reuse in the 1-D Newton solve (`run(jacobian=...)`).

The kept factorisation serves later iterations, stages and steps; the
residual-only template twins make those iterations cheap; the numba
substitution on SuperLU's factors replaces scipy's slow `SuperLU.solve`."""

from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import hydrogen as hd
from hydrogen.numerics import equilibrated_splu, lu_solver


def test_lu_solver_matches_superlu():
    rng = np.random.default_rng(0)
    n = 300
    A = sp.random(n, n, density=0.01, random_state=1) + sp.diags(rng.uniform(1, 2, n))
    A = A.tocsc()
    # badly scaled rows, as in a thermofluid Jacobian
    A = (sp.diags(10.0 ** rng.uniform(-6, 6, n)) @ A).tocsc()
    b = rng.standard_normal(n)
    lu = spla.splu(A)
    x_ref, x = lu.solve(b), lu_solver(lu)(b)
    # same factors, different summation order: equal to round-off x cond(A)
    assert np.linalg.norm(x - x_ref) <= 1e-6 * np.linalg.norm(x_ref)
    assert np.linalg.norm(A @ x - b) <= 2 * np.linalg.norm(A @ x_ref - b) + 1e-300
    x = equilibrated_splu(A)(b)
    assert np.linalg.norm(x - x_ref) <= 1e-6 * np.linalg.norm(x_ref)


_LAYER = [{"__type__": "WallLayer", "material": {
    "__type__": "WallMaterial", "name": "steel", "rho": 7990.0, "cp": 500.0,
    "k": 15.0}, "thickness": 0.003, "dynamic": True}]


def _front(jacobian, N=20, stop=20.0, numba=False):
    """70 kg/s of water through a 100 m pipe; the inlet temperature steps
    by 20 K at t = 1 s (CoolProp BICUBIC medium: numpy templates)."""
    W = "Water"
    spec = {"schema_version": 2,
            "media": {W: {"fluid": "Water", "disable_warnings": True,
                          "backend": "BICUBIC&HEOS"}},
            "components": {
                "step": {"type": "hydrogen.control.Step",
                         "params": {"height": 20.0, "start_time": 1.0,
                                    "offset": 293.15}},
                "src": {"type": "hydrogen.thermofluid.TemperatureInlet", "medium": W,
                        "params": {"m_flow": 70.0, "p_init": 101325.0, "T_init": 293.15}},
                "pipe": {"type": "hydrogen.thermofluid.Pipe", "medium": W,
                         "params": {"D": 0.3, "L": 100.0, "epsilon": 1e-6,
                                    "z_in": 0.0, "z_out": 0.0,
                                    "n_segments": N, "layers": _LAYER,
                                    "outer_thermal": "adiabatic",
                                    "dynamic": "advective", "advection_scheme": "U2D1"}},
                "out": {"type": "hydrogen.thermofluid.PressureOutlet", "medium": W,
                        "params": {"p_ambient": 101325.0, "T_ambient": 293.15}}},
            "connections": [{"from": "step.y", "to": "src.T_set"},
                            {"from": "src.outlet", "to": "pipe.inlet"},
                            {"from": "pipe.outlet", "to": "out.inlet"}]}
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = hd.from_dict(spec)
        m.instantiate(aditional_modules=m["pipe"].medium.modules, numba=numba)
        m.initialise()
        m.jac_stats = {"factorisations": 0, "reuses": 0}
        s = m.run(strategy={"name": "tr_bdf2", "tol_local": 1e-3, "atol": 1.0},
                  stop_time=stop, dt_start=0.1, dt_max=5.0, grow=3.0,
                  raise_on_no_convergence=False, jacobian=jacobian)
    return m, s


def _outlet_T(m):
    names = list(m.record["vars_names"])
    i = next(k for k, n in enumerate(names) if n.endswith("pipe.T_20"))
    return np.asarray(m.record["state"])[:, i]


def test_adaptive_matches_newton_with_fewer_factorisations():
    m_n, s_n = _front("newton")
    m_a, s_a = _front("adaptive")
    assert s_n["stop_reason"] == s_a["stop_reason"] == "stop_time"
    assert m_n.jac_stats["reuses"] == 0
    st = m_a.jac_stats
    assert st["reuses"] > st["factorisations"] > 0
    # same accepted steps, same answer within the Newton tolerance
    assert s_a["steps"] == s_n["steps"]
    np.testing.assert_allclose(_outlet_T(m_a), _outlet_T(m_n), rtol=0, atol=1e-5)


def test_residual_only_twins_match_full_evaluation():
    m, _ = _front("adaptive", stop=2.0)
    m.set_vars_values(m.get_vars_values() * (1 + 1e-4))   # off the cached point
    m._eval_cache["key"] = None
    r_twin = m._residual_only_values()
    r_full = np.asarray(m.eval_residuals(m.get_vars_values())).reshape(-1)
    assert any(t is not None for t in m._res_only)
    np.testing.assert_allclose(r_twin, r_full, rtol=1e-12, atol=1e-12)


def test_policy_is_validated():
    m, _ = _front("newton", stop=0.2)
    with pytest.raises(ValueError):
        next(m.iter_run(stop_time=1.0, dt=0.1, strategy="fixed", jacobian="secant"))


def _noisy_run(monkeypatch, floor, sigma=1e-8, stop=4.0):
    """Continue the front with rounding-like noise of RMS ``sigma`` (scaled
    units) added to every fresh Newton step.  The step norm then stalls at
    a few hundred x sigma on these ~1800 unknowns: 1e-8 stalls at a few
    1e-6, above `tol` = 1e-6 in the 2-norm, below 0.1 x tol per unknown."""
    monkeypatch.setenv("HYDROGEN_NEWTON_FLOOR", "1" if floor else "0")
    m, _ = _front("adaptive", N=100, stop=0.5)
    rng = np.random.default_rng(3)
    scale = 1.0 / np.asarray(m._var_inv_scales) if m._var_scaling_active else 1.0
    orig = m.update_delta

    def noisy():
        orig()
        m.delta_values += sigma * rng.standard_normal(m.delta_values.size) * scale
    m.update_delta = noisy
    m.jac_stats = {"factorisations": 0, "reuses": 0}
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = m.run(strategy={"name": "tr_bdf2", "tol_local": 1e-3, "atol": 1.0},
                  stop_time=stop, dt_start=0.1, dt_max=5.0, grow=3.0, max_iter=30,
                  max_retries=4, raise_on_no_convergence=False, jacobian="adaptive")
    return m, s


def test_newton_accepts_the_round_off_floor(monkeypatch):
    """A step norm that stops shrinking under fresh Jacobians at a noise
    level tiny per unknown is converged (`Model._FLOOR_RMS`); without the
    test every attempt runs to `max_iter` and is rejected."""
    m, s = _noisy_run(monkeypatch, True)
    assert s["stop_reason"] == "stop_time" and s["rejections"] == 0, s.get("error")
    assert m.jac_stats.get("floor_accepts", 0) > 0
    m0, s0 = _noisy_run(monkeypatch, False)
    assert s0["rejections"] > 0 or s0["stop_reason"] != "stop_time", s0
    # a stall far above the per-unknown noise level is NOT accepted
    m2, s2 = _noisy_run(monkeypatch, True, sigma=4e-8, stop=1.5)
    assert m2.jac_stats.get("floor_accepts", 0) == 0


def test_contraction_estimate_converges_kept_steps_sooner(monkeypatch):
    """Kept-Jacobian steps converge by the error estimate theta / (1 - theta)
    ||d|| (`Model._JAC_ETA_TEST`): fewer Newton iterations than the
    step-size test (on large models, where rounding noise stalls theta, also
    far fewer factorisations), the
    same answer within the tolerance; `initialise` keeps the step-size test
    (identical start either way)."""
    runs = {}
    for on in (False, True):
        monkeypatch.setattr(hd.Model, "_JAC_ETA_TEST", on)
        m, s = _front("adaptive", N=100)
        assert s["stop_reason"] == "stop_time"
        runs[on] = (m, s, np.asarray(m.record["state"])[0])
    (m_off, s_off, x0_off), (m_on, s_on, x0_on) = runs[False], runs[True]
    np.testing.assert_array_equal(x0_on, x0_off)
    st_on, st_off = m_on.jac_stats, m_off.jac_stats
    assert st_on["factorisations"] <= st_off["factorisations"] + 2
    assert (st_on["factorisations"] + st_on["reuses"]
            < 0.95 * (st_off["factorisations"] + st_off["reuses"]))
    np.testing.assert_allclose(_outlet_T(m_on)[-1], _outlet_T(m_off)[-1], rtol=0, atol=1e-4)


def test_solution_weights_cut_iterations(monkeypatch):
    """The Newton norm weights each unknown by max(nominal scale, |x|)
    (`Model._SOLUTION_WEIGHTS`): a flux whose nominal scale is 1 but which
    runs at ~1e5 no longer dominates the step norm, so fewer iterations,
    the same answer within the tolerance (N=100: 316 vs 368 Newton
    iterations, 21 vs 59 factorisations)."""
    runs = {}
    for on in (False, True):
        monkeypatch.setattr(hd.Model, "_SOLUTION_WEIGHTS", on)
        m, s = _front("adaptive", N=100)
        assert s["stop_reason"] == "stop_time"
        runs[on] = m
    st_on, st_off = runs[True].jac_stats, runs[False].jac_stats
    assert (st_on["factorisations"] + st_on["reuses"]
            < st_off["factorisations"] + st_off["reuses"])
    np.testing.assert_allclose(_outlet_T(runs[True])[-1], _outlet_T(runs[False])[-1],
                               rtol=0, atol=1e-4)
