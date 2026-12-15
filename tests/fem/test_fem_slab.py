"""FEM slab coupled to hydrogen: analytic transient, all steppers, policies, Robin."""

from __future__ import annotations

import numpy as np
import pytest

from .models import (AREA, H_ROBIN, K, L, T_HOT, T_INF, RobinPlant, SlabPlant,
                     slab_Q_exact, slab_T_exact)

Q = "SlabPlant.slab.cold_side_Q_0"
PROBE = "SlabPlant.slab.T_probe"


def _plant(**kw):
    m = SlabPlant(**kw)
    m.instantiate(lambda_cache_dir=False)
    m.initialise()
    return m


def test_fixed_step_cn_matches_analytic_and_probe():
    m = _plant(n=(40, 1, 1))
    for _ in range(40):
        m.solve_dae_step(2000.0)
        m.next_step()
    t = m.get_t_value()
    assert m.state_value(Q) == pytest.approx(slab_Q_exact(t), rel=2e-3)
    assert m.state_value("SlabPlant.slab.T_probe") == pytest.approx(
        slab_T_exact(0.37, t), abs=0.05)
    # patch-average output on the coupled face equals the reservoir temperature
    assert m.state_value("SlabPlant.slab.T_cold_avg") == pytest.approx(300.0, abs=1e-8)


@pytest.mark.parametrize("strategy", ["richardson", "tr_bdf2", "predictor_corrector",
                                      "kencarp4"])
def test_adaptive_strategies(strategy):
    m = _plant()
    m.run(stop_time=40000.0, strategy=strategy, dt=500.0)
    t = m.get_t_value()
    assert t == pytest.approx(40000.0)
    assert m.state_value(Q) == pytest.approx(slab_Q_exact(t), rel=5e-3)


def test_saveat_steps_onto_the_points():
    m = _plant()
    m.run(stop_time=20000.0, strategy="tr_bdf2", dt=500.0, saveat=3000.0)
    t = [float(x) for x in m.record["time"]]
    assert all(min(abs(x - k * 3000.0) for x in t) < 1e-6 for k in range(1, 7))
    assert m.state_value(Q) == pytest.approx(slab_Q_exact(t[-1]), rel=5e-3)


@pytest.mark.parametrize("coupling", ["monolithic", "nested"])
@pytest.mark.parametrize("policy", ["newton", "step", "frozen", "adaptive"])
def test_jacobian_policies_agree(policy, coupling):
    m = _plant(jacobian=policy, linear=False, coupling=coupling)
    for _ in range(20):
        m.solve_dae_step(1000.0)
        m.next_step()
    ref = _plant(linear=False)
    for _ in range(20):
        ref.solve_dae_step(1000.0)
        ref.next_step()
    assert m.state_value(Q) == pytest.approx(ref.state_value(Q), rel=1e-9)


def test_affine_fast_path_is_exact_and_saves_solves():
    # the affine shortcut belongs to the nested coupling
    lin = _plant(coupling="nested")
    gen = _plant(coupling="nested", linear=False)
    assert lin["slab"]._affine and not gen["slab"]._affine
    for m in (lin, gen):
        for _ in range(15):
            m.solve_dae_step(1000.0)
            m.next_step()
    assert lin.state_value(Q) == pytest.approx(gen.state_value(Q), rel=1e-9)
    assert lin["slab"].stats["solves"] < gen["slab"].stats["solves"]
    assert lin["slab"].stats["affine_updates"] > 0


def test_robin_steady_initialise():
    """initialise(steady=True) drives the coupled FEM + 1-D system to steady state."""
    m = RobinPlant()
    m.instantiate(lambda_cache_dir=False)
    m.initialise(steady=True, steady_dt=1e12)   # >> diffusion time L^2/alpha ~ 2.6e5 s
    q_exact = (T_HOT - T_INF) / (L / K + 1.0 / H_ROBIN) * AREA
    q_in = m.state_value("RobinPlant.slab.hot_side_Q_0")
    q_loss = m.state_value("RobinPlant.slab.Q_loss")
    assert q_in == pytest.approx(q_exact, rel=1e-6)
    assert q_loss == pytest.approx(q_in, rel=1e-6)


@pytest.mark.parametrize("coupling", ["monolithic", "nested"])
def test_predictor_and_fast_math_do_not_change_the_answer(coupling):
    """Starting guesses and compiler flags change the cost, not the solution."""
    runs = {}
    for name, kw in (("plain", {"predictor": False}),
                     ("pred", {}),
                     ("fast", {"fast_math": True, "jacobian": "adaptive"})):
        m = _plant(linear=False, coupling=coupling, **kw)
        m.run(stop_time=20000.0, strategy="tr_bdf2", dt=500.0)
        runs[name] = m
    ref = runs["plain"]
    for name in ("pred", "fast"):
        m = runs[name]
        assert len(m.record["time"]) == len(ref.record["time"])
        assert m.state_value(Q) == pytest.approx(ref.state_value(Q), rel=1e-7)
        assert m.state_value(PROBE) == pytest.approx(ref.state_value(PROBE), rel=1e-9)
    assert runs["pred"]["slab"].stats["predictions"] > 0
    assert runs["plain"]["slab"].stats["predictions"] == 0


@pytest.mark.parametrize("coupling", ["monolithic", "nested"])
def test_a_dropped_model_is_freed(coupling):
    """Each FEM model holds about 20 of a process's 2048 MPI communicators."""
    import gc
    import weakref
    m = _plant(coupling=coupling)
    m.run(stop_time=2000.0, strategy="kencarp4", dt=500.0)
    slab = weakref.ref(m["slab"])
    del m
    gc.collect()
    assert slab() is None
