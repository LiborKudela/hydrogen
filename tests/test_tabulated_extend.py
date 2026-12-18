"""Extendable `TabulatedMedium` tables, the cache key / atomic MPI-safe cache,
and tabulated media in specs (`make_medium`, fallback warning, UI round trip).

An extendable table lives on a fixed (ln p, h) tile lattice anchored to its
initial window; `Model` grows it at accepted steps to cover the states the run
reaches."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import os
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import hydrogen as hd
from hydrogen.medium import CoolPropMedium
from hydrogen.serialization.registry import (MediumFallbackWarning, make_medium,
                                             serialize_medium)
from hydrogen.tabulated import TabulatedMedium, _source_signature

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    d = tmp_path / "cache"
    monkeypatch.setenv("HYDROGEN_LAMBDA_CACHE", str(d))
    return d


@pytest.fixture(scope="module")
def co2():
    return CoolPropMedium("CO2", backend="HEOS", disable_warnings=True)


def _h(src, p, T):
    return float(src.eval_h_pT(p, T))


def _table(src, **kw):
    """CO2 gas table, 0.5..2 bar, 260..330 K, 2x2 tiles of 20 intervals."""
    kw = dict(dict(n_p=41, n_h=41, tile_n=20, extend=True), **kw)
    return TabulatedMedium(src, (0.5e5, 2e5), (_h(src, 2e5, 260), _h(src, 0.5e5, 330)), **kw)


# --- the extendable table itself ---------------------------------------------

def test_extendable_table_matches_source_with_consistent_derivatives(co2, cache_dir):
    tab = _table(co2)
    assert tab.extend and tab._rect == (0, 1, 0, 1)
    p, h = 1.3e5, _h(co2, 1.3e5, 300.0)
    for prop in ("rho", "T", "mu", "k"):
        ref = getattr(co2, f"eval_{prop}_ph")(p, h)
        assert getattr(tab, f"eval_{prop}_ph")(p, h) == pytest.approx(ref, rel=1e-6)
    # analytic partials are derivatives of the interpolant (central differences)
    for d1, d2, step in (("drho_ph_dp", "d2rho_ph_dp2", 20.0),
                         ("drho_ph_dh", "d2rho_ph_dh2", 20.0)):
        f1 = getattr(tab, f"eval_{d1}")
        arg = (lambda e: (p + e, h)) if d1.endswith("dp") else (lambda e: (p, h + e))
        fd = (f1(*arg(step)) - f1(*arg(-step))) / (2 * step)
        assert getattr(tab, f"eval_{d2}")(p, h) == pytest.approx(fd, rel=1e-5)
    # array and scalar paths agree
    arr = tab.eval_rho_ph(np.array([p, p]), np.array([h, h]))
    assert arr[0] == pytest.approx(tab.eval_rho_ph(p, h), rel=1e-14)


def test_growth_covers_the_probed_box_and_is_deterministic(co2, cache_dir):
    tab = _table(co2)
    p_in, h_in = 1.3e5, _h(co2, 1.3e5, 300.0)
    before = tab.eval_rho_ph(p_in, h_in)
    # a state far outside the window: 6 bar, 380 K
    p_out, h_out = 6e5, _h(co2, 6e5, 380.0)
    tab.begin_probe()
    tab.eval_rho_ph(np.array([p_out, p_in]), np.array([h_out, h_in]))
    box = tab.end_probe()
    assert box[1] == pytest.approx(p_out) and box[3] == pytest.approx(h_out)
    assert tab.grow_to(box)
    assert tab.n_extensions == 1
    assert tab.p_max > p_out and tab.h_max > h_out
    assert tab.eval_rho_ph(p_out, h_out) == pytest.approx(
        co2.eval_rho_ph(p_out, h_out), rel=1e-6)
    assert tab.eval_rho_ph(p_in, h_in) == pytest.approx(before, rel=1e-8)
    assert not tab.grow_to(box)                 # already covered
    # a fresh table grown to the same box is identical: tiles sit on a fixed
    # lattice (and come from the per-tile cache files this time)
    tab2 = _table(co2)
    tab2.grow_to(box)
    assert tab2._rect == tab._rect
    assert tab2.eval_rho_ph(p_out, h_out) == tab.eval_rho_ph(p_out, h_out)
    tiles = sorted(cache_dir.glob("proptab_*_t*.npz"))
    assert len(tiles) == len(tab._tiles)
    assert not list(cache_dir.glob("*.tmp*"))   # atomic writes leave no temp files


def test_growth_respects_max_tiles(co2, cache_dir):
    tab = _table(co2, max_tiles=3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tab.grow_to((0.5e5, 50e5, tab.h_min, tab.h_max))
    i0, i1, j0, j1 = tab._rect
    assert i1 - i0 + 1 <= 3 and j1 - j0 + 1 <= 3
    assert any("max_tiles" in str(w.message) for w in caught)


def test_growth_stops_at_the_two_phase_dome(cache_dir):
    n2 = CoolPropMedium("Nitrogen", backend="HEOS", disable_warnings=True)
    # vapour window just above saturation at 1..2 bar
    tab = TabulatedMedium(n2, (1e5, 2e5), (_h(n2, 1e5, 100.0), _h(n2, 1e5, 140.0)),
                          n_p=21, n_h=21, tile_n=20, extend=True)
    h_liq = _h(n2, 1.5e5, 70.0)                 # subcooled liquid at 1.5 bar
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert not tab.grow_to((1.5e5, 1.5e5, h_liq, tab.h_max))
    assert any("dome" in str(w.message) for w in caught)


def test_dome_window_ignores_extend(cache_dir):
    n2 = CoolPropMedium("Nitrogen", backend="HEOS", disable_warnings=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tab = TabulatedMedium(n2, (1e5, 3e5), (_h(n2, 1e5, 70.0), _h(n2, 1e5, 120.0)),
                              n_p=21, n_h=21, extend=True)
    assert tab._two_phase and not tab.extend


def test_cache_key_includes_library_version_and_reference_state(co2):
    import CoolProp
    sig = _source_signature(co2)
    assert sig["lib"] == f"CoolProp {CoolProp.__version__}"
    assert sig["href"] != "na"


# --- media specs -------------------------------------------------------------

def test_bicubic_out_of_range_falls_back_to_tabulated_with_a_warning(cache_dir):
    with pytest.warns(MediumFallbackWarning, match="tabulated"):
        med = make_medium({"fluid": "CO2", "backend": "BICUBIC&HEOS",
                           "disable_warnings": True})
    assert isinstance(med, TabulatedMedium) and med.extend
    assert med.source.backend == "HEOS"


def test_tabulated_spec_and_round_trip(co2, cache_dir):
    med = make_medium({"fluid": "CO2", "backend": "HEOS", "disable_warnings": True,
                       "tabulated": {"p_range": [1e5, 3e5], "T_range": [280, 320],
                                     "n": 41}})
    assert isinstance(med, TabulatedMedium)
    assert (med.p_min, med.p_max) == pytest.approx((1e5, 3e5), rel=1e-12)
    assert med.h_min == pytest.approx(min(_h(co2, p, 280) for p in np.linspace(1e5, 3e5, 7)))
    spec = serialize_medium(med)
    assert spec["fluid"] == "CO2" and spec["tabulated"]["extend"] is True
    again = make_medium(spec)
    assert (again.p_min, again.p_max) == pytest.approx((med.p_min, med.p_max), rel=1e-12)
    assert again.eval_rho_ph(2e5, _h(co2, 2e5, 300)) == med.eval_rho_ph(2e5, _h(co2, 2e5, 300))
    auto = make_medium({"fluid": "CO2", "tabulated": True, "disable_warnings": True})
    assert auto.extend and auto.p_min < 101325.0 < auto.p_max


# --- in a model ----------------------------------------------------------------

DATA = json.loads((ROOT / "tests" / "data" / "valve_fill_system.json").read_text())


def _co2_fill(media_spec, stop=2.0):
    """The UI fill system (source 2 bar -> valve -> 8-cell pipe -> tank at
    1 atm) in CO2; the valve opens from t = 1 s."""
    spec = copy.deepcopy(DATA["spec"])
    spec.pop("_note", None)
    spec["media"] = {"Hydrogen": media_spec}
    so = DATA["sim_options"]
    m = hd.from_dict(spec)
    sim = dict(so["simulate"])
    strat = {"name": sim.pop("strategy"), "tol_local": sim.pop("tol_local"),
             "atol": sim.pop("atol")}
    sim["stop_time"] = stop
    sim["dt_max"] = 0.02       # resolve the transient: compare physics, not step sequences
    with contextlib.redirect_stdout(io.StringIO()):
        m.instantiate(aditional_modules=m["pipe_1"].medium.modules, **so["instantiate"])
        m.initialise(**so["initialise"])
        summary = m.run(strategy=strat, raise_on_no_convergence=False, **sim)
    assert summary["stop_reason"] == "stop_time", summary
    names = list(m.record["vars_names"])
    t = np.linspace(0.0, stop, 21)
    return m, m.interp_series(next(n for n in names if n.endswith("tank_2.gas.p")), t)


def test_model_grows_a_too_small_table_and_matches_heos(cache_dir):
    """The table starts at 0.95..1.05 bar; the source sits at 2 bar and the
    tank fills, so `initialise` and the accepted steps must grow it.  The
    result matches plain HEOS."""
    base = {"fluid": "CO2", "disable_warnings": True, "scalar_cache_maxsize": 1000}
    m_t, p_tab = _co2_fill(dict(base, backend="HEOS",
                                tabulated={"p_range": [0.95e5, 1.05e5],
                                           "T_range": [285, 300], "n": 41}))
    med = m_t["pipe_1"].medium
    assert isinstance(med, TabulatedMedium) and med.n_extensions >= 1
    assert med.p_max >= 2.0e5
    _, p_ref = _co2_fill(dict(base, backend="HEOS"))
    assert p_tab[-1] > 1.04e5                  # the valve has opened (from t = 1 s)
    np.testing.assert_allclose(p_tab, p_ref, rtol=1e-8)


# --- MPI ---------------------------------------------------------------------

def test_mpi_ranks_grow_identical_tables(tmp_path):
    """Two ranks probe different boxes; the collective growth gives both the
    same table, and rank 0 alone writes the tile cache."""
    mpirun = shutil.which("mpirun")
    if mpirun is None:
        pytest.skip("mpirun not available")
    pytest.importorskip("mpi4py")
    env = dict(os.environ, OMP_NUM_THREADS="1",
               HYDROGEN_LAMBDA_CACHE=str(tmp_path / "cache"))
    res = subprocess.run([mpirun, "-n", "2", sys.executable, "-m",
                          "tests._tabulated_mpi_driver"], cwd=ROOT, env=env,
                         capture_output=True, text=True, timeout=600)
    lines = [ln for ln in res.stdout.splitlines() if ln.startswith("JSON")]
    assert res.returncode == 0 and len(lines) == 2, res.stdout[-2000:] + res.stderr[-2000:]
    out = [json.loads(ln[4:]) for ln in lines]
    assert out[0]["rect"] == out[1]["rect"]
    assert out[0]["vals"] == out[1]["vals"]
    assert out[0]["grew"] and out[1]["grew"]
    assert not list((tmp_path / "cache").glob("*.tmp*"))


def test_a_sensor_nobody_is_wired_to_makes_the_table_grow():
    """Its reading is not part of the solve, so the residuals do not ask for it."""
    from hydrogen.components.thermofluid.flow import MassSource, PressureOutlet
    from hydrogen.components.thermofluid.sensors import TemperatureSensor
    from hydrogen.model import Model
    air = make_medium({"fluid": "Air", "tabulated": True})

    class S(Model):
        def declare_components(self):
            self.add_component("source", MassSource(air, m_flow=0.1, T_source=500.0))
            self.add_component("sensor", TemperatureSensor(air))
            self.add_component("sink", PressureOutlet(air))

        def declare_equations(self):
            self.connect(self["source"].ports["outlet"], self["sensor"].ports["inlet"])
            self.connect(self["sensor"].ports["outlet"], self["sink"].ports["inlet"])
            return []

    m = S()
    m.instantiate(aditional_modules=air.modules)
    m.initialise()
    m.run(stop_time=20.0, dt=10.0)
    assert np.allclose(m.series("sensor.y"), 500.0, atol=0.01)


def test_a_failed_state_does_not_spoil_the_next_one(co2):
    """The same good state asked for again after a bad one is set again."""
    good = co2.eval_dh_pT_dT(1e5, 300.0)
    with pytest.raises(Exception):
        co2.eval_dh_pT_dT(1e5, 1.0)
    assert co2.eval_dh_pT_dT(1e5, 300.0) == good
