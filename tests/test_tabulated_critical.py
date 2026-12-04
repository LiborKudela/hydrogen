"""`TabulatedMedium` windows that cross the critical pressure.

Below p_crit the table keeps the dome-conforming block (fitted in
xi = ((p_s - p) / (p_s - p_min))^(1/3), in which the saturation lines are
smooth); above it a single-phase block split at h_crit.  The two meet at the
seam p_s = p_crit (+1e-9 relative)."""

from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pytest

import hydrogen as hd
from hydrogen.medium import CoolPropMedium
from hydrogen.tabulated import TabulatedMedium


@pytest.fixture(scope="module")
def co2():
    return CoolPropMedium("CO2", backend="HEOS", disable_warnings=True)


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    d = tmp_path_factory.mktemp("cache")
    mp.setenv("HYDROGEN_LAMBDA_CACHE", str(d))
    yield d
    mp.undo()


@pytest.fixture(scope="module")
def table(co2, cache_dir):
    """CO2, 50..100 bar, both sides of the dome (h_crit = 332 kJ/kg)."""
    return TabulatedMedium(co2, (5e6, 1e7), (2.0e5, 5.0e5), n_p=121, n_h=121)


def test_window_crossing_p_crit_builds_two_blocks(table, co2):
    crit = co2.critical_point()
    p_s, h_c = table._crit
    assert p_s == pytest.approx(crit["p"], rel=1e-8) and h_c == crit["h"]
    assert table._has_liq and table._has_vap
    assert max(table.validation_max_rel_err.values()) < 1e-5


def test_crossing_table_matches_the_source(table, co2):
    rng = np.random.default_rng(0)
    p = rng.uniform(5e6, 1e7, 1500)
    h = rng.uniform(2.0e5, 5.0e5, 1500)
    ref = np.array([co2.eval_rho_ph(a, b) for a, b in zip(p, h)])
    rel = np.abs(table.eval_rho_ph(p, h) - ref) / ref
    p_s, h_c = table._crit
    near = (np.abs(p / p_s - 1.0) < 0.02) & (np.abs(h - h_c) < 3e4)
    assert rel[~near].max() < 1e-5
    assert rel.max() < 1e-3                    # the critical point itself


def test_values_are_continuous_across_p_crit(table):
    p_s, h_c = table._crit
    for h in (2.2e5, 3.0e5, h_c - 5e3, h_c + 5e3, 3.6e5, 4.8e5):
        below = table.eval_rho_ph(p_s * (1.0 - 1e-12), h)
        above = table.eval_rho_ph(p_s, h)
        assert below == pytest.approx(above, rel=1e-6)
    # every evaluator stays finite over the whole window, the seam included
    P, H = np.meshgrid(np.linspace(5e6, 1e7, 151), np.linspace(2e5, 5e5, 151))
    P[::7] = p_s
    for name in ("rho_ph", "drho_ph_dp", "drho_ph_dh", "d2rho_ph_dp2", "T_ph",
                 "mu_ph", "k_ph", "s_ph"):
        assert np.isfinite(getattr(table, f"eval_{name}")(P, H)).all(), name


def test_pressure_slope_just_below_p_crit(table, co2):
    """The saturation lines have a vertical tangent at p_crit; fitting the
    dome block in xi keeps d(rho)/dp right next to it (a p-fitted block
    was off by a factor ~2-8 within 0.1 % of p_crit)."""
    p_s, _ = table._crit
    for e in (3e-2, 1e-2, 1e-3, 1e-4):
        p = p_s * (1.0 - e)
        for h in (2.5e5, 4.5e5):
            d = 2e-6 * p
            ref = (co2.eval_rho_ph(p + d, h) - co2.eval_rho_ph(p - d, h)) / (2 * d)
            assert table.eval_drho_ph_dp(p, h) == pytest.approx(ref, rel=2e-3), (e, h)


def test_scalar_and_array_paths_agree(table):
    p_s, h_c = table._crit
    for p in (6e6, p_s * (1.0 - 1e-6), p_s, 9e6):
        for h in (2.5e5, h_c, 4.5e5):
            for name in ("rho_ph", "drho_ph_dp", "drho_ph_dh", "d2rho_ph_dp2"):
                f = getattr(table, f"eval_{name}")
                arr = f(np.array([p]), np.array([h]))[0]
                assert f(p, h) == pytest.approx(arr, rel=1e-9, abs=1e-300)


@pytest.mark.parametrize("h_range, liq, vap", [((1.5e5, 3.0e5), True, False),
                                               ((3.6e5, 5.7e5), False, True)])
def test_one_sided_crossing_windows(co2, cache_dir, h_range, liq, vap):
    tab = TabulatedMedium(co2, (5e6, 1e7), h_range, n_p=61, n_h=61)
    assert tab._crit is not None and (tab._has_liq, tab._has_vap) == (liq, vap)
    p = np.linspace(5.1e6, 9.9e6, 25)
    h = np.linspace(h_range[0] + 1e3, h_range[1] - 1e3, 25)
    P, H = np.meshgrid(p, h)
    ref = np.array([[co2.eval_rho_ph(a, b) for a, b in zip(rp, rh)]
                    for rp, rh in zip(P, H)])
    assert np.max(np.abs(tab.eval_rho_ph(P, H) - ref) / ref) < 1e-5


def test_source_without_critical_point_keeps_the_clear_error(co2, cache_dir):
    class NoCrit:
        """`co2` without the `critical_point` hook."""
        def __getattr__(self, name):
            if name == "critical_point":
                raise AttributeError(name)
            return getattr(co2, name)

    with pytest.raises(ValueError, match="critical"):
        TabulatedMedium(NoCrit(), (5e6, 1e7), (2.0e5, 5.0e5), n_p=21, n_h=21,
                        cache=False, validate=False)


# --- in a model: a pipe pressurised through p_crit --------------------------

_LAYER = [{"__type__": "WallLayer", "material": {
    "__type__": "WallMaterial", "name": "steel", "rho": 7990.0, "cp": 500.0,
    "k": 15.0}, "thickness": 0.002, "dynamic": True}]


def _ramped_pipe(media, T, p0=6e6, p1=9e6, stop=2.0):
    """A pressure source ramped from 60 to 90 bar feeds a capped compressible
    pipe; returns the pressure and enthalpy at the capped end."""
    spec = {"schema_version": 2, "media": {"m": media}, "components": {
        "ramp": {"type": "hydrogen.control.Ramp",
                 "params": {"height": p1 - p0, "duration": 0.8 * stop,
                            "start_time": 0.1 * stop, "offset": p0}},
        "src": {"type": "hydrogen.thermofluid.PressureSource", "medium": "m",
                "params": {"p_source": p0, "T_source": T, "A": 7.85e-5,
                           "p_control": True}},
        "pipe": {"type": "hydrogen.thermofluid.Pipe", "medium": "m",
                 "params": {"D": 0.01, "L": 2.0, "epsilon": 1e-6, "z_in": 0.0,
                            "z_out": 0.0, "n_segments": 4, "layers": _LAYER,
                            "outer_thermal": "adiabatic", "T_wall_init": T,
                            "p_init": p0, "dynamic": "compressible"}},
        "cap": {"type": "hydrogen.thermofluid.ClosedEnd", "medium": "m",
                "params": {"p_init": p0, "T_init": T}}},
        "connections": [{"from": "ramp.y", "to": "src.p_set"},
                        {"from": "src.outlet", "to": "pipe.inlet"},
                        {"from": "pipe.outlet", "to": "cap.inlet"}]}
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")          # coarse-pipe Peclet note
        m = hd.from_dict(spec)
        # a consistent 60-bar start (the library default is an ambient state)
        m["pipe"]["pipe"].seed_state(p0, p0, T=T)
        m.instantiate(aditional_modules=m["pipe"].medium.modules)
        m.initialise()
        summary = m.run(strategy={"name": "tr_bdf2", "tol_local": 1e-4, "atol": 1.0},
                        stop_time=stop, dt_start=1e-3, dt_max=stop / 50,
                        raise_on_no_convergence=False)
    assert summary["stop_reason"] == "stop_time", summary
    names = list(m.record["vars_names"])
    t = np.linspace(0.0, stop, 21)
    get = lambda suf: m.interp_series(next(n for n in names if n.endswith(suf)), t)
    return m, get("pipe.pipe.p_3"), get("pipe.pipe.h_3")


@pytest.mark.parametrize("T", [290.0, 340.0], ids=["liquid", "gas"])
def test_pipe_pressurised_through_p_crit_matches_heos(cache_dir, T):
    base = {"fluid": "CO2", "disable_warnings": True}
    m_t, p_t, h_t = _ramped_pipe(dict(base, backend="HEOS", tabulated={
        "p_range": [5e6, 1e7], "T_range": [280, 360], "n": 81}), T)
    med = m_t["pipe"].medium
    assert isinstance(med, TabulatedMedium) and med._crit is not None
    assert p_t[0] < med._crit[0] < p_t[-1]
    _, p_h, h_h = _ramped_pipe(dict(base, backend="HEOS"), T)
    np.testing.assert_allclose(p_t, p_h, rtol=1e-6)
    np.testing.assert_allclose(h_t, h_h, rtol=1e-5)
