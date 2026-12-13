"""numba-compiled equation templates with tabulated media.

Compiled templates call `tabulated._tab_kernel` with each table's CURRENT
arrays as arguments, so fixed AND extendable (growing) tables compile, and a
grown table is used without recompiling.  The generated template source and
numba's cache live in the lambda cache directory."""

from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path

import numpy as np
import pytest

import hydrogen as hd
from hydrogen.medium import CoolPropMedium
from hydrogen.tabulated import TabulatedMedium, numba_table_kernel

numba = pytest.importorskip("numba")

ROOT = Path(__file__).resolve().parents[1]
_COMPS = ("", "d{p}_ph_dp", "d{p}_ph_dh")


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    d = tmp_path_factory.mktemp("cache")
    mp.setenv("HYDROGEN_LAMBDA_CACHE", str(d))
    yield d
    mp.undo()


@pytest.fixture(scope="module")
def co2():
    return CoolPropMedium("CO2", backend="HEOS", disable_warnings=True)


def _h(src, p, T):
    return float(src.eval_h_pT(p, T))


def _check_kernel(tab, p, h):
    kern = numba_table_kernel()
    names = {"rho": ["rho_ph", "drho_ph_dp", "drho_ph_dh", "d2rho_ph_dp2",
                     "d2rho_ph_dpdh", "d2rho_ph_dh2"],
             "T": ["T_ph", "dT_ph_dp", "dT_ph_dh"],
             "mu": ["mu_ph", "dmu_ph_dp", "dmu_ph_dh"]}
    for prop, evs in names.items():
        args = tab.numba_table(prop)
        assert args is not None
        for comp, name in enumerate(evs):
            ref = getattr(tab, f"eval_{name}")(p, h)
            got = kern(p, h, *args, comp)
            np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-300,
                                       err_msg=f"{prop} comp {comp}")


def test_kernel_matches_numpy_fixed_and_grown_tables(co2, cache_dir):
    lo, hi = _h(co2, 2e5, 260), _h(co2, 0.5e5, 330)
    fixed = TabulatedMedium(co2, (0.5e5, 2e5), (lo, hi), n_p=41, n_h=41)
    ext = TabulatedMedium(co2, (0.5e5, 2e5), (lo, hi), n_p=41, n_h=41,
                          tile_n=20, extend=True)
    rng = np.random.default_rng(3)
    # in the window and outside it (clamped + extended)
    p = np.concatenate([rng.uniform(0.6e5, 1.9e5, 40), [0.3e5, 3e5, 5e5]])
    h = np.concatenate([rng.uniform(lo + 2e3, hi - 2e3, 40), [hi + 5e3, lo - 5e3, hi]])
    _check_kernel(fixed, p, h)
    _check_kernel(ext, p, h)
    before = ext.numba_table("rho")
    assert ext.grow_to((0.5e5, 6e5, lo, _h(co2, 6e5, 380)))
    after = ext.numba_table("rho")
    assert after[2].shape != before[2].shape and after[3][1] > before[3][1]
    _check_kernel(ext, p, h)                       # the grown table, same kernel


def test_dome_table_has_no_numba_form(cache_dir):
    n2 = CoolPropMedium("Nitrogen", backend="HEOS", disable_warnings=True)
    tab = TabulatedMedium(n2, (1e5, 3e5), (_h(n2, 1e5, 70.0), _h(n2, 1e5, 120.0)),
                          n_p=21, n_h=21)
    assert tab._two_phase and tab.numba_table("rho") is None


# --- in a model: a table that must grow during the run ----------------------

DATA = json.loads((ROOT / "tests" / "data" / "valve_fill_system.json").read_text())


def _co2_fill(numba_on, stop=2.0):
    """The UI fill system in CO2 (source 2 bar -> valve -> 8-cell pipe ->
    tank at 1 atm), on a table that starts at 0.95..1.05 bar."""
    spec = copy.deepcopy(DATA["spec"])
    spec.pop("_note", None)
    spec["media"] = {"Hydrogen": {
        "fluid": "CO2", "disable_warnings": True, "backend": "HEOS",
        "tabulated": {"p_range": [0.95e5, 1.05e5], "T_range": [285, 300], "n": 41}}}
    so = DATA["sim_options"]
    m = hd.from_dict(spec)
    sim = dict(so["simulate"])
    strat = {"name": sim.pop("strategy"), "tol_local": sim.pop("tol_local"),
             "atol": sim.pop("atol")}
    sim.update(stop_time=stop, dt_max=0.02)
    with contextlib.redirect_stdout(io.StringIO()):
        m.instantiate(aditional_modules=m["pipe_1"].medium.modules,
                      numba=numba_on, **so["instantiate"])
        m.initialise(**so["initialise"])
        summary = m.run(strategy=strat, raise_on_no_convergence=False, **sim)
    assert summary["stop_reason"] == "stop_time", summary
    names = list(m.record["vars_names"])
    t = np.linspace(0.0, stop, 21)
    return m, m.interp_series(next(n for n in names if n.endswith("tank_2.gas.p")), t)


def test_growing_table_with_numba_matches_numpy(cache_dir):
    m_n, p_n = _co2_fill(True)
    stats = m_n._numba_template_stats
    assert stats["jitted"] > 0
    # every vectorised template compiled: the medium's calls did not block it
    assert not [s for s in stats["skipped"] if "numba" in s[1]], stats["skipped"]
    med = m_n["pipe_1"].medium
    assert med.extend and med.n_extensions >= 1 and med.p_max >= 2.0e5
    m_p, p_p = _co2_fill(False)
    assert p_n[-1] > 1.04e5
    np.testing.assert_allclose(p_n, p_p, rtol=1e-9)
    # a second instantiate loads the compiled templates from the disk cache
    m_again, _ = _co2_fill(True, stop=0.1)
    assert m_again._numba_template_stats["cached"] == stats["jitted"]


def test_numba_is_an_instantiate_option_in_the_ui():
    from hydrogen.service import host
    from hydrogen.ui import simulate
    assert "numba" in host._INSTANTIATE_OPTS
    opt = next(o for o in simulate._INSTANTIATE_OPTS if o["name"] == "numba")
    assert opt["type"] == "bool" and opt["default"] is False
    assert "numba_inline" in host._INSTANTIATE_OPTS
    opt = next(o for o in simulate._INSTANTIATE_OPTS if o["name"] == "numba_inline")
    from hydrogen.fused import INLINE_DEFAULT, INLINE_MODES
    assert opt["type"] == "choice" and opt["default"] == INLINE_DEFAULT
    assert sorted(opt["choices"]) == sorted(INLINE_MODES)
    assert simulate.default_sim_options()["instantiate"]["numba_inline"] == INLINE_DEFAULT


def _same_with_search(tab, props=("rho", "T")):
    """Every component with the table's own ``lim`` equals the one with the
    binary search forced; returns whether the axes were indexed directly."""
    from hydrogen.fused import helpers
    kern = numba_table_kernel()
    point = helpers()["_tab_point"]
    direct = []
    for prop in props:
        x, y, A, lim = tab.numba_table(prop)
        direct.append(lim[7] != 0.0 and lim[9] != 0.0)
        lim_s = lim.copy()
        lim_s[6:10] = 0.0                               # force the search
        px = np.exp(x) if lim[5] else x
        nodes_p = np.concatenate([px, np.nextafter(px, 0), np.nextafter(px, np.inf)])
        nodes_h = np.concatenate([y, np.nextafter(y, -np.inf), np.nextafter(y, np.inf)])
        rng = np.random.default_rng(3)
        p = np.concatenate([rng.choice(nodes_p, 400),
                            rng.uniform(0.5 * px[0], 2.0 * px[-1], 200),
                            [np.nan, 1.0, 1e9, px[3]]])
        h = np.concatenate([rng.choice(nodes_h, 400),
                            rng.uniform(y[0] - 1e4, y[-1] + 1e4, 200),
                            [y[3], np.nan, y[3], y[-1] + 1.0]])
        with np.errstate(all="ignore"):
            for comp in range(3):
                np.testing.assert_array_equal(kern(p, h, x, y, A, lim, comp),
                                              kern(p, h, x, y, A, lim_s, comp))
            for k in range(p.size):
                np.testing.assert_array_equal(point(p[k], h[k], x, y, A, lim),
                                              point(p[k], h[k], x, y, A, lim_s))
    return all(direct)


def test_direct_cell_index_matches_the_search_bitwise(co2):
    """Uniform axes (extendable tables) are indexed directly (``lim[6:10]``);
    the corrected index is exactly the binary search's, so every component
    is bit-identical -- on grid nodes, one ulp either side of them, outside
    the window, NaN.  Clustered axes keep the search."""
    lo, hi = _h(co2, 2e5, 260), _h(co2, 0.5e5, 330)
    ext = TabulatedMedium(co2, (0.5e5, 2e5), (lo, hi), n_p=41, n_h=41,
                          tile_n=20, extend=True)
    assert _same_with_search(ext)
    assert ext.grow_to((0.5e5, 6e5, lo, _h(co2, 6e5, 380)))
    assert _same_with_search(ext)                   # grown: still uniform
    fixed = TabulatedMedium(co2, (0.5e5, 2e5), (lo, hi), n_p=33, n_h=33)
    assert not _same_with_search(fixed)
