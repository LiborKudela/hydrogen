"""Fused template kernels (`hydrogen.fused`): one numba loop per template,
residual-only twins and one table evaluation per point.  They must give
bit-identical residuals, Jacobians and runs to the array templates."""

from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

import hydrogen as hd
from hydrogen import fused
from hydrogen.medium import CoolPropMedium
from hydrogen.tabulated import TabulatedMedium, numba_table_kernel

numba = pytest.importorskip("numba")

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "tests" / "data" / "valve_fill_system.json").read_text())


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    d = tmp_path_factory.mktemp("cache")
    mp.setenv("HYDROGEN_LAMBDA_CACHE", str(d))
    yield d
    mp.undo()


def test_table_point_matches_array_kernel_bitwise(cache_dir):
    co2 = CoolPropMedium("CO2", backend="HEOS", disable_warnings=True)
    lo, hi = float(co2.eval_h_pT(2e5, 260)), float(co2.eval_h_pT(0.5e5, 330))
    tab = TabulatedMedium(co2, (0.5e5, 2e5), (lo, hi), n_p=41, n_h=41)
    rng = np.random.default_rng(7)
    # inside the window and outside it (clamped + extended, both branches)
    p = np.concatenate([rng.uniform(0.6e5, 1.9e5, 60), [0.3e5, 3e5, 5e5, 1e5]])
    h = np.concatenate([rng.uniform(lo + 2e3, hi - 2e3, 60), [hi + 5e3, lo - 5e3, hi, lo - 1e4]])
    kern = numba_table_kernel()
    point = fused.helpers()["_tab_point"]
    for prop in ("rho", "T", "mu"):
        args = tab.numba_table(prop)
        got = np.array([point(pk, hk, *args) for pk, hk in zip(p, h)])
        for comp in range(6):
            np.testing.assert_array_equal(got[:, comp], kern(p, h, *args, comp),
                                          err_msg=f"{prop} comp {comp}")


def test_table_value_matches_table_point_bitwise(cache_dir):
    """`_tab_value` (value only) is `_tab_point(...)[0]` bit for bit: inside
    the window, outside it (extension), NaN; clustered and uniform grids."""
    co2 = CoolPropMedium("CO2", backend="HEOS", disable_warnings=True)
    lo, hi = float(co2.eval_h_pT(2e5, 260)), float(co2.eval_h_pT(0.5e5, 330))
    tabs = [TabulatedMedium(co2, (0.5e5, 2e5), (lo, hi), n_p=41, n_h=41),
            TabulatedMedium(co2, (0.5e5, 2e5), (lo, hi), n_p=41, n_h=41,
                            tile_n=20, extend=True)]
    rng = np.random.default_rng(11)
    p = np.concatenate([rng.uniform(0.6e5, 1.9e5, 200), [0.3e5, 3e5, 5e5, 1e5, np.nan, 1e5]])
    h = np.concatenate([rng.uniform(lo + 2e3, hi - 2e3, 200),
                        [hi + 5e3, lo - 5e3, hi, lo - 1e4, lo + 1e4, np.nan]])
    point, value = fused.helpers()["_tab_point"], fused.helpers()["_tab_value"]
    for tab in tabs:
        for prop in ("rho", "T", "mu"):
            args = tab.numba_table(prop)
            with np.errstate(all="ignore"):
                a = np.array([point(pk, hk, *args)[0] for pk, hk in zip(p, h)])
                b = np.array([value(pk, hk, *args) for pk, hk in zip(p, h)])
            np.testing.assert_array_equal(a, b, err_msg=prop)


def test_generator_uses_the_value_lookup_when_no_derivative_is_read():
    src = ("def f(_jac_ph_0, _jac_ph_1, _tab0_x, _tab0_y, _tab0_A, _tab0_lim):\n"
           "    x0 = K(_jac_ph_0, _jac_ph_1, _tab0_x, _tab0_y, _tab0_A, _tab0_lim, 0)\n"
           "    x1 = K(_jac_ph_0, _jac_ph_1, _tab0_x, _tab0_y, _tab0_A, _tab0_lim, 1)\n"
           "    return (_jac_ph_0*x0, x0, _jac_ph_0*x1)\n")
    full, res, probe, free = fused.kernel_sources(5, src, {"K"}, "all")
    assert "_tab_value(" in res and "_tab_point(" not in res
    assert "_tab_point(" in full and "_tab_value(" not in full


def test_generator_groups_table_points_and_drops_jacobian_code():
    src = ("def f(_jac_ph_0, _jac_ph_1, _jac_ph_2, _tab0_x, _tab0_y, _tab0_A, _tab0_lim):\n"
           "    x0 = K(_jac_ph_0, _jac_ph_1, _tab0_x, _tab0_y, _tab0_A, _tab0_lim, 0)\n"
           "    x1 = K(_jac_ph_0, _jac_ph_1, _tab0_x, _tab0_y, _tab0_A, _tab0_lim, 2)\n"
           "    x2 = where(x0 > 0, _jac_ph_2, -_jac_ph_2)\n"
           "    x3 = 2*x2\n"
           "    return (x0 + x1, x3, 1)\n")
    full, res, probe, free = fused.kernel_sources(4, src, {"K"}, "all")
    # rho and drho/dh at the same (p, h): ONE table evaluation
    assert full.count("_tab_point(") == 1 and res.count("_tab_point(") == 1
    # the probe records the (p, h) box of that point without evaluating it
    assert "_tab_point(" not in probe and probe.count("_box[0, 0] = _pp") == 1
    assert "_where(" not in probe and "def fused_probe_4(" in probe
    assert "_where(" in full and "x3" not in res and "_G" not in res
    assert "def fused_full_4(" in full and "def fused_res_4(" in res
    assert "K" not in free and "where" not in free
    with pytest.raises(ValueError):
        fused.kernel_sources(0, "def f(a):\n    if a:\n        return (a,)\n    return (a,)\n",
                             set())


def test_generator_rewrites_simple_powers(monkeypatch):
    """``name ** -1.5`` -> the numpy-error-model helper (inf at 0, like
    pow); other exponents and non-name bases stay; HYDROGEN_FUSED_POW=0
    keeps every pow."""
    src = ("def f(_jac_ph_0, _jac_ph_1):\n"
           "    x0 = _jac_ph_0 + _jac_ph_1\n"
           "    x1 = x0 ** (-1.5) + x0 ** 0.9 + x0 ** (-1) + (2*x0) ** 0.5\n"
           "    return (x1, x0)\n")
    _full, res, _probe, _free = fused.kernel_sources(2, src, set())
    assert "_pw_m15(x0)" in res and "_pw_m1(x0)" in res
    assert "x0 ** 0.9" in res and "(2 * x0) ** 0.5" in res
    monkeypatch.setenv("HYDROGEN_FUSED_POW", "0")
    _full, res0, _probe, _free = fused.kernel_sources(2, src, set())
    assert "_pw_" not in res0 and "x0 ** (-1.5)" in res0
    h = fused.helpers()
    assert h["_pw_m15"](0.0) == np.inf and h["_pw_m1"](0.0) == np.inf
    for b in (0.37, 2.0, 1e5):
        for name, e in (("_pw_m1", -1.0), ("_pw_m2", -2.0), ("_pw_h", 0.5),
                        ("_pw_mh", -0.5), ("_pw_m15", -1.5), ("_pw_m25", -2.5)):
            np.testing.assert_allclose(h[name](b), b ** e, rtol=4e-16, err_msg=name)


def test_generator_inline_modes_pick_the_lookup_helpers():
    """"all" (default) inlines both lookups; "value" the value lookup only
    (the point lookup a plain call); "none" neither."""
    src = ("def f(_jac_ph_0, _jac_ph_1, _jac_ph_2, _tab0_x, _tab0_y, _tab0_A, _tab0_lim):\n"
           "    x0 = K(_jac_ph_0, _jac_ph_1, _tab0_x, _tab0_y, _tab0_A, _tab0_lim, 0)\n"
           "    x1 = K(_jac_ph_0, _jac_ph_1, _tab0_x, _tab0_y, _tab0_A, _tab0_lim, 2)\n"
           "    return (x0 - _jac_ph_2, x1)\n")
    got = {mode: fused.kernel_sources(4, src, {"K"}, mode)[:2]
           for mode in (None, "value", "all", "none")}
    assert got[None] == got["all"]
    full, res = got["value"]
    assert "_tab_value(" in res and "_tab_point_call(" in full and "_tab_point(" not in full
    full, res = got["all"]
    assert "_tab_value(" in res and "_tab_point(" in full and "_call" not in full + res
    full, res = got["none"]
    assert "_tab_value_call(" in res and "_tab_point_call(" in full
    assert "_tab_value(" not in res and "_tab_point(" not in full
    with pytest.raises(ValueError, match="numba_inline"):
        fused.kernel_sources(4, src, {"K"}, "some")


@pytest.mark.parametrize("inline", ["value", "none"])
def test_inline_modes_give_the_default_results_bitwise(cache_dir, monkeypatch, inline):
    """Inlining only moves code: every evaluator matches the default mode bit
    for bit."""
    m_d, _ = _fill_model(monkeypatch, True)
    m_i, _ = _fill_model(monkeypatch, True, inline)
    assert m_i._numba_inline == inline and set(m_i._fused) == set(m_d._fused)
    ev_d, ev_i = _evaluations(m_d), _evaluations(m_i)
    for k in ev_d:
        np.testing.assert_array_equal(ev_i[k], ev_d[k], err_msg=k)


def test_instantiate_rejects_an_unknown_inline_mode():
    with pytest.raises(ValueError, match="numba_inline"):
        hd.Model().instantiate(numba=True, numba_inline="sometimes")


def _fill_model(monkeypatch, on, inline=None, edit=None):
    """The UI fill system in CO2 on a table that must grow during the run
    (``edit(spec)``: change it first)."""
    monkeypatch.setenv("HYDROGEN_FUSED", "1" if on else "0")
    spec = copy.deepcopy(DATA["spec"])
    spec.pop("_note", None)
    if edit is not None:
        edit(spec)
    spec["media"] = {"Hydrogen": {
        "fluid": "CO2", "disable_warnings": True, "backend": "HEOS",
        "tabulated": {"p_range": [0.95e5, 1.05e5], "T_range": [285, 300], "n": 41}}}
    so = DATA["sim_options"]
    m = hd.from_dict(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        m.instantiate(aditional_modules=m["pipe_1"].medium.modules, numba=True,
                      numba_inline=inline, **so["instantiate"])
        m.initialise(**so["initialise"])
    return m, so


def _evaluations(m):
    v = np.asarray(m.values, dtype=float)
    m._eval_cache["key"] = None
    r = np.asarray(m.lambdified_eqs(*v)).ravel().copy()
    j = np.asarray(m._lambdified_jac_values(*v)).ravel().copy()
    m._eval_cache["key"] = None
    rr = np.asarray(m._residual_only_values()).ravel().copy()
    rows = np.arange(0, m.delta_values.size, 2)
    rp, jp = m.make_row_evaluator(rows)(v)
    rpr = m.make_row_evaluator(rows, residual_only=True)(v)
    return {"r": r, "j": j, "rr": rr, "rp": rp, "jp": jp, "rpr": rpr}


def _run(m, so, stop=2.0):
    sim = dict(so["simulate"])
    strat = {"name": sim.pop("strategy"), "tol_local": sim.pop("tol_local"),
             "atol": sim.pop("atol")}
    sim.update(stop_time=stop, dt_max=0.02)
    with contextlib.redirect_stdout(io.StringIO()):
        s = m.run(strategy=strat, raise_on_no_convergence=False, **sim)
    assert s["stop_reason"] == "stop_time", s
    return s, np.asarray(m.values, dtype=float).copy()


def test_fused_model_is_bit_identical_to_array_templates(cache_dir, monkeypatch):
    monkeypatch.setenv("HYDROGEN_FUSED_POW", "0")      # rounding-level rewrite off
    # rare templates replace per-instance numpy scalars, not array templates
    # (equal to rounding: the test below)
    monkeypatch.setenv("HYDROGEN_VECTORISE_MIN", "8")
    m_f, so = _fill_model(monkeypatch, True)
    assert m_f._fused and set(m_f._fused) == set(m_f._numba_export)
    assert not m_f._fused_refused
    m_a, _ = _fill_model(monkeypatch, False)
    assert not m_a._fused
    ev_f, ev_a = _evaluations(m_f), _evaluations(m_a)
    for k in ev_a:
        np.testing.assert_array_equal(ev_f[k], ev_a[k], err_msg=k)
    # a run whose table grows (the kernels read the CURRENT table arrays)
    s_f, v_f = _run(m_f, so)
    s_a, v_a = _run(m_a, so)
    assert m_f["pipe_1"].medium.n_extensions >= 1
    assert s_f["steps"] == s_a["steps"]
    np.testing.assert_array_equal(v_f, v_a)


def test_rare_templates_of_a_real_model_agree_to_rounding(cache_dir, monkeypatch):
    _no_cutoff(monkeypatch)
    m, so = _fill_model(monkeypatch, True)
    assert m._rare_fused and not m._fused_refused
    monkeypatch.setenv("HYDROGEN_VECTORISE_MIN", "8")
    ref, _ = _fill_model(monkeypatch, True)
    v = np.asarray(ref.values, dtype=float)
    a, b = m._lambdified_jac_values(v), ref._lambdified_jac_values(v)
    # (friction at rest leaves entries of 1e-28: what rounding makes of a 0)
    np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-24)
    (s, x), (s0, x0) = _run(m, so), _run(ref, so)
    assert s["steps"] == s0["steps"]
    n = m.n_v
    np.testing.assert_allclose(x[:n] / m.var_scales, x0[:n] / m.var_scales,
                               rtol=1e-6, atol=1e-7)


def test_fused_kernels_load_from_the_disk_cache(cache_dir, monkeypatch):
    m1, _ = _fill_model(monkeypatch, True)
    m2, _ = _fill_model(monkeypatch, True)
    stats = m2._numba_template_stats
    assert len(m2._fused) == stats["jitted"] and stats["cached"] == stats["jitted"]
    assert list((cache_dir / "fused").glob("fz_*.py"))


def _kernel_file(m, tid):
    import sys
    return sys.modules[m._fused[tid][0].py_func.__module__].__file__


def test_fused_kernels_are_cached_per_template_across_models(cache_dir, monkeypatch):
    """One kernel file per template, named by its text alone: a different
    model (the valve removed, so the templates are numbered differently)
    reuses the files of the templates it shares and adds only new ones."""
    m1, _ = _fill_model(monkeypatch, True)
    files1 = {_kernel_file(m1, tid): tid for tid in m1._fused}
    assert len(files1) <= len(m1._fused)          # identical templates share a file
    before = set((cache_dir / "fused").glob("fz_*.py"))

    def no_valve(spec):
        del spec["components"]["valve_5"], spec["components"]["smoothramp_3"]
        spec["connections"] = [c for c in spec["connections"]
                               if "valve_5" not in c["from"] + c["to"]]
        spec["connections"].append({"from": "pressuresource_6.outlet", "to": "pipe_1.inlet"})

    m2, _ = _fill_model(monkeypatch, True, edit=no_valve)
    shared = {tid: _kernel_file(m2, tid) for tid in m2._fused
              if _kernel_file(m2, tid) in files1}
    assert shared, "no template shared with the first model"
    assert any(files1[f] != tid for tid, f in shared.items()), "template ids did not move"
    new = set((cache_dir / "fused").glob("fz_*.py")) - before
    assert {str(f) for f in new}.isdisjoint(shared.values())
    assert len(new) == len({_kernel_file(m2, tid) for tid in m2._fused} - set(files1))
    assert m2._numba_template_stats["cached"] >= len(shared)


def test_parallel_compile_fills_the_disk_cache(tmp_path, monkeypatch):
    """With a thread budget > 1 the kernels the disk cache lacks compile in
    worker processes; the model then loads every one of them from the
    cache, and evaluates bit for bit like a serially compiled model."""
    from hydrogen import parallel
    sent = []
    orig = fused.compile_parallel

    def spy(kernels, workers, **kw):
        n = orig(kernels, workers, **kw)
        sent.append((n, [fused.is_cached(d, sig) for d, sig in kernels]))
        return n

    monkeypatch.setattr(fused, "compile_parallel", spy)
    # kernel modules earlier tests imported (keyed by content) would be
    # reused in-process, compiled: start from fresh ones
    import sys
    for name in [n for n in sys.modules if n.startswith("_hydrogen_fused_")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setenv("HYDROGEN_LAMBDA_CACHE", str(tmp_path / "par"))
    # numba read its cache dir at import: the workers must use that one,
    # not this (changed) environment value
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "par_nb"))
    prev = parallel.threads()
    parallel.set_threads(3)
    try:
        m_p, _ = _fill_model(monkeypatch, True)
    finally:
        parallel.set_threads(prev)
    (n, cached), = sent
    assert n == 3 * len(m_p._fused) and all(cached)
    stats = m_p._numba_template_stats
    assert stats["cached"] == stats["jitted"] == len(m_p._fused)
    # serial compile in another cache (fresh modules again): same results
    for name in [n for n in sys.modules if n.startswith("_hydrogen_fused_")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setenv("HYDROGEN_LAMBDA_CACHE", str(tmp_path / "ser"))
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "ser_nb"))
    m_s, _ = _fill_model(monkeypatch, True)
    assert len(sent) == 1                             # one thread: no workers
    # compiled here, serially: nothing came from the disk cache
    assert not any(fused.cache_hits(fz[i]) for fz in m_s._fused.values() for i in (0, 1, 3))
    ev_p, ev_s = _evaluations(m_p), _evaluations(m_s)
    for k in ev_s:
        np.testing.assert_array_equal(ev_p[k], ev_s[k], err_msg=k)


def test_parallel_compile_sends_nothing_when_cached_or_single(cache_dir, monkeypatch):
    """Nothing to compile, or one worker: no processes are started."""
    m, _ = _fill_model(monkeypatch, True)
    import subprocess

    def no_popen(*a, **k):
        raise AssertionError("a compile worker was started")

    monkeypatch.setattr(subprocess, "Popen", no_popen)
    full = m._fused[next(iter(m._fused))][0]
    sig = full.signatures[0]
    assert fused.is_cached(full, sig)
    assert fused.compile_parallel([(full, sig)] * 3, 4) == 0
    assert fused.compile_parallel([(full, sig)], 1) == 0


def test_fused_probe_records_the_numpy_probe_box(cache_dir, monkeypatch):
    m, so = _fill_model(monkeypatch, True)
    med = m["pipe_1"].medium
    boxes = []
    for mode in ("numpy", "fused"):
        med.begin_probe()
        if mode == "numpy":
            m._residual_only_values(numpy_only=True)
        else:
            m._residual_only_values(numpy_only=True, skip=m._fused)
            m._fused_probe(np.asarray(m.values, dtype=float))
        boxes.append(med.end_probe())
    assert boxes[0] == boxes[1] and np.isfinite(boxes[0]).all()


def test_fused_probe_run_matches_numpy_probe_run(cache_dir, monkeypatch):
    """The table grows during the run: growth decided by the fused probe
    kernels gives the identical run to the numpy probe."""
    monkeypatch.setenv("HYDROGEN_FUSED_PROBE", "0")
    m_n, so = _fill_model(monkeypatch, True)
    s_n, v_n = _run(m_n, so)
    monkeypatch.setenv("HYDROGEN_FUSED_PROBE", "1")
    m_f, _ = _fill_model(monkeypatch, True)
    s_f, v_f = _run(m_f, so)
    assert m_f["pipe_1"].medium.n_extensions == m_n["pipe_1"].medium.n_extensions >= 1
    assert s_f["steps"] == s_n["steps"]
    np.testing.assert_array_equal(v_f, v_n)


def test_evaluators_take_the_value_array_or_scalars(cache_dir, monkeypatch):
    m, _ = _fill_model(monkeypatch, True)
    v = np.asarray(m.values, dtype=float)
    m._eval_cache["key"] = None
    r1 = np.asarray(m.lambdified_eqs(v)).copy()
    j1 = np.asarray(m._lambdified_jac_values(v)).copy()
    m._eval_cache["key"] = None
    r2 = np.asarray(m.lambdified_eqs(*v)).copy()
    j2 = np.asarray(m._lambdified_jac_values(*v)).copy()
    np.testing.assert_array_equal(r1, r2)
    np.testing.assert_array_equal(j1, j2)


def test_threaded_kernels_are_bit_identical_to_serial(cache_dir, monkeypatch):
    """Instance ranges on helper threads (`hydrogen.parallel.run_kernels`)
    give the same residual and Jacobian values and the same run as one
    serial pass, with no extra compiled kernels."""
    from hydrogen import parallel
    monkeypatch.setattr(parallel, "PAR_MIN_INSTANCES", 1)
    try:
        parallel.set_threads(1)
        m1, so = _fill_model(monkeypatch, True)
        ev1 = _evaluations(m1)
        parallel.set_threads(3)
        m3, _ = _fill_model(monkeypatch, True)
        assert all(len(fz[0].signatures) == 1 for fz in m3._fused.values())
        ev3 = _evaluations(m3)
        for k in ev1:
            np.testing.assert_array_equal(ev3[k], ev1[k], err_msg=k)
        s3, v3 = _run(m3, so)
        parallel.set_threads(1)
        s1, v1 = _run(m1, so)
        assert s3["steps"] == s1["steps"]
        np.testing.assert_array_equal(v3, v1)
    finally:
        parallel.set_threads(1)


def test_thread_budget_resolution(monkeypatch):
    from hydrogen import parallel
    monkeypatch.setattr(parallel, "physical_cores", lambda: 12)
    monkeypatch.setattr(parallel, "local_ranks", lambda: 4)
    assert parallel.resolve(0) == parallel.resolve("auto") == 3
    assert parallel.resolve(5) == 5
    monkeypatch.setattr(parallel, "local_ranks", lambda: 30)
    assert parallel.resolve(None) == 1
    try:
        assert parallel.set_threads(2) == parallel.threads() == 2
    finally:
        parallel.set_threads(1)


def test_run_kernels_covers_every_item_once_and_propagates_errors():
    from hydrogen import parallel
    seen = []

    def kern(c0, c1, out):
        seen.append((c0, c1))
        out[c0:c1] += 1

    try:
        parallel.set_threads(3)
        parallel.PAR_ITEMS_PER_THREAD, items = 1, parallel.PAR_ITEMS_PER_THREAD
        big, small = np.zeros(1000), np.zeros(10)
        parallel.run_kernels([(kern, big.size, (big,)), (kern, small.size, (small,))])
        assert (big == 1).all() and (small == 1).all()
        assert sorted(r for r in seen if r[1] > 10) == [(0, 333), (333, 666), (666, 1000)]

        def boom(c0, c1):
            if c0 > 0:
                raise ValueError("bad range")
        with pytest.raises(ValueError):
            parallel.run_kernels([(boom, 1000, ())])
        # a batch too small for the budget uses fewer threads
        parallel.PAR_ITEMS_PER_THREAD = 400
        seen.clear()
        parallel.run_kernels([(kern, big.size, (big,))])
        assert sorted(seen) == [(0, 500), (500, 1000)]
    finally:
        parallel.PAR_ITEMS_PER_THREAD = items
        parallel.set_threads(1)


class _Rare(hd.Model):
    """Every equation occurs once: far below the vectorisation cutoff."""

    def __init__(self, rhs):
        self.rhs = rhs
        super().__init__()

    def declare_components(self):
        self.add_component("x", hd.DifferentialVariable(1.0))
        self.add_component("y", hd.Variable(0.5))

    def declare_equations(self):
        x, y, dx = self["x"].symbol, self["y"].symbol, self["der_x"].symbol
        return [y - self.rhs(x) + 0.1 * y ** 3, dx + y * x ** 2]


def _rare(rhs, fns=None):
    m = _Rare(rhs)
    with contextlib.redirect_stdout(io.StringIO()):
        m.instantiate(numba=True, aditional_modules=[fns] if fns else [])
        m.initialise()
        m.run(stop_time=1.0, dt=0.05, strategy={"name": "kencarp4"})
    return m


def _no_cutoff(monkeypatch):
    monkeypatch.delenv("HYDROGEN_VECTORISE_MIN", raising=False)


def test_rare_templates_get_fused_kernels(cache_dir, monkeypatch):
    _no_cutoff(monkeypatch)
    m = _rare(lambda x: sp.exp(-x))
    assert m._rare_fused and m._rare_fused == set(m._fused)
    assert all(m._vec_template_use[t] for t in m._rare_fused)
    monkeypatch.setenv("HYDROGEN_VECTORISE_MIN", "8")      # set by hand: obeyed
    old = _rare(lambda x: sp.exp(-x))
    assert not old._rare_fused and not old._fused
    np.testing.assert_allclose(m.values, old.values, rtol=1e-10, atol=1e-12)
    v = np.array(old.values)
    for a, b in zip((m.lambdified_eqs(v), m._lambdified_jac_values(v)),
                    (old.lambdified_eqs(v), old._lambdified_jac_values(v))):
        np.testing.assert_allclose(a, b, rtol=1e-14, atol=1e-15)


def test_rare_kernels_divide_like_the_per_instance_path(cache_dir, monkeypatch):
    """``1 / 0`` in a branch that is not used must not stop the solve."""
    _no_cutoff(monkeypatch)
    m = _rare(lambda x: sp.Piecewise((1 / (x - 2), x > 3), (sp.exp(-x), True)))
    assert m._rare_fused
    v = np.array(m.values)
    v[[a.name for a in m.active_vars_references].index("x")] = 2.0
    with np.errstate(all="ignore"):
        r, j = m.lambdified_eqs(v), m._lambdified_jac_values(v)
    assert np.isfinite(r).all() and np.isfinite(j).all()


def test_rare_templates_calling_python_stay_per_instance(cache_dir, monkeypatch):
    """A property function without a table cannot be compiled: its callback
    must go on seeing plain numbers."""
    _no_cutoff(monkeypatch)
    seen = set()

    class slow(sp.Function):
        def fdiff(self, argindex=1):
            return -slow(self.args[0])

    def value(x):
        seen.add(np.ndim(x))
        return np.exp(-x)
    m = _rare(slow, {"slow": value})
    kept = [t for t, use in enumerate(m._vec_template_use) if not use]
    assert kept and m._rare_fused and not set(kept) & set(m._fused)
    assert all(m._template_lambdas[t] is m._template_lambdas_numpy[t] for t in kept)
    assert not set(kept) & set(m._numba_export)
    assert seen == {0}
    ref = _rare(lambda x: sp.exp(-x))
    np.testing.assert_allclose(m.values, ref.values, rtol=1e-9, atol=1e-12)
