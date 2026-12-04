"""CoolPropMedium tests covering the batch evaluators and `backend` kwarg.

The batch evaluators (`eval_*_batch`) MUST agree bit-for-bit with their
scalar counterparts on the HEOS backend, since they are exposed as
`hydrogen.batch_modules` for users who want to opt into vectorised
property evaluation.  The `backend` kwarg lets callers swap the slow
Newton-loop HEOS solver for the much faster BICUBIC&HEOS tabular
backend (~50x faster per state update, ~1e-4 max relative error on
typical pipe-flow operating envelopes).
"""

from __future__ import annotations

import numpy as np
import pytest

from hydrogen import CoolPropMedium


@pytest.fixture(scope="module")
def heos_air():
    return CoolPropMedium("Air", disable_warnings=True)


@pytest.fixture(scope="module")
def bicubic_air():
    return CoolPropMedium("Air", disable_warnings=True, backend="BICUBIC&HEOS")


# Properties exposed via `self.modules` -> their `_batch` counterparts.
_PH_PROPS = (
    "rho_ph", "drho_ph_dp", "drho_ph_dh",
    "mu_ph",  "dmu_ph_dp",  "dmu_ph_dh",
    "T_ph",   "dT_ph_dp",   "dT_ph_dh",
    "s_ph",   "ds_ph_dp",   "ds_ph_dh",
    "k_ph",   "dk_ph_dp",   "dk_ph_dh",
)


@pytest.mark.parametrize("prop", _PH_PROPS)
def test_batch_agrees_with_scalar_heos(heos_air, prop):
    """Bit-exact agreement: batch evaluators must reproduce scalar `eval_*`."""
    scalar = getattr(heos_air, f"eval_{prop}")
    batch = getattr(heos_air, f"eval_{prop}_batch")
    ps = np.linspace(0.5e5, 5e5, 16)
    hs = np.linspace(2.5e5, 5.0e5, 16)
    expected = np.array([scalar(float(p), float(h)) for p, h in zip(ps, hs)])
    got = batch(ps, hs)
    np.testing.assert_array_equal(got, expected)


def test_batch_scalar_fast_path(heos_air):
    """Calling a `_batch` evaluator with scalar args returns a scalar (not array)."""
    rho = heos_air.eval_rho_ph_batch(2e5, 4e5)
    assert isinstance(rho, float)
    assert rho == heos_air.eval_rho_ph(2e5, 4e5)


def test_batch_marker(heos_air):
    """`_hydrogen_vectorised = True` is set so `_vectorise_callable` skips
    re-wrapping batch evaluators (see hydrogen.model._vectorise_callable)."""
    for prop in _PH_PROPS:
        fn = getattr(heos_air, f"eval_{prop}_batch")
        assert getattr(fn, "_hydrogen_vectorised", False), (
            f"eval_{prop}_batch missing _hydrogen_vectorised marker")


def test_modules_default_uses_scalar(heos_air):
    """`self.modules` (the default lambdify namespace) MUST point at the scalar
    evaluators -- the lru_cache hits between templates that share boundary
    nodes (a splitter junction's (p, h) reused by every connected pipe) are
    the dominant CoolProp speedup in HEOS systems and a 3x measured
    regression came from accidentally exposing the batch variants here."""
    # Each module dict has exactly one key -> callable mapping; the callable
    # should be the lru_cache-decorated scalar `eval_*` (i.e. carry
    # `cache_info`), not the un-cached batch wrapper.
    for module in heos_air.modules:
        ((_name, fn),) = module.items()
        assert hasattr(fn, "cache_info"), (
            f"hydrogen.modules entry {_name} should be the scalar lru_cache "
            "wrapper, got something else (batch_modules?)")


def test_backend_kwarg_bicubic_accuracy(heos_air, bicubic_air):
    """BICUBIC tabular backend agrees with HEOS to engineering accuracy
    over typical air operating envelopes."""
    ps = np.linspace(0.5e5, 5e5, 11)
    hs = np.linspace(2.5e5, 5.0e5, 11)
    for p in ps:
        for h in hs:
            rho_h = heos_air.eval_rho_ph(float(p), float(h))
            rho_b = bicubic_air.eval_rho_ph(float(p), float(h))
            T_h = heos_air.eval_T_ph(float(p), float(h))
            T_b = bicubic_air.eval_T_ph(float(p), float(h))
            assert abs(rho_b - rho_h) / rho_h < 1e-3, f"rho mismatch at ({p}, {h})"
            assert abs(T_b - T_h) / T_h < 1e-3, f"T mismatch at ({p}, {h})"


def test_batch_state_pool_reuses_states(heos_air):
    """Repeated batch calls at the same `(p_arr, h_arr)` should hit the LRU
    cache and skip the EOS update.  Easy to verify by counting `set_state_ph`
    misses (the scalar fall-back doesn't run, so its `lru_cache` is untouched)."""
    heos_air._batch_state_cache_ph.clear()
    ps = np.linspace(1e5, 3e5, 8)
    hs = np.linspace(3e5, 4e5, 8)
    rho = heos_air.eval_rho_ph_batch(ps, hs)
    n_after_first = len(heos_air._batch_state_cache_ph)
    mu = heos_air.eval_mu_ph_batch(ps, hs)
    n_after_second = len(heos_air._batch_state_cache_ph)
    # Same `(p, h)` arrays -> single cache entry containing pre-updated states
    assert n_after_first == 1, f"expected 1 cached pool, got {n_after_first}"
    assert n_after_second == 1, "second property call must REUSE states"
    # Sanity: the property values are correct
    expected_rho = np.array([heos_air.eval_rho_ph(float(p), float(h)) for p, h in zip(ps, hs)])
    expected_mu = np.array([heos_air.eval_mu_ph(float(p), float(h)) for p, h in zip(ps, hs)])
    np.testing.assert_array_equal(rho, expected_rho)
    np.testing.assert_array_equal(mu, expected_mu)


def test_scalar_cache_maxsize_kwarg_overrides_default():
    """Per-instance `scalar_cache_maxsize` kwarg sets the `lru_cache` size on
    every scalar evaluator -- bumping this is the main fix for the HEOS
    super-linear scaling at N>~50 segments where the default 100 thrashes."""
    big = CoolPropMedium("Air", disable_warnings=True, scalar_cache_maxsize=2048)
    small = CoolPropMedium("Air", disable_warnings=True, scalar_cache_maxsize=4)
    default = CoolPropMedium("Air", disable_warnings=True)
    assert big.eval_rho_ph.cache_info().maxsize == 2048
    assert small.eval_rho_ph.cache_info().maxsize == 4
    assert default.eval_rho_ph.cache_info().maxsize == 100
    # Same kwarg propagates to ALL scalar evaluators (not just rho).
    for name in CoolPropMedium._SCALAR_EVAL_NAMES:
        assert getattr(big, name).cache_info().maxsize == 2048, (
            f"{name} cache should respect scalar_cache_maxsize kwarg")


def test_scalar_cache_isolation_per_instance():
    """Two instances with different cache sizes must not share cache entries
    (a shared class-level lru_cache would conflate `(self, p, h)` keys; the
    per-instance wrapping in `__init__` avoids this)."""
    a = CoolPropMedium("Air", disable_warnings=True)
    b = CoolPropMedium("Air", disable_warnings=True)
    a.clear_cache()
    b.clear_cache()
    a.eval_rho_ph(1e5, 4e5)
    a.eval_rho_ph(1.5e5, 4e5)
    a.eval_rho_ph(2e5, 4e5)
    # `a`'s cache now has 3 entries; `b`'s should still be empty.
    assert a.eval_rho_ph.cache_info().misses == 3
    assert b.eval_rho_ph.cache_info().misses == 0


def test_clear_cache_clears_per_property_caches():
    """`clear_cache()` must drop the per-property entries, not just the
    size-1 `set_state_*` caches."""
    m = CoolPropMedium("Air", disable_warnings=True)
    m.eval_rho_ph(1e5, 4e5)
    m.eval_T_ph(1e5, 4e5)
    assert m.eval_rho_ph.cache_info().currsize == 1
    assert m.eval_T_ph.cache_info().currsize == 1
    m.clear_cache()
    assert m.eval_rho_ph.cache_info().currsize == 0
    assert m.eval_T_ph.cache_info().currsize == 0


def test_batch_modules_have_same_keys_as_scalar(heos_air):
    """`batch_modules` is a drop-in replacement for `modules` (same dict keys)
    so callers can opt in by switching the `aditional_modules=` argument."""
    scalar_keys = {next(iter(d)) for d in heos_air.modules}
    batch_keys = {next(iter(d)) for d in heos_air.batch_modules}
    assert scalar_keys == batch_keys


def test_failing_transport_partial_is_tried_once():
    """CoolProp >= 8 raises for every analytic d(mu|k) partial; the medium
    remembers the first failure and then goes straight to the central
    difference (same values, no exception per call)."""
    import CoolProp.CoolProp as CP
    med = CoolPropMedium("Water", disable_warnings=True)
    p, h = 2e5, 2e5
    try:
        med.set_state_ph(p, h)
        med.abstarct_state_ph.first_partial_deriv(CP.iviscosity, CP.iP, CP.iHmass)
        pytest.skip("this CoolProp has analytic transport partials")
    except ValueError:
        pass
    assert med._analytic_transport_partials
    first = med.eval_dmu_ph_dp(p, h)
    assert not med._analytic_transport_partials
    eps = max(10.0, 1e-5 * p)
    fd = (med.eval_mu_ph(p + eps, h) - med.eval_mu_ph(p - eps, h)) / (2 * eps)
    assert first == fd == med.eval_dmu_ph_dp(p, h)
    ps, hs = np.full(5, p), np.linspace(1e5, 3e5, 5)
    np.testing.assert_array_equal(med.eval_dk_ph_dh_batch(ps, hs),
                                  [med.eval_dk_ph_dh(a, b) for a, b in zip(ps, hs)])


def test_spec_media_use_batch_modules_by_default():
    from hydrogen.serialization.registry import make_medium, serialize_medium
    on = make_medium({"fluid": "Water", "backend": "BICUBIC&HEOS"})
    off = make_medium({"fluid": "Water", "backend": "BICUBIC&HEOS", "batch": False})
    assert on.batch and on.modules is on.batch_modules
    assert not off.batch and off.modules is off.scalar_modules
    assert [list(d) for d in on.modules] == [list(d) for d in off.modules]
    assert "batch" not in serialize_medium(on)            # default: unchanged files
    assert serialize_medium(off)["batch"] is False
    assert not make_medium(serialize_medium(off)).batch
    # the Python constructor keeps the scalar set unless asked
    assert not CoolPropMedium("Water", disable_warnings=True).batch


def test_batch_and_scalar_media_give_identical_runs():
    """The UI fill system (hydrogen, 8-cell pipe) with and without batch."""
    import contextlib, copy, io, json
    from pathlib import Path
    import hydrogen as hd
    data = json.loads((Path(__file__).parent / "data" / "valve_fill_system.json").read_text())

    def run(batch):
        spec = copy.deepcopy(data["spec"]); spec.pop("_note", None)
        spec["media"]["Hydrogen"]["batch"] = batch
        so = data["sim_options"]; sim = dict(so["simulate"])
        strat = {"name": sim.pop("strategy"), "tol_local": sim.pop("tol_local"),
                 "atol": sim.pop("atol")}
        sim.update(stop_time=1.0)
        m = hd.from_dict(spec)
        assert m["pipe_1"].medium.batch is batch
        with contextlib.redirect_stdout(io.StringIO()):
            m.instantiate(aditional_modules=m["pipe_1"].medium.modules, **so["instantiate"])
            m.initialise(**so["initialise"])
            m.run(strategy=strat, raise_on_no_convergence=False, **sim)
        return np.asarray(m.record["state"])

    a, b = run(True), run(False)
    assert a.shape == b.shape
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=0)


def test_ui_default_medium_is_tabulated(tmp_path, monkeypatch):
    import warnings
    from hydrogen.serialization.registry import (MediumFallbackWarning,
                                                 make_medium, serialize_medium)
    from hydrogen.tabulated import TabulatedMedium
    from hydrogen.ui.media import default_media_spec
    monkeypatch.setenv("HYDROGEN_LAMBDA_CACHE", str(tmp_path))
    spec = default_media_spec("Hydrogen")
    assert spec["tabulated"] is True
    med = make_medium(spec)
    assert isinstance(med, TabulatedMedium) and med.extend
    assert "batch" not in serialize_medium(med)
    # an automatic window that cuts the dome (R134a boils at -26 C) falls
    # back to the CoolProp backend instead of failing
    with pytest.warns(MediumFallbackWarning, match="no automatic table"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            warnings.simplefilter("always", MediumFallbackWarning)
            r = make_medium(default_media_spec("R134a"))
    assert isinstance(r, CoolPropMedium) and r.backend == "BICUBIC&HEOS" and r.batch
