"""``run(saveat=...)`` (`hydrogen.saveat`): no gap in the record longer than asked."""
import numpy as np
import pytest

from hydrogen import DifferentialVariable, Model, Variable
from hydrogen.components.control.control_components import FirstOrder, Step
from hydrogen.model import Input
from hydrogen.saveat import SaveAt


class _Sine(Model):
    """y = sin t behind an algebraic, nonlinear z = y^2 and an alias a = 2 y.
    Unstable where y < 0: accuracy is checked up to t = 3."""

    def declare_components(self):
        self.add_component("y", DifferentialVariable(0.0, None))
        self.add_component("z", Variable(0.0, None))
        self.add_component("a", Variable(0.0, None))
        self.add_component("u", Input(lambda t: np.cos(t) + np.sin(t) ** 2, None))

    def declare_equations(self):
        y, z = self["y"].symbol, self["z"].symbol
        return [self["der_y"].symbol + z - self["u"].symbol,
                z * (1 + 0.1 * z) - y ** 2 * (1 + 0.1 * y ** 2),
                self["a"].symbol - 2 * y]


def _run(strategy="kencarp4", saveat=None, stop=6.0, tol=1e-5, model=_Sine, **kw):
    m = model()
    m.instantiate()
    m.initialise()
    strat = strategy if strategy == "fixed" else {
        "name": strategy, "tol_local": tol, "atol": 1.0}
    opts = dict(dt_start=0.01, dt_max=1.0, max_steps=2000)
    opts.update(kw)
    out = m.run(stop_time=stop, strategy=strat, saveat=saveat, **opts)
    assert out["stop_reason"] == "stop_time"
    return m, out


def _t(m):
    return np.asarray(m.record["time"])


def test_steps_are_unchanged_and_all_recorded():
    a, sa = _run()
    b, sb = _run(saveat=0.05)
    assert sa["steps"] == sb["steps"]
    np.testing.assert_array_equal(a.get_vars_values(), b.get_vars_values())
    t = _t(b)
    assert np.all(np.diff(t) > 0)
    assert set(_t(a)) <= set(t) and len(t) > len(_t(a))
    k = np.isin(t, _t(a))
    np.testing.assert_array_equal(np.asarray(b.record["state"])[k],
                                  np.asarray(a.record["state"]))


def test_gaps_and_round_times():
    m, _ = _run(saveat=0.05)
    t = _t(m)
    assert np.diff(t).max() <= 0.05 * (1 + 1e-9)
    grid = 0.05 * np.arange(1, 120)
    assert np.abs(t[:, None] - grid).min(axis=0).max() < 1e-7


@pytest.mark.parametrize("strategy, bound", [
    ("kencarp4", 2e-3), ("tr_bdf2", 2e-3), ("richardson", 2e-2)])
def test_every_variable_is_accurate_between_steps(strategy, bound):
    m, out = _run(strategy, saveat=0.05, stop=3.0)
    t = _t(m)
    for name, exact in (("y", np.sin(t)), ("a", 2 * np.sin(t)),
                        ("z", np.sin(t) ** 2), ("der_y", np.cos(t))):
        err = np.abs(np.asarray(m.series("_Sine." + name)) - exact)[t > 0]
        assert err.max() < bound, (name, t[1:][err.argmax()], err.max())


def test_beats_straight_lines():
    m, _ = _run(tol=1e-4, saveat=0.05, stop=3.0)
    s, _ = _run(tol=1e-4, stop=3.0)
    t = _t(m)
    cubic = np.abs(np.asarray(m.series("_Sine.y")) - np.sin(t)).max()
    lines = np.abs(s.interp_series("_Sine.y", t) - np.sin(t)).max()
    assert cubic < 0.2 * lines


def test_fixed_steps_use_the_previous_step():
    m, _ = _run("fixed", saveat=0.05, dt=0.2, stop=3.0)
    t = _t(m)
    assert np.abs(np.asarray(m.series("_Sine.y")) - np.sin(t))[t > 0.2].max() < 4e-3


def test_short_steps_at_an_event_are_kept_and_not_smoothed():
    class Lag(Model):
        def declare_components(self):
            self.add_component("u", Step(height=1.0, start_time=5.0))
            self.add_component("lag", FirstOrder(T=0.5))

        def declare_equations(self):
            self.connect(self["u"].ports["y"], self["lag"].ports["u"])
            return []

    m, out = _run(saveat=0.5, stop=10.0, model=Lag)
    t = _t(m)
    near = t[np.abs(t - 5.0) < 0.5]
    assert len(near) > 6 and np.diff(near).min() < 1e-5      # event steps kept
    assert np.diff(t).max() <= 0.5 * (1 + 1e-9)
    y = np.asarray(m.series("lag.y"))
    exact = np.where(t > 5.0, 1.0 - np.exp(-np.clip(t - 5.0, 0, None) / 0.5), 0.0)
    assert np.abs(y - exact).max() < 1e-3
    assert np.abs(y[t < 5.0 - 2e-6]).max() < 1e-12           # nothing leaks back


def test_list_of_times():
    times = [0.123, 2.5, 4.75, 99.0]
    m, _ = _run(saveat=times)
    t = _t(m)
    for x in times[:3]:
        assert np.abs(t - x).min() < 1e-9
    assert t[-1] == pytest.approx(6.0)


def test_continued_run_stays_on_the_grid():
    m, _ = _run(saveat=0.25, stop=3.1)
    m.run(stop_time=6.0, strategy={"name": "kencarp4", "tol_local": 1e-5, "atol": 1.0},
          saveat=0.25, dt_max=1.0)
    t = _t(m)
    assert np.all(np.diff(t) > 0) and np.diff(t).max() <= 0.25 * (1 + 1e-9)
    assert np.abs(t - 3.25).min() < 1e-7
    assert m._stage_nodes is None                       # off again after the run


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), [1.0, float("inf")]])
def test_rejects_bad_values(bad):
    with pytest.raises(ValueError, match="saveat"):
        SaveAt(bad)


def test_points_skip_the_step_ends():
    np.testing.assert_allclose(SaveAt(0.1).between(0.3, 0.6), [0.4, 0.5])
    assert len(SaveAt(0.1).between(0.31, 0.39)) == 0
    assert len(SaveAt(0.1).between(1e6 + 0.1, 1e6 + 0.2)) == 0


def test_warns_about_memory():
    with pytest.warns(UserWarning, match="GB"):
        SaveAt(1e-6).warn_if_large(0.0, 1e3, 800)
