"""Step-size look-ahead on the inputs: no pulse is stepped over."""
import numpy as np
import pytest

from hydrogen.components.control.control_components import (
    CsvTable, FirstOrder, Ramp, Sine, SmoothRamp)
from hydrogen.lookahead import InputLookahead
from hydrogen.model import DifferentialVariable, Input, Model


def _csv(tmp_path, t, v):
    f = tmp_path / "u.csv"
    f.write_text("time,v\n" + "".join(f"{a!r},{b!r}\n" for a, b in
                                      zip(map(float, t), map(float, v))))
    return CsvTable(str(f), value_column="v")


def _run(source, stop=100.0, strategy="tr_bdf2", **kw):
    """First-order lag (T = 0.5 s) behind ``source``; (times, output, summary, model)."""
    class S(Model):
        def declare_components(self):
            self.add_component('u', source)
            self.add_component('lag', FirstOrder(T=0.5))

        def declare_equations(self):
            self.connect(self['u'].ports['y'], self['lag'].ports['u'])
            return []

    m = S()
    m.instantiate()
    m.initialise()
    i = next(i for i, v in enumerate(m.active_vars_references) if v is m['lag']['y'])
    ts, ys = [], []

    def on_step(model, info):
        ts.append(info["t"])
        ys.append(float(model.get_vars_values()[i]))

    opts = dict(dt_start=0.1, dt_max=100.0, max_steps=3000)
    opts.update(kw)
    out = m.run(strategy={"name": strategy, "tol_local": 1e-3, "atol": 1e-3},
                stop_time=stop, on_step=on_step, **opts)
    assert ts[-1] == pytest.approx(stop)
    return np.array(ts), np.array(ys), out, m


PULSE = ([0, 50, 50.5, 51, 51.5, 100], [0, 0, 1, 1, 0, 0])


def _lag_exact(t_knots, u_knots, t, T=0.5):
    """Exact lag response to the piecewise-linear input (zero start)."""
    y, t0 = 0.0, t_knots[0]
    for a, b, ua, ub in zip(t_knots, t_knots[1:], u_knots, u_knots[1:]):
        e = min(b, t)
        s = (ub - ua) / (b - a)
        part = lambda x: ua + s * (x - a) - s * T
        y = part(e) + (y - part(a)) * np.exp(-(e - a) / T)
        if t <= b:
            break
    return y


@pytest.mark.parametrize("strategy", ["kencarp4", "tr_bdf2", "richardson", "predictor_corrector"])
def test_csv_pulse_is_not_skipped(tmp_path, strategy):
    t, y, out, m = _run(_csv(tmp_path, *PULSE), strategy=strategy)
    exact = np.array([_lag_exact(*PULSE, x) for x in t])
    assert exact.max() > 0.7
    assert np.max(np.abs(y - exact)) < 0.02
    assert m.lookahead_stats["limited"] > 0


def test_look_ahead_off_skips_the_pulse(tmp_path):
    # the failure this guards against: no trace of the pulse, no rejection
    t, y, out, m = _run(_csv(tmp_path, *PULSE), input_tol=0)
    assert np.max(np.abs(y)) < 1e-9 and out["rejections"] == 0


def test_very_narrow_table_pulse_is_seen(tmp_path):
    t, y, _, _ = _run(_csv(tmp_path, [0, 50, 50.001, 50.002, 100], [0, 0, 1, 0, 0]))
    assert y.max() == pytest.approx(0.002, rel=0.1)      # area / T


def test_undeclared_jump_in_a_plain_input_is_crossed():
    class M(Model):
        def declare_components(self):
            self.add_component('x', DifferentialVariable(0.0))
            self.add_component('u', Input(lambda t: 1.0 if 50.0 <= t < 55.0 else 0.0))

        def declare_equations(self):
            return [self['der_x'].symbol - self['u'].symbol]

    m = M()
    m.instantiate()
    m.initialise()
    out = m.run(strategy={"name": "tr_bdf2", "tol_local": 1e-3, "atol": 1e-3},
                stop_time=100.0, dt_start=0.1, dt_max=100.0, max_steps=500)
    assert out["stop_reason"] == "stop_time"
    i = next(i for i, v in enumerate(m.active_vars_references) if v is m['x'])
    assert m.get_vars_values()[i] == pytest.approx(5.0, abs=1e-2)


def test_smooth_ramp_and_fast_sine_are_resolved():
    t, y, _, _ = _run(SmoothRamp(height=1.0, duration=1.0, start_time=50.0))
    near = (t > 50.0) & (t < 51.0)
    assert near.sum() >= 5 and y[-1] == pytest.approx(1.0, abs=1e-3)
    # the steps would alias with the period: dt_max is a multiple of it
    t, y, _, _ = _run(Sine(amplitude=1.0, freq=1.0), stop=20.0, dt_max=5.0, dt_start=5.0)
    amp = 1.0 / np.hypot(1.0, 2 * np.pi * 0.5)
    assert y[t > 5].max() == pytest.approx(amp, rel=0.05)


def test_dense_table_does_not_stop_at_every_row(tmp_path):
    ts = np.linspace(0.0, 100.0, 20001)
    _, y, out, _ = _run(_csv(tmp_path, ts, np.sin(2 * np.pi * ts / 100.0)))
    assert out["steps"] < 150


def test_declared_events_keep_their_steps():
    a = _run(Ramp(height=1.0, duration=10.0, start_time=20.0))
    b = _run(Ramp(height=1.0, duration=10.0, start_time=20.0), input_tol=0)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_limit_is_close_to_the_feature_and_never_zero():
    inp = Input(lambda t: max(0.0, t - 10.0))
    look = InputLookahead([inp], 0.01, 1e-6, 0.0, 20.0)
    h = look.limit(0.0, 20.0, "tr_bdf2")
    assert 10.0 <= h < 11.0                       # just past the kink
    jump = InputLookahead([Input(lambda t: float(t >= 1.0))], 0.01, 1e-6, 0.0, 20.0)
    assert jump.limit(1.0 - 1e-9, 5.0, "tr_bdf2") == 1e-6


def test_round_off_of_a_ramp_after_the_stop_time_does_not_hold_the_run():
    # its value is 0 but for round-off, which no step represents
    late = SmoothRamp(height=1.0, duration=300.0, start_time=5400.0)
    assert 0 < np.ptp([late.signal(t) for t in np.linspace(0, 3600, 500)]) < 1e-12
    ts, ys, _, _ = _run(late, stop=3600.0, dt_max=900.0)
    assert len(ts) < 60 and np.abs(ys).max() < 1e-9


def test_a_pulse_is_seen_through_noise():
    rng = np.random.default_rng(0)
    noise = dict()

    def f(t):
        pulse = 1.0 if 50.0 <= t <= 51.0 else 0.0
        return pulse + 1e-3 * noise.setdefault(t, rng.uniform(-1, 1))

    look = InputLookahead([Input(f)], 1e-4, 1e-6, 0.0, 100.0)
    t, steps, sizes = 0.0, 0, []
    while t < 100.0 and steps < 500:
        dt = look.limit(t, min(20.0, 100.0 - t), "tr_bdf2")
        sizes.append((t, dt))
        t, steps = t + dt, steps + 1
    assert t == pytest.approx(100.0)
    assert any(50.0 <= a <= 51.0 for a, _ in sizes), "stepped over the pulse"
