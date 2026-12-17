"""Events the solution decides (`hydrogen.events`), the logic blocks, and the
first step after any event."""
import math

import numpy as np
import pytest

from hydrogen import DifferentialVariable, Model, Parameter, Variable, from_dict, to_dict
from hydrogen.model import DiscreteParameter
from hydrogen.components.control.control_components import (
    PID, Constant, Feedback, FirstOrder, Gain, Integrator, Ramp, RealSignal, Sine, Step)
from hydrogen.components.control.logic import (
    Comparator, Latch, Logic, Not, OnOffDelay, Sampler, Switch)

KEN = {"name": "kencarp4", "tol_local": 1e-4, "atol": 1e-6}


class Net(Model):
    """Blocks and the wires between them: ``"a.y b.u"``."""

    def __init__(self, wires, **blocks):
        self._blocks, self._wires = blocks, wires
        super().__init__()

    def declare_components(self):
        for name, b in self._blocks.items():
            self.add_component(name, b)

    def declare_equations(self):
        for wire in self._wires:
            (a, p), (b, q) = (s.split(".") for s in wire.split())
            self.connect(self[a].ports[p], self[b].ports[q])
        return []


def build(wires, **blocks):
    m = Net(wires, **blocks)
    m.instantiate(max_remove_trival_passes=2)
    m.initialise()
    return m


def switches(m, name):
    """Times at which a recorded on/off signal changes."""
    t, y = np.asarray(m.record["time"]), np.asarray(m.series(name))
    return t[1:][np.diff(y) != 0.0]


def thermostat(gap=1.0):
    # y' = 2 x - 1 (x: heater), on below 0.5 - gap/2, off above 0.5 + gap/2
    return build(["level.y cmp.u", "x.y cmp.ref", "cmp.y two.u", "two.y sum.u1",
                  "one.y sum.u2", "sum.y x.u"],
                 level=Constant(0.5), cmp=Comparator(gap=gap), two=Gain(2.0),
                 one=Constant(1.0), sum=Feedback(), x=Integrator(y_start=0.5 - gap))


@pytest.mark.parametrize("strategy", [KEN, "tr_bdf2", "richardson", "predictor_corrector"])
def test_thermostat_switches_at_the_exact_times(strategy):
    m = thermostat()
    # from -0.5 up to 1.0: 1.5 s; then down and up again, 1 s each
    m.run(stop_time=6.0, dt_start=0.1, dt_max=5.0, strategy=strategy)
    at = switches(m, "cmp.y")
    assert at == pytest.approx([0.0, 1.5, 2.5, 3.5, 4.5, 5.5], abs=2e-3)
    x = np.asarray(m.series("x.y"))
    assert x.max() < 1.002 and x[5:].min() > -0.502


def test_a_crossing_of_a_curved_signal_costs_few_steps():
    m = build(["s.y lag.u", "lag.y cmp.u", "c.y cmp.ref"], s=Step(1.0, start_time=1.0),
              lag=FirstOrder(T=100.0), c=Constant(0.5), cmp=Comparator())
    out = m.run(stop_time=1000.0, dt_start=1.0, dt_max=200.0, strategy=KEN)
    # the instant is searched to 1e-4 of the step it lies in
    assert switches(m, "cmp.y") == pytest.approx([1.0 + 100.0 * math.log(2.0)], abs=0.02)
    assert out["steps"] < 60


def test_a_short_excursion_inside_a_step_is_seen():
    m = build(["s.y i.u", "i.y cmp.u", "c.y cmp.ref"], s=Sine(1.0, freq=0.05),
              i=Integrator(), c=Constant(6.2), cmp=Comparator())
    m.run(stop_time=20.0, dt_start=0.1, dt_max=20.0, strategy=KEN)
    w = 0.1 * math.pi
    t_on = math.acos(1.0 - 6.2 * w) / w
    assert switches(m, "cmp.y") == pytest.approx([t_on, 20.0 - t_on], abs=0.01)


def test_comparator_that_acts_on_itself_without_gap_is_stopped():
    m = thermostat(gap=0.0)
    with pytest.raises(RuntimeError, match="gap"):
        m.run(stop_time=6.0, dt_start=0.1, dt_max=5.0, strategy=KEN)


def test_logic_in_a_circle_is_reported():
    m = build(["cmp.y n.u", "n.y cmp.u", "c.y cmp.ref"], cmp=Comparator(), n=Not(),
              c=Constant(0.5))
    with pytest.raises(RuntimeError, match="does not settle"):
        m.run(stop_time=1.0, dt_start=0.1, strategy=KEN)


def test_alarm_with_a_delay_is_remembered():
    # ramp over 0.5 at 5 s -> 2 s later the latch; the ramp's end changes nothing
    m = build(["r.y cmp.u", "c.y cmp.ref", "cmp.y late.u", "late.y latch.set",
               "never.y latch.reset", "latch.y i.u"],
              r=Ramp(1.0, duration=10.0), c=Constant(0.5), cmp=Comparator(),
              late=OnOffDelay(on_delay=2.0), never=Constant(0.0), latch=Latch(),
              i=Integrator())
    m.run(stop_time=20.0, dt_start=0.1, dt_max=10.0, strategy=KEN)
    assert switches(m, "cmp.y") == pytest.approx([5.0], abs=2e-3)
    assert switches(m, "latch.y") == pytest.approx([7.0], abs=2e-3)
    assert m.series("i.y")[-1] == pytest.approx(13.0, abs=3e-3)


def test_a_pulse_shorter_than_the_delay_is_ignored():
    m = build(["a.y d.u1", "b.y d.u2", "d.y late.u", "late.y i.u"],
              a=Step(1.0, start_time=1.0), b=Step(1.0, start_time=2.0), d=Feedback(),
              late=OnOffDelay(on_delay=1.5), i=Integrator())
    m.run(stop_time=10.0, dt_start=0.1, strategy=KEN)
    assert not switches(m, "late.y").size


def test_sampler_holds_in_between():
    m = build(["r.y s.u", "s.y i.u"], r=Ramp(10.0, duration=10.0),
              s=Sampler(period=2.0), i=Integrator())
    m.run(stop_time=9.0, dt_start=0.1, dt_max=10.0, strategy=KEN)
    assert switches(m, "s.y") == pytest.approx([2.0, 4.0, 6.0, 8.0], abs=1e-5)
    # 2 s each of 0, 2, 4, 6 and 1 s of 8
    assert m.series("i.y")[-1] == pytest.approx(2 * (0 + 2 + 4 + 6) + 8, abs=1e-3)


def test_a_reading_that_changes_nothing_does_not_interrupt():
    m = build(["c.y s.u", "s.y i.u"], c=Constant(0.0), s=Sampler(period=1.0), i=Integrator())
    out = m.run(stop_time=20.0, dt_start=1.0, dt_max=5.0, strategy=KEN)
    assert out["steps"] <= 21


@pytest.mark.parametrize("op, table", [("and", (0, 0, 0, 1)), ("or", (0, 1, 1, 1)),
                                       ("xor", (0, 1, 1, 0))])
def test_truth_tables_and_switch(op, table):
    for k, want in enumerate(table):
        m = build(["a.y l.u1", "b.y l.u2", "l.y s.control", "x.y s.u1", "z.y s.u2"],
                  a=Constant(k // 2), b=Constant(k % 2), l=Logic(op), s=Switch(),
                  x=Constant(7.0), z=Constant(-3.0))
        assert m.series("l.y")[-1] == want
        assert m.series("s.y")[-1] == (7.0 if want else -3.0)


def test_a_mode_of_zero_is_not_divided_by():
    """Elimination with parameters as coefficients leaves modes alone."""
    m = Net(["c.y cmp.u", "r.y cmp.ref", "cmp.y s.control", "x.y s.u1", "z.y s.u2", "s.y i.u"],
            c=Step(1.0, start_time=1.0), r=Constant(0.5), cmp=Comparator(), s=Switch(),
            x=Constant(2.0), z=Constant(1.0), i=Integrator())
    m.instantiate(max_remove_trival_passes=3, eliminate_param_linear=True)
    m.initialise()
    m.run(stop_time=2.0, dt_start=0.1, strategy=KEN)
    assert m.series("i.y")[-1] == pytest.approx(3.0, abs=1e-4)


def test_fixed_steps_switch_at_the_end_of_a_step():
    m = thermostat()
    out = m.run(steps=60, strategy="fixed", dt=0.1)
    assert out["steps"] == 60 and m.get_t_value() == pytest.approx(6.0)
    assert switches(m, "cmp.y")[1:4] == pytest.approx([1.6, 2.6, 3.6], abs=0.11)


def test_a_second_run_starts_with_the_modes_of_the_start():
    m = thermostat()
    ends = []
    for _ in range(2):
        m.initialise()
        m.run(stop_time=2.0, dt_start=0.1, strategy=KEN)
        ends.append((m.series("cmp.y")[-1], m.series("x.y")[-1]))
    assert ends[0] == ends[1]


def test_a_run_goes_on_where_it_stopped():
    m = build(["r.y cmp.u", "c.y cmp.ref", "cmp.y late.u"], r=Ramp(1.0, duration=10.0),
              c=Constant(0.5), cmp=Comparator(), late=OnOffDelay(on_delay=2.0))
    for stop in (6.0, 12.0):             # the timer runs across the pause
        m.run(stop_time=stop, dt_start=0.1, strategy="fixed", dt=0.25)
    assert switches(m, "late.y") == pytest.approx([7.0], abs=0.51)


def test_save_points_do_not_smooth_a_switch():
    m = thermostat()
    m.run(stop_time=4.0, dt_start=0.1, dt_max=5.0, strategy=KEN, saveat=0.05)
    assert set(np.unique(m.series("cmp.y"))) == {0.0, 1.0}
    t = np.asarray(m.record["time"])
    assert np.diff(t).max() < 0.051 and np.diff(t).min() > 0.0


def test_blocks_survive_a_round_trip():
    for b in (Comparator(gap=2.0, y_start=True), OnOffDelay(1.0, 2.0), Latch(True),
              Sampler(3.0, 1.0, 5.0), Logic("xor"), Not(), Switch()):
        m = Model()
        m.add_component("b", b)
        spec = to_dict(m)
        again = from_dict(spec)
        assert type(again["b"]) is type(b) and to_dict(again) == spec


# --- the first step after an event ------------------------------------------

class Fast(Model):
    """x' = k (u - x): how fast is only known once ``u`` has jumped."""

    def __init__(self, k):
        self.k = k
        super().__init__()

    def declare_components(self):
        self.add_component("x", DifferentialVariable(1.0))
        self.add_component("u", Variable(1.0))
        self.add_component("k", Parameter(self.k))
        self.add_port("u", RealSignal.as_input(self, self["u"], name="u"))

    def declare_equations(self):
        return [self["der_x"].symbol - self["k"].symbol * (self["u"].symbol - self["x"].symbol)]


@pytest.mark.parametrize("strategy", [KEN, "tr_bdf2"])
@pytest.mark.parametrize("k", [1e-3, 1.0, 1e3])
def test_first_step_follows_the_model(k, strategy):
    m = build(["s.y f.u"], s=Step(1.0, start_time=10.0, offset=1.0), f=Fast(k))
    out = m.run(stop_time=10.0 + 20.0 / k, dt_start=1.0, dt_max=max(1.0, 10.0 / k), strategy=strategy)
    t = np.asarray(m.record["time"])
    after = np.diff(t[t >= 10.0])
    assert 1e-5 / k < after[0] < 1.0 / k      # neither timid nor beyond the change
    assert out["rejections"] <= 6
    x = np.asarray(m.series("f.x"))
    assert x == pytest.approx(np.where(t < 10.0, 1.0, 2.0 - np.exp(-k * (t - 10.0))), abs=5e-3)


def test_a_parameter_changed_between_runs_is_an_event():
    m = build(["c.y f.u"], c=Constant(1.0), f=Fast(100.0))
    m.run(stop_time=10.0, dt_start=1.0, strategy=KEN)
    m["c"]["k"].set_value(5.0)
    out = m.run(stop_time=11.0, dt_start=1.0, strategy=KEN)
    assert m.series("f.x")[-1] == pytest.approx(5.0, abs=1e-3)
    assert out["rejections"] <= 3


def test_derivative_filter_without_gain_does_not_limit_the_step():
    def run(kd):
        m = build(["w.y pid.reference", "lag.y pid.feedback", "pid.y lag.u"],
                  w=Sine(1.0, freq=1e-3, offset=3.0), pid=PID(kp=2.0, ki=0.01, kd=kd, Tf=0.1),
                  lag=FirstOrder(T=50.0))
        i = [v is m["pid"]["x_d"] for v in m.active_vars_references].index(True)
        return m, i, lambda: m._get_var_atols(1e-6)[i]
    m, _, atol = run(0.0)
    assert atol() == math.inf
    m["pid"]["kd"].set_value(1.0)             # (also during a run)
    assert atol() == 1e-6
    assert run(1.0)[2]() == 1e-6


class Relief(Model):
    """Logic of one's own, as in the README of the control blocks."""

    def declare_components(self):
        self.add_component("p", DifferentialVariable(0.0))
        self.add_component("p_max", Parameter(2.0))
        self.add_component("open", DiscreteParameter(0.0))

    def declare_equations(self):
        # fills at 1 per second, empties with a rate of 3 p once open
        return [self["der_p"].symbol - 1.0 + 3.0 * self["open"].symbol * self["p"].symbol]

    def event_guards(self, read):
        return (read(self["p"]) - self["p_max"].value if self["open"].value < 0.5 else -1.0,)

    def event_update(self, read):
        if any(g > 0 for g in self.event_guards(read)):
            self["open"].set_value(1.0)


def test_logic_of_ones_own():
    m = Relief()
    m.instantiate()
    m.initialise()
    m.run(stop_time=3.0, dt_start=0.1, dt_max=5.0, strategy=KEN)
    assert max(m.series("p")) == pytest.approx(2.0, abs=1e-3)
    assert m.series("p")[-1] == pytest.approx(1 / 3 + (2 - 1 / 3) * math.exp(-3.0), abs=1e-3)
