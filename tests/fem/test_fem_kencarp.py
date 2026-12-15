"""KenCarp4 with FEM blocks: order, 1-D states, jumps, conservation, restart."""
import numpy as np
import pytest

from hydrogen import Model
from hydrogen.components.control.control_components import FirstOrder, Step
from hydrogen.components.thermofluid.walls import FixedTemperature
from hydrogen.fem import load_checkpoint, save_checkpoint

from .models import T0, T_COLD, HeaterRig, Slab, SlabPlant, slab_Q_exact

KC = {"name": "kencarp4", "tol_local": 1e-4}


def _ready(m):
    m.instantiate(lambda_cache_dir=False)
    m.initialise()
    return m


class _DrivenSlab(Slab):
    """The hot face follows a signal."""

    def declare_components(self):
        self.add_input("T_hot", T0, "K")
        self.add_interface_bundle("cold_side", surface="cold", T_init=T0)


class _Driven(Model):
    """Step signal -> first-order lag (a 1-D state; ``lag=None``: none) -> hot
    face; a second lag follows the probe inside the slab."""

    def __init__(self, lag=None, **slab_kw):
        self.lag, self.slab_kw = lag, slab_kw
        super().__init__()

    def declare_components(self):
        self.add_component("slab", _DrivenSlab(**self.slab_kw))
        self.add_component("sink", FixedTemperature(T_set=T_COLD))
        self.add_component("src", Step(height=100.0, start_time=5000.0, offset=T0))
        if self.lag:
            self.add_component("lag", FirstOrder(T=self.lag, y_start=T0))
        self.add_component("sensor", FirstOrder(T=4000.0, y_start=T0))

    def declare_equations(self):
        slab = self["slab"]
        self.connect(slab.ports["cold_side_0"], self["sink"].ports["heat"])
        hot = self["src"].ports["y"]
        if self.lag:
            self.connect(hot, self["lag"].ports["u"])
            hot = self["lag"].ports["y"]
        self.connect(hot, slab.ports["T_hot"])
        self.connect(slab.ports["T_probe"], self["sensor"].ports["u"])
        return []


OUT = ("slab.cold_side_Q_0", "slab.T_probe", "sensor.y")


def _out(m):
    return np.array([m.state_value(n) for n in OUT])


@pytest.mark.parametrize("coupling", ["monolithic", "nested"])
def test_fourth_order_in_fields_and_1d_states(coupling):
    def run(n):
        m = _ready(_Driven(lag=20000.0, n=(10, 1, 1), coupling=coupling))
        m.run(stop_time=30000.0, strategy={"name": "kencarp4", "tol_local": 1e-8},
              dt=100.0, tol=1e-10)
        free = {"name": "kencarp4", "tol_local": 1e9}     # fixed steps
        for _ in range(n):
            m.solve_adaptive_step(60000.0 / n, strategy=free, dt_min=1e-9,
                                  dt_max=60000.0 / n, tol=1e-11)
            m._kencarp.theta = None       # iterate on: the tolerance is off
            m.next_step()
        return _out(m)
    ref = run(64)
    err = [np.abs(run(n) - ref) for n in (4, 8)]
    assert np.all(np.log2(err[0] / err[1]) > 3.6), err


@pytest.mark.parametrize("coupling", ["monolithic", "nested"])
def test_a_boundary_value_that_jumps(coupling):
    """The step signal moves a Dirichlet value at once, in mid-run.  (Not
    "richardson": it crosses the jump, but later stalls on the relative error
    of the sensor's slope, which passes through zero.)"""
    for strategy in ("tr_bdf2", "predictor_corrector"):
        m = _ready(_Driven(n=(40, 1, 1), coupling=coupling))
        m.run(stop_time=45000.0, strategy=strategy, dt=500.0)
        assert m.state_value(OUT[0]) == pytest.approx(slab_Q_exact(40000.0), rel=5e-3)
    m = _ready(_Driven(n=(40, 1, 1), coupling=coupling))
    m.run(stop_time=45000.0, strategy=KC, dt=500.0)
    assert m.state_value(OUT[0]) == pytest.approx(slab_Q_exact(40000.0), rel=2e-3)
    ref = _ready(_Driven(n=(40, 1, 1), coupling=coupling))
    ref.run(stop_time=45000.0, strategy={"name": "kencarp4", "tol_local": 1e-7}, dt=500.0)
    assert _out(m) == pytest.approx(_out(ref), rel=2e-5)
    assert m.kencarp_stats["fallbacks"] <= 2


ADAPTIVE = ["kencarp4", "tr_bdf2", "predictor_corrector"]


@pytest.mark.parametrize("coupling", ["monolithic", "nested"])
@pytest.mark.parametrize("strategy", ADAPTIVE)
def test_parameter_change_between_runs(strategy, coupling):
    """A prescribed temperature changed by hand, long after the start."""
    m = _ready(SlabPlant(n=(40, 1, 1), coupling=coupling))
    m.run(stop_time=1e6, strategy=strategy, dt=500.0)
    m["slab"].components["T_hot"].set_value(500.0)
    m.run(stop_time=1e6 + 40000.0, strategy=strategy, dt=500.0)
    # linear: the old steady state plus the response to 100 K more
    assert m.state_value("cold_side_Q_0") == pytest.approx(
        slab_Q_exact(1e9) + slab_Q_exact(40000.0), rel=5e-3)


@pytest.mark.parametrize("strategy", ADAPTIVE)
def test_parameter_change_during_a_run(strategy):
    m = _ready(SlabPlant(n=(40, 1, 1)))
    changed = None
    for _ in m.iter_run(stop_time=1e6, strategy=strategy, dt=500.0):
        t = m.get_t_value()
        if changed is None and t > 2e5:
            m["slab"].components["T_hot"].set_value(500.0)
            changed = t
        if t >= 1e6 - 1e-6:
            break
    assert changed is not None
    assert m.state_value("cold_side_Q_0") == pytest.approx(
        2.0 * slab_Q_exact(1e9), rel=2e-3)


def test_nonlinear_two_field_heater_agrees_with_tr_bdf2():
    out = {}
    for name, tol in (("kencarp4", 1e-7), ("kencarp4", 1e-4), ("tr_bdf2", 1e-6)):
        m = _ready(HeaterRig())
        m.run(stop_time=600.0, strategy={"name": name, "tol_local": tol}, dt=1.0)
        out[name, tol] = np.array([m.state_value("heater.E"), m.state_value("heater.I")])
    ref = out["kencarp4", 1e-7]
    assert out["kencarp4", 1e-4] == pytest.approx(ref, rel=1e-5)
    assert out["tr_bdf2", 1e-6] == pytest.approx(ref, rel=1e-4)


def test_one_field_jacobian_serves_the_whole_step():
    m = _ready(SlabPlant(n=(40, 1, 1)))
    m["slab"].reset_stats()
    m.run(stop_time=40000.0, strategy=KC, dt=500.0)
    steps = len(m.record["time"]) - 1
    assert m["slab"].stats["jacobians"] <= 1.6 * steps


def test_rejected_steps_leave_no_trace():
    """A first step far too long is cut; the fields must start over cleanly."""
    m = _ready(SlabPlant(n=(40, 1, 1)))
    m.run(stop_time=2000.0, strategy=KC, dt=10.0)
    strict = {"name": "kencarp4", "tol_local": 1e-6}
    _, info = m.solve_adaptive_step(30000.0, strategy=strict, dt_min=1e-6, dt_max=1e9)
    m.next_step()
    assert info["rejections"] > 0
    m.run(stop_time=40000.0, strategy=KC, dt=500.0)
    assert m.state_value("cold_side_Q_0") == pytest.approx(slab_Q_exact(40000.0), rel=2e-3)


def test_continues_from_a_checkpoint(tmp_path):
    m = _ready(HeaterRig())
    m.run(stop_time=100.0, strategy=KC, dt=1.0)
    save_checkpoint(m, tmp_path / "ck")
    m.run(stop_time=200.0, strategy=KC, dt=1.0)
    m2 = HeaterRig()
    m2.instantiate(lambda_cache_dir=False)
    load_checkpoint(m2, tmp_path / "ck")
    m2.run(stop_time=200.0, strategy=KC, dt=1.0)
    assert m2.state_value("heater.E") == pytest.approx(m.state_value("heater.E"), rel=1e-5)
