"""Pipe friction down to zero flow: laminar, hence linear in the flow, so a
liquid-filled pipe behind a shut valve has a well-determined flow."""
import math

import numpy as np
import pytest

from hydrogen import CoolPropMedium, Model
from hydrogen.components.control.control_components import Ramp
from hydrogen.components.thermofluid.assemblies import Valve
from hydrogen.components.thermofluid.flow import (
    PressureOutlet, PressureSource, SegmentedChannel, StraightPipe)

WATER = CoolPropMedium("Water")
D, L, T = 0.02, 20.0, 293.15


class _Line(Model):
    """Water from 3 bar through a pipe and a valve, which opens from fully
    shut at 50 s, to 2 bar."""

    def __init__(self, level):
        self.level = level
        super().__init__()

    def declare_components(self):
        self.add_component("src", PressureSource(WATER, p_source=3e5, T_source=T, A=1e-2))
        self.add_component("pipe", SegmentedChannel(
            WATER, D=D, L=L, epsilon=1e-5, z_in=0.0, z_out=0.0, N=8,
            dynamic=self.level, p_init=3e5))
        self.add_component("valve", Valve(WATER, D=D, Kv=3.0, flow_law="liquid", p_init=3e5))
        self.add_component("out", PressureOutlet(WATER, p_ambient=2e5, T_ambient=T))
        self.add_component("sig", Ramp(1.0, duration=2.0, start_time=50.0))

    def declare_equations(self):
        c = self.connect
        c(self["src"].ports["outlet"], self["pipe"].ports["inlet"])
        c(self["pipe"].ports["outlet"], self["valve"].ports["inlet"])
        c(self["valve"].ports["outlet"], self["out"].ports["inlet"])
        c(self["sig"].ports["y"], self["valve"].ports["opening"])
        return []


@pytest.mark.parametrize("dt_max", [10.0, 40.0])
@pytest.mark.parametrize("strategy", ["kencarp4", "tr_bdf2"])
@pytest.mark.parametrize("level", ["advective", "compressible"])
def test_shut_water_valve_opens(level, strategy, dt_max):
    m = _Line(level)
    m.instantiate(max_remove_trival_passes=5, aditional_modules=WATER.modules)
    m.initialise()
    out = m.run(stop_time=200.0, dt_start=1.0, dt_max=dt_max, max_iter=50, max_steps=500,
                strategy={"name": strategy, "tol_local": 1e-3, "atol": 1.0})
    assert out["stop_reason"] == "stop_time" and out["rejections"] <= 10
    t, flow = m.record_time(), m.series("pipe.M_8")
    assert np.abs(flow[t < 49.9]).max() < 1e-8
    assert flow[-1] == pytest.approx(0.6153, rel=1e-3)


@pytest.mark.parametrize("dp", [1e-6, 1e-3, 1.0])
@pytest.mark.parametrize("cls", ["static", "straight"])
def test_creeping_flow_follows_hagen_poiseuille(cls, dp):
    class Pipe(Model):
        def declare_components(self):
            A = math.pi * D ** 2 / 4
            self.add_component("src", PressureSource(WATER, p_source=2e5 + dp, T_source=T, A=A))
            self.add_component("pipe", SegmentedChannel(
                WATER, D=D, L=L, epsilon=0.0, z_in=0.0, z_out=0.0, N=1) if cls == "static"
                else StraightPipe(WATER, D=D, L=L, epsilon=0.0, z_in=0.0, z_out=0.0))
            self.add_component("out", PressureOutlet(WATER, p_ambient=2e5, T_ambient=T))

        def declare_equations(self):
            self.connect(self["src"].ports["outlet"], self["pipe"].ports["inlet"])
            self.connect(self["pipe"].ports["outlet"], self["out"].ports["inlet"])
            return []

    m = Pipe()
    m.instantiate(aditional_modules=WATER.modules)
    m.initialise()
    w = m.state_value("src.w_out")
    mu = float(WATER.eval_mu_ph(2e5, WATER.eval_h_pT(2e5, T)))
    assert 32.0 * mu * L * w / D ** 2 == pytest.approx(dp, rel=2e-2)
