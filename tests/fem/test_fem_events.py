"""Logic that watches a FEM field and acts on it (`hydrogen.events`)."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hydrogen import Model
from hydrogen.components.control.control_components import Constant, FirstOrder, Step
from hydrogen.components.control.logic import Comparator, Switch
from hydrogen.components.thermofluid.walls import FixedTemperature

from .models import T0, T_COLD
from .test_fem_kencarp import _DrivenSlab

KC = {"name": "kencarp4", "tol_local": 1e-4}
T_ON, T_OFF = T0 + 20.0, T0 + 24.0


class _Thermostat(Model):
    """The hot face is heated while the probe inside the slab is too cold."""

    def declare_components(self):
        self.add_component("slab", _DrivenSlab(n=(10, 2, 2)))
        self.add_component("sink", FixedTemperature(T_set=T_COLD))
        self.add_component("want", Constant(0.5 * (T_ON + T_OFF)))
        self.add_component("cmp", Comparator(gap=T_OFF - T_ON))
        self.add_component("hot", Constant(T0 + 100.0))
        self.add_component("cold", Constant(T0))
        self.add_component("face", Switch())
        self.add_component("lag", FirstOrder(T=500.0, y_start=T0))

    def declare_equations(self):
        c = self.connect
        c(self["slab"].ports["cold_side_0"], self["sink"].ports["heat"])
        c(self["want"].ports["y"], self["cmp"].ports["u"])
        c(self["slab"].ports["T_probe"], self["cmp"].ports["ref"])
        c(self["cmp"].ports["y"], self["face"].ports["control"])
        c(self["hot"].ports["y"], self["face"].ports["u1"])
        c(self["cold"].ports["y"], self["face"].ports["u2"])
        c(self["face"].ports["y"], self["lag"].ports["u"])
        c(self["lag"].ports["y"], self["slab"].ports["T_hot"])
        return []


def run(dt_max, stop=60000.0):
    m = _Thermostat()
    m.instantiate(lambda_cache_dir=False)
    m.initialise()
    out = m.run(stop_time=stop, dt_start=10.0, dt_max=dt_max, strategy=KC)
    t, y = np.asarray(m.record["time"]), np.asarray(m.series("cmp.y"))
    k = np.flatnonzero(np.diff(y)) + 1
    return t[k], y[k], np.asarray(m.series("slab.T_probe"))[k], out


def test_thermostat_on_a_field():
    t, y, T, out = run(5000.0)
    assert len(t) >= 4
    np.testing.assert_allclose(T[1:], np.where(y[1:] > 0.5, T_ON, T_OFF), atol=0.02)
    np.testing.assert_allclose(run(300.0)[0], t, rtol=2e-3)


@pytest.mark.skipif(not os.environ.get("HYDROGEN_FEM_MPI", "1"), reason="no MPI")
def test_every_rank_switches_at_the_same_time():
    code = ("from tests.fem.test_fem_events import run; from mpi4py import MPI; "
            "t = run(5000.0, 20000.0)[0]; c = MPI.COMM_WORLD; a = c.allgather(t.tolist()); "
            "assert all(x == a[0] for x in a) and len(t) > 1; "
            "print('SAME', t.tolist()) if c.rank == 0 else None")
    done = subprocess.run(["mpirun", "-n", "2", sys.executable, "-c", code], text=True,
                          capture_output=True, timeout=300,
                          cwd=Path(__file__).resolve().parents[2])
    line = [s for s in done.stdout.splitlines() if s.startswith("SAME")]
    assert done.returncode == 0 and line, done.stderr[-2000:]
    np.testing.assert_allclose(eval(line[0][5:]), run(5000.0, 20000.0)[0], rtol=1e-4)
