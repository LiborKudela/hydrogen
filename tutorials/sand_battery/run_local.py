"""The sand battery of ``sand_battery.json`` without the UI.

Reads the same project file, runs it, and checks the energy balance: what the
heater put in must be in the sand, in the air, or lost through the insulation.

    python tutorials/sand_battery/run_local.py            (pixi environment)
    mpirun -n 4 python tutorials/sand_battery/run_local.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hydrogen as hd  # noqa: E402

PROJECT = Path(__file__).with_name("sand_battery.json")


def system_spec(project: dict) -> dict:
    """The model of a UI project, as `hydrogen.from_dict` takes it."""
    from hydrogen.serialization import SCHEMA_VERSION
    components = {}
    for node in project["canvas"]["nodes"]:
        spec = {"type": node["type"], "params": node["params"]}
        if node.get("medium"):
            spec["medium"] = node["medium"]
        components[node["comp_id"]] = spec
    return {"hydrogen_version": hd.__version__, "schema_version": SCHEMA_VERSION,
            "media": project["media"], "components": components,
            "connections": project["canvas"]["connections"]}


def main():
    project = json.loads(PROJECT.read_text())
    sim = project["sim_options"]["simulate"]
    model = hd.from_dict(system_spec(project))
    battery = model["battery"]

    t0 = time.perf_counter()
    model.instantiate(aditional_modules=battery.medium.modules,
                      max_remove_trival_passes=5)
    model.initialise()
    t1 = time.perf_counter()
    model.run(stop_time=sim["stop_time"], dt=sim["dt_start"], dt_start=sim["dt_start"],
              dt_max=sim["dt_max"],
              strategy={"name": sim["strategy"], "tol_local": sim["tol_local"],
                        "atol": sim["atol"]})
    t2 = time.perf_counter()

    t = np.asarray(model.record["time"])

    def series(name):
        return np.asarray(model.series(f"battery.{name}"))

    def energy(name):
        """Time integral of a power [kWh]."""
        q = series(name)
        return float(np.sum(0.5 * (q[1:] + q[:-1]) * np.diff(t))) / 3.6e6

    put_in, gas, loss = energy("P_heat"), energy("Q_gas"), energy("Q_loss")
    stored = (series("E_stored")[-1] - series("E_stored")[0]) / 3.6e6
    error = abs(put_in - gas - loss - stored) / put_in
    if battery["solid"].comm.rank == 0:
        print(f"{len(t) - 1} steps; build {t1 - t0:.1f} s, run {t2 - t1:.1f} s")
        print(f"electric heat in   {put_in:7.2f} kWh")
        print(f"into the air       {gas:7.2f} kWh")
        print(f"lost to outside    {loss:7.2f} kWh")
        print(f"left in the store  {stored:7.2f} kWh")
        print(f"sand, mean         {series('T_sand')[-1] - 273.15:7.1f} °C "
              f"(highest {series('T_sand').max() - 273.15:.1f})")
        print(f"air at the outlet  {series('T_out')[-1] - 273.15:7.1f} °C")
        print(f"energy balance error {100 * error:.2f} % (trapezoid through the steps)")
    assert error < 0.01, f"the energy balance is off by {100 * error:.2f} %"


if __name__ == "__main__":
    main()
