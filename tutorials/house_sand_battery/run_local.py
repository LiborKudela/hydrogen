"""The house of ``house_sand_battery.json`` without the UI.

Reads the same project file, runs it, prints what the battery saved, and checks the energy
balance of the battery together with the room.  For comparison it adds ``house_without``, the same
house without air ports and battery.

    python tutorials/house_sand_battery/run_local.py            (pixi environment)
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
from tutorials.sand_battery.run_local import system_spec  # noqa: E402

PROJECT = Path(__file__).with_name("house_sand_battery.json")


def main():
    project = json.loads(PROJECT.read_text())
    sim = project["sim_options"]["simulate"]
    spec = system_spec(project)
    house = spec["components"]["house"]
    ports = ("n_supply", "n_extract", "gain_signal")
    spec["components"]["house_without"] = {"type": house["type"], "params": {
        k: v for k, v in house["params"].items() if k not in ports}}
    spec["connections"].append({"from": "weather.weather", "to": "house_without.weather"})
    model = hd.from_dict(spec)

    t0 = time.perf_counter()
    model.instantiate(aditional_modules=model["battery"].medium.modules,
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
        return np.asarray(model.series(name))

    def energy(name):
        """Time integral of a power [kWh]."""
        q = series(name)
        return float(np.sum(0.5 * (q[1:] + q[:-1]) * np.diff(t))) / 3.6e6

    put_in, loss = energy("battery.P_heat"), energy("battery.Q_loss")
    gas, fan = energy("battery.Q_gas"), energy("fan.P_el")
    stored = (series("battery.E_stored")[-1] - series("battery.E_stored")[0]) / 3.6e6
    brought = energy("house.Q_supply")
    error = abs(put_in - stored - loss - (brought - fan)) / put_in
    with_, without = (series(f"{h}.E_heat")[-1] / 3.6e6 for h in ("house", "house_without"))
    if model["battery"]["solid"].comm.rank != 0:
        return
    print(f"{len(t) - 1} steps; build {t1 - t0:.1f} s, run {t2 - t1:.1f} s")
    print(f"sun, offered                {energy('pv.P'):7.1f} kWh")
    print(f"into the battery            {put_in:7.1f} kWh")
    print(f"from it, by air             {gas:7.1f} kWh")
    print(f"from it, through its wall   {loss:7.1f} kWh")
    print(f"left in it                  {stored:7.1f} kWh")
    print(f"electricity of the fans     {fan:7.2f} kWh")
    print(f"heating, with the battery   {with_:7.1f} kWh")
    print(f"heating, without            {without:7.1f} kWh")
    for h in ("house", "house_without"):
        T = series(f"{h}.T_room") - 273.15
        print(f"{h:14s} room {T.min():5.1f} to {T.max():5.1f} °C")
    T, share = series("intake_sensor.y") - 273.15, series("valve_control.y")
    print(f"air into the room           {T.min():7.1f} to {T.max():.1f} °C")
    print(f"opening of the valve        {share.min():7.3f} to {share.max():.3f}")
    print(f"energy balance error {100 * error:.2f} % (trapezoid through the steps)")
    assert error < 0.02, f"the energy balance is off by {100 * error:.2f} %"


if __name__ == "__main__":
    main()
