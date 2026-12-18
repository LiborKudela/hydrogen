"""`Building` against ASHRAE Standard 140 (BESTEST), the usual test of building programs.

One room of 8 x 6 x 2.7 m with 12 m^2 of windows to the south stands in Denver for a year:

  600    light walls, heated to 20 degC and cooled to 27 degC
  640    the same, heated to 10 degC only from 23 to 7 h
  900    heavy walls and floor
  940    heavy, with the night setback
  600FF, 900FF  without heating and cooling: the temperature floats

Inputs: ANSI/ASHRAE Addendum a to Standard 140-2017 (tables 5-2, 5-5, 5-10, 5-13, section 5.2).
Limits and means of the reference programs: as listed in the user's guide of the
Modelica Buildings library, `Buildings.ThermalZones.Detailed.Validation.BESTEST`.

The weather file is not part of hydrogen: Denver International Airport, TMY3 725650, as EPW.
Give its path with ``--epw`` or put it into ``local_results/weather/``.  Without it the
benchmark is skipped.

    python benchmarks/bench_building_ashrae140.py --epw Denver.epw
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks._report import Report  # noqa: E402
from hydrogen import Model  # noqa: E402
from hydrogen.components.building.house import Building, BuildingLayer as L  # noqa: E402
from hydrogen.components.power.weather import WeatherFile  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BEFORE = 14                                  # days run before 1 January

ROOF = [L("roof deck", 0.019, 0.14, 530, 900), L("fiberglass", 0.1118, 0.04, 12, 840),
        L("plasterboard", 0.010, 0.16, 950, 840)]
LIGHT = dict(
    wall_layers=[L("wood siding", 0.009, 0.14, 530, 900), L("fiberglass", 0.066, 0.04, 12, 840),
                 L("plasterboard", 0.012, 0.16, 950, 840)],
    floor_layers=[L("insulation", 1.003, 0.04, 0, 0), L("timber", 0.025, 0.14, 650, 1200)])
HEAVY = dict(
    wall_layers=[L("wood siding", 0.009, 0.14, 530, 900), L("foam", 0.0615, 0.04, 10, 1400),
                 L("concrete block", 0.100, 0.51, 1400, 1000)],
    floor_layers=[L("insulation", 1.007, 0.04, 0, 0), L("concrete slab", 0.080, 1.13, 1400, 1000)])
#: table 5-11 gives the glass 1/5.208 + 2*0.00305 m^2 K/W.  Its U-value of 2.10 belongs to the
#: weak air films of that table; `Building` takes U-values with those of ISO 6946 (0.13, 0.04)
U_WINDOW = 1.0 / (1.0 / 5.208 + 2 * 0.00305 + 0.13 + 0.04)
#: table 5-12: SHGC at 0, 10, ... 90 degrees, and for light from everywhere
SHGC = (0.769, 0.768, 0.766, 0.761, 0.748, 0.718, 0.651, 0.509, 0.267, 0.0)
SHGC_DIFFUSE = 0.670
ROOM = dict(
    length=8.0, width=6.0, storeys=1, storey_height=2.7, azimuth=0.0, roof_layers=ROOF,
    floor_on="outside air", inner_walls=0.0, furniture=0.0,
    windows_front=12.0 / 21.6, windows_right=0.0, windows_back=0.0, windows_left=0.0,
    U_window=U_WINDOW, g_window=0.769, panes=2, frame=0.0,
    wall_absorbs=0.6, roof_absorbs=0.6, emissivity=0.9, albedo=0.2,
    floor_absorbs=0.642, sun_to_air=0.0,
    infiltration="constant", air_change=0.5, ventilation=0.0,
    gains=200.0 / 48.0, gains_profile="constant", gains_radiant=0.6,
    T_heat=293.15, T_cool=300.15, clock="00:00")
SETBACK = dict(T_heat_night=283.15, night="23:00-07:00")
FREE = dict(T_heat=None, T_cool=None)
CASES = {"600": LIGHT, "640": LIGHT | SETBACK, "900": HEAVY, "940": HEAVY | SETBACK,
         "600FF": LIGHT | FREE, "900FF": HEAVY | FREE}
#: MWh a year: heating (low, high, mean), cooling
ENERGY = {"600": ((3.75, 4.98, 4.213), (5.00, 6.83, 5.856)),
          "640": ((1.58, 3.76, 2.612), (4.44, 6.86, 5.636)),
          "900": ((1.04, 2.28, 1.626), (2.35, 2.60, 2.467)),
          "940": ((0.22, 1.91, 1.109), (2.24, 3.14, 2.401))}
#: degC: (low, high) or the mean of the reference programs
FLOATING = {"600FF": {"min": (-13.8, -9.9), "max": (62.4, 68.4), "mean": 25.2},
            "900FF": {"min": 1.3, "max": 44.6, "mean": 25.2}}


class TestRoom(Building):
    """With the set points of case 640 (down at once, up within an hour) and the glass of the
    standard at a slant."""

    _catalog_abstract = True
    _RAMPS = (60.0, 3600.0)

    def _glass(self):
        x = np.cos(np.radians(np.arange(0, 91, 10)))
        share, powers = np.array(SHGC) / SHGC[0], np.arange(1, 7)
        A = x[:, None] ** powers
        c, *_ = np.linalg.lstsq(A[:, :-1] - A[:, -1:], share - A[:, -1], rcond=None)
        c = np.append(c, 1.0 - c.sum())
        assert np.abs(A @ c - share).max() < 0.01
        return c, SHGC_DIFFUSE / SHGC[0]


def solve(case, epw, days, tol, n_nodes=5):
    class System(Model):
        def declare_components(self):
            self.add_component("w", WeatherFile(epw, "2020-12-18 00:00"))
            self.add_component("b", TestRoom(**{**ROOM, **CASES[case], "n_nodes": n_nodes}))

        def declare_equations(self):
            self.connect(self["w"].ports["weather"], self["b"].ports["weather"])
            return []

    with contextlib.redirect_stdout(io.StringIO()):
        m = System()
        m.instantiate()
        m.initialise()
        begin = time.perf_counter()
        m.run(stop_time=86400.0 * (BEFORE + days), dt_start=60.0, dt_max=3600.0,
              strategy={"name": "tr_bdf2", "tol_local": tol})
        wall = time.perf_counter() - begin
    t = np.array(m.record["time"], float)
    get = lambda name: np.array(m.series(f"b.{name}"), float)
    from_new_year = lambda E: (E[-1] - np.interp(86400.0 * BEFORE, t, E)) / 3.6e9
    year = t >= 86400.0 * BEFORE
    T = get("T_room") - 273.15
    sun = np.trapezoid(get("wall_front.G")[year], t[year]) / 3.6e6
    return dict(case=case, heat=from_new_year(get("E_heat")), cool=from_new_year(get("E_cool")),
                low=T[year].min(), high=T[year].max(),
                mean=np.trapezoid(T[year], t[year]) / np.ptp(t[year]),
                P_heat=get("Q_heat")[year].max() / 1e3, P_cool=get("Q_cool")[year].max() / 1e3,
                south=sun, steps=len(t), wall=wall)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--epw", help="weather file of Denver Intl AP 725650 TMY3")
    ap.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    ap.add_argument("--days", type=float, default=365.0, help="less than a year: no checks")
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--nodes", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args(argv)
    epw = a.epw or next((str(f) for f in sorted((ROOT / "local_results/weather").glob(
        "*725650*.epw"))), None)
    with Report("bench_building_ashrae140", "Building against ASHRAE 140",
                purpose="Heating, cooling and free-floating temperatures of the test room in "
                        "Denver against the spread of the reference programs.",
                config=vars(a)) as rep:
        if epw is None:
            rep.skip("no weather file (Denver Intl AP 725650 TMY3, EPW): see --epw")
            print("skipped: no weather file, see --epw")
            return
        with ProcessPoolExecutor(a.jobs) as pool:
            rows = list(pool.map(solve, a.cases, *([x] * len(a.cases) for x in
                                                   (epw, a.days, a.tol, a.nodes))))
        for r in rows:
            print("{case:6} heat {heat:6.3f} MWh  cool {cool:6.3f} MWh  T {low:6.1f} {mean:6.1f} "
                  "{high:6.1f} degC  peaks {P_heat:5.2f} {P_cool:5.2f} kW  sun on the south wall "
                  "{south:.0f} kWh/m2  {steps} steps  {wall:.0f} s".format(**r))
        rep.table("Results", rows, columns=[
            ("case", "Case", "{}"), ("heat", "Heating [MWh]", "{:.3f}"),
            ("cool", "Cooling [MWh]", "{:.3f}"), ("low", "T min [degC]", "{:.1f}"),
            ("mean", "T mean [degC]", "{:.1f}"), ("high", "T max [degC]", "{:.1f}"),
            ("P_heat", "Peak heating [kW]", "{:.2f}"), ("P_cool", "Peak cooling [kW]", "{:.2f}"),
            ("south", "Sun, south wall [kWh/m2]", "{:.0f}"), ("steps", "Steps", "{}"),
            ("wall", "Run time [s]", "{:.0f}")])
        if a.days < 365:
            return
        bad = []
        for r in rows:
            case = r["case"]
            if case in ENERGY:
                limits = {k: lim for k, lim in zip(("heat", "cool"), ENERGY[case])}
                unit = "MWh"
            else:
                limits = {"low": FLOATING[case]["min"], "high": FLOATING[case]["max"],
                          "mean": FLOATING[case]["mean"]}
                unit = "degC"
            for k, lim in limits.items():
                if isinstance(lim, tuple):
                    ok = lim[0] <= r[k] <= lim[1]
                    text = f"{r[k]:.2f} {unit}, limits {lim[0]:g} to {lim[1]:g}"
                    if len(lim) == 3:
                        text += f", mean of the programs {lim[2]:g}"
                    rep.check(f"{case} {k}", bool(ok), text)
                    print(f"{'ok ' if ok else 'OUT'} {case} {k}: {text}")
                    if not ok:
                        bad.append(f"{case} {k}")
                else:                        # no limits known: shown, not judged
                    print(f"    {case} {k}: {r[k]:.2f} {unit}, mean of the programs {lim:g}")
    if bad:
        sys.exit("outside the limits: " + ", ".join(bad))


if __name__ == "__main__":
    main()
