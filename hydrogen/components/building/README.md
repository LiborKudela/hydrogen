# Building domain

| Component | Module | |
|---|---|---|
| `Building` | `house` | heat demand and indoor temperature of a one-zone building |
| `OutdoorAir` | `air` | outdoor air to draw in and blow out, from the weather |

## `Building`

A box with walls, windows, flat roof and floor around one room of air. Connect its port
`weather` to the port of the same name of a weather component, best `Weather` (each group of
signals from a source of your choice); that wire carries everything, the sun's position
included. One weather component can serve many buildings and photovoltaics, so they all see
the same weather. Leave `albedo` empty to take the ground's albedo from the wire.

```python
class System(Model):
    def declare_components(self):
        self.add_component("weather", Weather(latitude=49.2, longitude=16.6,
                                              start="2020-01-01 00:00"))
        self.add_component("house", Building(length=12, width=9, azimuth=-20, U_wall=0.2))

    def declare_equations(self):
        self.connect(self["weather"].ports["weather"], self["house"].ports["weather"])
        return []
```

All outputs are signals. `T_room` is the air, `T_operative` what people feel. `Q_heat` and
`Q_cool` are what it takes to keep `T_heat` and `T_cool`; leave one empty and that side floats.
`E_heat` and `E_cool` add them up [J].

**Connect heating, ducts and controls** (all optional; they add ports)

| Parameter | Ports | |
|---|---|---|
| `n_supply`, `n_extract` | `supply_0`, ..., `extract_0`, ... | air in and out; need a `medium` |
| `n_heat` | `heat_0`, ... | heat from radiators, vessels, walls; the share `heat_radiant` is radiation |
| `gain_signal` | `Q_gain` | any other heat, as a signal [W] |
| `set_points` = "signals" | `T_set_heat`, `T_set_cool` | set points from a controller |

The ideal heating stays on and adds what is missing: compare `E_heat` of two runs, or of two
buildings in one run, to see what your system saves. Set `T_heat` to nothing to do without it.

* The room's pressure follows from the leaks (`n50`): air blown in and not drawn out leaves through
  them, and the other way round.
* Close ducts to the outside with `OutdoorAir`, not with a source of fixed pressure. At 300 m above sea the air has
  about 98 000 Pa, not 101 325, and the difference would blow hard through the house.
* For the same reason set `p_init` of pipes that store gas (`SandBattery`, dynamic pipes) to
  the outdoor pressure at the start, within about 500 Pa.
* Nothing limits the temperature of the air blown in. Mix hot air with room air (`Splitter`, `ThreeWayValve`).
* Directions are fixed: what flows into the room through an `extract` port counts as room air.

Tutorial: [`tutorials/house_sand_battery/`](../../../tutorials/house_sand_battery/README.md).

**What is calculated**

* Each wall, roof and floor by itself, `n_nodes` temperatures through its layers. Give U-values and
  a mass class, or the layers.
* Sun on each surface by its direction (Hay-Davies), through windows by the angle (Fresnel).
  `azimuth` is where the front faces: 0 south, -90 east, 90 west, 180 north.
* Heat radiation to the sky and among the inner surfaces.
* Leaks driven by wind and temperature from a blower door value `n50` (Sherman-Grimsrud), or a
  constant air change; ventilation with heat recovery.
* Ground below the floor with the steady loss of ISO 13370.
* People and appliances by the hour of a home, the same every day.

**What is not**

Shade of neighbours, overhangs or blinds; moisture; several rooms. See [the plan](../../../docs/building_plan.md).

**Good to know**

* The building has no calendar. `clock` is the local time of day at the start of the run, for
  `night` and the gains. Weather from the online services starts in UTC.
* At the start all masses have `T_init`. Let heavy buildings run two weeks before you count energy.
* The ideal heating holds the air within about 0.1 K of the set point, in hard frost.
