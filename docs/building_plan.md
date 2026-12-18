# Building component: plan

Status: phases B1 and B3 done (2026-12-17), B2 (3-D view) put off; results in section 9.

This is the **simple building**: one zone in a box. A second model, with floor plans, rooms of their own
temperature and an editor, comes later; its plan is in [building_rooms_plan.md](building_rooms_plan.md).
It will reuse the weather, sun, walls and windows made here.

## 1. What it has to do

| Wish | Answer in this plan |
|---|---|
| Hook up to weather data | one `weather` wire from any weather component (section 3) |
| See it in 3-D, turned towards the sun | 3-D view with compass, sun, shadows and surface colours (section 8) |
| Ambient temperature as an output | `T_out` (outdoor air) and `T_room` (room air); both, as "ambient" can mean either |
| Sun on its walls | beam, sky and ground-reflected light per surface, with shade (section 4) |
| Internal thermal dynamics | heat conduction through layered walls, internal mass, room air (section 5) |
| Optional air intake and outlet | `supply` and `extract` fluid ports, for a fan, heat recovery or `SandBattery` (section 6) |
| Hot water demand | draw-off profiles, as heat, as flow or as real water ports (section 7) |
| Energy requirements | heating, cooling, hot water and electricity: power now and energy so far (section 7) |
| All sorts of settings | three levels of input over the same equations (section 2) |

## 2. The model in one picture

`Building` is a composite like `SandBattery`: it assembles smaller parts, which can also
be used alone.

```
weather ──► sun on each surface ──► walls, roof, floor (layers, n nodes each)
   │                                     │ convection       │ radiation
   │        windows ── sun let in ──►  room air ◄──────► radiant node ◄── internal mass
   │                                  ▲   ▲   ▲
   └── infiltration ──────────────────┘   │   └── people, appliances, ideal heater
                        supply / extract ─┘         heat ports (radiators, floor heating)
```

Three levels of input. Each fills in the values of the next, and any value can be overridden:

1. **Quick**: floor area, storeys, age or standard of the house, direction it faces.
2. **Shape and U-values**: length, width, height, roof, share of windows per side, U-value and
   heaviness of each kind of surface, airtightness.
3. **Surfaces**: a list of `Surface(name, area, tilt, azimuth, layers, boundary)` and
   `Window(...)`, like `ProbePoint` and `WallLayer` now. For anything that is not a box.

`boundary` of a surface is `outside`, `ground`, `adiabatic` (a neighbour with the same
temperature) or `port`, which gives a `ThermalPort_TQ` on its outer face. A cellar, a
glasshouse or a FEM block can be attached there.

### Why this model

| Model | Used by | For us |
|---|---|---|
| 5R1C, ISO 13790 | RC_BuildingSimulator, EUReCA `1C` | one capacity only; the standard was replaced by ISO 52016-1 |
| 1 to 4 lumped elements, VDI 6007 | Modelica Buildings, AixLib, EUReCA `2C`; TEASER makes parameters for it | good, but walls facing different ways are lumped, so no temperature per wall to show in 3-D |
| **Every surface by itself, few nodes** | ISO 52016-1 (up to 5 nodes per element), pyBuildingEnergy | **chosen** |
| Full conduction, view factors, air flow network | EnergyPlus, Modelica Buildings `Detailed` | more input than most users have |

The chosen one gives a temperature and a heat flow for each wall, and its inputs are
those people have. ISO 52016-1 spreads the mass by a class (inside, outside, even). We
instead place the nodes in the real layers when layers are given, and use classes only when just a
U-value is. We follow its structure and do not claim to implement the standard.

Rough size: 6 surfaces and internal mass at 5 nodes each have about 35 thermal states, small next
to the field of a sand battery.

## 3. Weather: one wire

A building needs about ten signals. Wired one by one that is unusable, so:

* **`WeatherPort`** (kind `weather`): `T, p, RH, wind, G, G_diffuse, G_sun, G_space, sun_x, sun_y, sun_z,
  T_sky, T_ground` (the sun as a unit vector: east, north, up). No flow channels, so one weather
  component can feed many buildings (`allow_fanout`). Modelica Buildings has the same idea
  as its weather bus.
* `WeatherOpenMeteo` and `WeatherNASAPower` get this port **in addition** to their present ones,
  so saved projects stay valid.
* The **sun's position comes from the weather component**, calculated from its place and
  `start`. The building has no place or date of its own, so the two cannot disagree.
* New sources: `WeatherFile` (EPW, needed for the validation cases and for typical years) and
  `WeatherFromSignals` (wire anything in, e.g. a `CsvTable` of measurements; moved to B3).
* Sky temperature: from long-wave radiation where the service has it (NASA POWER does);
  otherwise estimated from air temperature, humidity and clouds. Open-Meteo, as we
  use it, has no long-wave signal.
* Ground temperature: a yearly sine wave fitted to the air temperature.

Directions as in the photovoltaics components: 0 south, -90 east, 90 west.

Code this touches: `nets.py` (`SIGNAL_KINDS`: one driver, many readers) and `ui/style.py`
(a colour for the wire).

## 4. Sun on the surfaces

For a surface with tilt β and angle of incidence θ:

```
G_surface = G_beam · max(cos θ, 0) · f_sun                        direct
          + G_diffuse · [A·R_b·f_sun + (1 − A)·(1 + cos β)/2]     sky (Hay-Davies)
          + albedo · G · (1 − cos β)/2                            from the ground
```

with `A = G_beam / G_extraterrestrial`, `R_b = cos θ / cos(zenith)`, limited near the horizon, where it
would grow without bound. This is the Hay-Davies model as in pvlib. Perez is an option for later.

* **Walls** absorb the share `absorptance` and reflect the rest. They also exchange
  long-wave radiation with sky and ground.
* **Windows** let in `g(θ) · G`. The light goes to floor, walls and internal mass by fixed
  shares, a small part straight to the air. Blinds: fixed, or a signal port `blinds` (0..1).
* **Shade** `f_sun`: the sunlit share of each surface depends on the sun's position only. It
  is calculated once, on a grid of sun positions, by casting rays against the building itself,
  overhangs and `obstacles` (boxes: neighbours, trees). The run reads the table.

The sun's direction is an `Input` of the weather component, a known function of time, and comes
over the weather wire. It adds no unknowns and the step-size look-ahead sees it.

## 5. Heat inside

* **Wall**: finite volumes through the layers, surface nodes included; `n_nodes` default 5.
  Outside: wind-dependent convection, absorbed sun, long-wave exchange.
  Inside: convection to the air and radiation to one common radiant node.
* **Internal mass**: partition walls, ceilings and furniture, as a wall with the room on both sides.
* **Room air**: `C dT/dt` = convection + gains + air streams. `C` includes furniture that
  follows the air quickly, through a factor.
* **Ground floor**: the floor with a layer of soil, then `T_ground`. The steady loss is that of ISO 13370.
* **Gains**: people, appliances and light by a daily schedule, weekdays and weekends, or by signal port.

## 6. Air

The room's air is a medium of the project, so the ports match `SandBattery`, valves and pipes.

* `n_supply`, `n_extract` (default 0): each adds a `FluidPort_phm`. Leaving air has the
  room's enthalpy, arriving air brings its own.
* **Pressure**: the walls leak, `m_leak = C · Δp^n`, with `C` from the blower-door value
  `n50`, smoothed at zero. This one relation fixes the room pressure for anything attached: a fan
  that imposes a flow, a pressure source, only one of the two ports, or nothing. No fast
  pressure state is needed.
* **Infiltration** by wind and temperature difference (Sherman-Grimsrud) comes on top. Simple
  option: a fixed air change rate.
* Supply and extract are directional, like those of `Splitter`. If the flow reverses, the
  energy balance of the room stays right, but the pipe attached sees the wrong
  temperature. (Planned: the run warns about it. Not made yet.)

Ways to attach a sand battery, each to become an example:

1. **Room loop**: `extract` → fan → battery → `supply`.
2. **Fresh air**: outdoors → fan → battery → `supply`; the surplus leaves by leaks or `extract`.
3. **Through a heat exchanger** to water, for radiators and hot water.

Air from the battery can have several hundred °C. Ways 1 and 2 therefore need a **mixing bypass** with a
controller on the supply temperature. The tutorial mixes with a constant flow of room air instead, which is
simpler and enough there. Not made yet: a warning above `T_supply_max` (60 °C).

With `ambient_signal`, `SandBattery.T_ambient` is a signal port, for a battery in the cellar
or outdoors, wired to `T_room` or `T_out`. Its loss
`Q_loss` can then be wired back to the building as a gain.

**Heat ports**: `n_heat` `ThermalPort_TQ`s with a share of radiation each, for
radiators, floor heating or heat from equipment.

## 7. Demand for energy

**Heating and cooling.** `ideal_heating` and `ideal_cooling`: equipment that holds a set
temperature (schedule or signal) up to a maximum power. Alone, this gives the building's demand. With a real
source attached, it gives what is **still missing**, so the benefit of a sand battery is the
difference of two runs. Either can be switched off, and the temperature then floats.

**Hot water**: a component `HotWaterDemand`, inside the building and also in the catalogue by itself.

* Amount: people × litres per person and day at a reference temperature. Planning values found: 40 to
  45 l per person and day, heated from 10 to 60 °C. Cold water temperature varies over the year.
* Pattern: `even`, `hourly profile`, `EU tapping profile` (S, M, L, XL), `random draw-offs` (method of
  DHWcalc/OpenDHW, with a seed, so runs repeat exactly), or a CSV.
* Draw-offs last minutes. They are given to the solver as known points in time, so that
  long steps do not skip them. Each profile must deliver its daily litres exactly; a test checks it.
* Outputs `Q_dhw` [W] and `m_dhw` [kg/s]. With `water_ports`, real `cold` and `hot` ports draw water from a
  tank model; water colder than needed then shows as unmet demand.

**Electricity**: `P_el` of appliances, fans and the ideal equipment through a COP, to wire against photovoltaics.

**Outputs**: `T_room`, `T_operative`, `T_out`, `Q_heat`, `Q_cool`, `Q_solar`, `Q_loss`, `Q_ventilation`,
`Q_dhw`, `P_el`, the energies `E_heat`, `E_cool`, `E_dhw`, `E_el`, and hours too warm or too
cold. Energy also per m² of floor and per year, as in energy certificates.

## 8. 3-D view

The present view (`ui/field_view.py`) draws FEM blocks only: its data comes from dolfinx recorders on
the host. A building needs no recorder. Its shape is known from the parameters, and the value of a
surface is an ordinary recorded variable.

* A component may offer `scene()`: polygons, each with a name and the variables that can colour it
  (temperature outside / inside, sunlight, heat flow). It works **before a run** too, like *Show mesh*.
* The view becomes able to show such a scene beside FEM meshes, with the same time slider,
  camera and colours.
* Extra for buildings: compass, ground, sun with its path over the day, shadows, obstacles, windows
  in their places, and the names and values of the surface under the mouse.
* Turning `azimuth` in the properties turns the house in the view at once.

The view needs PyVista, which is in the pixi environment but not in `requirements.txt`. The model
itself runs without it and without FEM.

## 9. How we know it is right

1. **By hand**: steady loss equals ΣUA·ΔT; a wall against the analytical response to a sine and a
   step; more nodes converge.
2. **Energy balance** closes over any run, with every port in use.
3. **Sun**: position and tilted irradiance against pvlib (tests only, not a dependency), and
   against `PhotovoltaicsPVGIS` for the same place and tilt.
4. **ASHRAE 140 (BESTEST)**: the usual test of building programs. Yearly limits, as
   listed in the Modelica Buildings user's guide, to be compared with the standard before use:

   | Case | Heating [MWh] | Cooling [MWh] |
   |---|---|---|
   | 600 light | 3.75 – 4.98 | 5.00 – 6.83 |
   | 640 light, night setback | 1.58 – 3.76 | 4.44 – 6.86 |
   | 900 heavy | 1.04 – 2.28 | 2.35 – 2.60 |
   | 940 heavy, night setback | 0.22 – 1.91 | 2.24 – 3.14 |

   and the free-running cases 600FF and 900FF against the published spread. pyBuildingEnergy reports
   that its ISO 52016-1 method passes this test, so this kind of model can.
5. **Coupled**: building with a pipe network, with a tank, and with a sand battery, valve closed and open.

**Results of B1** (2026-12-17, `tests/test_building.py`, `benchmarks/bench_building_ashrae140.py`)

* By hand: steady loss within 5 % of ΣUA·ΔT (the air films differ); walls within 5 % of
  the exact daily wave with 5 nodes, 1 % with 10. In a 60-day run of the ASHRAE rooms, 10 or 20 nodes
  instead of 5 change the energy by less than 0.2 %, where there is energy to speak of.
* Energy balance closes to 0.1 % of the largest heat flow.
* Sun: position within 0.04° of the NREL SPA example. Direct sunlight on a 35° slope in Brno, 2020, is within
  0.1 % of PVGIS for the year, when started from its direct sunlight at right angles. (Its diffuse part
  was not compared.)
* Glass: from Fresnel's equations. At steep angles it lets in up to 0.045 more than the two-pane table
  of ASHRAE 140, which mixes the polarisations between the panes.
* ASHRAE 140: **all limits are met** (10 of 10; Denver TMY3, inputs of addendum a to 140-2017).

  | Case | Heating [MWh], mean of the programs | Cooling [MWh], mean of the programs |
  |---|---|---|
  | 600 | 4.83, 4.21 | 5.80, 5.86 |
  | 640 | 3.04, 2.61 | 5.56, 5.64 |
  | 900 | 2.09, 1.63 | 2.41, 2.47 |
  | 940 | 1.39, 1.11 | 2.31, 2.40 |

  600FF floats between -13.0 and 65.7 °C (limits -13.8 to -9.9 and 62.4 to 68.4). The free-floating rooms are
  0.7 K colder in the mean than the programs say, and heating is 15 to 29 % above their mean: inside the limits, but always on the
  same side. Not explained yet; the first thing to look at is the outer air film, 4 + 4·wind for
  every surface, where the standard has a mean of 8 W/(m²K) for smooth glass.
  The first run missed two limits (900 cooling 2.82, 600FF 68.5 °C) because the script gave the window wrongly: the standard's
  U = 2.10 belongs to its own weak air films and is 2.72 with those of ISO 6946. The script also takes the standard's table for glass at a slant.
* Speed, Brno 2020, default house: a year takes about 50 s with `tr_bdf2` (11 000 steps) and 37 s with `kencarp4`.
  Their yearly heating agrees within 0.1 %.

**Results of B3** (2026-12-17, `tests/test_building_ports.py`, `tests/fem/test_building_battery.py`)

* Check 5 passes: two ducts, a pressure vessel and a sand battery, each shut for hours and then open in one run. The
  building's balance closes to 0.5 % of the largest flow.
* Fresh air through ports costs the same as the number `ventilation`, within 1 %.
* Tutorial, four sunny days at 0 °C: the battery lowers the electric heating from 101 to 54 kWh;
  energy balance within 0.4 %; 4.5 minutes in the UI.
* Found on the way and corrected, all older than B3: the readings of sensors that nothing is wired to
  could be wrong with a tabulated medium (552 instead of 500 K); a failed CoolProp call spoiled the next good one;
  in the UI, a newly placed building had walls of 10 cm brick whatever its U-values said.
* **Still weak**: pipes that store gas cannot start when their `p_init` is more than about 500 Pa from the
  pressure at their ends. That is so with a plain outlet, too. Finding these pressures at the
  start by itself would remove a trap for every user of real weather.

Speed: a year of a single building is the normal use, so its run time is measured in B1 and
decides how much detail is the default.

## 10. Order of work

| Phase | Content | Done when |
|---|---|---|
| **B1 Core** | `WeatherPort`, sun position, `WeatherFile` (EPW); box-shaped building, one zone, walls, windows, infiltration, gains, ideal heating and cooling | checks 1 to 4 pass; a year's run time is known |
| **B2 3-D view** | `scene()`, sun, compass, shadows; shade table and obstacles | the house can be seen and turned before and during a run |
| **B3 Air and heat ports** | supply, extract, leakage, heat ports, set points by signal, ambient port of `SandBattery`; tutorial *house + sand battery + photovoltaics* | check 5 passes; tutorial runs from the UI |
| **B4 Hot water and energy** | `HotWaterDemand`, water ports, electricity, yearly figures | daily litres exact; demand report in the tutorial |
| **B5 Presets** | quick input by age and standard, wall library, gable / hip roofs, free surface lists | a house in under ten inputs |
| **B6 Later** | moisture, heat pump, CO₂, import from TEASER | on demand |
| **Rooms model** | [building_rooms_plan.md](building_rooms_plan.md) | after this one |

Moisture is the hardest of B6, because `FluidPort_phm` does not carry it; until then air is dry and
latent loads are not counted.

## 11. Open points

**To decide**

1. Settled: one zone here, rooms in the second model.
2. Settled: one `weather` wire, next to the separate signals.
3. Hot water: heat and flow first, real water ports as an option (proposed)?

**To find out**

* Czech U-values by age of house. The TABULA project has a Czech typology (STU-K), but the table was not
  found in this search. B5 needs it from the TABULA WebTool or its Czech brochure.
* The exact EU tapping profiles (Regulation 814/2013, Annex III, Table 1), to be copied from the
  regulation. A draft to replace it exists.
* The ISO 52016-1 text, for its mass classes and shares of gains: not free. pyBuildingEnergy
  (BSD-3) shows one implementation.
* Licence of EUReCA and of RC_BuildingSimulator, if any code or data of theirs is to be used. Plan: use none.

## 12. Sources

Models and code

* [pyBuildingEnergy](https://github.com/EURAC-EEBgroup/pyBuildingEnergy): ISO 52016-1 hourly, EN 12831-3 hot water, ASHRAE 140 results. BSD-3.
* [Modelica Buildings, ReducedOrder](https://simulationresearch.lbl.gov/modelica/releases/latest/help/Buildings_ThermalZones_ReducedOrder_RC.html): VDI 6007, air ports, split of gains.
* [Modelica Buildings, BESTEST guide](https://simulationresearch.lbl.gov/modelica/releases/latest/help/Buildings_ThermalZones_Detailed_Validation_BESTEST_UsersGuide.html): limits in section 9.
* [TEASER](https://github.com/RWTH-EBC/TEASER): archetype buildings. MIT.
* [EUReCA](https://eureca.readthedocs.io), [RC_BuildingSimulator](https://github.com/architecture-building-systems/RC_BuildingSimulator): simple RC models.
* [dm4bem](https://cghiaus.github.io/dm4bem_book/intro.html): thermal circuits of buildings, step by step.

Sun and air

* [pvlib, Hay-Davies](https://pvlib-python.readthedocs.io/en/stable/reference/generated/pvlib.irradiance.haydavies.html).
* [EnergyPlus, infiltration](https://bigladdersoftware.com/epx/docs/23-2/engineering-reference/infiltration-ventilation.html): Sherman-Grimsrud and others.

Comparison of standards

* [Politecnico di Torino](https://iris.polito.it/retrieve/handle/11583/2808852/344896) and [Politecnico di Milano](https://re.public.polimi.it/retrieve/e0c31c10-71c8-4599-e053-1705fe0aef77/Paper_ISO52016_190826%20Rev.%20LM.pdf): ISO 52016-1 against ISO 13790 and detailed simulation. Only search extracts were read so far.

Hot water and building stock

* [OpenDHW](https://github.com/RWTH-EBC/OpenDHW): random draw-offs after DHWcalc. MIT.
* [HSLU](https://hslu-ige-laes.github.io/lcm/docs/modules/flatHotWater/interpretation): 40 to 45 l per person and day.
* [Regulation (EU) 814/2013](https://eur-lex.europa.eu/eli/reg/2013/814): tapping profiles.
* [TABULA, Czech report](https://episcope.eu/fileadmin/tabula/public/docs/scientific/CZ_TABULA_ScientificReport_STU-K.pdf).
