# Power-engineering domain

Building blocks of power systems: sources, storage and plumbing, with the weather
that drives them. They use the connectors of the **thermofluid** and **control**
domains, so a PV system wires straight into a controller or a heater.

| Component | Module | |
|---|---|---|
| `Weather` | `weather` | weather at a place, each group of signals from a source of your choice |
| `Photovoltaics` | `photovoltaics` | photovoltaic power calculated from the weather wire, as PVGIS does |
| `PhotovoltaicsPVGIS` | `photovoltaics` | photovoltaic power at a place, from PVGIS (EU) |
| `PhotovoltaicsOpenMeteo` | `photovoltaics` | the same until yesterday, from Open-Meteo |
| `WeatherOpenMeteo` | `weather` | weather at a place, from Open-Meteo (EU Copernicus data) |
| `WeatherNASAPower` | `weather` | weather at a place, from NASA POWER |
| `WeatherFile` | `weather` | weather from an EPW file on disk |
| `WeatherFromSignals` | `weather` | weather put together from signals, e.g. measurements |
| `SandBattery` | `sand_battery` | heat store with a 3-D field (pixi environment) |
| `ConjugatePipe` | `power_components` | pipe with a metal wall |

## Components

### One weather for everything: `Weather` and `Photovoltaics`

**`Weather`** is the single source of truth about the environment. It takes each group of
signals from a source chosen in its properties:

| Group | Signals | Sources |
|---|---|---|
| sunlight | `G`, `G_diffuse`, `G_beam` | NASA POWER, PVGIS, Open-Meteo, EPW file |
| temperature | `T` | NASA POWER, PVGIS, Open-Meteo, EPW file |
| humidity | `RH` | NASA POWER, Open-Meteo, EPW file |
| pressure | `p` | NASA POWER, Open-Meteo, EPW file |
| wind | `wind` | NASA POWER, PVGIS, Open-Meteo, EPW file |
| sky | sky radiation or `clouds` (for the sky temperature) | NASA POWER, Open-Meteo, EPW file |
| precipitation | `rain`, `snowfall` (mm of water per hour), `snow_depth` | NASA POWER, Open-Meteo, EPW file |
| albedo | `albedo` of the ground | fixed (default 0.2, as PVGIS), from snow depth, NASA POWER |

The default is NASA POWER for all, which is free for any use. PVGIS has the sharpest sunlight
(satellite images, 5 km) but only 2005 to 2023. The options of a source show only when a
group comes from it. The hills around shade the direct light (`shade`), from PVGIS's terrain
map or a horizon of your own, for every reader of the wire alike.

NASA POWER's snow depth comes from a weather model with cells of about 50 km: in Brno in
2020 it keeps snow on the ground for most of January and December, which the town did
not have. So the albedo is fixed by default.

More sources are plugins: a subclass of `_sources.Source`, passed to `_sources.register`
(see the docstring there).

**`Photovoltaics`** takes the port `weather` and has no place or date of its own, so the panels
see the same weather as the buildings. It calculates the power as PVGIS 5.3 does: angle of the
sun to the panels (fixed or any of PVGIS's six kinds of tracking), the sky's light on a tilted
surface (Muneer), the ground's light, reflection off the glass (Martin and Ruiz), cell
temperature (Faiman) and power by technology (Huld), less the losses. Not done: PVGIS's
correction for the colour of the light. With sunlight, temperature and wind from PVGIS, the
yearly energy in Brno in 2020 is within 0.4 % of PVGIS's own for each technology, both
mountings, three orientations and all six kinds of tracking; days differ by 0.1 to 0.3 kWh
for 8 kW. With `snow`, snowfall covers the panels and the snow slides off when they are warm
enough (Marion et al. 2013); PVGIS leaves snow to the losses. `peak_power` and `losses` can be
changed during a run.

### Photovoltaics and weather from one online service each

These components each take everything from one service, with that service's own options.
Kept for older projects and for comparison; in their wire, albedo is 0.2 and there is no snow. All its options are
parameters; hover over a name in the properties window for what it means, and over a
port for what it gives. None of the services needs an account.

| Service | Use | Period |
|---|---|---|
| [PVGIS](https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis_en) | any; name PVGIS (c) European Union | 2005 to 2023 |
| [Open-Meteo](https://open-meteo.com/en/terms) | **non-commercial only**; commercial use needs their paid plan | 1940 until yesterday |
| [NASA POWER](https://power.larc.nasa.gov/) | any; name NASA POWER | 2001 until some months ago (sunlight comes late) |

Hydrogen contains none of this data: every user downloads it and is the one bound by the
terms of the service. The properties window shows them. They may change, so check the links.
Users with a paid plan of Open-Meteo put their key in the environment variable
`HYDROGEN_OPEN_METEO_KEY`; it is never saved in a project. (Written from their
documentation; not tried with a real key.)

Type the place or press *Choose on map…* in the properties: search for a town, then click.
The map needs a network; map and search are from OpenStreetMap.

Simulation time 0 is `start` (UTC). With the same place and `start`, all of them show
the same days.

**`PhotovoltaicsPVGIS`** gives `P` [W] as PVGIS calculates it, and what it is calculated from:
sunlight on the panels `G` with its parts, height of the sun, air temperature, wind. Options:
cell technology, mounting, losses, tracking about one or two axes, tilt and azimuth or their
optimum, shade of the terrain or a horizon of your own, sunlight database.
`peak_power` can be changed during a run and needs no new download.

**`PhotovoltaicsOpenMeteo`** takes sunlight on the tilted or turning panels from the service and
calculates the power itself, with a simple cell temperature (see its docstring). It counts no
shade. For Brno in 2020 the yearly energy is 3 % above PVGIS for fixed panels and within 1 %
for tracking ones. Losses, temperature coefficient and cooling can be changed during a run.

**`WeatherOpenMeteo`** and **`WeatherNASAPower`** both give `T` [K], `p` [Pa], `RH` [0..1],
`wind` [m/s], `G`, `G_diffuse`, `G_beam` [W/m²], `clouds` [0..1] and `rain` [mm/h], so one can
replace the other. `more` adds any other signal of the service by name, each with a port
in SI units, e.g. `wind_gusts_10m, soil_temperature_28_to_100cm`. The two do not agree
exactly: in Brno in 2020 the yearly sunlight on level ground differs by 4 %, the mean
temperature by 0.4 K, the mean wind by a third.

**`WeatherFile`** reads an EPW file, the usual format of typical years, and gives the same signals.
Its year is used for any year. `start` is in the standard time of the place, not UTC.

**`WeatherFromSignals`** makes the same from signals, such as a `CsvTable` of your own measurements.
`signals` names what comes from a port; the rest are parameters. If only the total sunlight `G` is
known, it is split into direct and diffuse light by the correlation of Erbs.

**The port `weather`** of all weather components carries the weather in one wire, for a
[`Building`](../building/README.md) and `Photovoltaics`: the signals above, the sun's position,
the temperature of the sky and that of the ground, albedo, rain and snow. The sky comes from measured long-wave radiation in EPW files, otherwise
it is estimated from temperature, humidity and clouds. The ground is a yearly wave
fitted to the air temperature.

### Data from the internet

They download whole calendar years, the first when the model is built and a further one
if the run goes past New Year. Answers are kept in `local_results/online`, so the next run
works offline. (The year we are in is downloaded anew each day, because it grows.) Between the hourly values the signals are straight lines. There is
no guessing: a time without data stops the run with a message.

### `ConjugatePipe`

A thin specialisation of `thermofluid.Pipe` with a single, non-permeable
`WallLayer`: a fluid `StraightPipe` (built with `heat_port=True`) whose every
segment is wrapped in a `CylindricalWall`, giving the metal wall real thermal
mass and letting the fluid exchange heat with it segment-by-segment. For
multi-layer walls or wall permeation, use `thermofluid.Pipe` directly.

```
fluid:   ===[ segment_0 ]===[ segment_1 ]=== ... ===[ segment_N-1 ]===
               |  wall          |  wall                 |  wall
            port_a           port_a                  port_a
metal:    [ wall_0_0 ]      [ wall_1_0 ]     ...   [ wall_{N-1}_0 ]
            |  port_b          |  port_b              |  port_b
            outer_0           outer_1               outer_N-1
```

Each segment's `wall` thermal port publishes the convective heat rate `q`
(W) and the inner wall-node temperature. The connection to
`CylindricalWall.port_a`:

- closes the segment's `T_wall` to the wall metal temperature (across
  channel `T`), and
- feeds `-q` into the wall node (same-orientation `Q_dot` sum-to-zero),

so energy is conserved across the fluid/metal interface.

#### Outer boundary (`outer=`)

- `"adiabatic"` (default) — `FixedHeatFlow(0)` per segment; the outer
  surface is perfectly insulated, so all heat the fluid gives up is stored in
  the metal. Self-contained and well-posed standalone.
- `"convective"` — `ConvectiveBoundary(h_ext, A_outer, T_ext)` per segment;
  Newton cooling to a far-field at `T_ext` through film coefficient `h_ext`
  over each segment's outer area `2·π·r_out·L_segment`.
- `"expose"` — no internal termination; each outer node is re-exposed as a
  `wall_outer_{i}` `ThermalPort_TQ` for the parent model to wire.

Fluid connectivity is re-exposed as `inlet` / `outlet` `FluidPort_phm`, so a
`ConjugatePipe` is a drop-in replacement for a `StraightPipe` in a fluid
network.

## Physics notes

The conjugate coupling relies on two corrections made to the fluid segment
energy balance (see `components/thermofluid/flow.py`):

1. **Specific heat input.** The wall heat `q` [W] enters the fluid energy
   balance as `q / ṁ` [J/kg], so the fluid gains exactly `q` watts — matching
   the heat the wall loses. (Adding the raw power `q` to a specific enthalpy
   is dimensionally wrong and breaks conservation.)
2. **Per-segment wetted area.** The convective area is the inner surface of
   one segment, `π·D·L_segment`, not the full pipe length.

A direct consequence, checkable at any converged step, is the telescoping
energy balance

```
ṁ · (h_out − h_in)  ≈  Σ_i q_i
```

i.e. the total enthalpy rise of the fluid equals the sum of the per-segment
heat inputs.

### `SandBattery`

A cylinder of sand in insulation, with electric heater rods and vertical gas pipes.

| Port | | |
|---|---|---|
| `inlet`, `outlet` | fluid | gas, shared evenly by all pipes |
| `P_heat` | signal in | total heater power [W] |
| `T_sand`, `T_heater`, `T_out` | signal out | volume means, and mixed gas at the outlet [K] |
| `Q_gas`, `Q_loss`, `E_stored` | signal out | heat to the gas and to the outside [W], stored energy [J] |

Inside: a `Splitter`, one `SegmentedChannel` per pipe, a `MixingJunction`, and the
FEM block `solid` (regions `sand`, `insulation`, `heater`). Each pipe segment
exchanges heat with its own patch of the pipe wall in the mesh, along the sand only:
where the pipes pass the insulation (surface `bore_ends`) their wall is adiabatic. The pipes are of the
`compressible` level: it is the one that stays right when the gas stands still.

* `rod_fins` and `pipe_fins` put metal fins on a sleeve around every rod and pipe
  (region `fins`). Near 2 mm cells they make meshes of many hundred thousand points, so use
  them with `slice_only`.
* `slice_only` solves just the part that repeats around the axis, 1/8 for 4 rods and 8
  pipes, 1/2 for 2 rods and 3 pipes. It is bounded by planes that mirror pipes and rods alike;
  without such a plane it is refused. Every pipe in the slice
  has its own channel and temperatures; its `count` is the number of real pipes it stands
  for (for 8 pipes and 6 rods: 2, 4 and 2). All variables, inside too, are those of the
  whole battery, and the 3-D view draws all of it.
* `probes` adds points whose temperature is recorded as `T_<name>`.
* `ambient_signal` makes `T_ambient` a port, for a battery in a room or outdoors. Wire `Q_loss` to
  `Q_gain` of a `Building` to give the room the losses.
* `p_init` is the pressure of the gas in the pipes at the start. Set it within about 500 Pa of what the battery is
  connected to; a larger difference is a burst that the solver often cannot start with.
* `T_ambient` and `h_ext` can be changed during a run; geometry and mesh
  parameters rebuild the model.
* The mesh is cached by geometry in `local_results/fem_meshes/sand_battery`.
* Running it needs the pixi environment; placing it in the UI and setting its
  parameters does not.

Tutorials: `tutorials/sand_battery/`, and in a house `tutorials/house_sand_battery/`.

## Components that need something before a run

A mesh or a download takes a while, depends on a few parameters only, and can be
kept. Such a component does that work through a cache, and tells the UI about it. The UI
then starts the work in the background as soon as the properties are changed, shows the
progress on the component, and gives up work for older parameters. A run finds the result
in the cache, or waits for it.

For anything but a mesh:

* set `_prepares = True` on the class;
* `prepared_file()` returns the file the result is kept in, with a name made from
  the parameters it depends on. It must not do the work;
* `prepare(say)` does the work unless the file is there, and calls `say(text)` with what it is
  doing;
* call the same code when the component is built, but not while
  `hydrogen.describe.is_describe_only()`: the UI builds components just to see their ports.

`hydrogen.online.fetch_json` does the cache and the locking for data from a web service;
`_hourly.HourlyData` is the base for hourly signals from one.

### Writing another FEM component

* Put the field model in a module of its own next to the component, with a name
  starting with `_` (the catalogue does not import those). Import it only where the
  block is created, and only when
  `hydrogen.describe.is_describe_only()` is false: the UI builds components just
  to see their ports.
* Set `_contains_external_block = True` on the class, so that the UI starts the
  host with the chosen number of MPI ranks and offers *Show mesh*.
* Give the component a `mesh_kwargs()` with everything its mesh depends on. *Show
  mesh* then reuses a mesh until one of these changes; without it, until any
  parameter changes. Raise the class's `MESH_VERSION` when you change the mesh script.
* Make the mesh with `FEMMesh.from_gmsh`. The UI then shows gmsh's progress on the
  component, and starts on a new mesh as soon as the properties are changed.
* Say what can be shown in 3-D with `field_blocks()`, as `{block: {field: unit}}`.
  Then a 3-D view can be set to the component before the first run.
* Give each `Field` its `unit`. The 3-D view then works with nothing more to do.
