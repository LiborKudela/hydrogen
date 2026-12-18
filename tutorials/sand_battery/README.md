# Sand battery

A store for solar power as heat: photovoltaic panels feed electric rods that heat a
block of sand, and air blown through pipes in the sand takes the heat out again later. The sand
is a 3-D finite-element model; the air is solved in 1-D pipes; both are solved
together.

Needs the pixi environment (`pixi install`), as every FEM model does, and the internet
once, for the solar data.

![The project after a run](images/canvas.png)

## Run it

1. Start the UI with `pixi run python -m hydrogen.ui` and open
   `tutorials/sand_battery/sand_battery.json`.
2. Optional: *Settings*, set *MPI ranks* to 4. The run is then about twice as fast.
3. Press **Run**. The first run makes the mesh and downloads the solar data; both are
   kept for later runs.

What happens in the 48 simulated hours:

| Time | | |
|---|---|---|
| 0 – 14 h | 30 June 2020, sunny | valve shut, charging |
| 14 – 17 h | evening | rest: the heat spreads from the rods into the sand |
| from 17 h | night, then 1 July | valve open: air at 3000 Pa above ambient flows through the pipes; from about 25 h the sun charges at the same time |

## Where the power comes from

`pv` is a `Photovoltaics`: 5 kW of panels at the Faculty of Mechanical Engineering in Brno,
fixed, 35° to the south. It calculates what they give from the wire of `weather`, the way
PVGIS (a service of the European Commission) does. `weather` takes the sunlight, temperature
and wind from PVGIS, from satellite images, and the rest from NASA POWER; its properties have
a source for each. Simulation time 0 is `start` of `weather`, in UTC. Change `latitude`,
`longitude` or `start` there: the new data is fetched at once.

The rods must not get too hot, so a controller throttles the power:

* `T_limit` is the highest temperature allowed, 773.15 K (500 °C).
* `limiter`, a `PID`, compares it with the rods' mean temperature `T_heater` and gives a number
  from 0 to 1. Far below the limit it is 1.
* `heater_power` multiplies the available power by that number.

In the *Power* chart the gap between *PV, available* and *P_heat* is the power that could
not be used: the panels offer 60 kWh in the two days, the battery takes 41 kWh. The rods stay within
5 K of the limit. Without the limiter they would pass 650 °C on the first day.

The limiter's settings: `kp` 0.02 lowers the power from full to zero within 50 K, `ki` removes
the remaining error. `Ni` = 1/`kp` keeps the integral ready at 1 while the rods are cold, so the
limiter acts without delay when they get hot.

The valve follows a `Ramp` and opens within 5 seconds. Use `Ramp` for fast switching, not
`SmoothRamp`: the solver steps exactly to the start and end of a `Ramp`.

## Follow the run

The *Run* table shows the simulation time, wall time, progress and the current time
step. Times change from seconds to minutes, hours or days as they grow. To fix the
unit, right-click the table and choose *Time units*, or type `s`, `min`, `h` or `d` in
the *Unit* column. For a chart it is in *Chart settings…*.

The *Stored energy* chart is the one to watch for charge and discharge: it rises on both
days and falls in both nights. The rods cooling down before the valve opens is not discharge,
only heat moving on into the sand.

## Look at the mesh

Right-click the battery and choose **Show mesh…**. This works before any run and
shows the mesh for the parameters as they are now. If the parts do not fit
together, the window says what is wrong.

![Mesh](images/mesh.png)

Try it: open the battery's *Properties* and change the geometry. The new mesh is
started at once, and one still being made for the old geometry is given up. A bar on
the battery shows the progress; the mesh window also shows what the mesher reports. The
window can stay open: it changes to the new mesh when that is ready. A run
started afterwards uses the same mesh.

| Parameter | Meaning |
|---|---|
| `d_sand`, `h_sand`, `t_insulation` | size of the sand and of the insulation around it |
| `n_pipes`, `d_pipe`, `pipe_ring` | air pipes, evenly spaced on a ring (`pipe_ring`: ring radius / sand radius) |
| `n_rods`, `d_rod`, `rod_length`, `rod_ring` | heater rods, in the same way; `rod_length` is a fraction of the sand height |
| `rod_fins`, `rod_fin_length` | metal fins around each rod, on a sleeve (0: none) |
| `pipe_fins`, `pipe_fin_length`, `pipe_fin_height` | the same around each air pipe |
| `fin_thickness`, `mesh_fins` | thickness of fins and sleeves; cell size at them |
| `rod_angle` | turns the ring of rods against the pipes |
| `slice_only` | solve only the part that repeats around the axis (see below) |
| `n_segments` | pieces each air pipe is divided into |
| `mesh_size`, `mesh_around` | largest cell size; cells around a pipe or rod |

**Fins and `slice_only`.** Fins need small cells, so a whole battery with fins gets a large
mesh. With `slice_only` only the smallest part that repeats (and is mirrored) around the axis
is solved: 1/8 for 4 rods and 8 pipes, 1/4 for the 6 rods and 8 pipes here. All ports, variables and
charts still give the whole battery. The 3-D view mirrors the slice all around; untick *Whole
body* to see it alone. Its cut faces are the surface `mirror`, which no heat crosses. It is refused if rods and pipes have no common mirror
plane. Probe points may lie anywhere; they are read at their mirror image in the slice.

In the window, *Show* chooses the colouring:

* **Mesh, by region**: sand, insulation, heater rods.
* **Mesh, by surface**: the surface tags of the mesh. `bore_0`, `bore_1`, … are the
  pipe walls that exchange heat with the air, `bore_ends` the pipe walls inside the
  insulation (no heat exchange), `outer` the outside. Faces without a tag are grey.

* **Mesh, by pipe segment**: how the pipe walls are split. Each colour is one segment of
  the 1-D air pipe. Point at a wall to read the pipe, the segment and its area; after
  a run also which port of which pipe it is joined to. Below the picture is the range of
  the areas: they should be nearly equal.

Beside the picture are the numbers of elements, points and unknowns (DOFs), element
sizes and quality. For the 3-D view on the canvas, right-click and choose *Mesh
information…*.

Untick regions or surfaces to look behind them. The 3-D view on the canvas offers the
same in its right-click menu under *Show*.

![Pipe walls by segment](images/surfaces.png)

## Look at the temperature

The 3-D view shows the newest state while the model runs.

* **Time**: drag the time slider, or press play. Press *live* to go back to the
  newest time and follow the run.
* **Cut**: drag the *cut* slider. Right-click to cut along another axis or at an angle.
  *Crinkle cut* shows whole cells at the cut, otherwise the cut is a flat face. The mesh
  and the fields each keep their own choice. A cut along a mirror plane of a slice looks
  flat either way, as the cells end there.
* **Perspective**: in the right-click menu, and a box in the large window and in *Show
  mesh*. Off, parallel edges stay parallel and sizes compare across the picture.
* **Turn**: drag the picture. Shift+drag moves it. The wheel zooms once the
  object is selected.
* **Double-click** for a large window with all the controls. Point at the body
  there to read the value.

To add another view, right-click the component and choose *Show in new 3-D view*, or
use *Plots → Add 3-D view*. With several FEM components, *Model* in the view's
right-click menu (or in its large window) says which one the data comes from, and
*Show* which of its fields. Both can be set before a run; the view's header names them.

![Cut across the rods at 10 h](images/cut.png)

After 10 h the rods are at their 500 °C while the sand has a mean of about 140 °C and is
still cold at the edge: sand conducts heat badly. This, not the sun, limits how much
such a store can take.

## Time series

Right-click the battery, choose *Variables…*, and drag what you want into a chart:
`T_sand`, `T_heater` (mean values), `T_out`, `Q_gas`, `Q_loss`, `E_stored`.

To follow a point of your own, add it to `probes` in the battery's properties
(name, radius and height in m, angle in degrees). It appears as `T_<name>`; the project has `core`
and `edge`.

## Things to try

* More or longer rods (`n_rods`, `rod_length`): how much more of the solar power fits in?
* A winter day: `start` of `weather` = `2020-12-20 06:00`.
* A higher `T_limit`.
* The weather of the same days: drag the signals of `weather` into a chart.
* Panels that turn with the sun: `tracking` of `pv`.
* Half the pipes (`n_pipes` 4): how much slower is the discharge?
* Less pressure (`p_source` of `air_supply`): below some flow the air in the pipes
  turns laminar and takes up much less heat.
* Rods closer to the middle (`rod_ring` 0.25).
* A longer rest, with `start_time` of `valve_opening`.
* Other insulation: `t_insulation`, or the outer heat transfer `h_ext`.

## How good are the numbers?

* Energy balance over the whole run: within 0.3 % (`run_local.py` checks it).
* The mesh is coarse. Beside the steep temperature gradients a few nodes come
  out 1 to 3 K below the coldest real temperature. A smaller `mesh_size` reduces this.
* Not modelled: radiation, air movement inside the sand, and buoyancy in the pipes.

## Without the UI

[`run_local.py`](run_local.py) runs the same project from Python. Time on a
12-thread laptop (105 000 cells, 20 000 nodes, about 150 time steps):

| | 1 rank | 4 ranks |
|---|---|---|
| build | 5 s | 7 s |
| run | 195 s | 90 s |
