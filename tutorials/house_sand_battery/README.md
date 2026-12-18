# House with a sand battery

Solar panels charge the sand battery of the [other tutorial](../sand_battery/README.md), and a
house draws its heat from it.

Needs the pixi environment (`pixi install`) and the internet once, for weather and solar data.

![The project after a run](images/canvas.png)

## Run it

1. Start the UI with `pixi run python -m hydrogen.ui` and open
   `tutorials/house_sand_battery/house_sand_battery.json`.
2. Press **Run**. The four days take four to five minutes on a laptop.

Without the UI: `python tutorials/house_sand_battery/run_local.py`. It also runs the same house
without a battery for comparison, and checks the energy balance.

## What happens

22 to 26 March 2020 in Brno: around 0 °C, and after a dull first day very sunny.

| Four days | |
|---|---|
| the panels offer | 175 kWh |
| into the battery | 105 kWh |
| from it to the house, by air | 54 kWh |
| from it to the house, through its wall | 1 kWh |
| still in it at the end | 50 kWh |
| electric heating, with the battery | **54 kWh** |
| electric heating, without | **98 kWh** |

The sand starts cold. For the first day and a half the valve is fully open and the air still does not
reach its 30 °C; the house's own electric heating covers the rest. From then on the valve holds
the 30 °C, but for a few hours on the third morning. The 70 kWh of sun that are not used come around noon,
when the rods are at their limit of 500 °C: sand conducts heat badly.

## How it is connected

* **Weather**: one wire from `weather` to the house and to `pv` carries temperature, wind, sun and
  sky, so both see the same days. Sunlight, temperature and wind come from PVGIS (satellite
  images), the rest from NASA POWER; the properties of `weather` have a source for each.
  `pv` calculates the power of 8 kW of panels from it, as PVGIS does.
* **Air**: a loop with one fan. `house.extract_0` → `fan` → `split`; from there through the battery
  or past it; `valve` mixes both → `intake_sensor` → `house.supply_0`. The fan always moves 0.08 kg/s. It stands before
  the split, because it has to push the air of both ways.
* **Control**: the three-way `valve` takes hot air from the battery (`inlet_a`) and room air
  (`inlet_b`). `valve_control` compares the temperature from `intake_sensor` with `T_intake` (30 °C) and sets the share of hot
  air. It only integrates (`kp` = 0), so the valve starts shut: a jump at the start costs the solver
  hundreds of iterations. Nothing looks at the room: in the afternoon sun it gets up to 21.6 °C.
* **Electric heating**: part of the house. It holds 20 °C, so it adds only what the battery cannot give.
* **The battery stands in the house**: `house.T_room` → `battery.T_ambient` is the temperature around it,
  `battery.Q_loss` → `house.Q_gain` gives its losses to the room.
* **Charging** is limited as in the other tutorial: `T_limit`, `limiter`, `heater_power`.

## If you change the date or the place

* Change `start`, `latitude` and `longitude` of `weather`; `pv` follows.
* Set `p_init` of the battery to the air pressure there at that time, within about 500 Pa (here
  99 750 Pa). It is the signal `p` of `weather`. The air in the battery's pipes starts with this pressure; if the room has
  another one, the run begins with a burst of air and can fail at once, with the message
  *the t = 0 solve did not converge*.

## Try it

* More sun than heat: raise the battery's `h_sand`, or add pipes and rods.
* A better house: lower `U_wall` and `U_window`.
* Warmer air: 35 °C in `T_intake`. The battery is too weak for it and the valve stays fully open.
* Start in December and see how little the panels give then.
