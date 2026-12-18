# Photovoltaics

Solar panels: how much electric power they deliver under the weather of your model,
calculated the way PVGIS does.

## At a glance

- **What it gives you:** the power `P` the panels deliver at each moment, in watts, with
  the sunlight on the panels and the temperature of the cells.
- **What it needs:** the `weather` wire from a **Weather** component. The panels have
  no place or date of their own: they see the same sky as the buildings in the model.
- **What you set:** how big the system is (`peak_power`), which way the panels face
  (`tilt`, `azimuth`), whether they turn with the sun (`tracking`), and the losses.
- **How good it is:** over a year it gives the same energy as PVGIS to within 0.4 %
  (12 setups checked, Brno 2020), and hour by hour the two agree closely
  (correlation 0.997–0.998).

A typical use: wire `Weather.weather` → `weather`, and use `P` to drive a heater, charge
a battery or simply to plot the yield.

### Ports

| Port | Kind | What it carries |
|---|---|---|
| `weather` | input (×) | the weather wire of a Weather component |
| `P` | output (•) | power delivered now [W] |
| `G_panel` | output (•) | sunlight on the panels, all of it [W/m²] |
| `T_cell` | output (•) | temperature of the cells [K] |
| `snow_cover` | output (•) | share of the panels under snow, 0…1 (only with `snow` on) |

### Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `peak_power` | 5000 W | rated power of all panels together, at 1000 W/m² and 25 °C |
| `technology` | crystSi | kind of cells: crystSi, crystSi2025, CIS or CdTe |
| `mounting` | free | `free`: air flows behind the panels; `building`: on a roof or façade, warmer |
| `losses` | 14 % | cables, inverter, dirt, ageing… |
| `tracking` | fixed | fixed, or turning about one or two axes (see below) |
| `tilt` | 35° | angle to the ground: 0 flat, 90 upright |
| `azimuth` | 0° | direction they face: 0 south, −90 east, +90 west |
| `albedo` | 0.2 | share of the light the ground in front reflects; empty: from the wire |
| `snow` | off | snow covers the panels and slides off (PVGIS doesn't do this) |

![The angles](images/pv_angles.svg)

## How it works

The calculation goes in five steps. Each one is the method PVGIS 5.3 uses.

![The steps of the calculation](images/pv_steps.svg)

### 1. Where the sun is, seen from the panels

The weather wire carries the direction to the sun as a unit vector **s** (east, north,
up). The panels' normal **n**, the direction they face, follows from the tilt β and the
azimuth α:

$$
\mathbf{n} = \left(-\sin\beta\,\sin\alpha,\ -\sin\beta\,\cos\alpha,\ \cos\beta\right)
$$

The angle of incidence θ is the angle between the two, and the sun lights the front of
the panels only when it is positive:

$$
\cos\theta = \max(\mathbf{n}\cdot\mathbf{s},\ 0)
$$

With `tracking` the normal turns with the sun:

| `tracking` | How the panels turn |
|---|---|
| fixed | they don't |
| two axes | they always face the sun, so cos θ = 1 |
| vertical axis | they keep their tilt and turn round to face the sun |
| horizontal axis north-south | they roll from east to west during the day |
| horizontal axis east-west | they tip up and down with the sun's height |
| inclined axis north-south | as north-south, about an axis tilted by `tilt` |

### 2. The light on the panels

The light reaching the panels, `G_panel`, has three parts: straight from the sun, from
the sky, and reflected by the ground in front:

$$
G_\mathrm{panel} = G_b\cos\theta + D_\mathrm{sky} + G_\mathrm{ground},\qquad
G_\mathrm{ground} = \rho\,G\,\frac{1-\cos\beta}{2}
$$

Here G_b is the direct light on a surface facing the sun (`G_sun` in the wire), G is the
light on level ground, D is its diffuse part, and ρ is the albedo.

The sky's light is not even: it is brighter round the sun and near the horizon.
PVGIS uses the model of Muneer for this, and so does this component. How clear the
sky is enters as K_b, the direct light over the light above the atmosphere (`G_space`):

$$
K_b = \frac{G_b}{G_0},\qquad N = 0.00263 - 0.712\,K_b - 0.6883\,K_b^2
$$

$$
F(N) = \frac{1+\cos\beta}{2} + \left(\sin\beta - \beta\cos\beta - \pi\,\sin^2\frac{\beta}{2}\right) N
$$

With the sun in front of the panels and higher than 0.1 rad (5.7°) the sky gives

$$
D_\mathrm{sky} = D\left[F(N)\,(1-K_b) + K_b\,\frac{\cos\theta}{\sin h}\right]
$$

where h is the sun's height. With the sun behind the panels or below the horizon it is
D·F(0.25227). Low in the sky, sin h is replaced by a straight line that keeps the
light from growing without limit, as in r.sun, the program PVGIS uses.

### 3. Less what the glass reflects

Light coming in at a slant is partly reflected by the glass and never reaches the cells.
Martin and Ruiz give the share that gets through. For the direct light, with a_r = 0.16:

$$
f_b = \frac{1 - \exp(-\cos\theta / a_r)}{1 - \exp(-1/a_r)}
$$

For the light from the sky and the ground an angle is put in for each, x, from the tilt
alone; c_1 = 4/(3π) and c_2 = −0.069:

$$
f(x) = 1 - \exp\left(-\frac{c_1 x + c_2 x^2}{a_r}\right)
$$

$$
x_\mathrm{sky} = \sin\beta + \frac{\pi - \beta - \sin\beta}{1+\cos\beta},\qquad
x_\mathrm{ground} = \sin\beta + \frac{\beta - \sin\beta}{1-\cos\beta}
$$

So the cells get

$$
G_\mathrm{eff} = G_b\cos\theta\,f_b + D_\mathrm{sky}\,f(x_\mathrm{sky}) + G_\mathrm{ground}\,f(x_\mathrm{ground})
$$

### 4. The temperature of the cells

Panels warm up in the sun and are cooled by the air and the wind (Faiman). The cell
temperature follows from the light on the panels, the air temperature T and the wind
speed v:

$$
T_\mathrm{cell} = T + \frac{G_\mathrm{panel}}{U_0 + U_1\,v}
$$

| technology | U₀, free [W/(m² K)] | U₁, free [W s/(m³ K)] | U₀, building | U₁, building |
|---|---|---|---|---|
| crystSi, crystSi2025 | 26.9 | 6.2 | 20.0 | 3.2 |
| CIS | 22.64 | 3.6 | 20.0 | 2.0 |
| CdTe | 23.37 | 5.44 | 20.0 | 3.2 |

On a building less air gets behind the panels, so they run warmer and deliver less.

### 5. Power at that light and temperature

Cells do not turn every bit of light into power at the same rate. They do a little
worse in weak light and noticeably worse when hot. Huld and others fitted this for each
technology. With g = G_eff / 1000 W/m², L = ln g and ΔT = T_cell − 25 °C, the output
per watt peak is

$$
\frac{P_\mathrm{dc}}{P_\mathrm{peak}} = g\left(1 + k_1 L + k_2 L^2 + k_3 \Delta T + k_4 \Delta T\,L + k_5 \Delta T\,L^2 + k_6 \Delta T^2\right)
$$

![Output per watt peak](images/pv_efficiency.svg)

The left chart shows why hot panels give less: at 65 °C crystalline silicon gives about
18 % less than at 25 °C. Last come the losses:

$$
P = P_\mathrm{peak}\left(1 - \frac{\mathrm{losses}}{100}\right)\frac{P_\mathrm{dc}}{P_\mathrm{peak}}
$$

### Snow (optional)

PVGIS counts snow in the losses. With `snow` on, this component follows Marion and
others instead. The share of the panels under snow, c, grows quickly when more than
1 mm of water an hour falls as snow, covering the panels in about ten minutes. It slides
off at 0.197·sin β of the panel per hour once the panel is warm enough, that is when
T − 273.15 K + G_panel / (80 W/(m² K)) > 0. The power is then multiplied by (1 − c).

### Shade of hills and mountains

The panels don't compute shade themselves: a Weather component with `shade` on takes
the hidden direct light out of the wire already, using the terrain profile from PVGIS.

## Not included

- PVGIS's correction for the colour of the light (the spectrum), worth about 1 %.
- Shade from nearby objects such as trees, chimneys or the next row of panels.
- The inverter's own limit (clipping): `P` can exceed what an undersized inverter
  would pass.

## References

- T. Huld et al., *A power-rating model for crystalline silicon PV modules*, Solar Energy
  Materials and Solar Cells 95 (2011) 3359–3369.
- D. Faiman, *Assessing the outdoor operating temperature of photovoltaic modules*,
  Progress in Photovoltaics 16 (2008) 307–315.
- N. Martin, J. M. Ruiz, *Calculation of the PV modules angular losses under field
  conditions by means of an analytical model*, Solar Energy Materials and Solar Cells 70
  (2001) 25–38.
- T. Muneer, *Solar radiation model for Europe*, Building Services Engineering Research
  and Technology 11 (1990) 153–163.
- B. Marion et al., *Measured and modeled photovoltaic system energy losses from snow for
  Colorado and Wisconsin locations*, Solar Energy 97 (2013) 112–121.
- PVGIS 5.3, European Commission Joint Research Centre:
  <https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis_en>
