# Weather as the single source of truth, and PV computed from it

Status (18 December 2026): steps 1 to 6 built, step 7 (tutorials) and step 8 not yet.

What turned out differently from the plan below:

- **Groups are finer**: air is split into temperature, humidity and pressure, because PVGIS
  has temperature but not the other two.
- **The horizon belongs to the weather**, not to the PV: the hills shade the direct light
  for every reader of the wire (`Weather.shade`, `Weather.horizon`), so a house and its
  panels see the same sunrise. PVGIS's terrain map is fetched for the weather's place.
- **Albedo is fixed (0.2) by default**: NASA POWER's snow depth (about 50 km cells) keeps
  snow on the ground in Brno for most of January and December 2020. The house's `albedo`
  stays 0.2 unless left empty (then it is taken from the wire); the PV's likewise.
- **Checked**: with sunlight, temperature and wind from PVGIS, `Photovoltaics` gives the
  yearly energy of `PhotovoltaicsPVGIS` within 0.4 % in Brno 2020 for every technology, both
  mountings, three orientations and all six kinds of tracking (daily rms 0.1 to 0.3 kWh for
  8 kW). The script is not in the repository; `tests/test_weather_sources.py` checks the
  formulas on made-up data.

## Goal

One weather component per model supplies everything outside: air, wind, sun, sky, rain and
snow. The house, the photovoltaics and anything else read it from the weather port. Nothing
else has its own date or place, so components can no longer disagree (as PVGIS and the weather
did, a month apart).

- The weather component chooses a **source for each group of signals** separately (sunlight
  from PVGIS, air from NASA POWER, …). Sources are plugins, so more can be added later.
- The PV component computes power from the weather port **the way PVGIS does, with the same
  options**. PVGIS's own download stays as a component to compare against.
- The default sources are **free for any use, also commercial**.

## What the weather port carries

| Channel | Unit | Who needs it | New? |
|---|---|---|---|
| T air temperature | K | house, PV (cell temperature) | |
| p air pressure | Pa | house | |
| RH relative humidity | 1 | house | |
| wind speed at 10 m | m/s | house, PV (cooling) | |
| G sunlight on level ground | W/m² | house, PV | |
| G_diffuse part of G from the sky | W/m² | house, PV | |
| G_sun direct sunlight facing the sun | W/m² | house, PV | |
| G_space the same above the atmosphere | W/m² | house, PV (sky model) | |
| sun_x, sun_y, sun_z direction of the sun | 1 | house, PV | |
| T_sky sky temperature | K | house | |
| T_ground ground temperature, about 2 m deep | K | house | |
| **albedo** share of sunlight the ground reflects | 1 | house, PV | yes |
| **clouds** cloud cover | 1 | (sky temperature), other users | yes, on the port |
| **rain** rain and melted snow | mm/h | PV (cleaning), later rainwater | yes, on the port |
| **snowfall** fresh snow | mm/h of water | PV (snow on panels) | yes |
| **snow_depth** snow on the ground | m | PV, albedo | yes |
| **wind_direction** where the wind comes from | deg | later: wind pressure on walls | maybe |

Rain and snow cost little to carry, and are useful:

- **Snow on the panels** costs several % of a Czech year's PV energy, most of it in winter, when
  the battery needs it most. PVGIS ignores snow (it hides it in "losses"). The PV component can
  model it optionally (Marion et al. 2013, as in pvlib: the snow slides off once the panel warms
  up or the sun is strong), **off by default** so the result still matches PVGIS.
- **Snow on the ground** raises albedo from about 0.2 to 0.6–0.8. Reflected light on panels and
  windows goes up. The weather component can compute `albedo` from `snow_depth`, or take it
  from a source (NASA POWER has it). The house's `albedo` parameter becomes "from the weather".
- **Rain** cleans dusty panels (soiling models of Kimber or HSU). This matters little in
  central Europe, so it's low priority. Rainwater tanks would also need it.
- The house hardly needs rain itself: EnergyPlus only uses it to mark wet outside surfaces.

## Sources (plugins)

A source is given the place and a calendar year, and returns hourly values of the channels it
offers, in SI units, with its licence and the credit it asks for. It is downloaded once, then
cached as now. Each source states which channels it has. The weather component offers only
those sources for each group.

| Channel group | NASA POWER | PVGIS (real year) | PVGIS typical year | CAMS (Copernicus) | Open-Meteo | EPW file |
|---|---|---|---|---|---|---|
| sunlight G, G_diffuse, beam | yes, 1° grid (CERES) | **yes, satellite 5 km (SARAH-3)** | yes | **yes, satellite** | yes, model | yes |
| T | yes | yes | yes | no | yes | yes |
| wind | yes | yes | yes (+ direction) | no | yes (+ direction) | yes |
| RH, p | yes | **no** | yes | no | yes | yes |
| sky radiation / clouds | yes / yes | no / no | yes / no | no / no | no / yes | yes / yes |
| rain, snowfall, snow depth | yes | no | no | no | yes | rain only |
| albedo | yes | no | no | no | no | no |
| years | 2001 – a few months ago (sunlight) | 2005–2023 | typical | 2004 – 2 days ago | 1940 – yesterday | the file's |
| licence | free, credit asked | free, no restrictions | free | CC BY, free account | **non-commercial only** unless paid | the file's |

Plan for which sources to build:

1. **NASA POWER**: exists; becomes a source. Default for everything.
2. **PVGIS real year**: sunlight (level ground: tilt 0, two-axis tracking for the beam),
   temperature, wind.
3. **EPW file** and **signals** (measurements): exist; become sources.
4. **Open-Meteo**: exists; becomes a source, with the note "non-commercial unless paid".
5. Later: **CAMS** (satellite sunlight until 2 days ago; needs a free account with a key the
   user enters), **PVGIS typical year**, **SARAH-3** directly.

## The weather component

Parameters: place (latitude, longitude, elevation), `start`, and one source choice per group:
`sunlight`, `air` (T, RH, p), `wind`, `sky` (sky radiation or clouds), `precipitation` (rain,
snow). Each group comes from one source as a whole, so that G and G_diffuse, for example,
always agree. Each source keeps its own options (Open-Meteo's model, NASA's wind height, …).

What is missing gets derived, and the component says so in its description:

- no diffuse part: Erbs split, as in `WeatherFromSignals` now
- no sky radiation: sky temperature from T, RH and clouds (as now); no clouds either: from the
  clear-sky index of the sunlight in the day, clear at night
- no albedo: 0.2, or from snow depth (0.2 → 0.8 over the first 10 cm, as a parameter)
- ground temperature: fitted to T, as now

The UI shows the credits of all sources in use (CC BY needs them).

Existing projects: `WeatherNASAPower`, `WeatherOpenMeteo` and `WeatherFile` stay, as the new
component with all groups set to that source, so saved projects load unchanged.

## The PV component

Input: the weather port. No date, no place, no download.

Options, as in PVGIS: peak power, technology (crystSi, crystSi2025, CIS, CdTe), mounting
(free-standing, building-integrated), system losses, tracking (fixed, vertical axis, inclined
axis, two axes), tilt, azimuth, horizon (none, terrain from PVGIS `printhorizon`, or typed in).
Extras, off by default so results match PVGIS: snow on the panels, albedo from the port (PVGIS
uses fixed reflection).

The PVGIS calculation chain:

1. angle of the sun to the panel, from the sun direction and the tracking mode
2. horizon: no direct light while the sun is behind terrain
3. sunlight on the panel: direct + sky (the Muneer model, as PVGIS) + reflected from the ground
4. reflection off the glass (Martin & Ruiz)
5. spectral correction: not reproduced (it needs data we don't have; it is ≈ 1 % for c-Si)
6. cell temperature (Faiman: U0, U1 per technology and mounting)
7. power (Huld: k1…k6 per technology), times (1 − losses)

Outputs: electric power. The sunlight on the panel and the cell temperature go on separate
outputs for plots, without control logic in them.

The trial on the Brno 2020 data (8 kW crystSi, free-standing, 35° south) already reproduced
PVGIS within +0.6 % per year, hourly correlation 1.000, on PVGIS's own sunlight, using
Hay-Davies instead of Muneer. With Muneer it should come closer.

## Checks

- On PVGIS's own sunlight (PVGIS real year as the source): yearly energy within 1 % of
  `PhotovoltaicsPVGIS`, for each technology and mounting, fixed and tracking, with and without
  horizon.
- Same start and place everywhere: the house and the PV see identical T and sunlight (one
  wire).
- The tutorials (`sand_battery`, `house_sand_battery`) load and give the same results as before
  when the sources are unchanged.
- Sources return data offline from the cache (tests use cached answers, as now).

## Steps

1. Sources as plugins: an interface, then NASA POWER, Open-Meteo and EPW moved behind it.
2. The weather component with a choice per group, derived channels, credits; new channels on
   the port (albedo, clouds, rain, snowfall, snow depth); house albedo from the port.
3. The PVGIS source (real year).
4. The PV component (PVGIS chain), checked against `PhotovoltaicsPVGIS`.
5. Horizon (PVGIS terrain and typed).
6. Snow on panels (optional).
7. Tutorials moved to the new components.
8. Later: CAMS, PVGIS typical year, wind direction.

## Open questions

- Should the default sunlight be NASA POWER (any year until a few months ago, coarse) or PVGIS
  (satellite, sharper, but only 2005–2023)?
- Is a choice per group fine-grained enough, or is a choice per channel needed?
- Should a horizon download from PVGIS be automatic, or only when asked?
