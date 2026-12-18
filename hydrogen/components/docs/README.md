# Documentation of components and plots

The info button on a tile in the Place window opens `<type>.md` from this folder, for
example `hydrogen.control.PID.md` or `plots.timeseries.md`. The `type` is the one a
tile's tooltip shows. While a component or plot has no file here, its info button is
greyed out.

Written so far: `hydrogen.power.Photovoltaics.md`, `hydrogen.control.PID.md` and
`plots.timeseries.md`. Use them as the pattern.

## How a page is laid out

1. **Title and one sentence:** what the thing is for, in everyday words.
2. **At a glance:** a few bullets: what it gives, what it needs, what you set, how good
   it is. Then tables of the **ports** (with their mark: input ×, output •) and the
   **parameters** (name, default, meaning). Someone who reads only this far can use it.
3. **How it works:** the physics in detail, step by step, with the formulas the
   component actually solves, and where they come from.
4. **Not included / Good to know:** what it does not model, and its quirks.
5. **References:** the papers and sources.

## Pictures

Put them in `images/` and link them relative to the page:
`![The angles](images/pv_angles.svg)`. SVG or PNG; give SVGs a white background so they
read in the dark theme too, and keep them up to about 700 px wide. Pictures computed from
the code (charts, screenshots) are made by `make_figures.py`; run it again after the code
changes:

    python -m hydrogen.components.docs.make_figures

## Formulas

Write them in TeX between `$$` lines, one formula a block:

    $$
    T_\mathrm{cell} = T + \frac{G_\mathrm{panel}}{U_0 + U_1\,v}
    $$

The viewer draws them with matplotlib's mathtext, which knows most of TeX's math
(`\frac`, `\sqrt`, `\left( \right)`, `\mathrm`, `\dot`, Greek letters) but not environments
such as `aligned`. GitHub shows the same blocks with its own renderer. In running text
use plain names (`G_panel`) or Unicode (θ, β, °C).
