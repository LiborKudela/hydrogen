# Timeseries

A chart of variables over time. It draws while the model runs, and keeps the whole run.

![A timeseries chart](images/timeseries_example.png)

## At a glance

- **Place it:** drag the *Timeseries* tile from **Place** onto the canvas.
- **Fill it:** drag variables onto it, from the **Variables** window or from a
  component's own variables (right-click a component → *Variables…*). Each variable
  becomes a line.
- **Watch:** run the model; the lines grow as it runs.
- **Style it:** right-click the chart for its settings and the style of each line.

## Adding lines

- Drag one or more variables from a Variables window and drop them **on the chart**.
  Dropping them on empty canvas makes a **table** instead.
- Right-click → *Add run status* adds a line of how the run itself is going: progress,
  simulation time, wall-clock time, step size and more.
- Derived variables, sums or formulas of other variables built in the Variables window,
  are dragged on the same way.

A variable already on the chart is not added twice.

## Settings

Right-click the chart → *Chart settings…*:

| Setting | What it does |
|---|---|
| Title | the chart's heading, also shown in its title bar |
| Show legend, Legend position | the list of lines and where it goes: below, above, left or right |
| Title font size, Axis font size | text sizes |
| X axis label, Y axis label | the axis names |
| Time unit | s, min, h or d; *auto* picks the one that suits the length of the run |

Right-click → *Traces* → a line:

- *Edit style…*: its name in the legend, colour, width, solid or dashed, and whether it
  shows. A hidden line also leaves the axis ranges.
- *Remove*: takes the line off the chart.

## Moving, resizing and more

- Drag the chart by its **title bar**; double-click the title bar to rename it.
- Drag the **bottom-right corner** to resize it.
- Right-click → *Edit…* opens it in a large window of its own.
- Right-click → *Delete object* removes it.

The chart, its lines and their styles are saved with the project.

## Good to know

- Both axes fit the data as it comes; the time axis switches unit as the run gets
  longer (with *Time unit* on *auto*).
- To keep drawing fast, each line shows at most 2000 points, evenly spread over the run.
  The data itself is not thinned, only the drawing.
- Points that don't exist yet (a step size before the first step, say) are left out
  rather than drawn as zero.
