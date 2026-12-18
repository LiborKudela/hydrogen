# Building with rooms and floors: plan

Status: set aside on 2026-12-17, to be built after the simple building
([building_plan.md](building_plan.md)). Nothing here is built.

A second component beside `Building`: floors are drawn, stacked, and every room has its own
temperature and set point. It reuses the weather wire, sun, walls, windows, checks and 3-D view
of the simple building; new are the floor plan format, walls derived from rooms, heat and air between
rooms, and the editor.

## Size

An estimated 200 to 300 thermal states for ten rooms at 5 nodes per wall, since neighbours share walls.
Rooms that behave alike can share a `zone`, which then has one air temperature.

## Floors and rooms

The floor plan is plain data in the system JSON, a parameter of `Building`. The editor, a
person and an AI all write the same data; nothing else describes the house.

```json
{
  "azimuth": 20,
  "constructions": {
    "outer": {"U": 0.25, "mass": "heavy"},
    "inner": {"layers": [["plaster", 0.01], ["brick", 0.115], ["plaster", 0.01]]}
  },
  "floors": [
    {
      "name": "ground", "height": 2.7,
      "rooms": [
        {"name": "kitchen", "outline": [[0, 0], [4, 0], [4, 5], [0, 5]], "T_heat": 293.15},
        {"name": "living", "outline": [[4, 0], [10, 0], [10, 5], [4, 5]],
         "T_heat": {"06:00": 294.15, "22:00": 291.15}}
      ],
      "windows": [{"room": "living", "side": "bottom", "at": 1.5, "width": 2.0, "height": 1.4, "sill": 0.9}],
      "doors": [{"between": ["kitchen", "living"], "width": 0.9, "open": 0.5}]
    },
    {"name": "upper", "copy_of": "ground", "changes": {"kitchen": {"name": "bathroom", "T_heat": 297.15}}}
  ],
  "roof": {"type": "gable", "pitch": 35}
}
```

(A sketch. The names are settled when this model is built.)

* **Only rooms are drawn, walls follow from them.** An edge shared by two rooms is an inner wall, any
  other an outer one; where floors lie on each other there is a ceiling, else a roof or the
  ground. So a plan cannot contradict itself, and an AI has little to get wrong.
* Outlines are polygons of straight walls, in metres. `side` is a side of the drawing (`top`,
  `bottom`, `left`, `right`), or two points where that is not unique. `azimuth` turns the house.
* **Each room** has its air temperature, heating and cooling set points (number, schedule or
  signal port), gains, and an optional limit of the heating power. Rooms without a set point,
  such as a cellar, staircase or attic, float.
* **Between rooms**: heat through the shared wall, and air through doors. Door exchange matters:
  an open door evens out much of a difference in set points.
* **Ports carry the room's name**: `supply_living`, `extract_kitchen`, `heat_bathroom`, `T_living`. One
  battery feeds several rooms through a `Splitter` with valves.
* **Checks** name the room and the cure: rooms that overlap, gaps that look like a mistake, a window
  longer than its wall, a room above nothing. The same messages serve the editor and an AI.
* A JSON schema comes from the existing catalogue of value objects (`value_object_catalog`), as for
  the other components. Values keep SI units (K) as everywhere in a spec; the editor shows °C.

**Editor**: draw rooms on a grid with snapping, drag walls, place windows and doors, floor tabs with
the floor below shown faintly, copy a floor; room properties at the side, the 3-D house next to
it. It edits only the JSON, so undo, saving and the AI's changes go through one path.

**AI, later**: gets the schema, an example and the checks; returns a plan or a change to it; the
user sees it in 3-D before accepting.

Similar formats exist: FloorspaceJS (NREL: floors, spaces, windows as JSON, for OpenStudio; upright
walls only) and the Dragonfly schema of Ladybug Tools (rooms as floor outlines with boundaries
and windows per edge). We take over the idea, not the format, since ours needs ports, set points and our
names. Importing either can follow.

Limits: upright walls within a floor, flat floors; sloped surfaces only as roof. Anything else goes
through the list of surfaces.

## Air

All rooms share one pressure at first, and the balance of each room is closed by air through the doors. A
flow network between rooms with their own pressures can follow.

## Order of work

1. Format with checks; walls derived from rooms; several rooms and floors; doors; set points,
   heating and cooling per room. Done when one room gives the same as the simple building, two equal
   rooms give twice one room, and the run time of a year is known for 10 rooms.
2. 3-D view of it, with the view of the simple building.
3. Ports per room.
4. Editor.
5. A plan from a description by an AI (an AI can already write the JSON after step 1).
6. Later: air flow network, import from FloorspaceJS or CityJSON.

## Sources

* [FloorspaceJS](https://www.osti.gov/biblio/1429292-floorspacejs-new-open-source-web-based-geometry-editor-building-energy-modeling-bem-preprint) (NREL): open-source floor plan editor with its own JSON; [its limits](https://openstudiocoalition.github.io/reference/geometry_editor/).
* [dragonfly-schema](https://github.com/ladybug-tools/dragonfly-schema), [Room2D](https://www.ladybug.tools/dragonfly-core/docs/dragonfly.room2d.html): rooms as floor outlines.
