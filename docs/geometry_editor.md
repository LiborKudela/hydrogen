# Geometry scripts and the geometry editor

Open the editor with *Tools > Geometry editor…*, or

```bash
pixi run python -m hydrogen.ui.geometry_editor [script.py]
```

It shows the build script, the body it makes, a field for each parameter the
script exposes, and a chat box for an AI (not connected yet). *Build*
(Ctrl+Enter) runs the script in a separate process; opening a file does not run it.
A changed parameter field builds again. It does not change the script's default.

## Script types

| Type | The script | Parameters |
|---|---|---|
| Shapes (simple) | one `@geometry` function that adds named shapes | arguments `name: Size("what", "unit", min, max) = value` |
| GMSH (Python) | `build(model, name=value, ...)`: geometry, physical groups and mesh | arguments with a number as default |

Each type keeps its own text; nothing is converted between them. A script is
Python and can do anything Python can: build only scripts you trust.

## Shapes

```python
@geometry
def tank(g, d: Size("Diameter", "m", 1, 10) = 2.0, n: Size("Pipes", "1", 1, 12) = 4):
    g.cylinder("sand", d=d, h=1.5)
    for k, (x, y) in enumerate(g.ring(n, radius=0.3 * d)):
        g.channel(f"pipe_{k}", d=0.1, start=(x, y, 0), end=(x, y, 1.5), segments=5)
    g.surface("ground", of="sand", side="bottom")
    g.mesh_size(0.3)
    g.refine("pipe_*", 0.05)
```

- Solids: `box(name, size, at)`, `cylinder(name, d, h, at, axis)`, `sphere(name, d, at)`.
  Each is a region with its name. Where solids overlap, the later one wins.
- `hole=True` removes the shape. The wall it leaves is a surface with its name.
- `channel(name, d, start, end, segments, extend)`: a hole for a 1-D pipe.
- `surface(name, of, side, inside)` names other faces; the rest is `outer`.
- `ring` and `grid` give positions. `mesh_size` and `refine` set the element size.

Not there yet: 2-D and axisymmetric bodies, cones, extrusions, fillets, STEP files.

## In an FEM model

```python
class TankField(FEMModel):
    def __init__(self, **sizes):
        self.sizes = tank.values(**sizes)           # defaults filled in, limits checked
        super().__init__()

    def declare_mesh(self, comm):
        return tank.mesh(comm, **self.sizes)        # cached; regions and surfaces by name

    def declare_components(self):
        for name, c in tank.channels(**self.sizes).items():
            self.add_interface_bundle(name, surface=name, partition=c.partition())
```

Sizes are structural: a changed one needs a new mesh and a rebuilt model.
`load_geometry("tank.py")` gets the script from a file, `tank.parameters` describes
its arguments, `tank.report()` gives volumes and areas, and `tank.check()` builds it
at the limits of every parameter and lists what fails.

## Telling the AI what to build

```text
Body:       what it is, and its parts from the outside in, with materials
Parameters: the sizes I want to change, each with a usual value and limits
Fixed:      the sizes that stay as they are
Pipes:      which holes carry a 1-D pipe, and in how many segments
Surfaces:   faces that need a name, and what happens there
Mesh:       where detail matters
```

## Connecting an AI

Set `GeometryEditor.assistant` to a function `(request, reply)`. `request` holds the
message, the conversation, the script and its type, the parameters, the last error
and the names in the mesh. Call `reply(text, script=None)` from any thread; a script
replaces the one in the editor (undo brings the old one back) and is built, so it
runs without a further question.

## Status and open questions (2026-12-17)

Paused: a working prototype, while the architecture of the whole is thought over.

Works: shape scripts, the editor with both script types, the 3-D view, parameter
fields, and the chat box without an AI.

Code: `hydrogen/fem/geometry.py` (scripts), `hydrogen/service/geometry_job.py`
(builds one in its own process), `hydrogen/ui/geometry_editor.py` (window). Tests:
`tests/fem/test_geometry.py`, `tests/test_ui_geometry_editor.py`.

To decide:

1. **Where a script lives.** In the project file, in a file next to it, or in a
   library as a plugin. Specs hold no Python so far (`hydrogen/plugins.py`).
2. **How the canvas uses it.** One general FEM component that takes a script, or a
   new component type per script. Its sizes become component parameters and its
   channels become ports, so changing the number of pipes changes the ports.
3. **How sizes meet FEM parameters.** Sizes are structural (new mesh, rebuilt model);
   material values and boundary conditions are not.
4. **Where the physics is set.** Whether materials, boundary conditions and outputs
   per named region and surface belong in this editor, the spec, or templates.
5. **Script or data.** Python is readable and easy for an AI, but unrestricted. A
   shape list as data would be safe and could be edited with forms, without loops.
6. **What the AI may do.** Only the geometry or the whole FEM spec; and whether its
   script waits for the user's OK. As written, a reply with a script builds at once.
7. **Which shapes are next.** 2-D and axisymmetric bodies, extrusions, STEP import.
   CadQuery 2.8.0 did not resolve in this pixi environment (it needs OpenCASCADE
   7.9.3, the environment has 8.0.2); it did in a separate one with gmsh.
