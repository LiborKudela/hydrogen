"""Readable, parametric geometry scripts for FEM models.

A geometry script is a function that adds named shapes to ``g``.  Its arguments
are the parameters it exposes; everything else in it is fixed::

    from hydrogen.fem.geometry import Size, geometry

    @geometry
    def sand_tank(g,
                  d: Size("Sand diameter", "m", 1, 10) = 4.0,
                  h: Size("Sand height", "m", 1, 10) = 3.0,
                  n_pipes: Size("Number of pipes", "1", 1, 24) = 4):
        wall = 0.2                                     # fixed, not exposed
        g.cylinder("insulation", d=d + 2 * wall, h=h + 2 * wall, at=(0, 0, -wall))
        g.cylinder("sand", d=d, h=h)
        for k, (x, y) in enumerate(g.ring(n_pipes, radius=0.3 * d)):
            g.channel(f"pipe_{k}", d=0.1, start=(x, y, 0), end=(x, y, h),
                      segments=10, extend=wall)
        g.mesh_size(0.4)
        g.refine("pipe_*", 0.04)

Rules:

* a solid shape is a mesh region of the same name; where solids overlap the
  later one wins; shapes with the same name are one region;
* ``hole=True`` removes the shape; the wall it leaves is a surface with its name;
* every other outside face belongs to the surface ``outer``, unless
  `Geometry.surface` gives it a name;
* `Geometry.channel` is a round hole for a 1-D pipe, cut into segments.

``sand_tank.mesh(comm, d=5.0)`` returns the (cached) `FEMMesh` with those names;
``sand_tank.channels(d=5.0)`` what couples to 1-D pipes; ``sand_tank.parameters``
describes the arguments; ``sand_tank.report(d=5.0)`` measures every region and
surface.  Recording a script needs no gmsh, only meshing does.
"""

from __future__ import annotations

import fnmatch
import hashlib
import inspect
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

from ..paramspec import ParamSpec

__all__ = ["geometry", "Size", "Geometry", "GeometryScript", "GeometryError",
           "Channel", "load_geometry"]

#: meshes kept in the cache folder of each script, newest first
MESH_CACHE_KEEP = 12
#: the surface of every outside face that has no other name
OUTER = "outer"
_SIDES = {"box": ("left", "right", "front", "back", "bottom", "top"),
          "cylinder": ("side", "bottom", "top"), "sphere": ("side",)}


class GeometryError(ValueError):
    """A geometry script, or the values given to it, that cannot work."""


@dataclass(frozen=True)
class Size(ParamSpec):
    """An exposed parameter: ``Size(description, unit, min, max)``."""

    min: float | None = None
    max: float | None = None

    def __init__(self, description, unit="m", min=None, max=None, **kw):
        super().__init__(description, unit=unit, **{"structural": True, **kw})
        object.__setattr__(self, "min", min)
        object.__setattr__(self, "max", max)


@dataclass(frozen=True)
class Channel:
    """A hole that a 1-D pipe runs through, in ``segments`` equal pieces."""

    name: str
    d: float
    start: tuple
    end: tuple
    segments: int

    @property
    def length(self):
        return math.dist(self.start, self.end)

    def partition(self):
        """For ``add_interface_bundle(name, surface=name, partition=...)``."""
        import numpy as np

        from .partition import AlongPath
        return AlongPath(np.array([self.start, self.end], dtype=float), self.segments)


def _sub(a, b):
    return tuple(p - q for p, q in zip(a, b))


def _dot(a, b):
    return sum(p * q for p, q in zip(a, b))


@dataclass
class _Shape:
    name: str
    kind: str
    hole: bool
    at: tuple            # corner of a box, bottom centre of a cylinder, centre of a sphere
    size: tuple = ()     # box: edges
    axis: tuple = ()     # cylinder: from the bottom to the top centre
    d: float = 0.0

    def add(self, occ):
        if self.kind == "box":
            return occ.addBox(*self.at, *self.size)
        if self.kind == "cylinder":
            return occ.addCylinder(*self.at, *self.axis, self.d / 2)
        return occ.addSphere(*self.at, self.d / 2)

    def side_of(self, p, tol):
        """The side of this shape that point ``p`` lies on, or None."""
        q = _sub(p, self.at)
        if self.kind == "sphere":
            return "side" if abs(math.hypot(*q) - self.d / 2) < tol else None
        if self.kind == "box":
            if any(not -tol < c < s + tol for c, s in zip(q, self.size)):
                return None
            for i, (c, s) in enumerate(zip(q, self.size)):
                if abs(c) < tol:
                    return _SIDES["box"][2 * i]
                if abs(c - s) < tol:
                    return _SIDES["box"][2 * i + 1]
            return None
        length = math.hypot(*self.axis)
        along = _dot(q, self.axis) / length
        r = math.sqrt(max(_dot(q, q) - along ** 2, 0.0))
        if not -tol < along < length + tol or r > self.d / 2 + tol:
            return None
        if abs(along) < tol:
            return "bottom"
        if abs(along - length) < tol:
            return "top"
        return "side" if abs(r - self.d / 2) < tol else None


def _point(p, what):
    p = tuple(float(c) for c in p)
    if len(p) != 3:
        raise GeometryError(f"{what}: expected (x, y, z), got {p}")
    return p


class Geometry:
    """What a geometry script writes into (``g``)."""

    def __init__(self):
        self.shapes: list[_Shape] = []
        self.channels: dict[str, Channel] = {}
        self._rings: list[tuple] = []          # (centre, axis, radius) on channel walls
        self._surfaces: list[dict] = []
        self._refine: list[tuple] = []
        self._size = None

    # -- shapes -------------------------------------------------------------
    def _add(self, shape, *lengths):
        if not shape.name or any(c in shape.name for c in "*?[] "):
            raise GeometryError(f"shape name {shape.name!r}: use letters, digits and _")
        for v in lengths:
            if not v > 0:
                raise GeometryError(f"shape {shape.name!r}: every size must be positive, got {v:g}")
        if any(s.name == shape.name and s.hole != shape.hole for s in self.shapes):
            raise GeometryError(f"{shape.name!r} is both a solid and a hole")
        self.shapes.append(shape)

    def box(self, name, size, at=(0, 0, 0), hole=False):
        """A box with edges ``size``; ``at`` is its corner with the lowest x, y, z.
        Sides: left/right (x), front/back (y), bottom/top (z)."""
        size = _point(size, f"size of {name!r}")
        self._add(_Shape(name, "box", hole, _point(at, f"at of {name!r}"), size=size), *size)

    def cylinder(self, name, d, h, at=(0, 0, 0), axis=(0, 0, 1), hole=False):
        """A cylinder of diameter ``d`` and length ``h`` along ``axis``; ``at`` is
        the centre of its bottom.  Sides: side, bottom, top."""
        axis = _point(axis, f"axis of {name!r}")
        norm = math.hypot(*axis)
        if not norm:
            raise GeometryError(f"shape {name!r}: axis must not be zero")
        self._add(_Shape(name, "cylinder", hole, _point(at, f"at of {name!r}"),
                         axis=tuple(h * c / norm for c in axis), d=d), d, h)

    def sphere(self, name, d, at=(0, 0, 0), hole=False):
        """A sphere of diameter ``d`` around ``at``.  Side: side."""
        self._add(_Shape(name, "sphere", hole, _point(at, f"at of {name!r}"), d=d), d)

    def channel(self, name, d, start, end, segments=1, extend=0.0):
        """A round hole for a 1-D pipe, from ``start`` to ``end``, in ``segments``
        equal pieces.  ``extend`` drills it further at both ends; the wall there
        is the surface ``<name>_ends``, which does not touch the pipe."""
        start, end = _point(start, f"start of {name!r}"), _point(end, f"end of {name!r}")
        length, segments = math.dist(start, end), int(segments)
        if not length or segments < 1:
            raise GeometryError(f"channel {name!r}: needs a length and at least one segment")
        if extend < 0:
            raise GeometryError(f"channel {name!r}: extend must not be negative")
        if name in self.channels:
            raise GeometryError(f"two channels are named {name!r}")
        axis = tuple(c / length for c in _sub(end, start))

        def along(s):
            return tuple(p + s * c for p, c in zip(start, axis))
        self.cylinder(name, d, length, start, axis, hole=True)
        if extend:
            self.cylinder(f"{name}_ends", d, extend, along(-extend), axis, hole=True)
            self.cylinder(f"{name}_ends", d, extend, end, axis, hole=True)
        self._rings += [(along(k * length / segments), axis, d / 2) for k in range(1, segments)]
        self.channels[name] = Channel(name, float(d), start, end, segments)

    # -- positions ----------------------------------------------------------
    @staticmethod
    def ring(n, radius, centre=(0, 0), first=0.0):
        """``n`` points (x, y) evenly on a circle; ``first`` angle in degrees."""
        return [(centre[0] + radius * math.cos(math.radians(first) + 2 * math.pi * k / n),
                 centre[1] + radius * math.sin(math.radians(first) + 2 * math.pi * k / n))
                for k in range(int(n))]

    @staticmethod
    def grid(nx, ny, dx, dy, centre=(0, 0)):
        """``nx`` x ``ny`` points (x, y) with spacing ``dx``, ``dy``."""
        return [(centre[0] + (i - (nx - 1) / 2) * dx, centre[1] + (j - (ny - 1) / 2) * dy)
                for j in range(int(ny)) for i in range(int(nx))]

    # -- names and mesh -----------------------------------------------------
    def surface(self, name, of, side=None, inside=False):
        """Name faces that lie on shape ``of`` (a name or pattern like ``rod_*``),
        optionally only on one ``side``.  ``inside=True``: the faces between two
        regions instead of the outside ones."""
        shapes = [s for s in self.shapes if fnmatch.fnmatchcase(s.name, of)]
        if not shapes:
            raise GeometryError(f"surface {name!r}: no shape {of!r} so far; "
                                f"shapes: {sorted({s.name for s in self.shapes})}")
        sides = sorted({x for s in shapes for x in _SIDES[s.kind]})
        if side is not None and side not in sides:
            raise GeometryError(f"surface {name!r}: {of!r} has no side {side!r}; sides: {sides}")
        self._surfaces.append(dict(name=name, of=of, side=side, inside=inside))

    def mesh_size(self, size):
        """The largest element size."""
        if not size > 0:
            raise GeometryError("mesh_size must be positive")
        self._size = float(size)

    def refine(self, of, size, growth=0.5):
        """Elements of ``size`` at the faces on shape ``of`` (name or pattern),
        growing by ``growth`` per metre of distance up to `mesh_size`."""
        if not size > 0 or not growth > 0:
            raise GeometryError(f"refine {of!r}: size and growth must be positive")
        if not any(fnmatch.fnmatchcase(s.name, of) for s in self.shapes):
            raise GeometryError(f"refine: no shape {of!r} so far; "
                                f"shapes: {sorted({s.name for s in self.shapes})}")
        self._refine.append((of, float(size), float(growth)))

    @property
    def regions(self) -> list[str]:
        """The names of the solids."""
        return list(dict.fromkeys(s.name for s in self.shapes if not s.hole))

    def _check(self):
        if not self.regions:
            raise GeometryError("the script adds no solid shape")
        if self._size is None:
            raise GeometryError("the script sets no mesh_size")

    # -- gmsh ---------------------------------------------------------------
    def _solids(self, occ):
        """Add everything to gmsh; the owner (region) of each volume."""
        solid = [s for s in self.shapes if not s.hole]
        tags = [(3, s.add(occ)) for s in solid]
        pieces = [[t] for t in tags]
        if len(tags) > 1:
            pieces = occ.fragment(tags[:1], tags[1:])[1]
        owner = {v: s.name for s, vs in zip(solid, pieces) for v in vs}     # the later wins

        def follow(came_from):
            return {v: owner[old] for old, now in zip(list(owner), came_from)
                    for v in now if v[0] == 3}
        holes = [(3, s.add(occ)) for s in self.shapes if s.hole]
        if holes:
            owner = follow(occ.cut(list(owner), holes)[1])
        rings = [(1, occ.addCircle(*c, r, zAxis=list(axis))) for c, axis, r in self._rings]
        if rings:
            owner = follow(occ.fragment(list(owner), rings)[1])
        # what is left of the rings where they cut nothing
        occ.remove([e for dim in (2, 1, 0) for e in occ.getEntities(dim)], recursive=False)
        occ.synchronize()
        gone = set(self.regions) - set(owner.values())
        if gone:
            raise GeometryError(f"nothing is left of {sorted(gone)}: later shapes or holes "
                                "cover it completely")
        return owner

    def _faces(self, model, owner):
        """Per face: is it outside, and on which (shape, side)s it lies."""
        box = model.getBoundingBox(-1, -1)
        tol = 1e-6 * math.dist(box[:3], box[3:])
        outside = {t for _, t in model.getBoundary(list(owner), combined=True, oriented=False)}
        every = {t for _, t in model.getBoundary(list(owner), combined=False, oriented=False)}
        out = {}
        for tag in sorted(every):
            p = _point_in_face(model, tag)
            on = [(s, s.side_of(p, tol)) for s in self.shapes]
            out[tag] = (tag in outside, [(s, side) for s, side in on if side])
        return out

    def _named(self, faces):
        """Surface name -> faces.  Each face has one name."""
        names, claimed = {}, {}
        for q in self._surfaces:
            hit = [t for t, (outside, on) in faces.items() if outside != q["inside"] and any(
                fnmatch.fnmatchcase(s.name, q["of"]) and q["side"] in (None, side)
                for s, side in on)]
            if not hit:
                where = "between two regions" if q["inside"] else "on the outside"
                raise GeometryError(f"surface {q['name']!r}: no face {where} lies on "
                                    f"{q['of']!r}" + (f", side {q['side']!r}" if q["side"] else ""))
            for t in hit:
                if claimed.setdefault(t, q["name"]) != q["name"]:
                    raise GeometryError(f"surfaces {claimed[t]!r} and {q['name']!r} both "
                                        "claim the same face")
            names.setdefault(q["name"], set()).update(hit)
        for t, (outside, on) in faces.items():
            if outside and t not in claimed:
                hole = next((s.name for s, _ in on if s.hole), OUTER)
                names.setdefault(hole, set()).add(t)
        missing = [c for c in self.channels if c not in names]
        if missing:
            raise GeometryError(f"channels {missing} touch no solid, or lie inside another hole")
        return {n: sorted(t) for n, t in names.items()}

    def build(self, model, mesh=True):
        """Geometry, physical groups and mesh in a `gmsh.model`.  Returns the
        volume of each region and the area of each surface."""
        self._check()
        occ = model.occ
        owner = self._solids(occ)
        faces = self._faces(model, owner)
        surfaces = self._named(faces)
        regions = {}
        for (_, t), name in owner.items():
            regions.setdefault(name, []).append(t)
        for dim, groups in ((3, regions), (2, surfaces)):
            for i, (name, tags) in enumerate(sorted(groups.items()), start=1):
                model.addPhysicalGroup(dim, tags, i, name=name)
        if mesh:
            self._mesh(model, faces)
        return {"regions": {n: sum(occ.getMass(3, t) for t in ts) for n, ts in regions.items()},
                "surfaces": {n: sum(occ.getMass(2, t) for t in ts) for n, ts in surfaces.items()}}

    def _mesh(self, model, faces):
        import gmsh
        for opt in ("ExtendFromBoundary", "FromPoints", "FromCurvature"):
            gmsh.option.setNumber(f"Mesh.MeshSize{opt}", 0)
        gmsh.option.setNumber("Mesh.MeshSizeMax", self._size)
        gmsh.option.setNumber("Mesh.LcIntegrationPrecision", 1e-4)    # (default: very slow)
        field, limits = model.mesh.field, []
        wanted = list(self._refine)
        # a round shape needs at least 8 edges around it, or the mesh may fail
        for s in self.shapes:
            if s.d and math.pi * s.d / 8 < self._size:
                wanted.append((s.name, math.pi * s.d / 8, 0.5))
        for of, size, growth in dict.fromkeys(wanted):
            tags = [t for t, (_, on) in faces.items()
                    if any(fnmatch.fnmatchcase(s.name, of) for s, _ in on)]
            if not tags or size >= self._size:
                continue
            dist = field.add("Distance")
            field.setNumbers(dist, "SurfacesList", tags)
            field.setNumber(dist, "Sampling", 20)
            grow = field.add("Threshold")
            for option, value in (("InField", dist), ("SizeMin", size), ("SizeMax", self._size),
                                  ("DistMin", 0.0), ("DistMax", (self._size - size) / growth)):
                field.setNumber(grow, option, value)
            limits.append(grow)
        if limits:
            smallest = field.add("Min")
            field.setNumbers(smallest, "FieldsList", limits)
            field.setAsBackgroundMesh(smallest)
        model.mesh.generate(3)


def _point_in_face(model, tag):
    """A point inside face ``tag``, away from its edges."""
    (u0, v0), (u1, v1) = model.getParametrizationBounds(2, tag)
    for n in (2, 5, 11, 23, 47, 95, 191):
        grid = [c for i in range(1, n) for j in range(1, n)
                for c in (u0 + (u1 - u0) * i / n, v0 + (v1 - v0) * j / n)]
        for k in range(0, len(grid), 2):
            if model.isInside(2, tag, grid[k:k + 2], parametric=True):
                return tuple(model.getValue(2, tag, grid[k:k + 2]))
    raise GeometryError(f"face {tag} is too thin to identify")


class GeometryScript:
    """A geometry function with its parameters (made by `geometry`).

    Callable as ``script(gmsh_model, **values)``, so it is also a mesh plugin."""

    def __init__(self, fn, path=None):
        self.fn, self._path = fn, path
        self.__name__ = self.__qualname__ = fn.__name__
        self.__module__, self.__doc__ = fn.__module__, fn.__doc__
        self.parameters: dict[str, Size] = {}
        self.defaults: dict[str, float] = {}
        args = list(inspect.signature(fn, eval_str=True).parameters.values())
        for a in args[1:]:
            if not isinstance(a.annotation, Size) or a.default is a.empty:
                raise GeometryError(f"{fn.__name__}: parameter {a.name!r} needs a description "
                                    "and a default: name: Size(\"what it is\", \"m\", min, max) = value")
            self.parameters[a.name], self.defaults[a.name] = a.annotation, a.default
        try:
            source = inspect.getsource(fn)
        except OSError:
            code = fn.__code__           # (typed in: no text to be had)
            source = repr((code.co_code, code.co_names, [
                c for c in code.co_consts if isinstance(c, (int, float, str, tuple))]))
        #: changes with the text of the script and of this module
        self.version = hashlib.sha1((source + Path(__file__).read_text()).encode()).hexdigest()[:12]

    def __reduce__(self):                 # (the mesher runs in a process of its own)
        if self._path:
            return load_geometry, (self._path, self.__name__)
        return self.__qualname__

    def __repr__(self):
        return f"<geometry {self.__name__}({', '.join(self.parameters)})>"

    def values(self, **values) -> dict:
        """All parameter values: the defaults with ``values``, checked."""
        unknown = set(values) - set(self.defaults)
        if unknown:
            raise GeometryError(f"{self.__name__} has no parameter {sorted(unknown)}; "
                                f"it has {list(self.defaults)}")
        out = {}
        for name, default in self.defaults.items():
            v, spec = values.get(name, default), self.parameters[name]
            if isinstance(default, int) and not isinstance(default, bool):
                if v != int(v):
                    raise GeometryError(f"{name} must be a whole number, got {v}")
                v = int(v)
            elif isinstance(default, float):
                v = float(v)
            if (spec.min is not None and v < spec.min) or (spec.max is not None and v > spec.max):
                raise GeometryError(f"{name} = {v:g} {spec.unit} is outside "
                                    f"{spec.min} .. {spec.max} ({spec.description})")
            out[name] = v
        return out

    def record(self, **values) -> Geometry:
        """Run the script; needs no gmsh."""
        g = Geometry()
        self.fn(g, **self.values(**values))
        g._check()
        return g

    def channels(self, **values) -> dict[str, Channel]:
        return self.record(**values).channels

    def __call__(self, model, **values):
        self.record(**values).build(model)

    def report(self, **values) -> dict:
        """Volume of each region and area of each surface, without a mesh.  Uses
        gmsh in this process."""
        import gmsh
        started = not gmsh.isInitialized()
        if started:
            gmsh.initialize(interruptible=False)
        before = gmsh.model.getCurrent()
        terminal = gmsh.option.getNumber("General.Terminal")
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("hydrogen_report")
        try:
            return self.record(**values).build(gmsh.model, mesh=False)
        finally:
            gmsh.model.remove()
            gmsh.option.setNumber("General.Terminal", terminal)
            if started:
                gmsh.finalize()
            else:
                gmsh.model.setCurrent(before)

    def check(self) -> list[str]:
        """Build the default geometry, and that with each parameter at its lowest
        and highest value.  Returns what fails (empty: nothing)."""
        cases = [{}] + [{n: v} for n, s in self.parameters.items()
                        for v in (s.min, s.max) if v is not None]
        problems = []
        for case in cases:
            try:
                self.report(**case)
            except Exception as exc:      # noqa: BLE001 -- gmsh raises plain Exception
                problems.append(f"{case or 'defaults'}: {exc}")
        return problems

    def mesh(self, comm=None, **values):
        """The `FEMMesh` for these values.  One cache folder per geometry; an
        edited script meshes anew."""
        from mpi4py import MPI

        from ..plotting import local_results_path
        from .mesh import FEMMesh
        comm = comm or MPI.COMM_WORLD
        values = self.values(**values)
        key = hashlib.sha1(repr((self.version, sorted(values.items()))).encode()).hexdigest()[:16]
        root = Path(local_results_path("fem_meshes", self.__name__))
        fm = FEMMesh.from_gmsh(self, root / key, comm, kwargs=values, key=key)
        if comm.rank == 0:
            (root / key / "names.json").touch()
            kept = sorted(root.glob("*/names.json"), key=lambda p: -p.stat().st_mtime)
            for old in kept[MESH_CACHE_KEEP:]:
                shutil.rmtree(old.parent, ignore_errors=True)
        return fm


def geometry(fn) -> GeometryScript:
    """Decorator: make a function ``fn(g, name: Size(...) = default, ...)`` a
    `GeometryScript`."""
    return GeometryScript(fn)


def load_geometry(path, name=None) -> GeometryScript:
    """The geometry script in the Python file ``path`` (``name`` if it has
    several).  This runs the file: load only scripts you trust."""
    path = str(Path(path).resolve())
    space = {"__name__": "hydrogen_geometry_script", "__file__": path}
    text = Path(path).read_text()
    exec(compile(text, path, "exec"), space)          # noqa: S102
    found = {k: v for k, v in space.items() if isinstance(v, GeometryScript)}
    if name is None and len(found) == 1:
        name = next(iter(found))
    if name not in found:
        raise GeometryError(f"{path}: expected one @geometry function"
                            + (f" named {name!r}" if name else "") + f", found {sorted(found)}")
    script = found[name]
    script._path = path
    script.version = hashlib.sha1((script.version + text).encode()).hexdigest()[:12]
    return script
