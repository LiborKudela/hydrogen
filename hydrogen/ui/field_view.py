"""3-D view of the model's FEM blocks: the mesh, or a field on it, cut open.

:class:`FieldView` is the content of a canvas plot object (kind ``"field3d"``),
next to the table and the charts of :mod:`hydrogen.ui.plots`.  On the canvas it
shows the picture, a time slider and the position of the cut; everything else is
in its right-click menu, and as ordinary controls in the pop-out window.

Data comes from the host through a :class:`_Loader`, which keeps a
copy of the stored times, so that moving through them never waits for the
solver.  Cutting and drawing happen here: PyVista renders off-screen into an image.  PyVista is imported when the first picture is drawn; without it
the view says so and the rest of the UI is unaffected.
"""

from __future__ import annotations

import copy
import itertools
import math
import os
import tempfile
import threading
from collections import Counter

import numpy as np

from ..plotting import local_results_path
from ..service.prepare_job import read_mesh_file
from . import theme
from .qt import QtCore, QtGui, QtWidgets, Signal, exec_
from .timeunits import time_text

__all__ = ["FieldView", "MeshPreviewDialog", "time_text"]

#: colours of the regions, in the order the block names them
_REGION_COLORS = ["#d2a868", "#9fb6c9", "#c8553d", "#6a9f6a", "#8d78b5",
                  "#c98fb0", "#5fa8a3", "#a8a05a"]
#: colours of the surfaces, likewise
_SURFACE_COLORS = ["#8fa3b5", "#4c78a8", "#f58518", "#54a24b", "#e45756", "#b279a2",
                   "#eeca3b", "#72b7b2", "#9d755d", "#ff9da6", "#2f6f6a", "#7f5fc4"]
#: what has no surface tag: the faces a cut or a hidden region opens
UNTAGGED = "no tag"
_UNTAGGED_COLOR = "#dcdcd6"
#: the same when the colours are those of the pipe segments
UNCOUPLED = "not coupled"
#: what can colour the mesh: menu text, and the setting with the names hidden
MESH_BY = {"regions": ("Mesh, by region", "hidden"),
           "surfaces": ("Mesh, by surface", "hidden_surfaces"),
           "segments": ("Mesh, by pipe segment", "hidden_bundles")}
COLOR_MAPS = ["plasma", "viridis", "inferno", "coolwarm", "turbo", "gray"]
CUTS = [("none", "No cut"), ("x", "Across x"), ("y", "Across y"),
        ("z", "Across z (height)"), ("angle", "Vertical, at an angle")]
#: widest half angle of the perspective camera: wider would distort the body
_LENS = math.tan(math.radians(15))
_VTK_CELL = {"triangle": 5, "quadrilateral": 9, "tetrahedron": 10,
             "hexahedron": 12, "prism": 13, "pyramid": 14, "interval": 3}

DEFAULTS = {
    "title": "3-D view", "block": "", "field": "", "mesh_only": False,
    "mesh_by": "regions",        # one of MESH_BY
    "hidden_surfaces": [], "hidden_bundles": [],
    "whole": True,               # a slice of a symmetric body: draw all of it
    "hidden": [], "edges": False, "cmap": "plasma", "celsius": True,
    "range": None,               # None: from the data shown; else [low, high]
    "cut": "y", "cut_at": 0.0,   # -1..1 across the body
    "cut_angle": 45.0, "cut_keep": True, "flip": False, "camera": None,
    # whole cells at the cut instead of a flat face: of a field, and of the mesh
    "crinkle": False, "crinkle_mesh": True,
    "perspective": False,
}


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
class _History:
    """This process's copy of one field's stored times, in a temporary file."""

    def __init__(self):
        self.version, self.times = None, []
        self._slots: dict = {}               # time -> place in the file
        self._file, self._row = None, None   # (type, shape) of one time's values
        self._last = (None, None)
        self._lock = threading.Lock()        # filled and read on different threads

    def lacking(self, first=None, limit=200):
        """Times the host has and this copy does not, ``first`` before others."""
        with self._lock:
            out = [t for t in reversed(self.times) if t not in self._slots]
        if first in out:
            out.remove(first)
            out.insert(0, first)
        return out[:limit]

    def add(self, answer):
        """Take in an answer of ``fem_history``."""
        with self._lock:
            if answer["version"] != self.version:
                self.version, self._slots, self._last = answer["version"], {}, (None, None)
            self.times = list(answer["times"])
            known = set(self.times)          # a long run thins out its snapshots
            self._slots = {t: k for t, k in self._slots.items() if t in known}
            if not answer["got"]:
                return
            values = answer["values"]
            if self._file is None:
                folder = os.path.dirname(local_results_path("fem_fields", "x"))
                self._file = tempfile.TemporaryFile(dir=folder)
            self._row = values.dtype, values.shape[1:]
            used = set(self._slots.values())
            free = (k for k in itertools.count() if k not in used)
            for t, row in zip(answer["got"], values):
                if t in known and t not in self._slots:
                    self._slots[t] = k = next(free)
                    self._file.seek(k * row.nbytes)
                    self._file.write(row.tobytes())

    def read(self, index):
        """(version, times, index, values) of the stored time ``index``, counted
        from the end if negative; values is None while they are not here."""
        with self._lock:
            n = len(self.times)
            if not n:
                return self.version, [], -1, None
            index = max(-n, min(index, n - 1)) % n
            t = self.times[index]
            if t not in self._slots:
                return self.version, self.times, index, None
            if self._last[0] != t:           # the same array while nothing changes
                dtype, shape = self._row
                size = int(np.prod(shape)) * dtype.itemsize
                self._file.seek(self._slots[t] * size)
                self._last = t, np.frombuffer(self._file.read(size), dtype).reshape(shape)
            return self.version, self.times, index, self._last[1]

    def close(self):
        with self._lock:
            if self._file is not None:
                self._file.close()
            self._file, self._slots, self.times = None, {}, []


class _Loader(QtCore.QObject):
    """Keeps a copy of what a view may want to show.

    The host answers only between two steps, which can be many seconds apart.
    So a thread does the asking, one request per step, and collects every stored
    time; what is here already is shown at once, without the host."""

    loaded = Signal(object)
    _news = Signal()                         # from the thread to the window's

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self._session = session
        self._want = ("", "", -1)            # block, field, snapshot index
        self._wake = threading.Event()
        self._stop = False
        self._sysp = None
        self._blocks: dict = {}
        self._meshes: dict = {}
        self._histories: dict = {}           # (block, field) -> _History
        self._problem = {"status": "not built"}
        self._sent = None
        self._news.connect(self._show)
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="hydrogen-field-loader")

    def start(self):
        """Begin, once `loaded` is connected: nothing is sent twice."""
        self._thread.start()

    def want(self, block, field, index):
        new = (block, field, index)
        if new != self._want:
            self._want, self._sent = new, None
            self._show()
            self._wake.set()

    def stop(self):
        self._stop = True
        self._wake.set()
        if not self._thread.is_alive():
            self._forget()

    def _forget(self):
        self._blocks, self._meshes = {}, {}
        old, self._histories = self._histories, {}
        for h in old.values():
            h.close()

    def _loop(self):
        while not self._stop:
            more = False
            try:
                more = self._cycle()
            except Exception:  # noqa: BLE001 - host busy, rebuilding or gone
                pass
            self._wake.wait(0.05 if more else 0.4)
            self._wake.clear()
        self._forget()

    def _tell(self, problem=None):
        self._problem = problem
        if not self._stop:
            try:
                self._news.emit()
            except RuntimeError:             # the view was deleted meanwhile
                self._stop = True

    def _choice(self):
        """(block, field, index) to show, with the first ones where none is chosen."""
        block, field, index = self._want
        block = block or next(iter(self._blocks), "")
        fields = self._blocks.get(block, {"fields": {}})["fields"]
        if field not in fields:
            field = next(iter(fields), "")
        return block, field, index

    def _cycle(self):
        """Ask the host for what is new; true if there is more to fetch."""
        sysp = self._session.sysp
        if sysp is not self._sysp:
            self._sysp = sysp
            self._forget()
        if sysp is None:
            return self._tell({"status": "not built"})
        if not self._blocks:
            self._blocks = sysp.fem_blocks()
        if not self._blocks:
            return self._tell({"status": "no FEM block"})
        block, field, index = self._choice()
        if block not in self._blocks:        # never another model's data instead
            return self._tell({"status": "not in the model", "blocks": self._blocks,
                               "block": block})
        mesh_id = self._blocks[block]["fields"][field]["mesh"]
        if (block, mesh_id) not in self._meshes:
            self._meshes[block, mesh_id] = sysp.fem_mesh(block, mesh_id)
        history = self._histories.setdefault((block, field), _History())
        _, times, at, _ = history.read(index)
        history.add(sysp.fem_history(
            block, field, version=history.version, after=times[-1] if times else None,
            times=history.lacking(first=times[at] if times else None)))
        self._tell()
        return bool(history.lacking(limit=1))

    def _show(self):
        """Send the view what it wants, if that is here.  On the window's thread."""
        if self._stop:
            return
        state = self._problem
        if state is None:
            block, field, index = self._choice()
            history = self._histories.get((block, field))
            if history is None:
                return                       # its data is still to come
            info = self._blocks[block]["fields"][field]
            mesh_key = (block, info["mesh"])
            version, times, index, values = history.read(index)
            if times and values is None:
                return
            state = {"status": "ok", "blocks": self._blocks, "block": block,
                     "field": field, "unit": info["unit"], "mesh_key": mesh_key,
                     "mesh": self._meshes[mesh_key], "version": version, "times": times,
                     "count": len(times), "index": index, "values": values}
            if times:
                state["time"] = times[index]
        # by time, not index: a long run thins out its snapshots
        key = tuple(state.get(k) for k in ("status", "block", "field", "version",
                                           "index", "time", "count", "mesh_key"))
        if key != self._sent:
            self._sent = key
            self.loaded.emit(state)


# --------------------------------------------------------------------------- #
# drawing
# --------------------------------------------------------------------------- #
class _Scene:
    """One mesh with one set of node values, drawn off-screen by PyVista."""

    def __init__(self):
        import pyvista as pv
        self.pv = pv
        self.plotter = pv.Plotter(off_screen=True, window_size=(200, 200))
        self.plotter.enable_parallel_projection()
        self._mesh, self._copies = None, None
        self._grid = None
        self._bodies: dict = {}
        self._crinkled = (None, None)        # (what for, surface of whole cells)
        self._has_camera = False
        self._version = None
        self._painted = False
        self.range = (0.0, 1.0)

    def close(self):
        self.plotter.close()

    def set_mesh(self, mesh, whole=False):
        copies = (mesh.get("copies") or None) if whole else None
        if mesh is self._mesh and copies == self._copies:
            return
        if self._mesh is not None and copies != self._copies:
            self._has_camera = False         # another body to look at
        self._mesh, self._copies = mesh, copies
        points = np.asarray(mesh["points"], dtype=float)
        cells = np.asarray(mesh["cells"], dtype=np.int64)
        region, node = np.asarray(mesh["region"]), np.arange(len(points))
        if copies:
            turned = cells.copy()            # a mirrored tetrahedron, right side out
            if mesh["cell_type"] == "tetrahedron":
                turned[:, [0, 1]] = turned[:, [1, 0]]
            cells = np.vstack([k * len(points) + (turned if np.linalg.det(m) < 0 else cells)
                               for k, m in enumerate(copies)])
            points = np.vstack([points @ np.transpose(m) for m in copies])
            region, node = np.tile(region, len(copies)), np.tile(node, len(copies))
        self._region = region
        self._points, self._cells = points, cells
        n = cells.shape[1]
        conn = np.hstack([np.full((len(cells), 1), n, np.int64), cells]).ravel()
        kind = np.full(len(cells), _VTK_CELL[mesh["cell_type"]], np.uint8)
        self._grid = self.pv.UnstructuredGrid(
            conn, kind, points)
        self._grid.cell_data["region"] = region
        # which mesh point each point is; stays right through every extraction
        self._grid.point_data["node"] = node
        facets = mesh.get("facets")
        self._tagged = None
        if facets is not None and len(facets):
            keys = self._face_keys(np.asarray(facets, dtype=np.int64))
            order = np.argsort(keys)
            self._tagged = keys[order], order
        self._bodies, self._crinkled = {}, (None, None)

    def _face_keys(self, nodes):
        """One number per face (rows of mesh points), whatever their order.
        Three points settle which face it is."""
        n = np.sort(nodes, axis=1)
        return (n[:, 0] * self._grid.n_points + n[:, 1]) * self._grid.n_points + n[:, 2]

    def _facet_of(self, surf):
        """Index of the tagged facet each face of ``surf`` is, or -1."""
        out = np.full(surf.n_cells, -1)
        if self._tagged is None:
            return out
        keys, index = self._tagged
        node = np.asarray(surf.point_data["node"])
        polys = surf.GetPolys()
        conn = self.pv.convert_array(polys.GetConnectivityArray())
        start = self.pv.convert_array(polys.GetOffsetsArray())
        size = np.diff(start)
        for k in np.unique(size):
            rows = np.flatnonzero(size == k)
            mine = self._face_keys(node[conn[start[rows][:, None] + np.arange(k)]])
            at = np.minimum(np.searchsorted(keys, mine), len(keys) - 1)
            found = keys[at] == mine
            out[rows[found]] = index[at[found]]
        return out

    def _body(self, hidden):
        """(visible cells, their outer surface), both naming the mesh points
        they came from; kept, as only the values change with time."""
        hidden = frozenset(hidden)
        if hidden not in self._bodies:
            names = self._mesh["regions"]
            off = [i for i, r in enumerate(names) if r in hidden]
            keep = np.flatnonzero(~np.isin(self._region, off))
            grid = self._grid.extract_cells(keep)
            surf = grid.extract_surface(algorithm="dataset_surface") if len(keep) else None
            point_of = np.asarray(grid.point_data["node"])
            self._bodies = {hidden: (grid, point_of, surf, keep)}
        return self._bodies[hidden]

    def _crinkle(self, hidden, plane, keep_body):
        """Surface of the whole cells at and behind the cut, or without
        ``keep_body`` of those at it; None if there are none.  Kept, as only the
        values change with time."""
        key = (frozenset(hidden), *plane[0], *plane[1], keep_body)
        if self._crinkled[0] != key:
            grid, _, _, keep = self._body(hidden)
            side = (self._points - plane[1]) @ plane[0]
            # cells that only touch the plane from the other side stay out
            near = 1e-6 * np.ptp(side)
            side = side[self._cells[keep]]
            on = side.max(axis=1) > near
            if not keep_body:
                on &= side.min(axis=1) <= near
            on = np.flatnonzero(on)
            self._crinkled = key, (grid.extract_cells(on).extract_surface(
                algorithm="dataset_surface") if len(on) else None)
        return self._crinkled[1]

    def _labels(self, surf, s):
        """Per face of ``surf``: which label colours it, which name pointing at
        it gives, and whether it is hidden."""
        by, mesh = s["mesh_by"], self._mesh
        if by == "regions":                  # (hidden ones are not in ``surf``)
            region = np.asarray(surf.cell_data["region"])
            return region, region, np.zeros(len(region), bool)
        what = self._facet_of(surf)
        what = np.where(what < 0, -1, mesh["surface" if by == "surfaces" else "patch"][what])
        if by == "surfaces":
            label, group = what, mesh["surfaces"]
        else:                                # (-1 picks the last: what is not coupled)
            label = np.array([p["segment"] for p in mesh["patches"]] + [-1])[what]
            group = [p["bundle"] for p in mesh["patches"]]
        rest = UNTAGGED if by == "surfaces" else UNCOUPLED
        hidden = s[MESH_BY[by][1]]
        return label, what, np.array([g in hidden for g in [*group, rest]])[what]

    def plane(self, s):
        """(normal, origin) of the cut, or None."""
        if s["cut"] == "none":
            return None
        a = math.radians(s["cut_angle"])
        normal = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1),
                  "angle": (-math.sin(a), math.cos(a), 0)}[s["cut"]]
        normal = np.array(normal, dtype=float)
        p = self._grid.points @ normal
        mid, half = 0.5 * (p.max() + p.min()), 0.5 * (p.max() - p.min())
        # never exactly on the end faces, where the cut would be empty
        origin = normal * (mid + 0.998 * half * float(s["cut_at"]))
        # the side kept is the one behind the cut as first seen: from the front
        # and above, so the lower part of a horizontal cut
        flip = bool(s["flip"]) != (s["cut"] == "z")
        return (-normal if flip else normal), origin

    def draw(self, s, values, colors, size, version):
        """RGB image of ``size`` for the view settings ``s``.  With the same
        ``version`` as before only the camera has moved."""
        if version != self._version:
            self._version = version
            self._compose(s, values, colors)
        if not self._has_camera:
            self.set_camera(s["camera"])
        self._lens(s["perspective"])
        self.plotter.renderer.ResetCameraClippingRange(self._grid.bounds)
        self.plotter.window_size = size
        return self.plotter.screenshot(None, return_img=True)

    def _compose(self, s, values, colors):
        self._names = (patch_texts(self._mesh) if s["mesh_by"] == "segments" else
                       [name for name, _ in mesh_labels(self._mesh, s["mesh_by"])])
        self._painted = values is not None
        pl = self.plotter
        pl.clear_actors()
        pl.set_background(colors["bg"])
        grid, point_of, surf, keep = self._body(s["hidden"])
        plane = self.plane(s)
        light = dict(ambient=0.45, diffuse=0.6, specular=0.0, show_scalar_bar=False,
                     reset_camera=False)
        if surf is None:
            pass
        elif values is None:
            for part, color in self._mesh_parts(s, grid, surf, plane):
                # small cells are mostly edges: these keep the colour too
                edge = (QtGui.QColor(color).darker(140).name()
                        if s["mesh_by"] != "regions" else colors["edge"])
                pl.add_mesh(part, color=color, show_edges=True, edge_color=edge,
                            line_width=1, **light)
        else:
            shown = values[point_of]
            lo, hi = s["range"] or (float(shown.min()), float(shown.max()))
            if hi - lo < 1e-9 * max(1.0, abs(hi)):
                lo, hi = lo - 0.5, hi + 0.5
            self.range = (lo, hi)
            paint = dict(scalars="value", cmap=s["cmap"], clim=(lo, hi), n_colors=256,
                         show_edges=s["edges"], edge_color=colors["edge"], **light)
            if plane is None:
                surf.point_data["value"] = values[surf.point_data["node"]]
                pl.add_mesh(surf, **paint)
            elif s["crinkle"]:
                surf = self._crinkle(s["hidden"], plane, s["cut_keep"])
                if surf is not None:
                    surf.point_data["value"] = values[surf.point_data["node"]]
                    pl.add_mesh(surf, **paint)
            else:
                grid.point_data["value"] = shown
                face = grid.slice(normal=plane[0], origin=plane[1])
                if face.n_cells:
                    pl.add_mesh(face, **paint)
                if s["cut_keep"]:
                    surf.point_data["value"] = values[surf.point_data["node"]]
                    half = surf.clip(normal=plane[0], origin=plane[1], invert=False)
                    if half.n_cells:
                        pl.add_mesh(half, **paint)

    def _mesh_parts(self, s, grid, surf, plane):
        """``[(faces, colour), ...]`` of the mesh itself."""
        pieces = []                          # faces, and `_labels` of them
        if plane is None or s["crinkle_mesh"]:
            if plane is not None:
                surf = self._crinkle(s["hidden"], plane, s["cut_keep"])
            if surf is not None:
                pieces.append((surf, self._labels(surf, s)))
        else:
            if s["cut_keep"]:
                # labelled before the cut, which makes new points
                label, what, off = self._labels(surf, s)
                surf.cell_data["label"], surf.cell_data["what"] = label, what
                surf.cell_data["off"] = off.astype(np.uint8)
                half = surf.clip(normal=plane[0], origin=plane[1], invert=False)
                if half.n_cells:
                    pieces.append((half, [np.asarray(half.cell_data[k])
                                          for k in ("label", "what", "off")]))
            # one polygon per cell cut, so that the edges are those of the cells
            face = grid.slice(normal=plane[0], origin=plane[1], generate_triangles=False)
            if face.n_cells and s["mesh_by"] == "regions":
                pieces.append((face, self._labels(face, s)))
            elif face.n_cells:               # no surface of the mesh
                rest = UNTAGGED if s["mesh_by"] == "surfaces" else UNCOUPLED
                none = np.full(face.n_cells, -1)
                hidden = rest in s[MESH_BY[s["mesh_by"]][1]]
                pieces.append((face, (none, none, np.full(face.n_cells, hidden))))
        out = []
        for faces, (label, what, off) in pieces:
            faces.cell_data["what"] = what   # for `pick`
            for i, (name, color) in enumerate(mesh_labels(self._mesh, s["mesh_by"])):
                rest = name in (UNTAGGED, UNCOUPLED)
                part = faces.extract_cells(
                    np.flatnonzero((label == (-1 if rest else i)) & (off == 0)))
                if part.n_cells:
                    out.append((part, color))
        return out

    # -- camera ----------------------------------------------------------- #
    def _lens(self, perspective):
        """Perspective or parallel projection, with the same size of the body's
        middle: zooming narrows the view, so the camera never enters the body."""
        cam = self.plotter.camera
        cam.parallel_projection = not perspective
        if not perspective:
            return
        b = np.asarray(self._grid.bounds).reshape(3, 2)
        centre = np.array(cam.focal_point)
        d = np.subtract(cam.position, centre)
        now = np.linalg.norm(d)
        # as far away as `set_camera` puts it, and farther to see more
        far = max(2 * np.linalg.norm(b[:, 1] - b[:, 0]), cam.parallel_scale / _LENS)
        if abs(far - now) > 1e-9 * far:
            cam.position = tuple(centre + d * far / now)
        cam.view_angle = 2 * math.degrees(math.atan(cam.parallel_scale / far))

    def set_camera(self, saved=None):
        cam = self.plotter.camera
        self._has_camera = True
        if saved:
            cam.position, cam.focal_point, cam.up = saved[0], saved[1], saved[2]
            cam.parallel_scale = saved[3]
            return
        b = np.asarray(self._grid.bounds).reshape(3, 2)
        centre, r = b.mean(axis=1), 0.5 * np.linalg.norm(b[:, 1] - b[:, 0])
        d = np.array([-0.45, -0.8, 0.45])
        cam.focal_point = tuple(centre)
        cam.position = tuple(centre + 4 * r * d / np.linalg.norm(d))
        cam.up = (0, 0, 1)
        cam.parallel_scale = 0.92 * r

    def camera(self):
        cam = self.plotter.camera
        return [list(map(float, cam.position)), list(map(float, cam.focal_point)),
                list(map(float, cam.up)), float(cam.parallel_scale)]

    def rotate(self, dx, dy):
        cam = self.plotter.camera
        cam.Azimuth(-0.5 * dx)
        # stop short of the poles, where "up" loses its meaning
        d = np.subtract(cam.focal_point, cam.position)
        now = math.degrees(math.asin(-d[2] / np.linalg.norm(d)))
        cam.Elevation(max(-88.0, min(88.0, now + 0.5 * dy)) - now)

    def pan(self, dx, dy, height):
        cam = self.plotter.camera
        d = np.subtract(cam.focal_point, cam.position)
        d /= np.linalg.norm(d)
        right = np.cross(d, cam.up)
        right /= np.linalg.norm(right)
        up = np.cross(right, d)
        move = (-dx * right + dy * up) * 2 * cam.parallel_scale / max(height, 1)
        cam.position = tuple(np.add(cam.position, move))
        cam.focal_point = tuple(np.add(cam.focal_point, move))

    def zoom(self, factor):
        self.plotter.camera.parallel_scale /= factor

    def pick(self, x, y):
        """(point, value or region name) at a picture position, or None."""
        import vtk
        picker = vtk.vtkCellPicker()
        picker.SetTolerance(0.0005)
        if not picker.Pick(x, y, 0, self.plotter.renderer) or picker.GetCellId() < 0:
            return None
        data = self.pv.wrap(picker.GetDataSet())
        where = picker.GetPickPosition()
        if self._painted:
            cell = data.GetCell(picker.GetCellId())
            n = cell.GetNumberOfPoints()
            weights, closest = [0.0] * n, [0.0] * 3
            sub, dist = vtk.reference(0), vtk.reference(0.0)
            cell.EvaluatePosition(where, closest, sub, [0.0] * 3, dist, weights)
            ids = [cell.GetPointId(i) for i in range(n)]
            return where, float(np.dot(weights, data.point_data["value"][ids]))
        what = int(data.cell_data["what"][picker.GetCellId()])
        # untagged faces are -1, and the last name
        return where, self._names[what]


def mesh_labels(mesh, by):
    """``[(name, colour), ...]`` of what colours the mesh."""
    if by == "surfaces":
        return [(name, _SURFACE_COLORS[i % len(_SURFACE_COLORS)])
                for i, name in enumerate(mesh.get("surfaces", []))] + [
                    (UNTAGGED, _UNTAGGED_COLOR)]
    if by == "segments":
        n = max((p["segment"] + 1 for p in mesh.get("patches", [])), default=0)
        # neighbours differ; with many segments the colours come again
        colors = _SURFACE_COLORS[1:]
        return [(f"segment {i}", colors[i % len(colors)]) for i in range(n)] + [
            (UNCOUPLED, _UNTAGGED_COLOR)]
    return [(name, _REGION_COLORS[i % len(_REGION_COLORS)])
            for i, name in enumerate(mesh["regions"])]


_CELL_NAMES = {"tetrahedron": "tetrahedra", "hexahedron": "hexahedra",
               "prism": "prisms", "pyramid": "pyramids", "triangle": "triangles",
               "quadrilateral": "quadrilaterals", "interval": "line elements"}
_EDGES = {"interval": "01", "triangle": "01 12 20", "quadrilateral": "01 12 23 30",
          "tetrahedron": "01 12 20 03 13 23", "pyramid": "01 12 23 30 04 14 24 34",
          "prism": "01 12 20 34 45 53 03 14 25",
          "hexahedron": "01 12 23 30 45 56 67 74 04 15 26 37"}
#: elements of a lower quality are counted as poor
POOR_QUALITY = 0.1


def mesh_info(mesh):
    """``[(name, text), ...]`` about size, element sizes and quality of a mesh.

    Quality is the scaled Jacobian: 1 for a regular element, 0 for a flat one,
    negative for one turned inside out."""
    import pyvista as pv
    points, cells = np.asarray(mesh["points"], float), np.asarray(mesh["cells"])
    kind, region = mesh["cell_type"], np.asarray(mesh["region"])
    out = [("Elements", f"{len(cells):,} {_CELL_NAMES.get(kind, kind)}")]
    grid = pv.UnstructuredGrid({_VTK_CELL[kind]: cells.astype(np.int64)}, points)
    sizes = grid.compute_cell_sizes().cell_data
    size, unit = ((sizes["Volume"], "m³") if kind not in ("triangle", "quadrilateral")
                  else (sizes["Area"], "m²"))
    for i, name in enumerate(mesh.get("regions", [])):
        on = region == i
        out.append((f"  {name}", f"{on.sum():,}, {np.abs(size[on]).sum():.4g} {unit}"))
    out.append(("Points", f"{len(points):,}"))
    for name, d in mesh.get("dofs", {}).items():
        where = f", in {d['region']}" if d["region"] else ""
        out.append((f"DOFs of {name}", f"{d['dofs']:,} ({d['element']}{where})"))
    edges = np.array([[int(c) for c in e] for e in _EDGES[kind].split()])
    longest = np.linalg.norm(points[cells[:, edges[:, 0]]] - points[cells[:, edges[:, 1]]],
                             axis=2).max(axis=1)
    out.append(("Longest edge", f"{longest.min():.3g} to {longest.max():.3g} m, "
                                f"median {np.median(longest):.3g} m"))
    if kind != "interval":
        q = np.asarray(grid.cell_quality("scaled_jacobian")["scaled_jacobian"])
        x, y, z = points[cells[q.argmin()]].mean(axis=0)
        poor = int((q < POOR_QUALITY).sum())
        out += [("Quality", f"mean {q.mean():.2f}, worst {q.min():.2g} (1 is best)"),
                ("  worst at", f"x {x:.3g}, y {y:.3g}, z {z:.3g} m"),
                (f"  below {POOR_QUALITY:g}", f"{poor:,} ({100 * poor / len(q):.2g} %)")]
    return out


def patch_texts(mesh):
    """What pointing at each patch shows; the last one is for what has none."""
    count = Counter(p["bundle"] for p in mesh["patches"])
    return [f"{p['bundle']}, segment {p['segment']} (of {count[p['bundle']]}), "
            f"{1e4 * p['area']:.4g} cm²" + (f", joined to {p['to']}" if p.get("to") else "")
            for p in mesh["patches"]] + [UNCOUPLED]


def _color_ramp(cmap, n=64):
    import pyvista as pv
    return pv.LookupTable(cmap, n_values=n).values[:, :3]


class _Slider(QtWidgets.QSlider):
    """A slider that jumps to where it is clicked."""

    def __init__(self):
        super().__init__(QtCore.Qt.Horizontal)
        self.setFocusPolicy(QtCore.Qt.ClickFocus)

    def _to(self, event):
        pos = event.position() if hasattr(event, "position") else event.localPos()
        frac = (pos.x() - 7) / max(1, self.width() - 14)
        span = self.maximum() - self.minimum()
        self.setValue(round(self.minimum() + max(0.0, min(1.0, frac)) * span))

    def mousePressEvent(self, event):
        self.setSliderDown(True)
        self._to(event)

    def mouseMoveEvent(self, event):
        if self.isSliderDown():
            self._to(event)

    def mouseReleaseEvent(self, event):
        self.setSliderDown(False)


class _Picture(QtWidgets.QWidget):
    """The rendered image with its legend; the mouse turns the body."""

    def __init__(self, view):
        super().__init__()
        self._view = view
        self._image = None
        self._key = None
        self._last = None
        self._hover = ""
        self.setMouseTracking(True)
        self.setMinimumSize(60, 50)

    def invalidate(self):
        self._key = None
        self.update()

    def _rendered(self):
        scale = max(self._view.render_scale, self.devicePixelRatioF())
        w, h = self.width() * scale, self.height() * scale
        shrink = min(1.0, math.sqrt(3e6 / max(w * h, 1)))     # at most 3 Mpixel
        size = (max(2, int(w * shrink)), max(2, int(h * shrink)))
        if self._key != size:
            img = np.ascontiguousarray(self._view.draw(size))
            self._image = QtGui.QImage(img.tobytes(), img.shape[1], img.shape[0],
                                       3 * img.shape[1],
                                       QtGui.QImage.Format_RGB888).copy()
            self._key = size
        return self._image

    def paintEvent(self, _event):
        c = theme.current()
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor(c.plot_bg))
        text = self._view.message()
        if not text:
            try:
                p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
                p.drawImage(QtCore.QRectF(self.rect()), self._rendered())
                self._legend(p, c)
            except Exception as exc:  # noqa: BLE001 - no PyVista or no OpenGL
                self._view.fail(exc)
                text = self._view.message()
        if text:
            p.setPen(QtGui.QColor(c.muted))
            p.drawText(self.rect().adjusted(12, 12, -12, -12),
                       int(QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap), text)
        p.end()

    def _legend(self, p, c):
        f = p.font()
        f.setPointSizeF(8.5)
        p.setFont(f)
        p.setPen(QtGui.QColor(c.ink))
        x, y, h = self.width() - 70, 24, self.height() - 48
        if self._view.shows_mesh():
            for name, color in self._view.legend():
                if y > self.height() - 30:
                    break
                p.fillRect(QtCore.QRectF(8, y, 11, 11), QtGui.QColor(color))
                p.drawText(QtCore.QPointF(24, y + 10), name)
                y += 17
        elif h > 60:
            ramp = _color_ramp(self._view.settings["cmap"])
            for i, rgb in enumerate(ramp):
                top = y + h * (1 - (i + 1) / len(ramp))
                p.fillRect(QtCore.QRectF(x, top, 12, h / len(ramp) + 0.7),
                           QtGui.QColor(*(int(v) for v in rgb)))
            lo, hi = self._view.value_range()
            n = max(2, min(6, int(h / 35)))
            for k in range(n):
                v = lo + (hi - lo) * k / (n - 1)
                digits = max(0, min(4, 2 - int(math.floor(math.log10(max(hi - lo, 1e-9))))))
                p.drawText(QtCore.QPointF(x + 16, y + h * (1 - k / (n - 1)) + 4),
                           f"{v:.{digits}f}")
            p.drawText(QtCore.QRectF(x - 60, 4, 126, 16),
                       int(QtCore.Qt.AlignRight), self._view.field_label())
        if self._hover:
            p.drawText(QtCore.QPointF(8, self.height() - 8), self._hover)

    # -- mouse ------------------------------------------------------------ #
    @staticmethod
    def _pos(event):
        return event.position() if hasattr(event, "position") else event.localPos()

    def mousePressEvent(self, event):
        self._last = self._pos(event)
        event.accept()

    def mouseReleaseEvent(self, event):
        if self._last is not None:
            self._last = None
            self._view.camera_moved()

    def mouseMoveEvent(self, event):
        scene, pos = self._view.scene, self._pos(event)
        if scene is None or self._view.message():
            return
        if self._last is None or not event.buttons():
            self._show_value(scene, pos)
            return
        d = pos - self._last
        self._last = pos
        if (event.buttons() & (QtCore.Qt.RightButton | QtCore.Qt.MiddleButton)
                or event.modifiers() & QtCore.Qt.ShiftModifier):
            scene.pan(d.x(), d.y(), self.height())
        else:
            scene.rotate(d.x(), d.y())
        self._hover = ""
        self._view.redraw(camera_only=True)

    def _show_value(self, scene, pos):
        if self._key is None:
            return
        w, h = self._key
        got = scene.pick(pos.x() * w / self.width(), h - 1 - pos.y() * h / self.height())
        text = ""
        if got is not None:
            (x, y, z), what = got
            text = f"x {x:.3g}  y {y:.3g}  z {z:.3g} m:  "
            text += what if isinstance(what, str) else f"{what:.4g} {self._view.unit()}"
        if text != self._hover:
            self._hover = text
            self.update()

    def wheelEvent(self, event):
        self.wheel(event.angleDelta().y())
        event.accept()

    def wheel(self, delta):
        if self._view.scene is not None and delta:
            self._view.scene.zoom(1.0015 ** delta)
            self._view.camera_moved()


# --------------------------------------------------------------------------- #
# the view
# --------------------------------------------------------------------------- #
class FieldView(QtWidgets.QWidget):
    """The 3-D view (see module docstring)."""

    KIND = "field3d"
    #: `PlotItem` passes mouse drags and the wheel on to the content
    INTERACTIVE = True
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.settings = copy.deepcopy(DEFAULTS)
        self.render_scale = 1.0
        self.scene = None
        self._version = 0
        self._render_hook = None
        self._loader = None
        self._state = {"status": "not built"}
        self._error = ""
        self._info = None
        self._nodes = None
        self._index = -1                     # -1: follow the run
        self._drawn_block = None
        self._offered: dict = {}             # FEM blocks on the canvas
        self._dialog_parent = None

        self._picture = _Picture(self)
        self._panel = self._make_panel()
        self._panel.hide()
        self._play = QtWidgets.QToolButton(text="▶")
        self._play.setToolTip("Play the run")
        self._play.clicked.connect(self.toggle_play)
        self._time = _Slider()
        self._time.setToolTip("Stored time to show")
        self._time.valueChanged.connect(self._on_time)
        self._live = QtWidgets.QToolButton(text="live")
        self._live.setToolTip("Show the newest time and follow the run")
        self._live.setCheckable(True)        # only to show that it follows
        self._live.setChecked(True)
        self._live.clicked.connect(self.go_live)
        self._time_label = QtWidgets.QLabel("")
        self._cut = _Slider()
        self._cut.setRange(-100, 100)
        self._cut.setToolTip("Position of the cut")
        self._cut.valueChanged.connect(lambda v: self.set_setting("cut_at", v / 100.0))
        self._cut_label = QtWidgets.QLabel("cut")
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self._play_next)

        times = QtWidgets.QHBoxLayout()
        times.setContentsMargins(6, 0, 6, 0)
        for w, stretch in ((self._play, 0), (self._time, 1), (self._live, 0)):
            times.addWidget(w, stretch)
        cut = QtWidgets.QHBoxLayout()
        cut.setContentsMargins(6, 0, 6, 4)
        cut.addWidget(self._cut_label)
        cut.addWidget(self._cut, 1)
        left = QtWidgets.QVBoxLayout()
        left.setSpacing(2)
        left.addWidget(self._picture, 1)
        left.addWidget(self._time_label)
        left.addLayout(times)
        left.addLayout(cut)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(left, 1)
        lay.addWidget(self._panel)
        self._time_label.setContentsMargins(8, 0, 8, 0)
        self._sync_controls()

    # -- what a plot object's content provides ---------------------------- #
    def opens_editor_at(self, pos):
        """Whether a double-click at ``pos`` opens the large window: not on the
        buttons and sliders, where it is two quick clicks."""
        return self.childAt(pos) in (None, self._picture, self._time_label)

    def title(self):
        return self.settings["title"]

    @property
    def LABEL(self):
        """What is on show, for the header of the plot object."""
        block = self._block()
        what = "mesh" if self._mesh_chosen() else self._field()
        return f"{block}: {what}" if block and what else "fields and mesh"

    def set_title(self, text):
        self.settings["title"] = text.strip() or DEFAULTS["title"]
        self.changed.emit()

    def variable_names(self):
        return []

    def consume_payload(self, _payloads):
        """Variables dropped here have nowhere to go."""

    def set_render_hook(self, fn):
        self._render_hook = fn

    def set_render_scale(self, scale):
        self.render_scale = scale

    def set_dialog_context(self, parent, _anchor):
        self._dialog_parent = parent

    def set_live_source(self, live):
        if self._loader is None:
            self._loader = _Loader(live.session, self)
            self._loader.loaded.connect(self.show_state)
            self._ask()
            self._loader.start()

    def refresh_live(self):
        """New data arrives through the loader."""

    def restyle(self):
        self.redraw()

    def set_editing(self, on):
        """In the pop-out window the choices are shown as controls."""
        self.render_scale = 1.0
        self._panel.setVisible(on)
        self._sync_controls()
        self._picture.invalidate()

    def wheel(self, delta):
        self._picture.wheel(delta)

    def dispose(self):
        self._timer.stop()
        if self._loader is not None:
            self._loader.stop()
            self._loader = None
        if self.scene is not None:
            self.scene.close()
            self.scene = None

    def to_dict(self):
        if self.scene is not None and self.scene._has_camera:
            self.settings["camera"] = self.scene.camera()
        return copy.deepcopy(self.settings)

    @classmethod
    def from_dict(cls, d):
        w = cls()
        w.settings.update({k: copy.deepcopy(v) for k, v in d.items() if k in DEFAULTS})
        if w.settings["cmap"] not in COLOR_MAPS:
            w.settings["cmap"] = DEFAULTS["cmap"]
        w._sync_controls()
        return w

    # -- data ------------------------------------------------------------- #
    def _ask(self):
        if self._loader is not None:
            self._loader.want(self.settings["block"], self.settings["field"], self._index)

    def show_state(self, state):
        """Show what a loader (or a mesh preview) delivered."""
        old, self._state = self._state, state
        before = old.get("version")
        if state.get("mesh") is not None:
            if self._drawn_block not in (None, state["block"]):
                self.settings["camera"] = None     # another body, maybe another size
                if self.scene is not None:
                    self.scene._has_camera = False
            self._drawn_block = state["block"]
        if self._index >= 0 and None is not before != state.get("version"):
            self.go_live()                   # another run: the old time means nothing
        self._error = ""
        self._sync_controls()
        self._time_label.setText(self._caption())
        # a run going on adds times; the picture changes only with its values
        if state["status"] != "ok" or any(old.get(k) is not state.get(k)
                                          for k in ("mesh", "values")):
            self.redraw()

    def _shown(self):
        return max(0, self._state.get("index", 0) or 0)

    def show_index(self, index):
        """Show the stored time ``index``; -1 follows the run."""
        self._index = index
        self._live.setChecked(index < 0)
        self._ask()
        if self._loader is not None and 0 <= index != self._shown():
            self._time_label.setText("loading this time...")

    def go_live(self):
        """Follow the run: each click does, also when it already follows (the
        picture can be a solver step late, which invites a second click)."""
        if self._timer.isActive():
            self.toggle_play()
        self.show_index(-1)

    def _on_time(self, value):
        self.show_index(value)

    def toggle_play(self):
        n = self._state.get("count", 0)
        if self._timer.isActive() or n < 2:
            self._timer.stop()
        else:
            if self._shown() >= n - 1:
                self.show_index(0)
            self._timer.start()
        self._play.setText("⏸" if self._timer.isActive() else "▶")

    def _play_next(self):
        if self._index >= 0 and self._shown() != self._index:
            return                           # the picture before is still coming
        if self._shown() + 1 >= self._state.get("count", 0):
            self.toggle_play()
        else:
            self.show_index(self._shown() + 1)

    # -- what is on show -------------------------------------------------- #
    def message(self):
        if self._error:
            return self._error
        if self._state["status"] == "not in the model":
            return (f"'{self._state['block']}' is not in the model that was run.\n"
                    "Press Run, or choose another model.")
        return {"not built": "Run the model to see its fields.\nTo see the mesh before that, "
                             "right-click the component and choose Show mesh.",
                "no FEM block": "This model has no component with a 3-D field.",
                "ok": ""}.get(self._state["status"], self._state["status"])

    def fail(self, exc):
        if isinstance(exc, ImportError):
            self._error = ("The 3-D view needs PyVista, which is not installed here. "
                           "It is part of the pixi environment.")
        else:
            self._error = f"The 3-D view failed: {exc}"

    def regions(self):
        return (self._state.get("mesh") or {}).get("regions", [])

    def surfaces(self):
        return (self._state.get("mesh") or {}).get("surfaces", [])

    def bundles(self):
        """Names of what couples the mesh to 1-D components."""
        patches = (self._state.get("mesh") or {}).get("patches", [])
        return list(dict.fromkeys(p["bundle"] for p in patches))

    def mesh_parts(self):
        """Names that can be hidden besides the regions, for the colours shown."""
        by = self._mesh_by() if self.shows_mesh() else "regions"
        return {"regions": [], "surfaces": [*self.surfaces(), UNTAGGED],
                "segments": [*self.bundles(), UNCOUPLED]}[by]

    def legend(self):
        """``[(name, colour), ...]`` of the mesh parts on show."""
        by = self._mesh_by()
        return [(name, color) for name, color in mesh_labels(self._state["mesh"], by)
                if name not in self.settings[MESH_BY[by][1]]]

    def _mesh_by(self):
        """What colours the mesh: the setting, if this mesh has that."""
        by = self.settings["mesh_by"]
        has = {"surfaces": self.surfaces, "segments": self.bundles}.get(by)
        return by if has is not None and has() else "regions"

    def parts(self):
        """How many parts like the mesh make the whole body."""
        return len((self._state.get("mesh") or {}).get("copies") or [0])

    def shows_mesh(self):
        return self.settings["mesh_only"] or self._state.get("values") is None

    def mesh_info(self):
        """`mesh_info` of the mesh on show, worked out once."""
        mesh = self._state.get("mesh")
        if mesh is None:
            return []
        if self._info is None or self._info[0] is not mesh:
            try:
                self._info = mesh, mesh_info(mesh)
            except ImportError:              # no PyVista: the view says so
                return []
        return self._info[1]

    def _show_mesh_info(self):
        QtWidgets.QMessageBox.information(
            self._dialog_parent or self, "Mesh information", self._info_html())

    def _info_html(self):
        rows = "".join(f"<tr><td>{k.replace('  ', '&nbsp;&nbsp;')}&nbsp;&nbsp;</td>"
                       f"<td>{v}</td></tr>" for k, v in self.mesh_info())
        return f"<b>Mesh</b><table>{rows}</table>" if rows else ""

    def unit(self):
        unit = self._state.get("unit") or ""
        return "°C" if unit == "K" and self.settings["celsius"] else unit

    def field_label(self):
        unit = self.unit()
        return f"{self._state['field']} [{unit}]" if unit else self._state["field"]

    def value_range(self):
        return self.scene.range

    def _values(self):
        v = self._state.get("values")
        if v is None or self.settings["mesh_only"]:
            return None
        if v.ndim > 1:                       # a vector: its length
            v = np.linalg.norm(v, axis=1)
        return v - 273.15 if self.unit() == "°C" else v

    def _visible_nodes(self, mesh):
        """Which points belong to a region on show; kept while that is the same."""
        hidden = [i for i, r in enumerate(self.regions()) if r in self.settings["hidden"]]
        if self._nodes is None or self._nodes[0] is not mesh or self._nodes[1] != hidden:
            on = np.zeros(len(mesh["points"]), bool)
            on[mesh["cells"][~np.isin(mesh["region"], hidden)]] = True
            self._nodes = mesh, hidden, on
        return self._nodes[2]

    def _caption(self):
        mesh = self._state.get("mesh")
        if mesh is None:
            return ""
        size = f"{len(mesh['cells'])} cells, {len(mesh['points'])} points"
        if self.parts() > 1:
            size += f" (1/{self.parts()} of the body is solved)"
        values = self._values()
        if values is None:
            if self._mesh_by() == "segments":
                area = [1e4 * p["area"] for p in mesh["patches"]]
                size += (f"; {len(area)} segments on {len(self.bundles())} surfaces, "
                         f"{min(area):.4g} to {max(area):.4g} cm² each")
            return size
        text = f"t = {time_text(self._state['time'])}"
        v = values[self._visible_nodes(mesh)]
        if len(v):
            text += f"    min {v.min():.4g}, max {v.max():.4g} {self.unit()}"
        return text

    def draw(self, size):
        if self.scene is None:
            self.scene = _Scene()
        c = theme.current()
        self.scene.set_mesh(self._state["mesh"], self.settings["whole"])
        return self.scene.draw({**self.settings, "mesh_by": self._mesh_by()}, self._values(),
                               {"bg": c.plot_bg, "edge": c.muted}, size,
                               self._version)

    def redraw(self, camera_only=False):
        if not camera_only:
            self._version += 1
        self._picture.invalidate()
        if self._render_hook is not None:
            self._render_hook()

    def camera_moved(self):
        self.redraw(camera_only=True)
        self.changed.emit()

    def set_setting(self, key, value):
        if self.settings[key] == value:
            return
        self.settings[key] = value
        self._ask()
        self._time_label.setText(self._caption())
        self._sync_controls()
        self.redraw()
        self.changed.emit()

    def reset_camera(self):
        if self.scene is not None and self.scene._grid is not None:
            self.scene.set_camera()
            self.camera_moved()

    def _toggle_region(self, name, on, key="hidden"):
        hidden = [r for r in self.settings[key] if r != name]
        self.set_setting(key, hidden if on else hidden + [name])

    def _toggle_part(self, name, on):
        self._toggle_region(name, on, MESH_BY[self._mesh_by()][1])

    def _choose(self, block, field):
        """Show ``field`` of ``block``; an empty field means the mesh, and
        ``block`` then says what colours it."""
        if field:
            self.settings.update(block=block, field=field)
        else:
            self.settings["mesh_by"] = block
        self.settings["mesh_only"] = field == ""
        self.settings["range"] = None
        self._ask()
        self._time_label.setText(self._caption())
        self._sync_controls()
        self.redraw()
        self.changed.emit()

    def set_models(self, models):
        """Offer the FEM blocks on the canvas, ``{block: {"fields": {name:
        {"unit": unit}}}}``, also before the model is built."""
        if models != self._offered:
            self._offered = models
            self._sync_controls()
            self.changed.emit()

    def models(self):
        """The FEM blocks to choose from: on the canvas, and in the model run."""
        return {**self._offered, **(self._state.get("blocks") or {})}

    def _block(self):
        """The FEM block chosen; unless one was, the first."""
        return (self.settings["block"] or self._state.get("block")
                or next(iter(self.models()), ""))

    def _field(self):
        fields = self.models().get(self._block(), {}).get("fields", {})
        chosen = self.settings["field"]
        return chosen if chosen in fields else next(iter(fields), "")

    def choose_model(self, block):
        """Take the data from the FEM block ``block``."""
        if block == self._block():
            self.settings["block"] = block
            return
        self.settings.update(block=block, range=None)
        if self._state.get("mesh") is not None:    # not the old one under a new name
            self._state = {"status": f"Loading {block}…", "block": block,
                           "blocks": self._state.get("blocks")}
        self._ask()
        self._time_label.setText(self._caption())
        self._sync_controls()
        self.redraw()
        self.changed.emit()

    def _mesh_chosen(self):
        return (self.settings["mesh_only"] if self._state.get("mesh") is None
                else self.shows_mesh())

    def _choices(self):
        """(label, block, field) of everything to show of the model chosen."""
        block = self._block()
        out = [(f, block, f) for f in self.models().get(block, {}).get("fields", {})]
        has = {"regions": True, "surfaces": self.surfaces(), "segments": self.bundles()}
        return out + [(text, by, "") for by, (text, _key) in MESH_BY.items() if has[by]]

    def _is_shown(self, block, field):
        if self._mesh_chosen():
            return not field and block == self._mesh_by()
        return (block, field) == (self._block(), self._field())

    def _ask_range(self):
        lo, hi = self.settings["range"] or (self.scene.range if self.scene else (0.0, 1.0))
        for k, label in enumerate(("Lowest value", "Highest value")):
            v, ok = QtWidgets.QInputDialog.getDouble(
                self._dialog_parent or self, "Colour range", f"{label} [{self.unit()}]:",
                (lo, hi)[k], -1e12, 1e12, 3)
            if not ok:
                return
            lo, hi = (v, hi) if k == 0 else (lo, v)
        if hi > lo:
            self.set_setting("range", [lo, hi])

    # -- right-click menu ------------------------------------------------- #
    def populate_menu(self, menu):
        s = self.settings

        def tick(to, label, on, fn):
            a = to.addAction(label)
            a.setCheckable(True)
            a.setChecked(bool(on))
            a.triggered.connect(lambda _=False: fn())
            return a

        if self.models():
            models = menu.addMenu("Model")
            for name in self.models():
                tick(models, name, name == self._block(), lambda b=name: self.choose_model(b))
        show = menu.addMenu("Show")
        for label, block, field in self._choices():
            tick(show, label, self._is_shown(block, field), lambda b=block, f=field: self._choose(b, f))
        if self.regions():
            regions = menu.addMenu("Regions")
            for name in self.regions():
                on = name not in s["hidden"]
                tick(regions, name, on, lambda n=name, v=on: self._toggle_region(n, not v))
        if self.mesh_parts():
            surfaces = menu.addMenu("Surfaces")
            for name in self.mesh_parts():
                on = name not in s[MESH_BY[self._mesh_by()][1]]
                tick(surfaces, name, on,
                     lambda n=name, v=on: self._toggle_part(n, not v))
        if self._state.get("mesh") is not None:
            menu.addAction("Mesh information…").triggered.connect(
                lambda _=False: self._show_mesh_info())
        cut = menu.addMenu("Cut")
        for key, label in CUTS:
            tick(cut, label, s["cut"] == key, lambda k=key: self.set_setting("cut", k))
        cut.addSeparator()
        tick(cut, "Show the body behind the cut", s["cut_keep"],
             lambda: self.set_setting("cut_keep", not s["cut_keep"]))
        tick(cut, "Show the other half", s["flip"],
             lambda: self.set_setting("flip", not s["flip"]))
        tick(cut, "Crinkle cut (whole cells)", s[self._crinkle_key()],
             lambda: self._set_crinkle(not s[self._crinkle_key()]))
        colors = menu.addMenu("Colours")
        for name in COLOR_MAPS:
            tick(colors, name, s["cmap"] == name, lambda n=name: self.set_setting("cmap", n))
        colors.addSeparator()
        tick(colors, "Range from the data shown", s["range"] is None,
             lambda: self.set_setting("range", None))
        tick(colors, "Fixed range…", s["range"] is not None, self._ask_range)
        tick(menu, "Mesh edges", s["edges"], lambda: self.set_setting("edges", not s["edges"]))
        tick(menu, "Perspective", s["perspective"],
             lambda: self.set_setting("perspective", not s["perspective"]))
        if self.parts() > 1:
            tick(menu, "Whole body", s["whole"], lambda: self.set_setting("whole", not s["whole"]))
        if self._state.get("unit") == "K":
            tick(menu, "Degrees Celsius", s["celsius"], self._toggle_celsius)
        menu.addAction("Reset view").triggered.connect(lambda *_: self.reset_camera())

    def _crinkle_key(self):
        """The mesh and the fields each keep how they are cut."""
        return "crinkle_mesh" if self._mesh_chosen() else "crinkle"

    def _set_crinkle(self, on):
        self.set_setting(self._crinkle_key(), bool(on))

    def _toggle_celsius(self):
        on = not self.settings["celsius"]
        if self.settings["range"]:
            shift = -273.15 if on else 273.15
            self.settings["range"] = [v + shift for v in self.settings["range"]]
        self.set_setting("celsius", on)

    # -- controls of the pop-out window ----------------------------------- #
    def _make_panel(self):
        panel = QtWidgets.QWidget()
        form = self._form = QtWidgets.QFormLayout(panel)
        self._c_model = QtWidgets.QComboBox()
        self._c_model.setToolTip("The component, and its FEM part, to show")
        self._c_model.activated.connect(
            lambda i: self.choose_model(self._c_model.itemText(i)))
        form.addRow("Model", self._c_model)
        self._c_show = QtWidgets.QComboBox()
        self._c_show.activated.connect(
            lambda i: self._choose(*self._c_show.itemData(i)))
        form.addRow("Show", self._c_show)
        self._c_regions = QtWidgets.QVBoxLayout()
        self._region_boxes: dict = {}
        form.addRow("Regions", self._c_regions)
        # in a scroll area: a component can have many surfaces
        inner = QtWidgets.QWidget()
        self._c_surfaces = QtWidgets.QVBoxLayout(inner)
        self._c_surfaces.setContentsMargins(0, 0, 0, 0)
        self._surface_boxes: dict = {}
        self._surface_area = QtWidgets.QScrollArea()
        self._surface_area.setWidget(inner)
        self._surface_area.setWidgetResizable(True)
        self._surface_area.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._surface_area.setMinimumHeight(120)
        self._surface_label = QtWidgets.QLabel("Surfaces")
        form.addRow(self._surface_label, self._surface_area)
        self._c_cut = QtWidgets.QComboBox()
        for key, label in CUTS:
            self._c_cut.addItem(label, key)
        self._c_cut.activated.connect(
            lambda i: self.set_setting("cut", self._c_cut.itemData(i)))
        form.addRow("Cut", self._c_cut)
        self._c_angle = QtWidgets.QDoubleSpinBox()
        self._c_angle.setRange(0.0, 180.0)
        self._c_angle.setSuffix(" °")
        self._c_angle.valueChanged.connect(lambda v: self.set_setting("cut_angle", v))
        form.addRow("Angle", self._c_angle)

        def box(label, key):
            b = QtWidgets.QCheckBox(label)
            b.clicked.connect(lambda on: self.set_setting(key, bool(on)))
            form.addRow("", b)
            return b

        self._c_keep = box("Body behind the cut", "cut_keep")
        self._c_flip = box("Other half", "flip")
        self._c_crinkle = QtWidgets.QCheckBox("Crinkle cut")
        self._c_crinkle.setToolTip("Show whole cells at the cut instead of a flat face")
        self._c_crinkle.clicked.connect(self._set_crinkle)
        form.addRow("", self._c_crinkle)
        self._c_cmap = QtWidgets.QComboBox()
        self._c_cmap.addItems(COLOR_MAPS)
        self._c_cmap.activated.connect(
            lambda i: self.set_setting("cmap", self._c_cmap.itemText(i)))
        form.addRow("Colours", self._c_cmap)
        self._c_fixed = QtWidgets.QCheckBox("Fixed range")
        self._c_fixed.clicked.connect(
            lambda on: self._ask_range() or self._sync_controls() if on
            else self.set_setting("range", None))
        form.addRow("", self._c_fixed)
        self._c_edges = box("Mesh edges", "edges")
        self._c_perspective = box("Perspective", "perspective")
        self._c_perspective.setToolTip("Draw what is farther away smaller")
        self._c_whole = box("Whole body", "whole")
        self._c_whole.setToolTip("Only a slice of this body is solved. Show it mirrored "
                                 "all around, or alone.")
        self._c_celsius = QtWidgets.QCheckBox("Degrees Celsius")
        self._c_celsius.clicked.connect(lambda _on: self._toggle_celsius())
        form.addRow("", self._c_celsius)
        reset = QtWidgets.QPushButton("Reset view")
        reset.clicked.connect(self.reset_camera)
        form.addRow("", reset)
        hint = QtWidgets.QLabel("Drag to turn, Shift+drag or right button to move, "
                                "wheel to zoom.")
        hint.setWordWrap(True)
        form.addRow(hint)
        self._c_info = QtWidgets.QLabel("")
        self._c_info.setWordWrap(True)
        self._c_info.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        form.addRow(self._c_info)
        scroll = QtWidgets.QScrollArea()     # a small window has no room for all
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(290)
        return scroll

    def _sync_controls(self):
        """Put the settings and the data's times into the controls, silently."""
        s = self.settings
        widgets = [self._time, self._cut, self._c_model, self._c_show, self._c_cut, self._c_angle,
                   self._c_cmap]
        for w in widgets:
            w.blockSignals(True)
        n = self._state.get("count", 0)
        self._time.setRange(0, max(0, n - 1))
        self._time.setEnabled(n > 1)
        self._play.setEnabled(n > 1)
        if not self._time.isSliderDown():
            self._time.setValue(self._shown() if self._index < 0 else self._index)
        self._cut.setValue(round(100 * s["cut_at"]))
        self._cut.setVisible(s["cut"] != "none")
        self._cut_label.setVisible(s["cut"] != "none")
        models = list(self.models())
        self._c_model.clear()
        self._c_model.addItems(models)
        self._c_model.setCurrentIndex(
            models.index(self._block()) if self._block() in models else -1)
        for w in (self._c_model, self._form.labelForField(self._c_model)):
            w.setVisible(bool(models))       # the mesh window has just the one
        self._c_show.clear()
        for label, block, field in self._choices():
            self._c_show.addItem(label, (block, field))
        current = 0
        for i, (_label, block, field) in enumerate(self._choices()):
            if self._is_shown(block, field):
                current = i
        self._c_show.setCurrentIndex(current)
        self._c_cut.setCurrentIndex([k for k, _ in CUTS].index(s["cut"]))
        self._c_angle.setValue(s["cut_angle"])
        self._c_angle.setEnabled(s["cut"] == "angle")
        self._c_keep.setChecked(s["cut_keep"])
        self._c_flip.setChecked(s["flip"])
        self._c_crinkle.setChecked(s[self._crinkle_key()])
        for w in (self._c_keep, self._c_flip, self._c_crinkle):
            w.setEnabled(s["cut"] != "none")
        self._c_perspective.setChecked(s["perspective"])
        self._c_cmap.setCurrentText(s["cmap"])
        self._c_fixed.setChecked(s["range"] is not None)
        self._c_edges.setChecked(s["edges"])
        self._c_whole.setChecked(s["whole"])
        self._c_whole.setVisible(self.parts() > 1)
        self._c_celsius.setChecked(s["celsius"])
        self._c_celsius.setEnabled(self._state.get("unit") == "K")
        self._sync_boxes(self._region_boxes, self._c_regions, self.regions(),
                         s["hidden"], self._toggle_region)
        self._sync_boxes(self._surface_boxes, self._c_surfaces, self.mesh_parts(),
                         s[MESH_BY[self._mesh_by()][1]], self._toggle_part)
        for w in (self._surface_label, self._surface_area):
            w.setVisible(bool(self.mesh_parts()))
        # the mesh has no values to colour, but has itself to describe
        mesh_only = self._state.get("mesh") is not None and self.shows_mesh()
        for w in (self._c_cmap, self._form.labelForField(self._c_cmap),
                  self._c_fixed, self._c_edges, self._c_celsius):
            w.setVisible(not mesh_only)
        self._c_info.setVisible(mesh_only)
        if mesh_only and not self._panel.isHidden():
            self._c_info.setText(self._info_html())
        for w in widgets:
            w.blockSignals(False)

    @staticmethod
    def _sync_boxes(boxes, layout, names, hidden, toggle):
        """One check box per name, ticked unless hidden."""
        if list(boxes) != list(names):
            for b in boxes.values():
                layout.removeWidget(b)
                b.hide()
                b.deleteLater()
            boxes.clear()
            for name in names:
                b = boxes[name] = QtWidgets.QCheckBox(name)
                b.clicked.connect(lambda on, n=name: toggle(n, on))
                layout.addWidget(b)
        for name, b in boxes.items():
            b.setChecked(name not in hidden)


# --------------------------------------------------------------------------- #
# the mesh of a component that has not run yet
# --------------------------------------------------------------------------- #
class MeshPreviewDialog(QtWidgets.QDialog):
    """The mesh of one component as it is set now.

    The meshes come from a `Preparer`, each made in a process of its own, so this
    neither waits for a running simulation nor disturbs the model that is
    built.  While one is made, its progress and gmsh's messages are shown; the
    window stays with the component when its geometry changes."""

    def __init__(self, name, node, mesher, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Mesh of {name}")
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose, True)
        self.resize(1000, 860)
        self._node, self._preparer, self._job, self._logged = node, mesher, None, 0
        self.view = FieldView()
        self.view.settings["mesh_only"] = True
        self.view.set_editing(True)
        self._stage = QtWidgets.QLabel("")
        self._stage.setWordWrap(True)
        self._bar = QtWidgets.QProgressBar()
        self._bar.setRange(0, 100)
        self._log = QtWidgets.QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumBlockCount(5000)
        self._log.setFixedHeight(150)
        self._log.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.view, 1)
        for w in (self._stage, self._bar, self._log):
            lay.addWidget(w)
        mesher.changed.connect(self._on_changed)
        self.finished.connect(self._on_closed)
        self._on_changed(node)

    def _on_closed(self, *_):
        self._preparer.changed.disconnect(self._on_changed)
        self.view.dispose()

    def _on_changed(self, node):
        job = self._preparer.job(node)
        if node is not self._node or job is None:
            return
        if job is not self._job:
            self._job, self._logged = job, 0
            self._log.clear()
        running, failed = job.status == "running", job.status == "failed"
        if len(job.log) > self._logged:
            self._log.appendPlainText("\n".join(job.log[self._logged:]))
            self._logged = len(job.log)
        self._stage.setText(f"Making the mesh: {job.stage}" if running else
                            f"No mesh could be made: {job.error}")
        self._bar.setValue(round(100 * job.progress))
        self._bar.setVisible(running)
        for w in (self._stage, self._log):
            w.setVisible(running or failed)
        if job.status == "done" and self.view._state.get("file") != job.file:
            got = read_mesh_file(job.file)
            if got is None:                  # damaged: made again
                job.file.unlink(missing_ok=True)
                self._preparer.update(node, job.spec)
            else:
                self.view.show_state({"status": "ok", "block": got[0], "field": "",
                                      "mesh": got[1], "file": job.file})
        elif failed:                         # an old mesh would look like the new one
            self.view.show_state({"status": f"No mesh could be made.\n\n{job.error}"})
        elif running and self.view._state.get("mesh") is None:
            self.view.show_state({"status": "Making the mesh…"})
