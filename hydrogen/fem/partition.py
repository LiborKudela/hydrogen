"""Split a named surface into ``n`` patches -- one per 1-D segment it couples to.

A partition maps each facet of the surface to a patch index ``0..n-1``.  The
FEM model then integrates per patch (patch-average temperature, patch heat
flow), which is exactly what a segmented 1-D pipe exchanges per segment.

* `AlongPath`  -- project facet midpoints onto a polyline (pipe centre-line) and
  cut it into ``n`` equal-length pieces.  Works for straight runs and, with a
  dense polyline, for helices/coils.
* `ByTags`     -- one patch per named sub-surface (explicit, e.g. from gmsh).
* `Whole`      -- the entire surface as one patch (``n == 1``).
* `ByFunction` -- any ``f(midpoints[3, m]) -> int[m]``.
"""

from __future__ import annotations

import numpy as np

__all__ = ["AlongPath", "ByTags", "Whole", "ByFunction", "helix_path"]


class Partition:
    n: int

    def assign(self, fmesh, facets: np.ndarray, midpoints: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class Whole(Partition):
    n = 1

    def assign(self, fmesh, facets, midpoints):
        return np.zeros(facets.size, dtype=np.int32)


class ByFunction(Partition):
    def __init__(self, n: int, func):
        self.n, self.func = int(n), func

    def assign(self, fmesh, facets, midpoints):
        idx = np.asarray(self.func(midpoints), dtype=np.int32)
        if idx.size and (idx.min() < 0 or idx.max() >= self.n):
            raise ValueError("ByFunction: patch index out of range")
        return idx


class ByTags(Partition):
    """One patch per named surface; ``surfaces[i]`` becomes patch ``i``."""

    def __init__(self, surfaces):
        self.surfaces = list(surfaces)
        self.n = len(self.surfaces)

    def assign(self, fmesh, facets, midpoints):
        out = np.full(facets.size, -1, dtype=np.int32)
        for i, name in enumerate(self.surfaces):
            out[np.isin(facets, fmesh.surface_facets(name))] = i
        return out


class AlongPath(Partition):
    """Patches = equal arc-length pieces of a polyline ``path`` (k x 3 points)."""

    def __init__(self, path, n: int):
        p = np.asarray(path, dtype=float)
        if p.ndim != 2 or p.shape[0] < 2:
            raise ValueError("AlongPath: path must be a list of >= 2 points")
        if p.shape[1] < 3:
            p = np.hstack([p, np.zeros((p.shape[0], 3 - p.shape[1]))])
        self.path = p
        self.n = int(n)
        seg = np.diff(p, axis=0)
        self._seg = seg
        self._len = np.linalg.norm(seg, axis=1)
        self._cum = np.concatenate([[0.0], np.cumsum(self._len)])
        self.length = float(self._cum[-1])

    def arc_length(self, pts: np.ndarray) -> np.ndarray:
        """Arc-length coordinate of the closest point on the path (pts: m x 3)."""
        best_d = np.full(pts.shape[0], np.inf)
        best_s = np.zeros(pts.shape[0])
        for a, d, L, s0 in zip(self.path[:-1], self._seg, self._len, self._cum[:-1]):
            if L == 0:
                continue
            tt = np.clip(((pts - a) @ d) / (L * L), 0.0, 1.0)
            proj = a + tt[:, None] * d
            dist = np.linalg.norm(pts - proj, axis=1)
            better = dist < best_d
            best_d[better] = dist[better]
            best_s[better] = s0 + tt[better] * L
        return best_s

    def assign(self, fmesh, facets, midpoints):
        s = self.arc_length(midpoints.T if midpoints.shape[0] == 3 else midpoints)
        idx = np.floor(s / self.length * self.n).astype(np.int32)
        return np.clip(idx, 0, self.n - 1)


def helix_path(radius, pitch, height, z0=0.0, points_per_turn=64, center=(0.0, 0.0)):
    """Dense polyline of a helix (for `AlongPath` on coils)."""
    turns = height / pitch
    m = max(2, int(np.ceil(turns * points_per_turn)) + 1)
    th = np.linspace(0.0, 2 * np.pi * turns, m)
    return np.column_stack([center[0] + radius * np.cos(th),
                            center[1] + radius * np.sin(th),
                            z0 + th / (2 * np.pi) * pitch])
