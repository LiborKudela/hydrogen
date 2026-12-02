"""Module-level gmsh scripts for the mesh workflow tests (importable by the
separate mesher process that `FEMMesh.from_gmsh` starts)."""

from __future__ import annotations


def plate_with_hole(model, h=0.1, marker=None):
    """Unit box with a cylindrical hole: regions ``solid``; surfaces ``hole``
    and ``outer``.  ``marker`` (a path) is touched so tests can see whether the
    script ran."""
    if marker is not None:
        from pathlib import Path
        p = Path(marker)
        p.write_text(str(int(p.read_text()) + 1) if p.exists() else "1")
    occ = model.occ
    box = occ.addBox(0, 0, 0, 1, 1, 0.5)
    hole = occ.addCylinder(0.5, 0.5, 0, 0, 0, 0.5, 0.2)
    occ.cut([(3, box)], [(3, hole)])
    occ.synchronize()
    vols = [t for _, t in model.getEntities(3)]
    model.addPhysicalGroup(3, vols, 1, name="solid")
    hole_s, outer = [], []
    for dim, tag in model.getBoundary([(3, v) for v in vols], oriented=False, combined=True):
        xmin, ymin, _z0, xmax, ymax, _z1 = model.getBoundingBox(dim, tag)
        (hole_s if xmax - xmin < 0.41 and ymax - ymin < 0.41 else outer).append(tag)
    model.addPhysicalGroup(2, hole_s, 2, name="hole")
    model.addPhysicalGroup(2, outer, 3, name="outer")
    import gmsh
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", h)
    model.mesh.generate(3)
