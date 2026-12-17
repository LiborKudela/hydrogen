"""Geometry scripts for `test_geometry` (importable by the mesher process)."""
from hydrogen.fem.geometry import Size, geometry


@geometry
def sand_tank(g,
              d: Size("Sand diameter", "m", 1, 10) = 2.0,
              h: Size("Sand height", "m", 0.5, 10) = 1.0,
              n_pipes: Size("Number of pipes", "1", 1, 12) = 3):
    """Insulated sand cylinder with a heater and vertical pipes."""
    wall, d_pipe = 0.2, 0.1
    g.cylinder("insulation", d=d + 2 * wall, h=h + 2 * wall, at=(0, 0, -wall))
    g.cylinder("sand", d=d, h=h)
    g.cylinder("heater", d=0.2, h=0.5 * h, at=(0, 0, 0.25 * h))
    for k, (x, y) in enumerate(g.ring(n_pipes, radius=0.3 * d)):
        g.channel(f"pipe_{k}", d=d_pipe, start=(x, y, 0), end=(x, y, h), segments=4,
                  extend=wall)
    g.surface("ground", of="insulation", side="bottom")
    g.surface("heater_skin", of="heater", inside=True)
    g.mesh_size(0.4)
    g.refine("pipe_*", 0.05)
