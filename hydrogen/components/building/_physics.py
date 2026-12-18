"""Numbers a building needs before its equations: layers, glass, ground, leaks."""

from __future__ import annotations

import math

import numpy as np

#: surface resistances of ISO 6946 [m^2 K/W]: inside (wall, roof, floor) and outside
R_SI = {"wall": 0.13, "roof": 0.10, "floor": 0.17}
R_SE = 0.04
#: convection inside [W/(m^2 K)]: at walls, where heat goes up, where it goes down
H_WALL, H_UP, H_DOWN = 2.5, 5.0, 0.7
CP_AIR, R_AIR = 1006.0, 287.05


def nodes_of(layers, n):
    """``(capacities [J/(m^2 K)], conductances [W/(m^2 K)])`` of a wall as a chain from
    surface to surface: one conductance more than capacities.

    Every layer with mass gets one node at least; the rest of the ``n`` goes where heat takes
    longest through a node's share of the layer."""
    heavy = [k for k, l in enumerate(layers) if l.rho * l.cp > 0]
    cells = dict.fromkeys(heavy, 1)

    def slowness(k):
        l = layers[k]
        return l.thickness ** 2 * l.rho * l.cp / l.k / cells[k] ** 2

    for _ in range(n - len(heavy) if heavy else 0):
        cells[max(heavy, key=slowness)] += 1
    capacities, conductances, r = [], [], 0.0
    for k, l in enumerate(layers):
        m = cells.get(k, 0)
        if not m:
            r += l.thickness / l.k
            continue
        half = 0.5 * l.thickness / l.k / m
        for _ in range(m):
            conductances.append(1.0 / (r + half))
            capacities.append(l.rho * l.cp * l.thickness / m)
            r = half
    conductances.append(1.0 / r)
    return capacities, conductances


def ground_resistance(area, perimeter, R_floor, wall=0.3, k_soil=2.0):
    """Resistance between a floor slab and the ground below [m^2 K/W], so that the steady loss is
    that of ISO 13370 (slab on ground, no edge insulation)."""
    B = area / (0.5 * perimeter)
    d = wall + k_soil * (R_SI["floor"] + R_floor + R_SE)
    U = (2 * k_soil / (math.pi * B + d) * math.log(math.pi * B / d + 1) if d < B
         else k_soil / (0.457 * B + d))
    return 1.0 / U - R_SI["floor"] - R_floor


def glass_at_angle(panes):
    """How much less sun a window lets in at a slant: ``(c, f_diffuse)``, with the
    share of the normal value ``c[0]*x + c[1]*x^2 + ...``, x the cosine of the angle of
    incidence, and its mean over the sky.  From Fresnel's equations for clear panes of 3 mm;
    coated glass is taken to change with the angle in the same way."""
    n, depth = 1.526, 0.1                    # refraction; absorption through a pane
    x = np.linspace(0.0, 1.0, 201)
    inside = np.sqrt(1.0 - (1.0 - x ** 2) / n ** 2)
    through = np.exp(-depth / inside)
    g = 0.0
    for r in (((x - n * inside) / (x + n * inside)) ** 2,
              ((n * x - inside) / (n * x + inside)) ** 2):      # both polarisations
        t1 = (1 - r) ** 2 * through / (1 - (r * through) ** 2)
        r1 = r * (1 + through * t1)
        # light between the panes, from the room outwards: T, R of the panes behind
        T, R, warm = np.ones_like(x), np.zeros_like(x), np.zeros_like(x)
        for k in range(panes, 0, -1):        # k-th from outside
            between = 1 / np.maximum(1 - r1 * R, 1e-12)
            absorbed = (1 - t1 - r1) * (1 + t1 * R * between)
            # of its warmth, more comes in the further inside the pane is
            warm = absorbed * (k - 0.5) / panes + t1 * between * warm
            T, R = t1 * between * T, r1 + t1 ** 2 * R * between
        g = g + 0.5 * (T + warm)
    share = g / g[-1]
    # the last coefficient makes the sum 1: exact at right angles
    powers = np.arange(1, 7)
    A = x[:, None] ** powers
    c, *_ = np.linalg.lstsq(A[:, :-1] - A[:, -1:], share - A[:, -1], rcond=None)
    c = np.append(c, 1.0 - c.sum())
    return c, float(np.sum(2.0 * c / (powers + 2)))


#: leakage model of Sherman and Grimsrud, coefficients of the ASHRAE Handbook, for 1, 2 and
#: 3 storeys: buoyancy [(L/s)^2/(cm^4 K)] and wind [(L/s)^2/(cm^4 (m/s)^2)]
_STACK = (0.000145, 0.000290, 0.000435)
SHELTER = {"open country": (0.000319, 0.000420, 0.000494),
           "few obstacles": (0.000246, 0.000325, 0.000382),
           "suburb": (0.000174, 0.000231, 0.000271),
           "town": (0.000104, 0.000137, 0.000161),
           "dense town": (0.000032, 0.000042, 0.000049)}


def leakage(n50, volume, storeys, shelter):
    """``(S, W)``: the wind and the temperature difference drive
    ``sqrt(S*|dT| + W*wind^2)`` [m^3/s] through the leaks found by a blower door."""
    # flow ~ dp^0.65; the area that passes it at 4 Pa
    q4 = n50 * volume / 3600.0 * (4.0 / 50.0) ** 0.65
    area = 1e4 * q4 / math.sqrt(2 * 4.0 / 1.2)                       # cm^2
    k = min(max(int(storeys), 1), 3) - 1
    return (1e-3 * area) ** 2 * _STACK[k], (1e-3 * area) ** 2 * SHELTER[shelter][k]
