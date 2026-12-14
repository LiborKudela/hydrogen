"""Stiff ODE / DAE problems from the Bari "Test Set for IVP Solvers".

F. Mazzia, C. Magherini et al., https://archimede.uniba.it/~testset/ --
equations, initial values, intervals and reference solutions transcribed
from the Fortran sources (`src/problems/*.f`, the `feval` / `meval` /
`init` / `solut` routines).

Each problem is written ONCE as a right-hand side over a tiny math library
(`rhs(y, u, lib)`, `lib.exp` / `lib.sqrt` from numpy or SymPy), so the same
formulas build both the hydrogen model (`build_model`) and the SciPy
reference integration (`make_reference.py`).  The problems are integrated
as ``M y' = f(t, y)``: `mass` lists the nonzero entries of M (None: the
identity); a variable whose column of M is empty is algebraic.

Per variable, `scale` is the typical magnitude (Newton weight and atol
reference; from the reference trajectory in `reference.json`) -- the
framework default ``max(|initial value|, 1)`` is meaningless for
concentrations of 1e-13.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REFERENCE_FILE = HERE / "reference.json"


class _NumLib:
    exp = staticmethod(np.exp)
    sqrt = staticmethod(np.sqrt)


class _SymLib:
    import sympy as _sp
    exp = staticmethod(_sp.exp)
    sqrt = staticmethod(_sp.sqrt)


@dataclass
class Problem:
    name: str
    title: str
    domain: str
    y0: list
    t_end: float
    reference: list                      # published, at t_end
    rhs: callable                        # rhs(y, u, lib) -> list of f_i
    mass: list | None = None             # [(i, j, value)] of M (0-based)
    inputs: dict = field(default_factory=dict)   # name -> u(t)
    t_quick: float | None = None         # quick tier horizon (None: t_end)
    # step control (TR-BDF2): local error tolerance, first step
    tol_local: float = 1e-4
    tol_local_quick: float = 1e-3
    dt_start: float = 1e-6
    note: str = ""

    @property
    def n(self):
        return len(self.y0)

    def differential(self):
        """Indices of the variables with a nonzero column of M."""
        if self.mass is None:
            return list(range(self.n))
        return sorted({j for _i, j, v in self.mass if v != 0.0})

    def rows(self):
        """M as a list of rows of (j, value)."""
        if self.mass is None:
            return [[(i, 1.0)] for i in range(self.n)]
        out = [[] for _ in range(self.n)]
        for i, j, v in self.mass:
            out[i].append((j, v))
        return out


# --------------------------------------------------------------------------- #
#  Problems
# --------------------------------------------------------------------------- #

def _rober(y, u, lib):
    y1, y2, y3 = y
    return [-0.04 * y1 + 1e4 * y2 * y3,
            0.04 * y1 - 1e4 * y2 * y3 - 3e7 * y2 ** 2,
            3e7 * y2 ** 2]


def _hires(y, u, lib):
    y1, y2, y3, y4, y5, y6, y7, y8 = y
    r = 280.0 * y6 * y8
    return [-1.71 * y1 + 0.43 * y2 + 8.32 * y3 + 0.0007,
            1.71 * y1 - 8.75 * y2,
            -10.03 * y3 + 0.43 * y4 + 0.035 * y5,
            8.32 * y2 + 1.71 * y3 - 1.12 * y4,
            -1.745 * y5 + 0.43 * (y6 + y7),
            -r + 0.69 * y4 + 1.71 * y5 - 0.43 * y6 + 0.69 * y7,
            r - 1.81 * y7,
            -(r - 1.81 * y7)]


_POLLU_K = [0.35, 26.6, 1.23e4, 8.6e-4, 8.2e-4, 1.5e4, 1.3e-4, 2.4e4, 1.65e4,
            9.0e3, 2.2e-2, 1.2e4, 1.88, 1.63e4, 4.8e7, 3.5e-4, 1.75e-2, 1.0e8,
            4.44e11, 1.24e3, 2.1, 5.78, 4.74e-2, 1.78e3, 3.12]


def _pollu(y, u, lib):
    k = _POLLU_K
    y = [None] + list(y)                 # 1-based like the source
    r = [None,
         k[0] * y[1], k[1] * y[2] * y[4], k[2] * y[5] * y[2], k[3] * y[7],
         k[4] * y[7], k[5] * y[7] * y[6], k[6] * y[9], k[7] * y[9] * y[6],
         k[8] * y[11] * y[2], k[9] * y[11] * y[1], k[10] * y[13],
         k[11] * y[10] * y[2], k[12] * y[14], k[13] * y[1] * y[6],
         k[14] * y[3], k[15] * y[4], k[16] * y[4], k[17] * y[16],
         k[18] * y[16], k[19] * y[17] * y[6], k[20] * y[19], k[21] * y[19],
         k[22] * y[1] * y[4], k[23] * y[19] * y[1], k[24] * y[20]]
    return [
        -r[1] - r[10] - r[14] - r[23] - r[24] + r[2] + r[3] + r[9] + r[11]
        + r[12] + r[22] + r[25],
        -r[2] - r[3] - r[9] - r[12] + r[1] + r[21],
        -r[15] + r[1] + r[17] + r[19] + r[22],
        -r[2] - r[16] - r[17] - r[23] + r[15],
        -r[3] + 2 * r[4] + r[6] + r[7] + r[13] + r[20],
        -r[6] - r[8] - r[14] - r[20] + r[3] + 2 * r[18],
        -r[4] - r[5] - r[6] + r[13],
        r[4] + r[5] + r[6] + r[7],
        -r[7] - r[8],
        -r[12] + r[7] + r[9],
        -r[9] - r[10] + r[8] + r[11],
        r[9],
        -r[11] + r[10],
        -r[13] + r[12],
        r[14],
        -r[18] - r[19] + r[16],
        -r[20],
        r[20],
        -r[21] - r[22] - r[24] + r[23] + r[25],
        -r[25] + r[24],
    ]


def _orego(y, u, lib):
    y1, y2, y3 = y
    return [77.27 * (y2 + y1 * (1 - 8.375e-6 * y1 - y2)),
            (y3 - (1 + y1) * y2) / 77.27,
            0.161 * (y1 - y3)]


def _vdpol(y, u, lib):
    y1, y2 = y
    return [y2, ((1 - y1 ** 2) * y2 - y1) / 1.0e-6]


_AKZO = dict(ks=115.83, k1=18.7, k2=0.58, k3=0.09, k4=0.42, kbig=34.4,
             kla=3.3, po2=0.9, hen=737.0)


def _chemakzo(y, u, lib):
    c = _AKZO
    y1, y2, y3, y4, y5, y6 = y
    r1 = c["k1"] * y1 ** 4 * lib.sqrt(y2)
    r2 = c["k2"] * y3 * y4
    r3 = (c["k2"] / c["kbig"]) * y1 * y5
    r4 = c["k3"] * y1 * y4 ** 2
    r5 = c["k4"] * y6 ** 2 * lib.sqrt(y2)
    fin = c["kla"] * (c["po2"] / c["hen"] - y2)
    return [-2 * r1 + r2 - r3 - r4,
            -0.5 * r1 - r4 - 0.5 * r5 + fin,
            r1 - r2 + r3,
            -r2 + r3 - 2 * r4,
            r2 - r3 + r5,
            c["ks"] * y1 * y4 - y6]


_TA = dict(ub=6.0, uf=0.026, alpha=0.99, beta=1e-6, r0=1000.0, r=9000.0,
           c1=1e-6, c2=2e-6, c3=3e-6, c4=4e-6, c5=5e-6)


def _transamp(y, u, lib):
    c = _TA
    y1, y2, y3, y4, y5, y6, y7, y8 = y
    ub, uf, al, be, r0, r = c["ub"], c["uf"], c["alpha"], c["beta"], c["r0"], c["r"]
    fac1 = be * (lib.exp((y2 - y3) / uf) - 1)
    fac2 = be * (lib.exp((y5 - y6) / uf) - 1)
    return [(y1 - u["uet"]) / r0,
            y2 / r + (y2 - ub) / r + (1 - al) * fac1,
            y3 / r - fac1,
            (y4 - ub) / r + al * fac1,
            y5 / r + (y5 - ub) / r + (1 - al) * fac2,
            y6 / r - fac2,
            (y7 - ub) / r + al * fac2,
            y8 / r]


def _transamp_mass():
    c1, c2, c3, c4, c5 = (_TA[k] for k in ("c1", "c2", "c3", "c4", "c5"))
    diag = [-c1, -c1, -c2, -c3, -c3, -c4, -c5, -c5]
    m = [(i, i, v) for i, v in enumerate(diag)]
    for i, cc in ((0, c1), (3, c3), (6, c5)):   # 2x2 blocks [[-c, c], [c, -c]]
        m += [(i, i + 1, cc), (i + 1, i, cc)]
    return m


PROBLEMS = {p.name: p for p in [
    Problem("rober", "Robertson chemical kinetics", "chemistry",
            [1.0, 0.0, 0.0], 1e11,
            [0.2083340149701255e-07, 0.8333360770334713e-13, 0.9999999791665050],
            _rober, t_quick=40.0, dt_start=1e-6,
            note="stiffness ratio ~1e11; y2 ~1e-5 .. 1e-13"),
    Problem("hires", "HIRES plant physiology", "biology",
            [1.0, 0, 0, 0, 0, 0, 0, 0.0057], 321.8122,
            [0.7371312573325668e-03, 0.1442485726316185e-03,
             0.5888729740967575e-04, 0.1175651343283149e-02,
             0.2386356198831331e-02, 0.6238968252742796e-02,
             0.2849998395185769e-02, 0.2850001604814231e-02],
            _hires, t_quick=5.0, dt_start=1e-4),
    Problem("pollu", "Pollution (atmospheric chemistry, 25 reactions)",
            "chemistry",
            [0, 0.2, 0, 0.04, 0, 0, 0.1, 0.3, 0.01, 0, 0, 0, 0, 0, 0, 0,
             0.007, 0, 0, 0], 60.0,
            [0.5646255480022769e-01, 0.1342484130422339e+00,
             0.4139734331099427e-09,     # exponent: see note
             0.5523140207484359e-02,
             0.2018977262302196e-06, 0.1464541863493966e-06,
             0.7784249118997964e-01, 0.3245075353396018e+00,
             0.7494013383880406e-02, 0.1622293157301561e-07,
             0.1135863833257075e-07, 0.2230505975721359e-02,
             0.2087162882798630e-03, 0.1396921016840158e-04,
             0.8964884856898295e-02, 0.4352846369330103e-17,
             0.6899219696263405e-02, 0.1007803037365946e-03,
             0.1772146513969984e-05, 0.5682943292316392e-04],
            _pollu, t_quick=2.0, dt_start=1e-8,
            note="y3 reference taken as 0.4139734331099427e-09: the e-08 we "
                 "transcribed disagrees with Radau at rtol 1e-12 by exactly "
                 "one decade while all eight mantissa digits match"),
    Problem("orego", "Oregonator (Belousov-Zhabotinskii oscillator)",
            "chemistry", [1.0, 2.0, 3.0], 360.0,
            [0.1000814870318523e+01, 0.1228178521549917e+04,
             0.1320554942846706e+03],
            _orego, t_quick=30.0, dt_start=1e-6,
            note="relaxation oscillation, period ~300"),
    Problem("vdpol", "Van der Pol oscillator, eps = 1e-6", "electrical",
            [2.0, 0.0], 2.0,
            [0.1706167732170483e+01, -0.8928097010247975e+00],
            _vdpol, t_quick=0.5, dt_start=1e-6,
            note="relaxation oscillator with sharp jumps"),
    Problem("chemakzo", "Chemical Akzo Nobel (index-1 DAE)", "chemistry",
            [0.444, 0.00123, 0.0, 0.007, 0.0, 115.83 * 0.444 * 0.007], 180.0,
            [0.1150794920661702e+00, 0.1203831471567715e-02,
             0.1611562887407974e+00, 0.3656156421249283e-03,
             0.1708010885264404e-01, 0.4873531310307455e-02],
            _chemakzo, mass=[(i, i, 1.0) for i in range(5)],
            t_quick=10.0, dt_start=1e-4),
    Problem("transamp", "Transistor amplifier (index-1 DAE, singular M)",
            "electrical",
            [0.0, 3.0, 3.0, 6.0, 3.0, 3.0, 6.0, 0.0], 0.2,
            [-0.5562145012262709e-02, 0.3006522471903042e+01,
             0.2849958788608128e+01, 0.2926422536206241e+01,
             0.2704617865010554e+01, 0.2761837778393145e+01,
             0.4770927631616772e+01, 0.1236995868091548e+01],
            _transamp, mass=_transamp_mass(),
            inputs={"uet": lambda t: 0.1 * math.sin(200.0 * math.pi * t)},
            t_quick=0.02, dt_start=1e-7,
            note="exponential diode laws, 100 Hz drive"),
]}


def load_reference():
    """Stored quick-tier references and typical magnitudes (`make_reference.py`)."""
    if REFERENCE_FILE.exists():
        return json.loads(REFERENCE_FILE.read_text())
    return {}


# --------------------------------------------------------------------------- #
#  hydrogen model
# --------------------------------------------------------------------------- #

def build_model(p: Problem, scales=None, atol_rel=1e-6):
    """A hydrogen `Model` for ``M y' = f``: one variable per component
    (`DifferentialVariable` where M has a nonzero column), one residual
    ``sum_j M_ij y_j' - f_i`` per row.  `scales` (typical magnitudes) set the
    Newton weight and ``atol = atol_rel * scale`` of each variable."""
    from hydrogen.model import DifferentialVariable, Input, Model, Variable

    diff = set(p.differential())
    scales = scales or [None] * p.n

    class TestSetProblem(Model):
        def declare_components(self):
            for i, v0 in enumerate(p.y0):
                s = scales[i]
                kw = {} if s is None else {"scale": s, "atol": atol_rel * s}
                cls = DifferentialVariable if i in diff else Variable
                self.add_component(f"y{i + 1}", cls(float(v0), None, **kw))
            for name, fn in p.inputs.items():
                self.add_component(name, Input(fn, None))

        def declare_equations(self):
            y = [self[f"y{i + 1}"].symbol for i in range(p.n)]
            u = {name: self[name].symbol for name in p.inputs}
            f = p.rhs(y, u, _SymLib)
            eqs = []
            for i, row in enumerate(p.rows()):
                lhs = sum(v * self[f"der_y{j + 1}"].symbol for j, v in row)
                eqs.append(lhs - f[i])
            return eqs

    TestSetProblem.__name__ = f"TestSet_{p.name}"
    return TestSetProblem()


def final_values(m, p: Problem):
    """The model's current values of y1..yn (recorded value if the reducer
    eliminated a variable)."""
    def find(names, req):
        for k, n in enumerate(names):
            if n == req or n.endswith("." + req):
                return k
        return None

    names = [getattr(v, "full_name", v.name) for v in m.active_vars_references]
    x = m.get_vars_values()
    out = []
    for i in range(p.n):
        k = find(names, f"y{i + 1}")
        if k is None:
            k2 = find(m.record["vars_names"], f"y{i + 1}")
            out.append(float(np.asarray(m.record["state"])[-1][k2]))
        else:
            out.append(float(x[k]))
    return out


def scd(computed, reference, atol=0.0):
    """Minimum number of significant correct digits over the components (the
    test set's accuracy measure, mixed absolute/relative error)."""
    c, r = np.asarray(computed, float), np.asarray(reference, float)
    err = np.abs(c - r) / np.maximum(np.abs(r), max(atol, 1e-300))
    err = np.where(np.abs(r) <= atol, np.abs(c - r), err)
    worst = float(np.max(err))
    return math.inf if worst == 0.0 else -math.log10(worst)
