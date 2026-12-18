"""Make the figures of the documentation that are computed, not drawn by hand.

    python -m hydrogen.components.docs.make_figures

Writes into ``images/``: ``pv_efficiency.svg`` (from the coefficients the Photovoltaics
component uses), ``pid_steps.svg`` (the PID component's equations on a small loop) and
``timeseries_example.png`` (a Timeseries plot of the canvas, with made-up data).
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

IMAGES = Path(__file__).resolve().parent / "images"

_STYLE = {"figure.facecolor": "white", "axes.facecolor": "white", "font.size": 10,
          "axes.grid": True, "grid.color": "#e0e0e0", "axes.spines.top": False,
          "axes.spines.right": False, "svg.fonttype": "none"}


def pv_efficiency(path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from hydrogen.components.power.photovoltaics import _HULD

    def relative(tech, G, T_cell):
        k1, k2, k3, k4, k5, k6 = _HULD[tech]
        g = G / 1000.0
        L = np.log(g)
        dT = T_cell - 25.0
        return 1 + k1 * L + k2 * L ** 2 + k3 * dT + k4 * dT * L + k5 * dT * L ** 2 + k6 * dT ** 2

    G = np.linspace(50, 1200, 200)
    with plt.rc_context(_STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.3), sharey=True)
        for T, color in ((10, "#1e88e5"), (25, "#43a047"), (45, "#fb8c00"), (65, "#e53935")):
            a.plot(G, relative("crystSi", G, T), color=color, label=f"cells at {T} °C")
        a.set_title("Crystalline silicon")
        a.set_xlabel("light on the cells [W/m²]")
        a.set_ylabel("output per watt peak,\nrelative to 1000 W/m², 25 °C")
        a.legend(frameon=False, loc="lower right")
        for tech, color in (("crystSi", "#43a047"), ("crystSi2025", "#00897b"),
                            ("CIS", "#8e24aa"), ("CdTe", "#6d4c41")):
            b.plot(G, relative(tech, G, 45.0), color=color, label=tech)
        b.set_title("Each technology, cells at 45 °C")
        b.set_xlabel("light on the cells [W/m²]")
        b.legend(frameon=False, loc="lower right")
        a.set_ylim(0.55, 1.12)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def _pid_loop(kp, ki, kd=0.0, Tf=1.0, limits=None, Ni=1.0, t_end=600.0, dt=0.05):
    """The PID component's equations on a first-order plant tau*dx/dt = y - x
    (tau = 60 s), the reference stepping from 0 to 0.9 at t = 10 s."""
    tau, n = 60.0, int(t_end / dt)
    t = np.arange(n) * dt
    x = x_i = x_d = 0.0
    out_x, out_y = np.empty(n), np.empty(n)
    for k in range(n):
        e = (0.9 if t[k] >= 10.0 else 0.0) - x
        der_x_d = (e - x_d) / Tf
        v = kp * e + x_i + kd * der_x_d
        y = v if limits is None else min(max(v, limits[0]), limits[1])
        x_i += dt * ki * (e + (Ni * (y - v) if limits is not None else 0.0))
        x_d += dt * der_x_d
        x += dt * (y - x) / tau
        out_x[k], out_y[k] = x, y
    return t, out_x, out_y


def pid_steps(path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context(_STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.3), sharey=True)
        t, *_ = _pid_loop(1, 0)
        a.plot(t, np.where(t >= 10, 0.9, 0.0), color="#9e9e9e", ls="--", label="reference")
        for (kp, ki, kd), label, color in (((4, 0, 0), "P: kp = 4", "#1e88e5"),
                                          ((4, 0.1, 0), "PI: + ki = 0.1 1/s", "#43a047"),
                                          ((4, 0.1, 40), "PID: + kd = 40 s", "#e53935")):
            t, x, _y = _pid_loop(kp, ki, kd)
            a.plot(t, x, color=color, label=label)
        a.set_title("No limits")
        a.set_xlabel("time [s]")
        a.set_ylabel("measured value (feedback)")
        a.legend(frameon=False, loc="lower right")
        b.plot(t, np.where(t >= 10, 0.9, 0.0), color="#9e9e9e", ls="--", label="reference")
        for Ni, label, color in ((0.0, "Ni = 0: no anti-windup", "#e53935"),
                                 (1.0, "Ni = 1 (default)", "#43a047")):
            t, x, _y = _pid_loop(4, 0.1, limits=(0.0, 1.0), Ni=Ni)
            b.plot(t, x, color=color, label=label)
        b.set_title("Output limited to 0 … 1, PI")
        b.set_xlabel("time [s]")
        b.legend(frameon=False, loc="lower right")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def timeseries_example(path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from hydrogen.ui.qt import QtWidgets
    from hydrogen.ui.plots import TimeseriesChart

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    t = np.linspace(0, 2 * 86400, 400)
    day = 2 * math.pi * (t / 86400 - 0.375)
    data = {"house.T_room": (t, 21.0 + 0.8 * np.sin(day)),
            "weather.T": (t, 4.0 + 5.0 * np.sin(day) + 0.6 * np.sin(5.3 * day))}

    class Source:
        def series(self, full):
            return data.get(full, ((), ()))

    chart = TimeseriesChart()
    chart.set_title("Room and outdoors")
    chart.consume_payload([{"full": "house.T_room", "label": "room [°C]"},
                           {"full": "weather.T", "label": "outdoors [°C]"}])
    chart._settings["y_title"] = "°C"
    chart._apply_settings()
    chart.set_live_source(Source())
    chart.resize(560, 320)
    chart.show()
    for _ in range(5):
        app.processEvents()
    chart.grab().save(str(path))
    chart.close()


def main():
    IMAGES.mkdir(exist_ok=True)
    pv_efficiency(IMAGES / "pv_efficiency.svg")
    pid_steps(IMAGES / "pid_steps.svg")
    timeseries_example(IMAGES / "timeseries_example.png")
    print("written to", IMAGES)


if __name__ == "__main__":
    main()
