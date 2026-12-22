"""Cooke (1987). Five depth readings per station, in mm from the bottom."""

import csv
import sys

import numpy as np
from firestructpy.materials.history import SteelHistoryPoint
from firestructpy.materials.steel import SteelEnvelope, thermal_strain
from firestructpy.sections.control import solve_section
from firestructpy.sections.nonlinear import NonlinearFiberSection, PointFiber

with open(sys.argv[1], encoding="utf-8-sig") as f:
    data = list(csv.DictReader(f))
assert len(data) == 60
ids = [str(i) for i in range(288)]
y = []
a = []
for l, h, w in [
    (0, 0.00597, 0.044),
    (0.00597, 0.104 - 0.00597, 0.0042),
    (0.104 - 0.00597, 0.104, 0.044),
]:
    dz = (h - l) / 96
    y.extend(l + (np.arange(96) + 0.5) * dz - 0.052)
    a.extend([w * dz] * 96)
y, a = np.array(y), np.array(a)
B = np.c_[np.ones_like(y), -y]
steel = SteelEnvelope(275e6, 200e9)
table = []
for station in range(1, 13):
    s = sorted(
        (r for r in data if r["station"] == str(station)),
        key=lambda x: float(x["depth_mm"]),
    )
    assert len(s) == 5
    depth = np.array([float(r["depth_mm"]) for r in s]) / 1000
    assert np.all(np.diff(depth) > 0)
    raw = np.interp(y + 0.052, depth, [float(r["temperature_C"]) for r in s])
    eq = 20 + B @ np.linalg.solve(B.T @ (a[:, None] * B), B.T @ (a * (raw - 20)))
    q = B.T @ (a * (raw - eq))
    assert max(abs(q)) < 2e-13
    for name, temp in [("piecewise", raw), ("equivalent", eq)]:
        assert min(temp) >= 20 and max(temp) <= 1000
        E, fp = [
            np.array([getattr(steel.properties(float(t)), k) for t in temp])
            for k in ("E", "fp")
        ]
        th = np.array([thermal_strain(float(t)) for t in temp])
        eps = np.linalg.solve(B.T @ ((a * E)[:, None] * B), B.T @ (a * E * th))
        ratio = max(abs(E * (B @ eps - th)) / fp)
        for steps in (6, 12, 24):
            sec = NonlinearFiberSection(
                tuple(
                    PointFiber(i, float(z), float(w), SteelHistoryPoint(275e6, 200e9))
                    for i, z, w in zip(ids, y, a, strict=True)
                )
            )
            for fraction in np.linspace(0, 1, steps + 1)[1:]:
                values = dict(
                    zip(ids, map(float, 20 + fraction * (temp - 20)), strict=True)
                )
                solve_section(sec, values, N=0.0, M=0.0, atol=1e-7)
                state = sec.commit()
                stress = np.array([f.state.stress for f in state.fibers])
                N, M = B.T @ (a * stress)
                assert abs(N) < 1e-5 and abs(M) < 1e-6

            ever = np.array([f.state.accumulated for f in state.fibers])
            table.append(
                {
                    "station": station,
                    "profile": name,
                    "increments": steps,
                    "curvature_per_m": state.strain[1],
                    "peak_stress_MPa": max(abs(stress)) / 1e6,
                    "plastic_fibers": sum(ever > 0),
                    "plastic_area_fraction": a @ (ever > 0) / sum(a),
                    "max_plastic_strain": max(ever),
                }
            )
with open(sys.argv[2], "x", newline="") as f:
    w = csv.DictWriter(f, fieldnames=table[0])
    w.writeheader()
    w.writerows(table)
