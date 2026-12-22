"""Manufactured I beam, fixed steps, EN nominal fire, SI."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import csv

import numpy as np
from examples.beam import model as b
from firethermalpy import MaterialTable, RobinRadiation, ThermalSolver, iso834


def response(mesh, T):
    y = mesh.node_loc_xy_m[mesh.tri_nodes, 1]
    theta = T[mesh.tri_nodes] - 20
    A = mesh.tri_area_m2
    q0 = A @ theta.mean(axis=1)
    q1 = A @ (theta.sum(axis=1) * y.sum(axis=1) + (theta * y).sum(axis=1)) / 12
    mid = -b.LOAD * b.SPAN**3 / (48 * b.E * b.INERTIA) + b.ALPHA * b.SPAN**2 * q1 / (
        8 * b.INERTIA
    )
    N = -b.E * b.ALPHA * q0
    return {
        "mean_C": 20 + q0 / b.AREA,
        "mid_m": mid,
        "axial_N": N,
        "extension_m": b.ALPHA * q0 * b.SPAN / b.AREA,
    }


def check(mesh, T):
    exact = response(mesh, T)
    sec = b.section(mesh, T)
    free = b.response(sec, False)
    blocked = b.response(sec, True)
    return dict(
        **exact,
        mid_actual_m=free["mid_uy_m"],
        blocked_mid_m=blocked["mid_uy_m"],
        N_actual=blocked["axial_N"],
        extension_actual_m=free["right_ux_m"],
        free_N=free["axial_N"],
    )


mesh = b.section_mesh()
rows = []
for dt in [1.0, 0.5, 0.25]:
    solver = ThermalSolver(
        mesh,
        {0: MaterialTable([0, 1200], [45, 45], [3.925e6, 3.925e6])},
        RobinRadiation(iso834, iso834, 25, 0.7),
    )
    T = np.full(mesh.n_node, 20.0)
    for i in range(1, int(120 / dt) + 1):
        T, _ = solver.advance(T, dt, i * dt)
    rows.append(dict(triangles=len(mesh.tri_nodes), dt=dt, **check(mesh, T)))
with Path(sys.argv[1]).open("x", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
