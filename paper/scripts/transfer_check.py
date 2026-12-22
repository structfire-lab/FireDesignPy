"""Compare two thermal transfers on opposite diagonals, in SI units."""

import csv
import sys
from pathlib import Path

import numpy as np
from firedesign.model.thermal_transfer.tri3_temperature import prepare_tri3_projection
from fireexchange import MemberFrame

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from examples.beam import model as b


def reference(xy, tri, T, n):
    for i in range(0, len(tri), 2):
        donors = tri[i : i + 2]
        box = xy[donors]
        lo, hi = box.min((0, 1)), box.max((0, 1))
        diag = xy[sorted(set(donors[0]) & set(donors[1]))]
        positive = np.prod(diag[1] - diag[0]) > 0
        gx, gy = np.linspace(lo, hi, n + 1).T
        inv = np.linalg.inv(
            np.concatenate([box.transpose(0, 2, 1), np.ones((2, 1, 3))], axis=1)
        )
        for j in range(n):
            for k in range(n):
                a, c = [gx[j], gy[k]], [gx[j + 1], gy[k + 1]]
                e, d = [gx[j + 1], gy[k]], [gx[j], gy[k + 1]]
                for v in [(a, e, d), (c, d, e)] if positive else [(e, c, a), (d, a, c)]:
                    v = np.array(v)
                    # Each half lies wholly in one linear donor. Integrate y*T
                    # exactly by a degree-two rule, independent of clipping.
                    midpoint = (v[1] + v[2]) / 2
                    m0, m1 = np.zeros((2, len(T)))
                    for u in v[1:]:
                        half = np.array([v[0], u, midpoint])
                        weights = inv @ np.vstack([half.T, np.ones(3)])
                        parent = np.argmax(weights.min(axis=(1, 2)))
                        if weights[parent].min() < -1e-11:
                            raise ValueError("Split crosses a donor interface")
                        vals = T[:, donors[parent]] @ weights[parent] @ b.BARY.T
                        m0 += vals.mean(1) / 2
                        m1 += vals @ (b.BARY @ half[:, 1]) / 6
                    wc = inv @ np.r_[v.mean(0), 1.0]
                    idx = np.argmax(wc.min(1))
                    if wc[idx].min() < -1e-11:
                        raise ValueError("Centroid outside donor pair")
                    yield v[:, ::-1], m0, m1, T[:, donors[idx]] @ wc[idx]


def main():
    mesh = b.section_mesh()
    times, samples = zip(*b.thermal_steps(mesh))
    T = np.asarray(samples) - 20.0
    xy = mesh.node_loc_xy_m
    tri = mesh.tri_nodes
    A = mesh.tri_area_m2
    y = xy[tri, 1]
    theta = T[:, tri]
    q0 = theta.mean(2) @ A
    q1 = (theta.sum(2) * y.sum(1) + (theta * y).sum(2)) @ A / 12
    cold = -b.LOAD * b.SPAN**3 / (48 * b.E * b.INERTIA)
    factor = b.ALPHA * b.SPAN**2 / (8 * b.INERTIA)
    frame = MemberFrame(
        np.zeros(3), np.eye(3), np.array([[0.0, 1.0], [1.0, 0.0]]), np.zeros(2)
    )
    source = {"nodes_m": xy, "triangles": tri, "material_id": np.zeros(len(tri), int)}
    rows = []
    for n in (1, 2, 4):
        target, mean, first, center = map(np.array, zip(*reference(xy, tri, T, n)))
        count = len(target)
        op = prepare_tri3_projection(
            **source,
            frame=frame,
            excluded_material_ids=(),
            target_vertices_yz_m=target,
            target_fiber_id=np.arange(count),
            target_material_id=np.zeros(count, int),
        )
        U = (
            op.project(
                **source, time_s=np.array(times), temperature_C=T + 20
            ).temperature_C
            - 20
        )
        np.testing.assert_allclose(U, mean.T, rtol=0, atol=2e-10)
        area = np.array([f.area_m2 for f in op.fibers])
        Y = target[:, :, 0] @ b.BARY.T
        yc = Y.mean(1)
        np.testing.assert_allclose(
            [area.sum(), area @ (Y**2).mean(1)], [b.AREA, b.INERTIA], rtol=1e-13, atol=0
        )
        np.testing.assert_allclose(first.T @ area, q1, rtol=0, atol=1e-16)
        np.testing.assert_allclose(U @ area, q0, rtol=0, atol=1e-13)
        for method, temp in [("area", U), ("centroid", center.T)]:
            err0 = temp @ area - q0
            err1 = temp @ (area * yc) - q1
            bound = abs(factor) * (np.abs(first.T - temp * yc) @ area)
            if np.any(np.abs(factor * err1) > bound + 1e-14):
                raise ArithmeticError("Moment bound")
            for i, t in enumerate(times):
                rows.append(
                    {
                        "method": method,
                        "cells": count,
                        "time_s": t,
                        "mean_error_K": err0[i] / b.AREA,
                        "force_error_N": -b.E * b.ALPHA * err0[i],
                        "mid_error_um": 1e6 * factor * err1[i],
                        "absolute_sum_um": 1e6 * bound[i],
                    }
                )
            fs = b.FiberSection(
                tuple(
                    b.Fiber(str(j), a, w, b.E, b.ALPHA, v, 20.0)
                    for j, (a, w, v) in enumerate(
                        zip(
                            Y.ravel(),
                            np.repeat(area / 3, 3),
                            np.repeat(temp[-1] + 20, 3),
                            strict=True,
                        )
                    )
                )
            )
            free = b.response(fs, False)
            held = b.response(fs, True)
            np.testing.assert_allclose(
                [free["mid_uy_m"], held["mid_uy_m"]],
                cold + factor * (q1[-1] + err1[-1]),
                atol=1e-13,
                rtol=0,
            )
            np.testing.assert_allclose(
                held["axial_N"], -b.E * b.ALPHA * (q0[-1] + err0[-1]), atol=1e-6, rtol=0
            )
            print(rows[-1], flush=True)
    with (root / "transfer.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
