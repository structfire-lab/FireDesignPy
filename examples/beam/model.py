"""A manufactured one-way thermal to elastic beam comparison. SI units and degC."""

import itertools
from collections import Counter
from importlib.metadata import version

import numpy as np

from firestructpy.model import NodalLoad, Node, Restraint
from firestructpy.sections import Fiber, FiberSection
from firestructpy.thermoelastic import ThermalMember, ThermalModel, solve_thermal
from firethermalpy import (
    MaterialTable,
    RobinRadiation,
    ThermalMesh,
    ThermalSolver,
    iso834,
)

from .ambient import AREA, CLEAR, HEIGHT, INERTIA, LOAD, SPAN, WEB, WIDTH, E, cold

ALPHA = 12e-6
STEP, END = 5, 120
# Three barycentric points, each with 1/3 of the triangle area. This rule
# integrates y^2 and y*T exactly when temperature is linear on a TRI3.
BARY = (np.eye(3) * 3 + 1) / 6


def section_mesh():
    """Width coordinate first, vertical local y second. Omit the top edge only."""
    z = np.r_[
        np.linspace(-WIDTH / 2, -WEB / 2, 8)[:-1],
        -WEB / 2,
        0,
        WEB / 2,
        np.linspace(WEB / 2, WIDTH / 2, 8)[1:],
    ]
    y = np.r_[
        np.linspace(-HEIGHT / 2, -CLEAR / 2, 3)[:-1],
        np.linspace(-CLEAR / 2, CLEAR / 2, 19),
        np.linspace(CLEAR / 2, HEIGHT / 2, 3)[1:],
    ]
    nodes, cells = {}, []
    for j, (bottom, top) in enumerate(itertools.pairwise(y)):
        for i, (a, b) in enumerate(itertools.pairwise(z)):
            if abs(bottom + top) < CLEAR and abs(a + b) > WEB:
                continue
            p, q, r, s = [
                nodes.setdefault(x, len(nodes))
                for x in [(a, bottom), (b, bottom), (b, top), (a, top)]
            ]
            cells.extend(
                [(p, q, r), (p, r, s)] if (i + j) % 2 else [(p, q, s), (q, r, s)]
            )
    xy = np.array(list(nodes))
    counts = Counter(
        tuple(sorted(edge)) for p, q, r in cells for edge in [(p, q), (q, r), (r, p)]
    )
    edges = [
        pair
        for pair, k in counts.items()
        if k == 1 and not (xy[list(pair), 1] == HEIGHT / 2).all()
    ]
    return ThermalMesh(xy, cells, np.zeros(len(cells), dtype=int), edges)


def thermal_steps(mesh):
    material = MaterialTable([0, 1200], [45, 45], [7850 * 500] * 2)
    fire = RobinRadiation(iso834, iso834, 25, 0.7)
    solver = ThermalSolver(mesh, {0: material}, fire)
    values = np.full(mesh.n_node, 20.0)
    yield 0, values.copy()
    for second in range(STEP, END + 1, STEP):
        values, _ = solver.advance(values, float(STEP), float(second))
        yield second, values.copy()


def section(mesh, values):
    y = (mesh.node_loc_xy_m[mesh.tri_nodes, 1] @ BARY.T).ravel()
    t = (values[mesh.tri_nodes] @ BARY.T).ravel()
    area = np.repeat(mesh.tri_area_m2 / 3, 3)
    return FiberSection(
        tuple(
            Fiber(str(i), coord, a, E, ALPHA, temp, 20.0)
            for i, (coord, a, temp) in enumerate(zip(y, area, t, strict=True))
        )
    )


def response(fibers, restrained):
    supports = [Restraint(0, 0), Restraint(0, 1), Restraint(2, 1)]
    if restrained:
        supports.append(Restraint(2, 0))
    model = ThermalModel(
        (Node(0, 0), Node(SPAN / 2, 0), Node(SPAN, 0)),
        (ThermalMember(0, 1, fibers), ThermalMember(1, 2, fibers)),
        supports,
        [NodalLoad(1, fy=-LOAD)],
    )
    result = solve_thermal(model)
    left, right = result.reaction[[0, 2], :2]
    return {
        "mid_uy_m": float(result.displacement[1, 1]),
        "right_ux_m": float(result.displacement[2, 0]),
        "axial_N": float(result.gauss_force[0, 0, 0]),
        "left_x_N": float(left[0]),
        "left_y_N": float(left[1]),
        "right_x_N": float(right[0]) if restrained else 0.0,
        "right_y_N": float(right[1]),
    }


def history():
    mesh = section_mesh()
    samples = []
    y = mesh.node_loc_xy_m[:, 1]
    for time, values in thermal_steps(mesh):
        fibers = section(mesh, values)
        samples.append(
            {
                "time_s": time,
                "gas_C": float(iso834(time)),
                "bottom_center_C": float(
                    values[(y == -HEIGHT / 2) & (mesh.node_loc_xy_m[:, 0] == 0)].item()
                ),
                "top_center_C": float(
                    values[(y == HEIGHT / 2) & (mesh.node_loc_xy_m[:, 0] == 0)].item()
                ),
                "roller": response(fibers, False),
                "restrained": response(fibers, True),
            }
        )
    return {
        "schema": "fdpy.elastic-beam/1",
        "basis": "synthetic",
        "versions": {n: version(n) for n in ("firedesignpy", "structdesignpy")},
        "span_m": SPAN,
        "downward_load_N": LOAD,
        "area_m2": AREA,
        "inertia_m4": INERTIA,
        "triangles": len(mesh.tri_nodes),
        "fibers": len(fibers.fibers),
        "sdpy_ambient": cold(),
        "samples": samples,
    }
