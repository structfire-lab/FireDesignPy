"""Direct convection/radiation and two insulated cuts for a quarter square."""

import numpy as np
from firethermalpy import (
    MaterialTable,
    RobinRadiation,
    StepFailure,
    ThermalMesh,
    ThermalSolver,
)


def temperatures(
    *,
    grid,
    conductivity,
    capacity,
    lengths,
    counts,
    initial,
    gas,
    h,
    emissivity,
    dt,
    times,
    quarter,
):
    if not np.isfinite(dt) or dt <= 0 or not len(times):
        raise ValueError("Expected a positive time step and output times")
    outputs = {}
    for t in times:
        if not np.isfinite(t) or t < 0:
            raise ValueError("Invalid output time")
        j = round(t / dt)
        if abs(j * dt - t) > 4 * np.spacing(float(t)) or j in outputs:
            raise ValueError("Use distinct times on the integration grid")
        outputs[j] = t
    nx, ny = counts
    scale = [lengths[0] / nx, lengths[1] / ny]
    nodes = np.array([[i, j] for j in range(ny + 1) for i in range(nx + 1)]) * scale
    tris = []
    edges = []
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            u, c, d = a + 1, a + nx + 2, a + nx + 1
            tris.extend(((a, u, c), (a, c, d)))
            if i == nx - 1:
                edges.append((u, c))
            if quarter and j == ny - 1:
                edges.append((c, d))
    mesh = ThermalMesh(nodes, np.array(tris), np.zeros(len(tris), int), np.array(edges))
    g = np.asarray(grid, float)
    mat = MaterialTable(g, conductivity, capacity + 0 * g, g * capacity)
    solver = ThermalSolver(
        mesh, {0: mat}, RobinRadiation(lambda t: gas, lambda t: gas, h, emissivity)
    )
    v = np.full(len(nodes), float(initial))
    out = {}
    for j in range(max(outputs) + 1):
        t = j * dt
        if j:
            before = v.copy()
            try:
                v, _ = solver.advance(v, dt, t)
            except StepFailure:
                np.testing.assert_array_equal(before, v)
                return out, t
        if j in outputs:
            out[outputs[j]] = (
                float(v[0])
                if quarter
                else float(
                    np.interp(lengths[1] * 0.5, nodes[:: nx + 1, 1], v[:: nx + 1])
                )
            )
    return out, None
