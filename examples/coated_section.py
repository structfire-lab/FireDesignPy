"""One-sided heating of a 10 mm steel plate with optional 10 mm insulation.

SI units, synthetic constant properties. The top and sides are insulated.
The two materials share interface nodes. Only the bottom edge sees the fire.
"""

import numpy as np

from firethermalpy import (
    MaterialTable,
    RobinRadiation,
    ThermalMesh,
    ThermalSolver,
    iso834,
)


def steel_mean(coated, *, divisions=4, dt_s=5.0, steps=120):
    """Area-weighted mean steel temperature (°C) after each accepted step."""
    # Each row spans 10 mm. Material 0 is steel and 1 is insulation.
    first = -divisions if coated else 0
    nodes = [
        (x, j * 0.01 / divisions)
        for j in range(first, divisions + 1)
        for x in (0.0, 0.01)
    ]
    cells, ids = [], []
    for j in range(first, divisions):
        i = 2 * (j - first)
        cells.extend([(i, i + 1, i + 3), (i, i + 3, i + 2)])
        ids.extend([int(j < 0)] * 2)
    mesh = ThermalMesh(nodes, cells, ids, [[0, 1]])
    # Temperature °C, conductivity W/(m K), volumetric heat capacity J/(m³ K).
    materials = {0: MaterialTable([0, 1200], [45, 45], [3925000, 3925000])}
    if coated:
        materials[1] = MaterialTable([0, 1200], [0.2, 0.2], [500000, 500000])
    solver = ThermalSolver(mesh, materials, RobinRadiation(iso834, iso834, 25.0, 0.7))
    steel = np.asarray(cells)[np.asarray(ids) == 0]
    temperature = np.full(len(nodes), 20.0)
    history = []
    for step in range(1, steps + 1):
        temperature, _ = solver.advance(temperature, dt_s, step * dt_s)
        # Equal-area linear triangles integrate exactly by their vertex mean.
        history.append(temperature[steel].mean())
    return np.asarray(history)


if __name__ == "__main__":
    for coated in (False, True):
        mean = steel_mean(coated)
        print(f"600 s, coated={coated}, steel mean = {mean[-1]:.2f} °C")
