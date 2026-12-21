"""Flux continuity, heat balance and relabeling on a skew, two-material TRI3 mesh."""

import numpy as np
import pytest

from firethermalpy import MaterialTable, RobinRadiation, ThermalMesh, ThermalSolver


def patch(relative, reverse):
    # Two conforming strips. Interior fans deliberately contain obtuse angles.
    xy = np.array(
        [
            [0, 0],
            [0.4, 0],
            [1, 0],
            [0, 1],
            [0.4, 1],
            [1, 1],
            [0.083, 0.23],
            [0.89, 0.614],
            [0.4, 0.37],
        ]
    )
    triangles = []
    for center, ring in ((6, (0, 1, 8, 4, 3)), (7, (1, 2, 5, 4, 8))):
        triangles.extend((center, i, j) for i, j in zip(ring, ring[1:] + ring[:1], strict=True))
    cells = np.array(triangles)
    ids = np.repeat([0, 1], 5)
    if reverse:
        cells, ids = cells[::-1, ::-1], ids[::-1]
    mesh = ThermalMesh(xy, cells, ids, [[0, 3], [2, 5]])
    mats = {
        i: MaterialTable([0.0, 100.0], [k, k], [c, c])
        for i, (k, c) in enumerate(((2, 1000), (6, 2500)))
    }
    wall = RobinRadiation([64.0, 44.0], 0.0, 10.0, 0.0)
    options = {} if relative is None else {"relative_conduction": relative}
    return ThermalSolver(mesh, mats, wall, **options)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("relative", [None, True])
def test_exact_interface_flux(relative, reverse):
    s = patch(relative, reverse)
    x = s.mesh.node_loc_xy_m[:, 0]
    # q=40 W/m² to the right, continuous T and k*dT/dx across x=0.4 m.
    steady = 60 - 20 * np.minimum(x, 0.4) - 40 / 6 * np.maximum(x - 0.4, 0)
    r, _, info = s.residual(steady, steady, 1.0, 1.0, True)
    assert abs(info["heat_J_m"]) < 1e-12
    assert max(abs(r)) < 1e-11
    trial, log = s.advance(steady, 1.0, 1.0)
    np.testing.assert_array_equal(trial, steady)
    assert log["iterations"] == 0


@pytest.mark.parametrize("reverse", [False, True])
def test_transient_balance_independent_of_labels(reverse):
    s = patch(True, reverse)
    mesh = s.mesh
    assert np.any(mesh.tri_conduction_geometry[:, 0, 1] > 0) or np.any(
        mesh.tri_conduction_geometry[:, 1, 2] > 0
    )
    initial = np.full(mesh.n_node, 50.0)
    times = np.arange(0.0, 21.0, 2.0)
    frames, logs = s.solve(initial, times, 1.0)
    reference, _ = patch(None, False).solve(initial, times, 1.0)
    np.testing.assert_allclose(frames, reference, rtol=0, atol=2e-11)
    capacity = np.choose(mesh.tri_material_id, [1000.0, 2500.0])
    change = (frames[-1] - initial)[mesh.tri_nodes].mean(axis=1)
    assert (change * capacity) @ mesh.tri_area_m2 == pytest.approx(
        sum(row["heat_J_m"] for row in logs), abs=1e-9
    )
    assert np.array_equal(initial, np.full(mesh.n_node, 50.0))
