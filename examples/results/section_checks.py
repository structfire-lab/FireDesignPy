"""Run two synthetic checks without external models or proprietary inputs."""

import numpy as np
from firedesign.model.structural_fire.planar_cuts import project_gauss_resultants
from firethermalpy import RobinRadiation, ThermalMesh, ThermalSolver
from firethermalpy.materials import code_table, steel
from firethermalpy.section.history import solve_history, verify_history


def steel_coupon():
    mesh = ThermalMesh(
        [[0, 0], [0.01, 0], [0, 0.01]], [[0, 1, 2]], [0], [[0, 1], [1, 2], [2, 0]]
    )
    material = code_table(
        steel, ambient_lower_C=0, ambient_extension="steel_polynomial"
    )
    model = ThermalSolver(
        mesh,
        {0: material},
        RobinRadiation(60.0, 60.0, 25.0, 0.0),
        relative_conduction=True,
    )
    history = solve_history(model, 10.0, [0.0, 1.0, 2.0], 0.5)
    digest = history.digest
    # Keep the trusted digest outside the history for later use.
    verify_history(model, history, expected_digest=digest)
    assert len(history.steps) == 4
    assert (
        10.0
        < history.temperatures_c[-1].min()
        <= history.temperatures_c[-1].max()
        < 60.0
    )
    print("Temperature at 2 s (deg C):", history.temperatures_c[-1])
    print("History SHA-256:", digest)


def beam_cut():
    # A 4 m chord under nodal actions. Ordered station data in N and N m.
    xi, _ = np.polynomial.legendre.leggauss(3)
    result = project_gauss_resultants(
        4.0, 10_000.0 + 500.0 * xi, 6_000.0 + 4_000.0 * xi
    )
    mid = result.at(0.5)
    np.testing.assert_allclose(
        [mid.axial_N, mid.shear_N, mid.moment_Nm], [10_000.0, 2_000.0, 6_000.0]
    )
    print("Midspan N (N), V (N), M (N m):", mid.axial_N, mid.shear_N, mid.moment_Nm)


if __name__ == "__main__":
    steel_coupon()
    beam_cut()
