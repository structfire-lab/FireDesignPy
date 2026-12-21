"""Conduction checks use independent constant-gradient virtual work per unit length."""

from itertools import permutations

import numpy as np
import pytest

from firethermalpy import MaterialTable, RobinRadiation, ThermalMesh, ThermalSolver


def solver(order=(0, 1, 2), **kwargs):
    mesh = ThermalMesh([[0.0, 0.0], [0.019, 0.001], [0.007, 0.37]], [order], [0], [[0, 1]])
    material = MaterialTable([0.0, 1000.0], [1.0, 3.0], [1000.0, 1000.0], [0.0, 1.0e6])
    return ThermalSolver(
        mesh, {0: material}, RobinRadiation(lambda t: 0.0, lambda t: 0.0, 0.0, 0.0), **kwargs
    )


@pytest.mark.parametrize("order", list(permutations(range(3))))
def test_partition_of_unity_and_affine_work(order):
    s = solver(order, relative_conduction=True)
    before = s.mesh.tri_conduction_geometry.copy()
    for c in (0.0, 19.95, 1000.0):
        v = np.full(3, c)
        r, _, info = s.residual(v, v, 1.0, 1.0, True)
        assert np.array_equal(r, np.zeros(3))
        assert info["heat_J_m"] == info["storage_J_m"] == 0.0
    x = s.mesh.node_loc_xy_m
    gradient = np.array([14.0, -36.0])
    v = 998.0 + x @ gradient
    r, j, info = s.residual(v, v, 1.0, 1.0, True)
    # Integral of k grad(N_i) dot grad(T), obtained by fitting affine coordinates.
    b = np.linalg.inv(np.column_stack((np.ones(3), x)))[1:]
    area = abs(np.linalg.det(x[1:] - x[0])) / 2
    expected = (1.0 + 0.002 * v.mean()) * area * (b.T @ gradient)
    np.testing.assert_allclose(r, expected, rtol=1e-11, atol=1e-12)
    assert abs(r.sum()) < 1e-13
    assert info["energy_relative"] == 0.0
    shift = np.array([0.2, -0.5, 0.3])
    h = 1.0e-3
    diff = (
        s.residual(v, v + h * shift, 1.0, 1.0)[0] - s.residual(v, v - h * shift, 1.0, 1.0)[0]
    ) / (2 * h)
    np.testing.assert_allclose(j @ shift, diff, rtol=1e-8, atol=1e-9)
    np.testing.assert_array_equal(before, s.mesh.tri_conduction_geometry)


def test_default_preserves_geometry_product():
    s = solver()
    v = np.full(3, 1000.0)
    flux = np.einsum("eij,ej->ei", s.mesh.tri_conduction_geometry, v[None, :])
    np.testing.assert_array_equal(s.residual(v, v, 1.0, 1.0)[0], 3 * flux[0])
    with pytest.raises(TypeError):
        solver(relative_conduction="False")


def test_multiple_materials_and_nonlinear_steel_tangent():
    from firethermalpy.materials import code_table, steel

    mesh = ThermalMesh(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 0.3], [0.0, 0.3]], [[0, 1, 2], [0, 2, 3]], [0, 1], [[0, 1]]
    )
    table = code_table(steel, ambient_lower_C=0, ambient_extension="steel_polynomial")
    other = MaterialTable([0.0, 1000.0], [0.1, 0.5], [1000.0] * 2, [0.0, 1.0e6])
    s = ThermalSolver(
        mesh,
        {0: table, 1: other},
        RobinRadiation(lambda t: 0.0, lambda t: 0.0, 0.0, 0.0),
        relative_conduction=True,
    )
    old = np.array([11.0, 12.0, 12.0, 22.0])
    v = np.array([14.0, 12.1, 21.0, 24.0])
    r, j, info = s.residual(old, v, 1.0, 1.0, True)
    assert r.sum() == pytest.approx(info["storage_J_m"], rel=1e-13)
    for direction in np.eye(4):
        delta = 1e-4 * direction
        dr = s.residual(old, v + delta, 1.0, 1.0)[0] - s.residual(old, v - delta, 1.0, 1.0)[0]
        np.testing.assert_allclose(j @ direction, dr / 2e-4, rtol=1e-6, atol=1e-5)
