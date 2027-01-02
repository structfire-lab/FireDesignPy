"""Reference check for a free, linear thermally strained section in SI units."""

from math import fsum

import numpy as np
from firestructpy.sections import Fiber, FiberSection


def solve_frozen(y, a, E, th, T):
    # Plane sections: strain = eps - y*k. Free equilibrium of N and M.
    fs = FiberSection(
        tuple(
            Fiber(
                str(i),
                float(u),
                float(v),
                float(e),
                float(t / (temp - 20)) if temp != 20 else 0.0,
                float(temp),
                20.0,
            )
            for i, (u, v, e, t, temp) in enumerate(zip(y, a, E, th, T, strict=True))
        )
    )
    eps, k = fs.free_strain()
    r = fs.response(eps, k)
    # Independent centered weighted covariance, avoiding a matrix solve.
    w = a * E
    c = fsum(w * y) / fsum(w)
    km = -fsum(w * (y - c) * th) / fsum(w * (y - c) ** 2)
    em = fsum(w * th) / fsum(w) + c * km
    np.testing.assert_allclose([eps, k], [em, km], atol=1e-13, rtol=0)
    np.testing.assert_allclose(r.stress, E * (em - y * km - th), atol=1e-4, rtol=0)
    return np.array([eps, k]), np.asarray(r.stress)


def test_equal_temperature_moments_do_not_preserve_local_stress():
    y = np.array([-0.03, -0.01, 0.01, 0.03])
    area = np.full(4, 0.001)
    affine = 200 + 1000 * y
    distorted = affine + [20, -20, -20, 20]

    def solve(t, modulus):
        return solve_frozen(y, area, modulus, 14e-6 * (t - 20), t)

    E = np.full(4, 200e9)
    ref, zero = solve(affine, E)
    q, stress = solve(distorted, E)
    np.testing.assert_allclose(ref, [0.00252, -0.014], atol=1e-14, rtol=0)
    np.testing.assert_allclose(q, ref, atol=1e-14, rtol=0)
    np.testing.assert_allclose(zero, 0, atol=1e-4)
    np.testing.assert_allclose(
        stress, 1e6 * np.array([-56, 56, 56, -56]), atol=1e-4, rtol=0
    )
    # Manufactured unequal moduli change the weighting of the same two moments.
    unequal = E * [1, 1, 1, 0.5]
    assert abs(solve(distorted, unequal)[0][1] - solve(affine, unequal)[0][1]) > 1e-5
