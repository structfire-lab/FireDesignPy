"""Read-only cut equilibrium on a reconstructed mixed small-strain centerline.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

# Independent reconstructed-centerline cut wrench diagnostic;
# see docs/MIXED_CUT_EQUILIBRIUM_SCOPE.md. Not exact director kinematics.
from dataclasses import dataclass

import numpy as np
from numpy.polynomial import Polynomial
from numpy.polynomial.legendre import leggauss

from ..frame3d_reference import corotating_kinematics
from ..mixed.corotational3d import MixedCorotationalElement3D
from ..mixed.distributed3d import MixedDistributedResponse


@dataclass(frozen=True, slots=True)
class MixedCutDiagnostic:
    station: tuple
    centerline_relative_m: tuple
    basis_rows: tuple
    reconstructed_centroid_relative_m: tuple
    end_slope_error_rad: float
    endpoint_error_m: float
    centroid_error_m: float
    left_cut_N_Nm: tuple
    right_cut_N_Nm: tuple
    section_N_Nm: tuple
    # Cut arrays are chord-local [Fx,Fy,Fz,Mx,My,Mz]; section [N,T,My,Mz].
    section_difference_N_Nm: tuple


def diagnose_mixed_cuts(element, response):
    """Compare actual station forces with equilibrium on an assumed polynomial curve.

    Both end-based cuts are in the chord basis, not a rotating section basis.
    Origin of reconstructed coordinates is the current i-end; no history mutation.
    """
    if (
        type(element) is not MixedCorotationalElement3D
        or type(response) is not MixedDistributedResponse
        or response.local_response.trial_state.element is not element._local
    ):
        raise ValueError('matching mixed distributed element and response required')
    frame = element.frame
    i, j = response.poses
    R, extension, rotations = corotating_kinematics(frame, i, j)
    L = frame.length_m
    t = np.array([s for s, _ in element.rule])
    strain = response.local_response.trial_state.station_strains
    if strain.shape != (len(t), 3) or not np.isfinite(strain).all():
        raise ValueError('invalid station strains')
    e, ky, kz = [
        Polynomial.fit(t, col, len(t) - 1, domain=[0.0, 1.0]).convert() for col in strain.T
    ]
    x = Polynomial([0.0, L]) + L * e.integ(lbnd=0.0)
    y = L**2 * kz.integ(2, lbnd=0.0)
    z = -(L**2) * ky.integ(2, lbnd=0.0)
    y -= Polynomial([0.0, y(1.0)])
    z -= Polynomial([0.0, z(1.0)])
    curves = (x, y, z)

    def pos(s):
        return np.stack([c(s) for c in curves], axis=-1)

    chord = np.array([L + extension, 0.0, 0.0])
    endpoint_error = float(np.linalg.norm(pos(1.0) - chord))
    slopes = np.array([[y.deriv()(s) / L, z.deriv()(s) / L] for s in (0.0, 1.0)])
    slope_error = float(np.max(abs(slopes - rotations[:, [2, 1]] * [1.0, -1.0])))
    mean = np.array([c.integ()(1.0) - c.integ()(0.0) for c in curves])
    centroid_error = float(
        np.linalg.norm(R.T @ mean + np.array(i.position_m) - response.effective_load_centroid_m)
    )
    q = response.force_local_N_m
    w = response.residual_N_Nm.reshape(2, 6)
    f0, f1 = R @ w[0, :3], R @ w[1, :3]
    m0, m1 = R @ w[0, 3:], R @ w[1, 3:]
    points, weights = leggauss(8)  # degree <= 8 curve, exact polynomial integration

    def arm_integral(a, b, center):
        s = a + (b - a) * (points + 1) / 2
        return L * (b - a) / 2 * (weights @ (pos(s) - center))

    left, right = [], []
    for s, p in zip(t, pos(t), strict=True):
        left.append(
            np.r_[-f0 - L * s * q, -m0 - np.cross(-p, f0) - np.cross(arm_integral(0.0, s, p), q)]
        )
        right.append(
            np.r_[
                f1 + L * (1 - s) * q,
                m1 + np.cross(chord - p, f1) + np.cross(arm_integral(s, 1.0, p), q),
            ]
        )
    section = np.array(
        [
            [
                sr.force_basic[0],
                response.local_response.trial_state.independent_force[5],
                *sr.force_basic[1:],
            ]
            for sr in response.local_response.section_results
        ]
    )
    left, right = np.array(left), np.array(right)
    difference = section - right[:, [0, 3, 4, 5]]
    if not all(np.isfinite(a).all() for a in (left, right, difference, mean, pos(t))):
        raise ValueError('nonfinite cut diagnostic')

    def rows(a):
        return tuple(tuple(float(v) for v in row) for row in a)

    return MixedCutDiagnostic(
        tuple(t),
        rows(pos(t) @ R),
        rows(R),
        tuple(R.T @ mean),
        slope_error,
        endpoint_error,
        centroid_error,
        rows(left),
        rows(right),
        rows(section),
        rows(difference),
    )
