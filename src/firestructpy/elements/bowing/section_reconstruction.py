"""Ambient diagnostic reconstruction, not an exact finite-strain director or solver.

Independent kinematic continuation of the existing small-slope field; see
BOWING_SECTION_RECONSTRUCTION_SCOPE.md. No material state is evaluated or interpolated.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import Legendre, Polynomial
from numpy.polynomial.legendre import leggauss, legvander
from scipy.spatial.transform import Rotation

from ..bowing.cut_diagnostics import _real
from ..coupled_elastic_bowing3d import _basic_vector, _basis
from ..fiber_corotational3d import lobatto_rule
from ..frame3d_reference import NodePose3D, ReferenceFrame3D, corotating_kinematics
from ..mixed.fiber_bowing3d import _immutable


@dataclass(frozen=True, slots=True, eq=False)
class BowingReconstructedField:
    """Positions and approximate director axes at requested reference coordinates."""

    xi: np.ndarray
    positions_m: np.ndarray
    basis_rows: np.ndarray
    tangent_directions: np.ndarray
    strains: np.ndarray
    director_tangent_angle_rad: np.ndarray
    closure_m: float


def reconstruct_bowing_field(frame, pose_i, pose_j, basic, internal, *, bubbles, stations, xi=None):
    """Recover u,v,w and section axes from saved equilibrium coordinates.

    The axial strain interpolant is solely for geometry reconstruction. Evaluate
    stress resultants only at the original material stations, not arbitrary xi.
    """
    if (
        type(frame) is not ReferenceFrame3D
        or type(pose_i) is not NodePose3D
        or type(pose_j) is not NodePose3D
    ):
        raise ValueError('reference frame and node poses required')
    if (
        type(bubbles) is not int
        or not 0 <= bubbles <= 3
        or type(stations) is not int
        or stations not in (5, 7, 12)
        or (stations, bubbles) == (5, 3)
    ):
        raise ValueError('supported history quadrature and bubbles required')
    d, x = _basic_vector(basic), _real(internal)
    if x.shape != (2 * bubbles + stations + 1,):
        raise ValueError('internal coordinates must contain bubbles, eta and axial force')
    q, extension, end_rotations = corotating_kinematics(frame, pose_i, pose_j)
    if np.max(abs(d - np.r_[extension, end_rotations.ravel()])) > 1e-10:
        raise ValueError('basic deformation does not match poses')
    nodes = (leggauss(12)[0] + 1) / 2 if stations == 12 else np.array(lobatto_rule(stations))[:, 0]
    t = nodes.copy() if xi is None else _real(xi)
    if t.ndim != 1 or not t.size or np.any((t < 0.0) | (t > 1.0)):
        raise ValueError('nonempty reference coordinate vector within [0,1] required')
    # Use a Legendre basis rather than an ill-conditioned monomial Vandermonde for eta.
    eta = Legendre(
        np.linalg.solve(legvander(2 * nodes - 1, stations - 1), x[2 * bubbles : -1]),
        domain=[0.0, 1.0],
    )
    basis = _basis(bubbles)
    py = sum(
        (a * p for a, p in zip(np.r_[d[2], d[5], x[:bubbles]], basis, strict=True)),
        Polynomial([0.0]),
    )
    pz = sum(
        (a * p for a, p in zip(np.r_[d[3], d[6], x[bubbles : 2 * bubbles]], basis, strict=True)),
        Polynomial([0.0]),
    )
    sy, sz = py.deriv(), pz.deriv()
    square = sy * sy + sz * sz
    integral = square.integ(lbnd=0.0)
    eta_integral = eta.integ(lbnd=0.0)
    L = frame.length_m
    closure = float(L * (eta_integral(1.0) - 0.5 * integral(1.0)) - extension)
    if not np.isfinite(closure) or abs(closure) / L > 1e-9:
        raise ValueError('axial compatibility does not close reconstructed centerline')
    axial = eta(t) - 0.5 * square(t)
    local = L * np.column_stack((t + eta_integral(t) - 0.5 * integral(t), pz(t), -py(t)))
    positions = local @ q + pose_i.position_m
    tangents = np.column_stack((1.0 + axial, sz(t), -sy(t))) @ q
    norms = np.linalg.norm(tangents, axis=1)
    if np.any(norms <= 0.0) or not np.isfinite(norms).all():
        raise ValueError('degenerate reconstructed tangent')
    tangents /= norms[:, None]
    rotations = np.column_stack(((1.0 - t) * d[1] + t * d[4], sy(t), sz(t)))
    # Rotation-vector interpolation is an explicit small-slope director convention.
    rows = Rotation.from_rotvec(rotations).as_matrix().transpose(0, 2, 1) @ q
    axes = rows[:, 0, :]
    angle = np.arctan2(
        np.linalg.norm(np.cross(axes, tangents), axis=1), np.sum(axes * tangents, axis=1)
    )
    strains = np.column_stack((eta(t), sy.deriv()(t) / L, sz.deriv()(t) / L))
    arrays = (t, positions, rows, tangents, strains, angle)
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError('nonfinite reconstructed field')
    return BowingReconstructedField(*map(_immutable, arrays), closure)
