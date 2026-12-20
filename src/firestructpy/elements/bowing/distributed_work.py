"""Fixed-global reference-length distributed force work for ambient bowing research.

Independent virtual work, endpoint-preserving off-constraint continuation and
chain rule; see BOWING_DISTRIBUTED_WORK_SCOPE.md. No loaded equilibrium solver.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import Legendre
from numpy.polynomial.legendre import leggauss, legvander

from ..bowing.cut_diagnostics import _real
from ..corotational3d import _deformation_and_basis_jets, _skew
from ..coupled_elastic_bowing3d import _basis
from ..fiber_corotational3d import _BASIC, lobatto_rule
from ..frame3d_reference import NodePose3D, ReferenceFrame3D, corotating_kinematics
from ..mixed.fiber_bowing3d import _immutable


@dataclass(frozen=True, slots=True, eq=False)
class BowingDistributedWork:
    """Positive external work and derivatives in [pose, bubbles, eta, N]."""

    work_J: float
    generalized_force: np.ndarray
    chart_hessian: np.ndarray
    spatial_tangent: np.ndarray


class _Centerline:
    def __init__(self, frame, pose_i, pose_j, internal, bubbles, stations):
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
        x = _real(internal)
        if x.shape != (2 * bubbles + stations + 1,):
            raise ValueError('internal coordinates must contain bubbles, eta and axial force')
        self.q, ext, rot = corotating_kinematics(frame, pose_i, pose_j)
        self.L = frame.length_m
        if abs(ext / self.L) > 0.01 or np.max(abs(rot[:, 1:])) > 0.2:
            raise ValueError('outside small-local-strain/slope research scope')
        self.origin = np.asarray(pose_i.position_m)
        self.w = np.r_[ext, rot.ravel(), x]
        self.size = len(self.w)
        self.eta = slice(7 + 2 * bubbles, self.size - 1)
        self.planes = ([2, 5, *range(7, 7 + bubbles)], [3, 6, *range(7 + bubbles, 7 + 2 * bubbles)])
        self.basis = _basis(bubbles)
        self.derivatives = [p.deriv() for p in self.basis]
        nodes = (
            (leggauss(12)[0] + 1) / 2 if stations == 12 else np.array(lobatto_rule(stations))[:, 0]
        )
        self.cardinal = np.linalg.solve(legvander(2 * nodes - 1, stations - 1), np.eye(stations))
        self.integrals = [
            Legendre.basis(k, domain=[0.0, 1.0]).integ(lbnd=0.0) for k in range(stations)
        ]
        self.gauss_x, self.gauss_w = leggauss(6)
        self.full_gram = self.gram(1.0)
        self.full_eta = self.integrated_eta(1.0)

    def gram(self, t):
        points = (self.gauss_x + 1) * t / 2
        slopes = np.column_stack([p(points) for p in self.derivatives])
        block = slopes.T @ ((self.gauss_w * t / 2)[:, None] * slopes)
        gram = np.zeros((self.size, self.size))
        for ids in self.planes:
            gram[np.ix_(ids, ids)] = block
        return gram

    def integrated_eta(self, t):
        return np.array([p(t) for p in self.integrals]) @ self.cardinal

    def local(self, t):
        """Local centerline, its mixed-coordinate derivative and axial Hessian."""
        L = self.L
        linear = np.zeros((3, self.size))
        linear[0, 0] = t
        linear[0, self.eta] = L * (self.integrated_eta(t) - t * self.full_eta)
        values = L * np.array([p(t) for p in self.basis])
        linear[1, self.planes[1]] = values
        linear[2, self.planes[0]] = -values
        axial_h = -L * (self.gram(t) - t * self.full_gram)
        r = np.array([L * t, 0.0, 0.0]) + linear @ self.w
        r[0] += 0.5 * self.w @ axial_h @ self.w
        linear[0] += axial_h @ self.w
        return r, linear, axial_h


def _loads(start_N_m, end_N_m):
    a, b = _real(start_N_m), _real(end_N_m)
    if a.shape != (3,) or b.shape != (3,):
        raise ValueError('two global force per reference length vectors required')
    return a, b


def _quadrature(start=0.0):
    t, w = leggauss(8)
    return zip(start + (1 - start) * (t + 1) / 2, (1 - start) * w / 2, strict=True)


def distributed_bowing_work(
    frame, pose_i, pose_j, internal, *, bubbles, stations, start_N_m, end_N_m
):
    """Exact polynomial load integration and analytical full chart chain rule.

    The axial multiplier is not a kinematic coordinate. The projected axial
    field matches both endpoints off equilibrium. The existing material and
    constraint equations must still be satisfied in a future loaded solver.
    """
    c = _Centerline(frame, pose_i, pose_j, internal, bubbles, stations)
    a, b = _loads(start_N_m, end_N_m)
    n = c.size + 5  # seven basic coordinates replaced by twelve spatial coordinates
    force, hessian = np.zeros(n), np.zeros((n, n))
    work = 0.0
    if np.any(a) or np.any(b):
        d, local_q = _deformation_and_basis_jets(frame, pose_i, pose_j)
        d = [d[i] for i in _BASIC]
        q = local_q @ frame.basis
        transform = np.zeros((c.size, n))
        transform[:7, :12] = np.stack([v.g for v in d])
        transform[7:, 12:] = np.eye(c.size - 7)
        basic_h = np.stack([v.h for v in d])
        total_force = c.L * (a + b) / 2
        work = float(total_force @ c.origin)
        force[:3] = total_force
        # q(t) is affine in reference coordinate, independent of all trial DOFs.
        for t, weight in _quadrature():
            r, jac, axial_h = c.local(t)
            lq = q @ ((1 - t) * a + t * b)
            v = np.array([j.v for j in lq])
            g = np.stack([j.g for j in lq])
            h = np.stack([j.h for j in lq])
            scale = c.L * weight
            pull = jac @ transform
            local_force = v @ jac
            work += scale * (v @ r)
            force += scale * (local_force @ transform)
            force[:12] += scale * (r @ g)
            hessian += scale * v[0] * (transform.T @ axial_h @ transform)
            hessian[:12, :12] += scale * (
                np.einsum('a,aij->ij', local_force[:7], basic_h) + np.einsum('a,aij->ij', r, h)
            )
            cross = scale * (g.T @ pull)
            hessian[:12, :] += cross
            hessian[:, :12] += cross.T
    spatial = hessian.copy()
    for block in (slice(3, 6), slice(9, 12)):
        spatial[block, block] -= 0.5 * _skew(force[block])
    if not np.isfinite(work) or not all(np.isfinite(v).all() for v in (force, hessian, spatial)):
        raise ValueError('nonfinite distributed work or derivatives')
    return BowingDistributedWork(
        float(work), _immutable(force), _immutable(hessian), _immutable(spatial)
    )


def distributed_bowing_cut_wrench(
    frame, pose_i, pose_j, internal, *, bubbles, stations, start_N_m, end_N_m, xi
):
    """Right-hand segment external resultant at xi, in fixed global axes.

    Only the distributed force is included; caller adds discrete nodal loads.
    This is statics on the projected centerline, not a fiber stress prediction.
    """
    c = _Centerline(frame, pose_i, pose_j, internal, bubbles, stations)
    a, b = _loads(start_N_m, end_N_m)
    t = _real(xi)
    if t.ndim != 0 or not 0 <= float(t) <= 1:
        raise ValueError('scalar reference coordinate within [0,1] required')
    t = float(t)
    local_cut = c.local(t)[0]
    force, moment = np.zeros(3), np.zeros(3)
    for r, w in _quadrature(t):
        q = (1 - r) * a + r * b
        force += c.L * w * q
        moment += c.L * w * np.cross(c.q.T @ (c.local(r)[0] - local_cut), q)
    result = np.r_[force, moment]
    if not np.isfinite(result).all():
        raise ValueError('nonfinite distributed cut wrench')
    return _immutable(result)
