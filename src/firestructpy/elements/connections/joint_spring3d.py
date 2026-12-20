"""Objective scalar springs for initially coincident joint endpoints.

The axis is carried by node i. Rotation uses a conservative principal-log
chart (relative angle < pi/2); multi-turn and large relative rotations are
outside this development scope. Absolute common rigid rotations are allowed.
The tangent differentiates the spatial wrench under left rotation increments,
not the Hessian in a fixed additive rotation chart.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from structdesignpy.materials.plasticity import kinematic_return

from ...core.errors import InputError
from ..frame3d_reference import NodePose3D, vector3
from ..connections.linear_spring3d import LinearSpring3D
from ..rigid_link3d import _skew


def _failure(code, detail):
    return InputError(code, 'joint_spring3d', detail)


@dataclass(frozen=True, slots=True)
class BilinearSpringLaw:
    """Scalar rate-independent linear kinematic hardening.

    E and H use N/m or N m/rad; yield_force uses N or N m, respectively.
    H is the plastic hardening modulus, not the post-yield tangent EH/(E+H).
    """

    elastic_stiffness: float
    yield_force: float
    hardening: float = 0.0

    def __post_init__(self):
        for name in ('elastic_stiffness', 'yield_force', 'hardening'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not math.isfinite(value):
                raise ValueError('finite spring law parameters required')
            object.__setattr__(self, name, float(value))
        if (
            self.elastic_stiffness <= 0
            or self.yield_force <= 0
            or self.hardening < 0
            or not math.isfinite(self.elastic_stiffness + self.hardening)
        ):
            raise ValueError('positive stiffness and yield, nonnegative finite hardening required')


@dataclass(frozen=True, slots=True)
class JointSpringState:
    element: object
    generation: int = 0
    plastic: float = 0.0
    accumulated: float = 0.0
    deformation: float = 0.0
    branch: int = 0


@dataclass(frozen=True, slots=True)
class JointSpringResponse:
    base_state: JointSpringState
    trial_state: JointSpringState
    poses: tuple
    force_or_moment: float
    scalar_tangent: float
    _force: bytes
    _spatial: bytes

    @property
    def internal_force_N_Nm(self):  # noqa: N802 - established SI response contract
        return np.frombuffer(self._force, dtype='<f8')

    @property
    def spatial_tangent(self):
        return np.frombuffer(self._spatial, dtype='<f8').reshape(12, 12)


@dataclass(frozen=True, slots=True)
class JointReference:
    """Zero-length reference used by the existing assembly/diagnostic API."""

    origin_m: tuple
    end_m: tuple
    length_m: float = 0.0


def _rotation_gradient(i, j, axis):
    """a0 dot log(R_i.T R_j), its spatial gradient and gradient derivative."""
    phi = Rotation.from_matrix(i.rotation.T @ j.rotation).as_rotvec()
    t = np.linalg.norm(phi)
    if t >= math.pi / 2:
        raise _failure('JOINT_CHART', 'relative rotation outside pi/2 chart')
    S = _skew(phi)
    S2 = S @ S
    if t < 0.01:
        A = 1 / 12 + t * t / 720 + t**4 / 30240 + t**6 / 1209600
        # B = A'(t)/t, smooth at origin.
        B = 1 / 360 + t * t / 7560 + t**4 / 201600
    else:
        cot = 1 / math.tan(t / 2)
        A = 1 / t**2 - cot / (2 * t)
        B = -2 / t**4 + cot / (2 * t**3) + (1 + cot * cot) / (4 * t * t)
    # Inverse left Jacobian of SO(3).
    L = np.eye(3) - 0.5 * S + A * S2
    g0 = L.T @ axis
    g = i.rotation @ g0
    v = np.zeros(12)
    v[3:6], v[9:12] = -g, g
    D = np.zeros((12, 12))
    for col in (3, 4, 5, 9, 10, 11):
        e = np.eye(3)[:, col % 6 - 3]
        dp = L @ i.rotation.T @ (e if col >= 9 else -e)
        T = _skew(dp)
        dg = i.rotation @ (0.5 * T @ axis + A * (T @ S + S @ T) @ axis + B * (phi @ dp) * S2 @ axis)
        if col < 6:
            dg += np.cross(e, g)
        D[3:6, col], D[9:12, col] = -dg, dg
    return float(axis @ phi), v, D


@dataclass(frozen=True, slots=True, eq=False)
class JointSpring3D:
    """One scalar spring, immutable owned trial/committed history.

    Reuses the registered LinearSpring3D scalar elastic law, not its
    fixed-axis 12-row mapping, which is not an objective finite-motion law.
    Separate scalar springs can connect the same pair of nodes.
    """

    reference_position_m: tuple
    spring: LinearSpring3D
    bilinear: BilinearSpringLaw | None = None

    def __post_init__(self):
        object.__setattr__(self, 'reference_position_m', tuple(vector3(self.reference_position_m)))
        if type(self.spring) is not LinearSpring3D:
            raise ValueError('LinearSpring3D coordinate required')
        if self.bilinear is not None and (
            type(self.bilinear) is not BilinearSpringLaw
            or not self.spring.active
            or self.spring.stiffness != self.bilinear.elastic_stiffness
        ):
            raise ValueError('bilinear law requires matching active elastic stiffness')

    @property
    def frame(self):
        return JointReference(self.reference_position_m, self.reference_position_m)

    def initialize_state(self):
        return JointSpringState(self)

    def validate_state(self, s):
        if (
            type(s) is not JointSpringState
            or s.element is not self
            or type(s.generation) is not int
            or s.generation < 0
            or type(s.branch) is not int
            or s.branch not in (0, 1)
            or not all(
                isinstance(x, (int, float, np.integer, np.floating))
                and not isinstance(x, (bool, np.bool_))
                and math.isfinite(x)
                for x in (s.plastic, s.accumulated, s.deformation)
            )
            or s.accumulated < abs(s.plastic)
            or (self.bilinear is None and (s.plastic != 0 or s.accumulated != 0 or s.branch != 0))
            or (s.generation == 0 and (s.plastic or s.accumulated or s.deformation or s.branch))
        ):
            raise _failure('JOINT_STATE', 'invalid joint spring state')
        if self.bilinear is not None:
            law = self.bilinear
            q = law.elastic_stiffness * (s.deformation - s.plastic)
            back = law.hardening * s.plastic
            xi = q - back
            scale = max(abs(q), abs(back), law.yield_force)
            # Allow only floating-point roundoff at the return-map yield surface.
            if (
                not all(math.isfinite(x) for x in (q, back, xi))
                or abs(xi) - law.yield_force > 32 * np.finfo(float).eps * scale
            ):
                raise _failure('JOINT_STATE', 'inadmissible committed spring yield state')

    def kinematics(self, i, j):
        if any(
            type(p) is not NodePose3D or p.reference_position_m != self.reference_position_m
            for p in (i, j)
        ):
            raise _failure('JOINT_STATE', 'joint endpoints must share reference position')
        axis = np.asarray(self.spring.axis)
        if self.spring.mode == 'rotation':
            return _rotation_gradient(i, j, axis)
        # Reference positions coincide, so subtract displacements directly.
        a = i.rotation @ axis
        d = np.asarray(j.displacement_m) - i.displacement_m
        v = np.r_[-a, np.cross(a, d), a, np.zeros(3)]
        D = np.zeros((12, 12))
        D[:3, 3:6], D[6:9, 3:6] = _skew(a), -_skew(a)
        D[3:6, :3], D[3:6, 6:9] = -_skew(a), _skew(a)
        D[3:6, 3:6] = _skew(d) @ _skew(a)
        return float(a @ d), v, D

    def evaluate(self, i, j, parent, *, dt_s):
        self.validate_state(parent)
        if not math.isfinite(dt_s) or dt_s <= 0:
            raise _failure('JOINT_STATE', 'positive spring time increment required')
        d, v, D = self.kinematics(i, j)
        p, acc, branch = parent.plastic, parent.accumulated, 0
        if self.bilinear is None:
            f = self.spring.evaluate(0.0, d).force_or_moment
            k = self.spring.stiffness
        else:
            law = self.bilinear
            f, k, p, acc, branch = kinematic_return(
                d, p, acc, law.elastic_stiffness, law.yield_force, law.hardening
            )
        s = JointSpringState(self, parent.generation + 1, p, acc, d, branch)
        self.validate_state(s)
        r = f * v
        K = k * np.outer(v, v) + f * D
        if not np.isfinite(r).all() or not np.isfinite(K).all():
            raise _failure('JOINT_STATE', 'nonfinite spring response')
        return JointSpringResponse(
            parent, s, (i, j), f, k, r.astype('<f8').tobytes(), K.astype('<f8').tobytes()
        )

    def validate_publication(self, old, new, out, poses):
        self.validate_state(old)
        self.validate_state(new)
        if (
            type(out) is not JointSpringResponse
            or out.base_state is not old
            or out.trial_state is not new
            or out.poses != poses
        ):
            raise _failure('JOINT_STATE', 'joint publication lineage')
        expected = self.evaluate(*poses, old, dt_s=1.0)  # rate-independent law
        if new != expected.trial_state or (
            out.force_or_moment,
            out.scalar_tangent,
            out._force,
            out._spatial,
        ) != (
            expected.force_or_moment,
            expected.scalar_tangent,
            expected._force,
            expected._spatial,
        ):
            raise _failure('JOINT_STATE', 'joint publication payload')
