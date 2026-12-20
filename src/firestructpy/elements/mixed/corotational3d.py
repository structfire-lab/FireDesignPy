"""Finite-rotation, small-strain ambient mixed element research; no global registration.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

# Independent composition of existing chart derivatives and mixed section equilibrium.
# See docs/COROTATIONAL_MIXED_SCOPE.md; literature lineage is in force_based_section3d.
from dataclasses import dataclass

import numpy as np

from ..corotational3d import _skew
from ..fiber_corotational3d import basic_kinematics
from ..force_based_section3d import ForceBasedSectionElement, ForceBasedState
from ..frame3d_reference import ReferenceFrame3D
from ..mixed.section3d import MixedSectionResponse, evaluate_mixed


@dataclass(frozen=True, slots=True, eq=False)
class MixedCorotationalResponse:
    base_state: ForceBasedState
    trial_state: ForceBasedState
    poses: tuple
    local_response: MixedSectionResponse
    _deformation: bytes
    _force: bytes
    _spatial: bytes
    _chart: bytes

    @property
    def basic_deformation(self):
        return np.frombuffer(self._deformation, dtype=np.float64)

    @property
    def section_results(self):
        return self.local_response.section_results

    @property
    def internal_force_N_Nm(self):
        return np.frombuffer(self._force, dtype=np.float64)

    @property
    def spatial_tangent(self):
        return np.frombuffer(self._spatial, dtype=np.float64).reshape(12, 12)

    @property
    def chart_hessian(self):
        return np.frombuffer(self._chart, dtype=np.float64).reshape(12, 12)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class MixedCorotationalElement3D:
    """Own a local mixed element; fixed parent for every evaluation, no loads or commit."""

    frame: ReferenceFrame3D
    _local: ForceBasedSectionElement

    def __init__(self, frame, section, rigidity_Nm2, count=5):
        if type(frame) is not ReferenceFrame3D:
            raise ValueError('reference frame required')
        expected = ReferenceFrame3D.from_endpoints(frame.origin_m, frame.end_m, frame.vecxz)
        if (
            frame.length_m != expected.length_m
            or frame.basis_rows != expected.basis_rows
            or frame.reference_chord_m != expected.reference_chord_m
        ):
            raise ValueError('inconsistent reference frame')
        object.__setattr__(self, 'frame', frame)
        object.__setattr__(
            self, '_local', ForceBasedSectionElement(frame.length_m, section, rigidity_Nm2, count)
        )

    @property
    def rule(self):
        return self._local.rule

    def initialize_state(self):
        return self._local.initialize_state()

    def evaluate(self, pose_i, pose_j, committed_state, *, dt_s, max_iterations=50):
        self._local._validate(committed_state)
        d, B, H = basic_kinematics(self.frame, pose_i, pose_j)
        local = evaluate_mixed(
            self._local,
            d,
            (0.0, 0.0, 0.0),
            committed_state,
            dt_s=dt_s,
            max_iterations=max_iterations,
        )
        Q = local.internal_basic_force
        force = B.T @ Q
        chart = B.T @ local.basic_tangent @ B + np.einsum('a,aij->ij', Q, H)
        spatial = chart.copy()
        for block in (slice(3, 6), slice(9, 12)):
            spatial[block, block] -= 0.5 * _skew(force[block])
        if not all(np.isfinite(x).all() for x in (force, chart, spatial)):
            raise ValueError('nonfinite mixed corotational response')
        return MixedCorotationalResponse(
            committed_state,
            local.trial_state,
            (pose_i, pose_j),
            local,
            d.tobytes(),
            force.tobytes(),
            spatial.tobytes(),
            chart.tobytes(),
        )
