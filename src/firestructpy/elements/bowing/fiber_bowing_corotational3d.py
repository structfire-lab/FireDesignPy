"""Ambient corotational fiber-bowing research element, not production registered.

Independent virtual-work composition: docs/FIBER_BOWING_COROTATIONAL_SCOPE.md.
Background: existing Crisfield (1990) provenance; no external element code reproduced.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from dataclasses import dataclass

import numpy as np

from ..bowing.fiber_bowing_history3d import (
    FiberBowingHistory3D,
    FiberBowingPathResult,
    FiberBowingPathState,
)
from ..corotational3d import _skew
from ..fiber_corotational3d import basic_kinematics
from ..frame3d_reference import NodePose3D, ReferenceFrame3D
from ..mixed.fiber_bowing3d import MixedFiberBowing3D, _immutable


@dataclass(frozen=True, slots=True, eq=False)
class FiberBowingCorotationalResponse:
    poses: tuple[NodePose3D, NodePose3D]
    path: FiberBowingPathResult
    internal_force_N_Nm: np.ndarray
    spatial_tangent: np.ndarray
    chart_hessian: np.ndarray

    @property
    def base_state(self):
        return self.path.parent

    @property
    def trial_state(self):
        return self.path.trial_state

    @property
    def local_response(self):
        return self.path.final_leaf

    @property
    def basic_deformation(self):
        return self.local_response.basic_deformation


@dataclass(frozen=True, slots=True, eq=False, init=False)
class FiberBowingCorotational3D:
    """Fixed frame and station owners; single leaf only, no implicit commit.

    The caller must adopt poses and trial state together at a global step boundary.
    """

    frame: ReferenceFrame3D
    _history: FiberBowingHistory3D

    def __init__(self, frame, section, rigidity_Nm2, *, bubbles=3, stations=7):
        if type(frame) is not ReferenceFrame3D:
            raise ValueError('reference frame required')
        expected = ReferenceFrame3D.from_endpoints(frame.origin_m, frame.end_m, frame.vecxz)
        if (
            frame.length_m != expected.length_m
            or frame.basis_rows != expected.basis_rows
            or frame.reference_chord_m != expected.reference_chord_m
        ):
            raise ValueError('inconsistent reference frame')
        local = MixedFiberBowing3D(
            frame.length_m, section, rigidity_Nm2, bubbles=bubbles, stations=stations
        )
        object.__setattr__(self, 'frame', frame)
        object.__setattr__(self, '_history', FiberBowingHistory3D(local))

    @property
    def rule(self):
        return self._history.element.rule

    def initialize_state(self):
        return self._history.initialize_state()

    def evaluate(
        self,
        pose_i,
        pose_j,
        committed_state: FiberBowingPathState,
        *,
        dt_s,
        max_iterations=50,
        recover_trial_strain=False,
    ):
        """Fixed-parent spatial trial. No local substepping or path tangent shortcut."""
        if type(recover_trial_strain) is not bool:
            raise ValueError('recover_trial_strain must be bool')
        if type(pose_i) is not NodePose3D or type(pose_j) is not NodePose3D:
            raise ValueError('node poses required')
        d, B, H = basic_kinematics(self.frame, pose_i, pose_j)
        path = self._history.advance(
            d,
            committed_state,
            dt_s=dt_s,
            substeps=1,
            max_bisections=0,
            max_iterations=max_iterations,
            **({'recover_trial_strain': True} if recover_trial_strain is True else {}),
        )
        local = path.final_leaf
        Q = local.basic_force
        force = B.T @ Q
        chart = B.T @ local.basic_tangent @ B + np.einsum('a,aij->ij', Q, H)
        spatial = chart.copy()
        # A fresh left-spatial increment is not the original exponential chart.
        # The local N*G term is already in the condensed basic tangent.
        for block in (slice(3, 6), slice(9, 12)):
            spatial[block, block] -= 0.5 * _skew(force[block])
        if not all(np.isfinite(a).all() for a in (force, chart, spatial)):
            raise ValueError('nonfinite corotational bowing response')
        return FiberBowingCorotationalResponse(
            (pose_i, pose_j), path, _immutable(force), _immutable(spatial), _immutable(chart)
        )
