"""A09-R: one physical j-end local-z release on ambient fiber element.
Only local trial/condensation. Caller publishes complete structural state.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from firestructpy.solve.releases.local_release import LocalEvaluation, LocalReleaseFailure, equilibrate_local
from ..fiber_corotational3d import AmbientFiberElement3D, FiberElementState, FiberLineageError
from ..frame3d_reference import NodePose3D

_USE_ELEMENT_SOLVER = object()


@dataclass(frozen=True, slots=True, eq=False)
class ReleasedFiberState3D:
    owner: object
    b_rad: float
    fiber: FiberElementState


@dataclass(frozen=True, slots=True, eq=False)
class ReleasedFiberResponse3D:
    base_state: ReleasedFiberState3D
    trial_state: ReleasedFiberState3D
    poses: tuple
    element_response: object
    _force: bytes
    _spatial: bytes
    _chart: bytes
    local_iterations: tuple

    @property
    def internal_force_N_Nm(self):
        return np.frombuffer(self._force, dtype=np.float64)

    @property
    def spatial_tangent(self):
        return np.frombuffer(self._spatial, dtype=np.float64).reshape(12, 12)

    @property
    def chart_hessian(self):
        return np.frombuffer(self._chart, dtype=np.float64).reshape(12, 12)


def _validate_response(element, parent, response, poses):
    if (
        response.base_state is not parent
        or response.trial_state.element is not element
        or response.poses[0] is not poses[0]
        or response.poses[1] is not poses[1]
        or len(response.section_results) != len(parent.stations)
        or len(response.trial_state.stations) != len(parent.stations)
    ):
        raise LocalReleaseFailure('INTEGRITY', 'element response lineage')
    for owner, old, new, out in zip(
        element._stations,
        parent.stations,
        response.trial_state.stations,
        response.section_results,
        strict=True,
    ):
        if (
            old.section is not owner
            or new.section is not owner
            or out.base_state is not old
            or out.trial_state is not new
            or len(old.blocks) != len(new.blocks)
            or len(out.material_response) != len(old.blocks)
        ):
            raise LocalReleaseFailure('INTEGRITY', 'station response lineage')
        for base, trial, material in zip(
            old.blocks, new.blocks, out.material_response, strict=True
        ):
            if material.base_state is not base or material.trial_state is not trial:
                raise LocalReleaseFailure('INTEGRITY', 'material response lineage')


@dataclass(frozen=True, slots=True, eq=False)
class ReleasedFiberElement3D:
    element: AmbientFiberElement3D
    force_scale_N: float
    length_scale_m: float
    local_solver: str = "legacy"
    refine_root: bool = False

    def __post_init__(self):
        if type(self.refine_root) is not bool or (
            self.refine_root and self.local_solver != "scalar"
        ):
            raise ValueError("refine_root requires the scalar local solver")
        if type(self.local_solver) is not str or self.local_solver not in ("legacy", "scalar"):
            raise ValueError("local_solver must be legacy or scalar")
        if type(self.element) is not AmbientFiberElement3D:
            raise ValueError('ambient fiber element required')
        if any(
            isinstance(v, (bool, np.bool_)) or not math.isfinite(v) or v <= 0.0
            for v in (self.force_scale_N, self.length_scale_m)
        ):
            raise ValueError('positive finite registered scales required')
        w = self.force_scale_N * self.length_scale_m
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError('invalid reference work')

    @property
    def frame(self):
        return self.element.frame

    def initialize_state(self):
        return ReleasedFiberState3D(self, 0.0, self.element.initialize_state())

    def evaluate(
        self,
        pose_i,
        pose_j,
        committed_state,
        *,
        dt_s,
        scalar_fallback=False,
        domain_aware=False,
        scalar_solver=_USE_ELEMENT_SOLVER,
    ):
        # Omitted means use the immutable element selection; explicit bool remains
        # available for element-level comparison with the prior candidate.
        if scalar_solver is _USE_ELEMENT_SOLVER:
            scalar_solver = self.local_solver == "scalar"
        if self.refine_root and scalar_solver is not True:
            raise LocalReleaseFailure("INTEGRITY", "refinement requires the scalar solver path")
        if type(scalar_solver) is not bool or (
            scalar_solver and (scalar_fallback is not False or domain_aware is not False)
        ):
            raise LocalReleaseFailure(
                'INTEGRITY', 'scalar solver requires exclusive explicit opt-in'
            )
        parent = committed_state
        if (
            type(parent) is not ReleasedFiberState3D
            or parent.owner is not self
            or type(parent.fiber) is not FiberElementState
            or parent.fiber.element is not self.element
            or not math.isfinite(parent.b_rad)
        ):
            raise LocalReleaseFailure('INTEGRITY', 'wrong release parent')
        if (
            type(pose_i) is not NodePose3D
            or type(pose_j) is not NodePose3D
            or pose_i.reference_position_m != self.frame.origin_m
            or pose_j.reference_position_m != self.frame.end_m
        ):
            raise LocalReleaseFailure('INTEGRITY', 'wrong retained reference pose')
        if not math.isfinite(dt_s) or dt_s <= 0.0:
            raise LocalReleaseFailure('INTEGRITY', 'positive pseudo-time increment required')
        axis0 = self.frame.basis[2]
        axis = pose_j.rotation @ axis0
        dq = np.array([self.length_scale_m] * 3 + [1.0] * 3 + [self.length_scale_m] * 3 + [1.0] * 4)
        w = self.force_scale_N * self.length_scale_m

        def evaluate(b):
            rotation = pose_j.rotation @ Rotation.from_rotvec(float(b[0]) * axis0).as_matrix()
            end = NodePose3D(
                pose_j.reference_position_m, tuple(map(tuple, rotation)), pose_j.displacement_m
            )
            try:
                response = self.element.evaluate(pose_i, end, parent.fiber, dt_s=dt_s)
            except FiberLineageError as exc:
                raise LocalReleaseFailure('INTEGRITY', str(exc)) from exc
            except (ValueError, ArithmeticError) as exc:
                if scalar_solver:
                    # The scalar solver classifies exact structured InputError, not wrapper text.
                    raise
                # Guard or material evaluation failed: no retry as local subdivision.
                raise LocalReleaseFailure('INTEGRITY', 'unreleased evaluation rejected') from exc
            _validate_response(self.element, parent.fiber, response, (pose_i, end))
            force = response.internal_force_N_Nm
            transform = np.zeros((12, 13))
            transform[:, :12] = np.eye(12)
            transform[9:12, 12] = axis
            residual = transform.T @ force
            tangent = transform.T @ response.spatial_tangent @ transform
            # d(a^T m)/dtheta_ret = (dtheta_ret x a)^T m + a^T dm.
            tangent[12, 9:12] += np.cross(axis, force[9:12])
            # All other retained rows are the original signed spatial wrench.
            return LocalEvaluation(residual * dq / w, tangent * np.outer(dq, dq) / w, response)

        if type(domain_aware) is not bool or (domain_aware and not scalar_fallback):
            raise LocalReleaseFailure('INTEGRITY', 'domain-aware requires explicit scalar fallback')
        precheck = None
        if domain_aware:
            from ..ambient_strain_precheck import VirginAmbientPrecheck

            if parent.b_rad == 0.0 and all(
                np.all(block.field("strain_total") == 0.0)
                and np.all(block.field("strain_plastic_accumulated") == 0.0)
                for st in parent.fiber.stations
                for block in st.blocks
            ):
                precheck = VirginAmbientPrecheck(self, pose_i, pose_j, parent, dt_s)
            else:
                from ..connections.release_history_screen import HistoryAmbientPrecheck

                precheck = HistoryAmbientPrecheck(self, pose_i, pose_j, parent, dt_s)
        if scalar_solver:
            from ..connections.release_scalar_ambient import equilibrate_ambient_release

            result = equilibrate_ambient_release(self, parent, evaluate)
        else:
            result = equilibrate_local(
                evaluate,
                (parent.b_rad,),
                rotation_trials=True,
                scalar_fallback=scalar_fallback,
                domain_precheck=precheck,
            )
        response = result.payload
        force = np.asarray(result.residual) * w / dq[:-1]
        spatial = np.asarray(result.tangent) * w / np.outer(dq[:-1], dq[:-1])
        chart = spatial.copy()
        for block in (slice(3, 6), slice(9, 12)):
            x, y, z = force[block]
            chart[block, block] += 0.5 * np.array(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)))
        if not all(np.isfinite(v).all() for v in (force, spatial, chart)):
            raise LocalReleaseFailure('NONFINITE', 'physical response')
        trial = ReleasedFiberState3D(self, float(result.b[0]), response.trial_state)
        return ReleasedFiberResponse3D(
            parent,
            trial,
            (pose_i, pose_j),
            response,
            force.tobytes(),
            spatial.tobytes(),
            chart.tobytes(),
            result.iterations,
        )
