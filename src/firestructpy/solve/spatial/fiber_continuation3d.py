"""Provisional ambient fiber continuation adapter; one accepted equilibrium per call.

Origin: ADR PT review, Riks (1979) and existing spatial wrench differentiation.
Optional single scalar release, one-level rigid links and nodal couples; no thermal evolution.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.sparse import block_diag, csr_matrix

from firestructpy.elements.connections.joint_spring3d import JointSpring3D
from firestructpy.elements.connections.released_fiber3d import ReleasedFiberElement3D

from ...core.numbers import validate_real
from ...materials.steel_batch import SteelHistoryMaterial
from ..ambient_trial_domain import validate_history
from ..continuation._continuation_core import (
    CONTROL_TOL,
    MAX_DOF,
    ContinuationFailure,
    ContinuationResidualTrial,
    ContinuationTrial,
    arc_length_step,
    displacement_step,
    load_factor_step,
    normal_plane_step,
)
from ..continuation.retry import ContinuationAttempt, solve_with_cutback
from ..spatial.fiber_assembly3d import assemble_fiber, release_balance
from ..spatial.fiber_corotational3d import (
    _EQUILIBRIUM_RTOL,
    CommittedState3D,
    FiberStep3D,
    work_scale,
)
from ..spatial.fiber_state_integrity3d import _state_fingerprint
from ..spatial.nodal_moment3d import moment_reference, validate_moments


@dataclass(frozen=True, slots=True)
class ControlledFiberStep3D:
    """Published state and continuation diagnostics (not load-Newton iterations)."""

    fiber_step: FiberStep3D
    load_factor: float
    secant: tuple[float, ...]
    residual_norm: float
    control_error: float
    corrections: int
    evaluations: int
    requested_increment: float
    achieved_increment: float
    force_closure: float
    moment_closure: float
    method: str
    attempts: tuple[ContinuationAttempt, ...] = ()
    # Displacement control only: the original requested increment was reached,
    # compared in units of the step's length scale. None for arc/plane steps.
    target_reached: bool | None = None

    @property
    def status(self):
        """'FULL' when the first attempt converged, 'REDUCED' after a cutback."""
        return 'FULL' if len(self.attempts) <= 1 else 'REDUCED'

    @property
    def state(self):
        return self.fiber_step.state

    @property
    def parent(self):
        return self.fiber_step.parent


def rotation_left_jacobian(rotation_rad):
    """Differential of exp(rotation) in the spatial left-increment convention.

    Origin: independent SO(3) exponential differentiation in the existing pose chart.
    Argyris (1982), doi:10.1016/0045-7825(82)90069-X, is rotation background only.
    The small-angle series and chart guard are implementation choices.
    """
    x, y, z = rotation_rad
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    angle = float(np.linalg.norm(rotation_rad))
    if not math.isfinite(angle) or angle >= math.pi:
        raise ContinuationFailure('ROTATION_CHART_DOMAIN')
    if angle < 1e-3:
        squared = angle**2
        first = 0.5 - squared / 24 + squared**2 / 720
        second = 1 / 6 - squared / 120 + squared**2 / 5040
    else:
        first = (1 - math.cos(angle)) / angle**2
        second = (angle - math.sin(angle)) / angle**3
    return np.eye(3) + first * skew + second * (skew @ skew)


def _evaluator(analysis, parent, time_s, scale):
    """Spatial residual rows; right multiplication by the parent-chart map only."""
    free = np.asarray(analysis._free, dtype=np.int64)
    dq = np.asarray(scale.displacement)
    row = np.asarray(scale.row)

    def evaluate(z):
        delta = np.zeros(len(dq))
        delta[free] = z * dq[free]
        poses, blocks = [], []
        for pose, d in zip(parent.poses, delta.reshape(-1, 6), strict=True):
            jacobian = rotation_left_jacobian(d[3:])
            poses.append(pose.trial(d[:3], d[3:]) if np.any(d) else pose)
            block = np.zeros((6, 6))
            block[:3, :3] = scale.length_m * np.eye(3)
            block[3:, 3:] = jacobian
            blocks.append(csr_matrix(block))
        poses = tuple(poses)
        internal, tangent, responses = assemble_fiber(
            poses,
            analysis._members,
            parent.histories,
            dt_s=time_s - parent.time_s,
        )
        chart = block_diag(blocks, format='csr')[free, :][:, free]
        scaled = (tangent[free, :][:, free] @ chart).multiply(row[free, None])
        return ContinuationTrial(
            internal[free] * row[free], scaled.tocsr(), (poses, internal, responses)
        )

    return evaluate


def _coupled_evaluator(analysis, parent, time_s, scale, reference, moments=()):
    """Total reduced residual and both derivatives in the fixed parent chart."""
    reduction = analysis._link_reduction
    nodes = tuple(range(len(parent.poses))) if reduction is None else reduction.retained_nodes
    retained = np.array([6 * i + j for i in nodes for j in range(6)])
    free = np.flatnonzero(np.isin(retained, analysis._free))
    dq = np.asarray(scale.displacement)[retained]
    row = np.asarray(scale.row)[retained]

    def evaluate(z, load_factor):
        delta = np.zeros(len(retained))
        delta[free] = z * dq[free]
        poses, blocks = [], []
        for node, d in zip(nodes, delta.reshape(-1, 6), strict=True):
            pose = parent.poses[node]
            jacobian = rotation_left_jacobian(d[3:])
            poses.append(pose.trial(d[:3], d[3:]) if np.any(d) else pose)
            block = np.zeros((6, 6))
            block[:3, :3] = scale.length_m * np.eye(3)
            block[3:, 3:] = jacobian
            blocks.append(csr_matrix(block))
        poses = tuple(poses)
        retained_poses = poses
        if reduction is not None:
            poses, jac, _ = reduction.expand_sparse(retained_poses)
        internal, tangent, responses = assemble_fiber(
            poses,
            analysis._members,
            parent.histories,
            dt_s=time_s - parent.time_s,
        )
        direction = reference
        # Independent differentiation: r = f_int - lambda*p(q).
        # dr/dq = K_int - lambda*dp/dq; dr/dlambda = -p(q).
        if moments:
            direction, load_tangent = moment_reference(poses, reference, moments)
            tangent = tangent - load_factor * load_tangent
        residual = internal - load_factor * direction
        # Existing D1-3b virtual-work pullback: J.T*r, J.T*K*J + G(r), -J.T*p.
        # The geometric term uses the TOTAL residual, including applied couples.
        if reduction is not None:
            residual, tangent = reduction.reduce_sparse(retained_poses, residual, tangent)
            direction = jac.T @ direction
        chart = block_diag(blocks, format='csr')[free, :][:, free]
        scaled = (tangent[free, :][:, free] @ chart).multiply(row[free, None])
        return ContinuationResidualTrial(
            residual[free] * row[free],
            scaled.tocsr(),
            direction[free] * row[free],
            (poses, internal, responses),
        )

    return evaluate


def advance_controlled(
    analysis,
    time_s,
    reference_loads,
    *,
    parent_load_factor,
    force_scale_N,
    length_scale_m,
    method,
    increment,
    control_dof=None,
    previous_secant=None,
    initial_load_sign=1,
    max_iterations=30,
    max_cutbacks=0,
    coupled=False,
    nodal_moments=(),
):
    """Candidate API; displacement increment in m, arc/plane increment dimensionless.

    Translational loads are fixed reference forces. Optional nodal couples use
    current spatial or node material axes, with actual applied wrenches committed.
    A numerical failure leaves the old committed state untouched.
    Optional cutback accepts one point.
    Coupled links/releases require explicit opt-in and a refined scalar root.
    """
    with analysis._lock:
        parent = analysis.committed
        if type(coupled) is not bool:
            raise ValueError('coupled must be bool')
        linked = analysis._link_reduction is not None
        moments = validate_moments(nodal_moments, len(parent.poses))
        extended = linked or analysis._has_releases or bool(moments)
        if extended and not coupled:
            raise ValueError(
                'controlled candidate excludes rigid links and released elements or moments '
                'unless coupled=True'
            )
        if not 1 <= len(analysis._free) <= MAX_DOF:
            raise ValueError(f'controlled candidate requires 1..{MAX_DOF} free DOFs')
        raw = np.asarray(reference_loads)
        if raw.dtype.kind not in 'fiu':
            raise ValueError('real reference loads required')
        time, reference = analysis._target(parent, time_s, raw, max_iterations)
        factor = validate_real(parent_load_factor, 'parent_load_factor')
        parent_reference = (
            moment_reference(parent.poses, reference, moments)[0] if moments else reference
        )
        if not np.array_equal(np.asarray(parent.loads_N_Nm), factor * parent_reference):
            raise ValueError('parent loads do not match proportional reference and load factor')
        for member, old in zip(analysis._members, parent.histories, strict=True):
            if type(member.element) is JointSpring3D:
                member.element.validate_state(old)
            else:
                element = member.element
                if type(element) is ReleasedFiberElement3D:
                    if not element.refine_root:
                        raise ValueError('controlled release requires refine_root=True')
                    if old.owner is not element or not math.isfinite(old.b_rad):
                        raise ValueError('invalid controlled release parent')
                    element, old = element.element, old.fiber
                if any(
                    type(m) is not SteelHistoryMaterial
                    for section in element._stations
                    for m in section.materials
                ):
                    raise ValueError('controlled candidate requires ambient steel history material')
                validate_history(element, old)
        # Preserve the legacy scale exactly for force-only calls. For mixed wrenches
        # use moment/length as a force equivalent; use body components so the norm
        # is independent of the current rotation.
        scale_reference = reference
        if moments:
            length = validate_real(length_scale_m, "length_scale_m")
            if length <= 0:
                raise ValueError("positive length scale required")
            scale_reference = reference.copy()
            for item in moments:
                start = 6 * item.node + 3
                scale_reference[start : start + 3] = np.asarray(item.moment_Nm) / length
        scale = work_scale(scale_reference, force_scale_N, length_scale_m)
        free = np.asarray(analysis._free, dtype=np.int64)
        p = parent_reference[free] * np.asarray(scale.row)[free]
        before = _state_fingerprint(parent)
        evaluate = (
            _coupled_evaluator(analysis, parent, time, scale, reference, moments)
            if extended
            else _evaluator(analysis, parent, time, scale)
        )
        if linked:
            reduction = analysis._link_reduction
            retained = np.asarray(reduction.retained_dofs)
            reduced = reduction.pullback_residual(
                tuple(parent.poses[i] for i in reduction.retained_nodes),
                parent_reference,
            )
            p = (reduced * np.asarray(scale.row)[retained])[list(reduction.free_reduced_dofs)]
        z0 = np.zeros(len(free))
        if method == 'displacement':
            if (
                type(control_dof) is not int
                or control_dof not in analysis._free
                or control_dof % 6 >= 3
                or previous_secant is not None
                or type(initial_load_sign) is not int
                or initial_load_sign != 1
            ):
                raise ValueError('displacement requires one free translation and no arc options')
            control = (free == control_dof).astype(float)

            def solve_attempt(value):
                return displacement_step(
                    evaluate,
                    z0,
                    factor,
                    p,
                    control,
                    value / scale.length_m,
                    max_corrections=max_iterations,
                    variable_load=extended,
                )
        elif method == 'load_factor':
            if (
                control_dof is not None
                or previous_secant is not None
                or type(initial_load_sign) is not int
                or initial_load_sign != 1
            ):
                raise ValueError('load_factor requires no displacement or arc options')

            def solve_attempt(value):
                return load_factor_step(
                    evaluate,
                    z0,
                    factor,
                    p,
                    value,
                    max_corrections=max_iterations,
                    variable_load=extended,
                )
        elif method in ('arc_length', 'normal_plane'):
            if control_dof is not None:
                raise ValueError('arc controls do not accept control_dof')
            solve = arc_length_step if method == 'arc_length' else normal_plane_step

            def solve_attempt(value):
                return solve(
                    evaluate,
                    z0,
                    factor,
                    p,
                    value,
                    previous_secant=previous_secant,
                    initial_load_sign=initial_load_sign,
                    max_corrections=max_iterations,
                    variable_load=extended,
                )
        else:
            raise ValueError('unknown continuation method')
        numerical, attempts = solve_with_cutback(
            solve_attempt,
            increment,
            max_cutbacks=max_cutbacks,
        )
        poses, internal, responses = numerical.trial.payload
        if method == 'displacement':
            node, axis = divmod(control_dof, 6)
            actual_increment_m = (
                poses[node].displacement_m[axis] - parent.poses[node].displacement_m[axis]
            )
            if (
                abs(actual_increment_m / scale.length_m - numerical.requested_increment)
                > CONTROL_TOL
            ):
                raise ContinuationFailure('ACTUAL_DISPLACEMENT_CONTROL_HOLD')
        final_reference = moment_reference(poses, reference, moments)[0] if moments else reference
        loads = numerical.load_factor * final_reference
        residual = internal - loads
        if linked:
            reduction = analysis._link_reduction
            reduced = reduction.pullback_residual(
                tuple(poses[i] for i in reduction.retained_nodes),
                residual,
            )
            error = np.linalg.norm(
                (reduced * np.asarray(scale.row)[retained])[list(reduction.free_reduced_dofs)]
            )
        else:
            error = np.linalg.norm(residual[free] * np.asarray(scale.row)[free])
        if analysis._has_releases:
            hidden, _ = release_balance(analysis._members, responses, free, scale.row, scale.work_J)
            error = math.hypot(error, hidden)
        if not math.isfinite(error) or error > _EQUILIBRIUM_RTOL:
            raise ContinuationFailure('GLOBAL_EQUILIBRIUM_HOLD')
        state = CommittedState3D(
            parent.generation + 1,
            time,
            poses,
            tuple(out.trial_state for out in responses),
            tuple(loads),
        )
        step = FiberStep3D(parent, state, responses, tuple(residual), scale, (), ())
        analysis._validate_path_step(parent, step, time, loads)
        total = (loads + analysis.support_reactions(step)).reshape(-1, 6)
        xyz = np.array([pose.position_m for pose in poses])
        force_error = float(np.linalg.norm(total[:, :3].sum(axis=0)) / scale.force_N)
        moment_error = float(
            np.linalg.norm((np.cross(xyz - xyz[0], total[:, :3]) + total[:, 3:]).sum(axis=0))
            / scale.work_J
        )
        if not all(
            math.isfinite(e) and e <= _EQUILIBRIUM_RTOL for e in (force_error, moment_error)
        ):
            raise ContinuationFailure('GLOBAL_RESULTANT_HOLD')
        if analysis.committed is not parent or _state_fingerprint(parent) != before:
            raise ContinuationFailure('PARENT_CHANGED')
        result = ControlledFiberStep3D(
            step,
            numerical.load_factor,
            tuple(numerical.secant),
            numerical.residual_norm,
            numerical.control_error,
            numerical.corrections,
            numerical.evaluations,
            float(increment),
            actual_increment_m if method == 'displacement' else numerical.achieved_increment,
            force_error,
            moment_error,
            method,
            attempts,
            (
                bool(abs(actual_increment_m - float(increment)) / scale.length_m <= CONTROL_TOL)
                if method == 'displacement'
                else None
            ),
        )
        analysis._publish(parent, step)
        return result
