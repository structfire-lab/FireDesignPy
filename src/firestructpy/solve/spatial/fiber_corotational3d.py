"""FD#77 ambient fiber Newton; strict residual merit, one prescribed target at a time.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import math
from dataclasses import dataclass, field
from enum import StrEnum
from threading import RLock

import numpy as np

from ...core.errors import InputError, IntegrationError, NumericalFailure
from ...core.numbers import validate_real
from ...elements.fiber_corotational3d import (
    AmbientFiberElement3D,
    FiberElementResponse,
    FiberElementState,
    FiberLineageError,
)
from ...elements.frame3d_reference import NodePose3D
from firestructpy.elements.connections.joint_spring3d import JointSpring3D, JointSpringState
from firestructpy.elements.connections.released_fiber3d import (
    ReleasedFiberElement3D,
    ReleasedFiberState3D,
)
from ...materials.contracts import MaterialResult, MaterialState
from ...sections.fiber3d import SectionResult3D, SectionState3D
from ..corotational3d import _factor_scaled, _scaled_roundoff_floor

# Keep the historical solver names as call-site seams and compatibility exports.
from ..spatial.fiber_assembly3d import assemble_fiber, release_balance
from ..spatial.fiber_path_orchestration3d import solve_private_path
from ..spatial.fiber_publication3d import (
    validate_link_publication,
    validate_path_endpoint,
    validate_path_payload,
    validate_path_replay,
    validate_step_lineage,
)
from ..spatial.fiber_resultant3d import ResultantEvaluation, evaluate_resultants, validate_resultant_scope
from ..spatial.fiber_state_integrity3d import _release_publication, _state_fingerprint
from ..releases.local_release import LocalReleaseFailure
from ..spatial.nodal_moment3d import moment_reference, validate_moments

_EQUILIBRIUM_RTOL = 1e-9
_ARMIJO_SLOPE_FRACTION = 1e-4
_TRIAL_ERRORS = (ValueError, ArithmeticError, IntegrationError, NumericalFailure)
_PATH_MAX_DEPTH = 4


class FailurePhase(StrEnum):
    INPUT = "INPUT"
    SOLVE = "SOLVE"
    PUBLICATION = "PUBLICATION"
    SUBDIVISION = "SUBDIVISION"


class FailureReason(StrEnum):
    ITERATION_LIMIT = "ITERATION_LIMIT"
    CLEAN_ARMIJO_EXHAUSTED = "CLEAN_ARMIJO_EXHAUSTED"
    CONTAMINATED_ARMIJO_EXHAUSTED = "CONTAMINATED_ARMIJO_EXHAUSTED"
    ASSEMBLY = "ASSEMBLY"
    LOCAL_RELEASE_FAILURE = "LOCAL_RELEASE_FAILURE"
    INTEGRITY = "INTEGRITY"
    FACTORIZATION = "FACTORIZATION"
    INVALID_DIRECTION = "INVALID_DIRECTION"
    NONFINITE = "NONFINITE"
    INPUT = "INPUT"
    PUBLICATION = "PUBLICATION"
    INVALID_MIDPOINT = "INVALID_MIDPOINT"
    RESULTANT_LIMIT = "RESULTANT_LIMIT"
    RESULTANT_UNRESOLVABLE = "RESULTANT_UNRESOLVABLE"
    RESULTANT_NONFINITE = "RESULTANT_NONFINITE"
    UNKNOWN = "UNKNOWN"


class TrialErrorKind(StrEnum):
    NUMERICAL = "NUMERICAL"
    INTEGRITY = "INTEGRITY"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class TrialError:
    kind: TrialErrorKind
    exception_type: str
    detail: str


@dataclass(frozen=True, slots=True)
class FailureInfo:
    phase: FailurePhase
    reason: FailureReason
    contaminated: bool = False
    after_resultant_rejection: bool = False

    @property
    def retryable(self):
        return (
            self.phase is FailurePhase.SOLVE
            and not self.contaminated
            and not self.after_resultant_rejection
            and self.reason in (FailureReason.ITERATION_LIMIT, FailureReason.CLEAN_ARMIJO_EXHAUSTED)
        )


@dataclass(slots=True)
class _SolveStatus:
    reason: FailureReason = FailureReason.UNKNOWN
    contaminated: bool = False
    resultants: list[ResultantEvaluation] = field(default_factory=list)
    after_resultant_rejection: bool = False


def _is_integrity_error(exc):
    return (
        isinstance(exc, FiberLineageError)
        or (
            isinstance(exc, InputError)
            and (
                exc.code == "JOINT_STATE"
                or (
                    exc.code == "SCHEMA_MISMATCH"
                    and exc.field in ("committed_state", "trial_state")
                )
            )
        )
        or (
            isinstance(exc, NumericalFailure)
            and exc.operation == "material_result"
            and (
                exc.code == "STATE_ALIAS"
                or exc.code == "INVALID_RESULT"
                and exc.field in ("base_state", "trial_state", "evaluation_context")
            )
        )
    )


def _trial_error(exc):
    if _is_integrity_error(exc):
        kind = TrialErrorKind.INTEGRITY
    elif isinstance(exc, (ArithmeticError, IntegrationError, NumericalFailure)):
        kind = TrialErrorKind.NUMERICAL
    else:
        kind = TrialErrorKind.UNKNOWN
    return TrialError(kind, type(exc).__name__, str(exc))


@dataclass(frozen=True, slots=True, eq=False)
class FiberMember3D:
    i: int
    j: int
    element: AmbientFiberElement3D | ReleasedFiberElement3D | JointSpring3D


@dataclass(frozen=True, slots=True, eq=False)
class CommittedState3D:
    generation: int
    time_s: float
    poses: tuple[NodePose3D, ...]
    histories: tuple[FiberElementState | ReleasedFiberState3D | JointSpringState, ...]
    loads_N_Nm: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class WorkScale:
    force_N: float
    length_m: float
    work_J: float
    displacement: tuple[float, ...]
    row: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class SearchTrial:
    iteration: int
    alpha: float
    slope: float
    psi: float
    bound: float
    psi_trial: float | None
    scaled_residual: float | None
    residual_N_Nm: tuple[float, ...] | None
    accepted: bool
    reason: str
    error: TrialError | None = None


@dataclass(frozen=True, slots=True)
class Iteration:
    residual_N_Nm: tuple[float, ...]
    scaled_residual: float
    roundoff_floor: float
    pivot_ratio: float | None
    slope: float | None
    ideal_slope: float | None
    backward_error: float | None
    linear_residual: tuple[float, ...] | None


@dataclass(frozen=True, slots=True, eq=False)
class FiberStep3D:
    parent: CommittedState3D
    state: CommittedState3D
    responses: tuple
    residual_N_Nm: tuple[float, ...]
    scale: WorkScale
    iterations: tuple[Iteration, ...]
    trials: tuple[SearchTrial, ...]
    resultants: tuple[ResultantEvaluation, ...] = ()


class NewtonFailure(ValueError):
    """Numerical failure only, retaining immutable target diagnostics."""

    def __init__(self, detail, parent, scale, iterations, trials, *, failure=None, resultants=()):
        super().__init__(detail + "; no physical verdict")
        self.parent = parent
        self.scale = scale
        self.iterations = tuple(iterations)
        self.trials = tuple(trials)
        self.resultants = tuple(resultants)
        self._failure = (
            failure
            if failure is not None
            else FailureInfo(FailurePhase.SOLVE, FailureReason.UNKNOWN)
        )

    @property
    def failure(self):
        return self._failure


@dataclass(frozen=True, slots=True)
class PathAttempt3D:
    attempt_id: int
    parent_attempt_id: int | None
    depth: int
    start_time_s: float
    target_time_s: float
    start_loads_N_Nm: tuple[float, ...]
    target_loads_N_Nm: tuple[float, ...]
    parent_generation: int
    parent_fingerprint: str
    scale: WorkScale | None
    iterations: tuple[Iteration, ...]
    trials: tuple[SearchTrial, ...]
    failure: FailureInfo | None
    message: str | None
    resultants: tuple[ResultantEvaluation, ...] = ()


@dataclass(frozen=True, slots=True, eq=False)
class FiberPath3D:
    parent: CommittedState3D
    state: CommittedState3D
    leaves: tuple[FiberStep3D, ...]
    attempts: tuple[PathAttempt3D, ...]
    target_id: int


class FiberPathFailure(NewtonFailure):
    """A failed user target with its public parent and private attempt history."""

    def __init__(self, cause, parent, attempts, leaves):
        super().__init__(
            str(cause).removesuffix("; no physical verdict"),
            parent,
            cause.scale,
            cause.iterations,
            cause.trials,
            failure=cause.failure,
            resultants=cause.resultants,
        )
        self.attempts = tuple(attempts)
        self.leaves = tuple(leaves)
        self.target_id = 0  # The root attempt ID, local to this trace.


def work_scale(loads, force_scale_N, length_scale_m):
    """Freeze the D1-1 work-conjugate scales for the whole target."""
    force = validate_real(force_scale_N, "force_scale_N")
    length = validate_real(length_scale_m, "length_scale_m")
    if force <= 0.0 or length <= 0.0:
        raise ValueError("positive declared scales required")
    applied = math.hypot(*loads)
    if not math.isfinite(applied):
        raise ValueError("nonfinite applied-force norm")
    effective = min(force, applied) if applied > 0.0 else force
    work = effective * length
    if not math.isfinite(work) or work <= 0.0:
        raise ValueError("invalid work scale")
    dq = np.tile([length] * 3 + [1.0] * 3, len(loads) // 6)
    row = dq / work
    if not np.isfinite(row).all() or np.any(row <= 0.0):
        raise ValueError("invalid row scale")
    return WorkScale(effective, length, work, tuple(dq), tuple(row))


def armijo_accept(psi, slope, alpha, psi_trial):
    """Scalar solver acceptance: resolved strict decrease, equality only to the decreased bound."""
    bound = psi + _ARMIJO_SLOPE_FRACTION * alpha * slope
    return bool(
        math.isfinite(psi)
        and math.isfinite(slope)
        and slope < 0.0
        and math.isfinite(psi_trial)
        and math.isfinite(bound)
        and bound < psi
        and psi_trial < psi
        and psi_trial <= bound
    )


def actual_direction(kff, rhat, lu):
    z = lu.solve(-rhat)
    linear = kff @ z + rhat
    denominator = float(np.max(np.asarray(abs(kff).sum(axis=1)))) * np.linalg.norm(
        z, ord=np.inf
    ) + np.linalg.norm(rhat, ord=np.inf)
    if not math.isfinite(denominator) or denominator <= 0.0:
        raise ValueError("invalid linear backward error denominator")
    backward = float(np.linalg.norm(linear, ord=np.inf) / denominator)
    slope = float(rhat @ (kff @ z))
    if not (
        np.isfinite(z).all()
        and np.isfinite(linear).all()
        and math.isfinite(backward)
        and math.isfinite(slope)
        and slope < 0.0
    ):
        raise ValueError("Newton direction does not descend in residual merit")
    return z, slope, backward, linear


def _trial_poses(poses, delta):
    return tuple(p.trial(s[:3], s[3:]) for p, s in zip(poses, delta.reshape(-1, 6), strict=True))


def _spatial_wrench_system(poses, internal, tangent, reference, moments):
    """Residual and spatial tangent at one actual trial pose (before link reduction)."""
    applied, derivative = moment_reference(poses, reference, moments)
    return internal - applied, tangent - derivative, applied


class AmbientFiberAnalysis3D:
    """Fixed topology, homogeneous supports, immutable history and atomic publication.

    Legacy advance accepts dead translational load targets. Explicit advance_wrench
    also accepts spatial nodal couples. Neither direct method subdivides targets.
    advance_path uses opt-in force-only pseudo-time subdivision.
    """

    def __init__(self, nodes_m, members, fixed_dofs, *, rigid_links=()):
        poses = tuple(NodePose3D.initial(p) for p in nodes_m)
        n = len(poses) * 6
        members = tuple(members)
        if not poses or not members:
            raise ValueError("nonempty nodes and members required")
        used = set()
        for m in members:
            if (
                type(m) is not FiberMember3D
                or type(m.element)
                not in (AmbientFiberElement3D, ReleasedFiberElement3D, JointSpring3D)
                or (
                    type(m.element) is ReleasedFiberElement3D and m.element.local_solver != "scalar"
                )
                or type(m.i) is not int
                or type(m.j) is not int
                or not 0 <= m.i < len(poses)
                or not 0 <= m.j < len(poses)
                or m.i == m.j
            ):
                raise ValueError("invalid fiber member endpoints or element")
            if (
                m.element.frame.origin_m != poses[m.i].reference_position_m
                or m.element.frame.end_m != poses[m.j].reference_position_m
            ):
                raise ValueError("element frame endpoint mismatch")
            used.update((m.i, m.j))
        links = tuple(rigid_links)
        fixed = tuple(fixed_dofs)
        self._link_reduction = None
        if links:
            from ..spatial.rigid_link_reduction3d import RigidLinkReduction3D

            self._link_reduction = RigidLinkReduction3D(
                tuple(p.reference_position_m for p in poses), links, fixed
            )
            for binding in links:
                used.update((binding.master, binding.slave))
            poses = self._expand_links(poses)
        if used != set(range(len(poses))):
            raise ValueError("isolated node in fiber model")
        if len(
            {
                id(m.element.element if type(m.element) is ReleasedFiberElement3D else m.element)
                for m in members
            }
        ) != len(members):
            raise ValueError("duplicate element owner")
        if any(type(i) is not int or not 0 <= i < n for i in fixed) or len(set(fixed)) != len(
            fixed
        ):
            raise ValueError("invalid fixed DOF")
        fixed_set = set(fixed)
        for i in range(len(poses)):
            if sum(6 * i + j in fixed_set for j in (3, 4, 5)) not in (0, 3):
                raise ValueError("partial finite-rotation fixity unsupported")
        if sum(type(m.element) is ReleasedFiberElement3D for m in members) > 1:
            # Validated scope: one released member per model (one released rotation each).
            raise ValueError("at most one released member per model is supported")
        self._members = members
        self._has_springs = any(type(m.element) is JointSpring3D for m in members)
        for m in members:
            if (
                type(m.element) is JointSpring3D
                and m.element.kinematics(poses[m.i], poses[m.j])[0] != 0.0
            ):
                raise ValueError("nonzero initial joint deformation unsupported")
        self._has_releases = any(type(m.element) is ReleasedFiberElement3D for m in members)
        self._free = tuple(i for i in range(n) if i not in fixed_set)
        if links:
            self._free = tuple(i for i in self._link_reduction.retained_dofs if i not in fixed_set)
        self._frames = tuple(m.element.frame for m in members)
        self._lock = RLock()
        self._committed = CommittedState3D(
            0, 0.0, poses, tuple(m.element.initialize_state() for m in members), (0.0,) * n
        )

    def _expand_links(self, poses):
        reduction = self._link_reduction
        return reduction.expand_poses(tuple(poses[i] for i in reduction.retained_nodes))

    def _linked_system(self, poses, residual, tangent):
        reduction = self._link_reduction
        return reduction.reduce_sparse(
            tuple(poses[i] for i in reduction.retained_nodes),
            residual,
            tangent,
        )

    def support_reactions(self, step):
        """Physical support wrenches; slave residuals are constraint actions, not supports."""
        if type(step) is not FiberStep3D or len(step.state.poses) != len(self._committed.poses):
            raise ValueError("complete step required")
        reaction = np.array(step.residual_N_Nm, dtype=float)
        if self._link_reduction is not None:
            reduction = self._link_reduction
            reduced = reduction.pullback_residual(
                tuple(step.state.poses[i] for i in reduction.retained_nodes),
                reaction,
            )
            reaction = np.zeros_like(reaction)
            reaction[list(reduction.retained_dofs)] = reduced
        reaction[list(self._free)] = 0.0
        return reaction

    def _check_link_publication(self, step):
        validate_link_publication(
            step,
            self._members,
            self._free,
            self._link_reduction,
            self._has_springs,
            expand_links=self._expand_links,
            support_reactions=self.support_reactions,
            release_balance=release_balance,
            equilibrium_rtol=_EQUILIBRIUM_RTOL,
        )

    @property
    def committed(self):
        return self._committed

    def _publish(self, parent, step):
        """Validate complete final evaluation before the single state assignment."""
        if self._committed is not parent:
            raise ValueError("incomplete or stale committed state")
        self._validate_step(parent, step)
        self._check_link_publication(step)
        self._committed = step.state

    def _validate_step(self, parent, step):
        validate_step_lineage(parent, step, self._members, release_publication=_release_publication)

    def _validate_path_step(self, parent, step, time, f, *, prescribed=None):
        self._validate_step(parent, step)
        validate_path_endpoint(
            parent,
            step,
            time,
            f,
            self._free,
            self._link_reduction,
            state_type=CommittedState3D,
            step_type=FiberStep3D,
            prescribed=prescribed,
        )
        self._check_link_publication(step)
        validate_path_payload(parent, step, self._members, member_type=FiberMember3D)

    @staticmethod
    def _target(parent, time_s, loads, max_iterations):
        time = validate_real(time_s, "time_s")
        if time <= parent.time_s:
            raise ValueError("strictly increasing target time required")
        f = np.array(loads, dtype=np.float64, copy=True)
        if (
            f.shape != (len(parent.poses) * 6,)
            or not np.isfinite(f).all()
            or np.any(f.reshape(-1, 6)[:, 3:])
        ):
            raise ValueError("finite dead translational forces only")
        f = np.frombuffer(f.tobytes(), dtype=np.float64)
        if type(max_iterations) is not int or not 1 <= max_iterations <= 30:
            raise ValueError("iteration limit must be 1 to 30")
        return time, f

    def _validate_mode(self, parent, length_m, strict_resultant):
        if type(strict_resultant) is not bool:
            raise ValueError("strict_resultant must be bool")
        if strict_resultant:
            if self._link_reduction is not None:
                raise ValueError("strict registered resultant scope excludes links")
            if self._has_springs:
                raise ValueError("strict registered resultant scope excludes springs")
            members = (
                tuple(
                    FiberMember3D(m.i, m.j, m.element.element)
                    if type(m.element) is ReleasedFiberElement3D
                    else m
                    for m in self._members
                )
                if self._has_releases
                else self._members
            )
            validate_resultant_scope(parent.poses, members, self._free, length_m)

    def advance(
        self,
        time_s,
        loads,
        *,
        force_scale_N,
        length_scale_m,
        max_iterations=30,
        strict_resultant=False,
    ):
        with self._lock:
            parent = self._committed
            time, f = self._target(parent, time_s, loads, max_iterations)
            scale = work_scale(f, force_scale_N, length_scale_m)
            self._validate_mode(parent, scale.length_m, strict_resultant)
            before = (
                _state_fingerprint(parent)
                if self._link_reduction is not None or self._has_springs
                else None
            )
            result = self._solve_attempt(
                parent,
                time,
                f,
                scale,
                max_iterations,
                path=False,
                strict_resultant=strict_resultant,
            )
            try:
                if self._link_reduction is not None or self._has_springs:
                    self._validate_path_step(parent, result, time, f)
                    if _state_fingerprint(parent) != before:
                        raise FiberLineageError("linked or spring parent changed")
                self._publish(parent, result)
            except _TRIAL_ERRORS as exc:
                raise NewtonFailure(
                    str(exc),
                    parent,
                    scale,
                    result.iterations,
                    result.trials,
                    failure=FailureInfo(FailurePhase.PUBLICATION, FailureReason.PUBLICATION),
                    resultants=result.resultants,
                ) from exc
            return result

    def advance_wrench(
        self, time_s, loads, *, nodal_moments, force_scale_N, length_scale_m, max_iterations=30
    ):
        """Absolute dead forces and explicit dead/body-fixed nodal couples.

        Spatial left-increment Newton with the derivative of the applied couple.
        No automatic cutback: a committed global wrench does not identify the
        preceding body-fixed load definition. Zero couples are omitted; use advance
        for a purely translational target. All quantities use SI.
        """
        with self._lock:
            parent = self._committed
            if np.asarray(loads).dtype.kind not in "fiu":
                raise ValueError("real translational forces required")
            time, f = self._target(parent, time_s, loads, max_iterations)
            moments = validate_moments(nodal_moments, len(parent.poses))
            if not moments:
                raise ValueError("explicit nonzero nodal moments required")
            if any(
                type(m.element) is ReleasedFiberElement3D and not m.element.refine_root
                for m in self._members
            ):
                raise ValueError("wrench release requires the refined scalar solver")
            length = validate_real(length_scale_m, "length_scale_m")
            if length <= 0:
                raise ValueError("positive length scale required")
            equivalent = f.copy()
            for item in moments:
                start = 6 * item.node + 3
                equivalent[start : start + 3] = np.asarray(item.moment_Nm) / length
            scale = work_scale(equivalent, force_scale_N, length)
            before = _state_fingerprint(parent)
            step = self._solve_attempt(
                parent, time, f, scale, max_iterations, path=False, nodal_moments=moments
            )
            try:
                actual, _ = moment_reference(step.state.poses, f, moments)
                self._validate_path_step(parent, step, time, actual)
                internal = np.zeros_like(actual)
                for member, response in zip(self._members, step.responses, strict=True):
                    indices = [6 * node + j for node in (member.i, member.j) for j in range(6)]
                    internal[indices] += response.internal_force_N_Nm
                residual = internal - actual
                if not np.array_equal(residual, np.asarray(step.residual_N_Nm)):
                    raise FiberLineageError("wrench residual does not match final responses")
                if self._committed is not parent or _state_fingerprint(parent) != before:
                    raise FiberLineageError("wrench parent changed")
                total = (actual + self.support_reactions(step)).reshape(-1, 6)
                xyz = np.array([p.position_m for p in step.state.poses])
                errors = (
                    np.linalg.norm(total[:, :3].sum(axis=0)) / scale.force_N,
                    np.linalg.norm(
                        (np.cross(xyz - xyz[0], total[:, :3]) + total[:, 3:]).sum(axis=0)
                    )
                    / scale.work_J,
                )
                if not all(math.isfinite(e) and e <= _EQUILIBRIUM_RTOL for e in errors):
                    raise LocalReleaseFailure("GLOBAL_RESULTANT_HOLD", "wrench balance")
                self._publish(parent, step)
            except _TRIAL_ERRORS as exc:
                raise NewtonFailure(
                    str(exc),
                    parent,
                    scale,
                    step.iterations,
                    step.trials,
                    failure=FailureInfo(FailurePhase.PUBLICATION, FailureReason.PUBLICATION),
                    resultants=step.resultants,
                ) from exc
            return step

    def advance_controlled(
        self,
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
        """Provisional opt-in proportional-load continuation, one committed point."""
        from ..spatial.fiber_continuation3d import advance_controlled

        return advance_controlled(
            self,
            time_s,
            reference_loads,
            parent_load_factor=parent_load_factor,
            force_scale_N=force_scale_N,
            length_scale_m=length_scale_m,
            method=method,
            increment=increment,
            control_dof=control_dof,
            previous_secant=previous_secant,
            initial_load_sign=initial_load_sign,
            max_iterations=max_iterations,
            max_cutbacks=max_cutbacks,
            coupled=coupled,
            nodal_moments=nodal_moments,
        )

    def advance_prescribed(
        self,
        time_s,
        loads,
        *,
        prescribed_displacements_m,
        force_scale_N,
        length_scale_m,
        max_iterations=30,
    ):
        """Opt-in ambient steel displacement control; absolute fixed translations.

        Other fixed coordinates retain the previous committed value. No automatic
        subdivision. The refined scalar solver is mandatory for every released member. The
        point screen excludes only definite outside-domain line-search trials.
        """
        from ..ambient_trial_domain import screen

        with self._lock:
            parent = self._committed
            time, f = self._target(parent, time_s, loads, max_iterations)
            if type(prescribed_displacements_m) is not dict or not prescribed_displacements_m:
                raise ValueError("nonempty prescribed translation mapping required")
            prescribed = {}
            for dof, value in prescribed_displacements_m.items():
                if (
                    type(dof) is not int
                    or not 0 <= dof < len(f)
                    or dof % 6 >= 3
                    or dof in self._free
                    or (
                        self._link_reduction is not None
                        and dof not in self._link_reduction.fixed_dofs
                    )
                ):
                    raise ValueError("prescribed DOF must be a fixed translation")
                prescribed[dof] = validate_real(value, "prescribed_displacement_m")
            if any(
                type(m.element) is ReleasedFiberElement3D and not m.element.refine_root
                for m in self._members
            ):
                raise ValueError("prescribed release requires the refined scalar solver")
            initial = []
            for i, pose in enumerate(parent.poses):
                u = tuple(prescribed.get(6 * i + j, x) for j, x in enumerate(pose.displacement_m))
                initial.append(NodePose3D(pose.reference_position_m, pose.rotation_rows, u))
            if self._link_reduction is not None:
                initial = self._expand_links(initial)
            scale = work_scale(f, force_scale_N, length_scale_m)
            before = _state_fingerprint(parent)
            step = self._solve_attempt(
                parent,
                time,
                f,
                scale,
                max_iterations,
                path=False,
                initial_poses=tuple(initial),
                domain_screen=screen,
                equilibrium_rtol=1e-12,
            )
            try:
                self._validate_path_step(parent, step, time, f, prescribed=prescribed)
                if self._committed is not parent or _state_fingerprint(parent) != before:
                    raise FiberLineageError("prescribed parent changed")
                reaction = self.support_reactions(step)
                total = (f + reaction).reshape(-1, 6)
                xyz = np.array([p.position_m for p in step.state.poses])
                force_error = np.linalg.norm(total[:, :3].sum(axis=0)) / scale.force_N
                moment_error = (
                    np.linalg.norm(
                        (np.cross(xyz - xyz[0], total[:, :3]) + total[:, 3:]).sum(axis=0)
                    )
                    / scale.work_J
                )
                if not (
                    math.isfinite(force_error)
                    and math.isfinite(moment_error)
                    and max(force_error, moment_error) <= _EQUILIBRIUM_RTOL
                ):
                    raise LocalReleaseFailure("GLOBAL_RESULTANT_HOLD", "prescribed balance")
                self._publish(parent, step)
            except _TRIAL_ERRORS as exc:
                raise NewtonFailure(
                    str(exc),
                    parent,
                    scale,
                    step.iterations,
                    step.trials,
                    failure=FailureInfo(FailurePhase.PUBLICATION, FailureReason.PUBLICATION),
                ) from exc
            return step

    def _solve_attempt(
        self, parent, time, f, scale, limit, *, path, strict_resultant=False, **controls
    ):
        iterations, trials = [], []
        status = _SolveStatus()
        try:
            return self._solve(
                parent,
                time,
                f,
                scale,
                limit,
                iterations,
                trials,
                status,
                path=path,
                strict_resultant=strict_resultant,
                **controls,
            )
        except _TRIAL_ERRORS as exc:
            reason = (
                FailureReason.LOCAL_RELEASE_FAILURE
                if isinstance(exc, LocalReleaseFailure)
                else FailureReason.INTEGRITY
                if _is_integrity_error(exc)
                else status.reason
            )
            raise NewtonFailure(
                str(exc),
                parent,
                scale,
                iterations,
                trials,
                failure=FailureInfo(
                    FailurePhase.SOLVE,
                    reason,
                    status.contaminated,
                    status.after_resultant_rejection,
                ),
                resultants=status.resultants,
            ) from exc
        except Exception as exc:
            if not path and not strict_resultant:
                raise
            raise NewtonFailure(
                str(exc),
                parent,
                scale,
                iterations,
                trials,
                failure=FailureInfo(
                    FailurePhase.SOLVE,
                    FailureReason.UNKNOWN,
                    status.contaminated,
                    status.after_resultant_rejection,
                ),
                resultants=status.resultants,
            ) from exc

    def advance_path(
        self,
        time_s,
        loads,
        *,
        force_scale_N,
        length_scale_m,
        max_iterations=30,
        strict_resultant=False,
    ):
        """Advance one public ambient target with bounded private bisection on numerical stops."""
        with self._lock:
            public = self._committed
            attempts, leaves = [], []
            try:
                time, target = self._target(public, time_s, loads, max_iterations)
                if np.any(np.asarray(public.loads_N_Nm).reshape(-1, 6)[:, 3:]):
                    raise ValueError("force-only path cannot subdivide a moment-loaded parent")
                declared = (
                    validate_real(force_scale_N, "force_scale_N"),
                    validate_real(length_scale_m, "length_scale_m"),
                )
                self._validate_mode(public, declared[1], strict_resultant)
            except _TRIAL_ERRORS as exc:
                cause = NewtonFailure(
                    str(exc),
                    public,
                    None,
                    (),
                    (),
                    failure=FailureInfo(FailurePhase.INPUT, FailureReason.INPUT),
                )
                raise FiberPathFailure(cause, public, attempts, leaves) from exc

            try:
                final = solve_private_path(
                    public,
                    time,
                    target,
                    attempts=attempts,
                    leaves=leaves,
                    declared=declared,
                    max_iterations=max_iterations,
                    strict_resultant=strict_resultant,
                    max_depth=_PATH_MAX_DEPTH,
                    make_scale=lambda *args: work_scale(*args),
                    state_fingerprint=lambda state: _state_fingerprint(state),
                    solve_attempt=lambda *args, **kw: self._solve_attempt(*args, **kw),
                    validate_path_step=lambda *args: self._validate_path_step(*args),
                    failure_phase=FailurePhase,
                    failure_reason=FailureReason,
                    newton_failure=NewtonFailure,
                    failure_info=FailureInfo,
                    path_attempt=PathAttempt3D,
                )
            except NewtonFailure as exc:
                raise FiberPathFailure(exc, public, attempts, leaves) from exc
            try:
                result = self._finish_path(public, final, leaves, attempts, time, target)
            except Exception as exc:
                last = leaves[-1]
                cause = NewtonFailure(
                    str(exc),
                    public,
                    last.scale,
                    last.iterations,
                    last.trials,
                    failure=FailureInfo(FailurePhase.PUBLICATION, FailureReason.PUBLICATION),
                    resultants=last.resultants,
                )
                raise FiberPathFailure(cause, public, attempts, leaves) from exc
            self._committed = result.state
            return result

    def _finish_path(self, public, final, leaves, attempts, time, target):
        validate_path_replay(
            public,
            final,
            leaves,
            attempts,
            time,
            target,
            validate_path_step=self._validate_path_step,
            current_committed=lambda: self._committed,
        )
        return FiberPath3D(public, final, tuple(leaves), tuple(attempts), 0)

    def _solve(
        self,
        parent,
        time,
        f,
        scale,
        limit,
        iterations,
        trials,
        status,
        *,
        path,
        strict_resultant,
        initial_poses=None,
        domain_screen=None,
        equilibrium_rtol=_EQUILIBRIUM_RTOL,
        nodal_moments=(),
    ):
        poses = parent.poses if initial_poses is None else initial_poses
        dt = time - parent.time_s
        free = np.array(self._free, dtype=np.int64)
        dq = np.asarray(scale.displacement)
        row = np.asarray(scale.row)
        reduction = self._link_reduction
        if reduction is not None:
            retained = np.asarray(reduction.retained_dofs, dtype=np.int64)
            reduced_free = np.asarray(reduction.free_reduced_dofs, dtype=np.int64)
        for index in range(limit + 1):
            status.reason = FailureReason.ASSEMBLY
            if domain_screen is not None:
                check = domain_screen(self._members, poses, parent.histories, dt)
                if check["status"] != "ELIGIBLE":
                    raise LocalReleaseFailure("GLOBAL_CURRENT_DOMAIN_HOLD", check["status"])
            internal, k, responses = assemble_fiber(poses, self._members, parent.histories, dt_s=dt)
            if nodal_moments:
                r, k, applied = _spatial_wrench_system(poses, internal, k, f, nodal_moments)
            else:
                applied = f
                r = internal - f
            if reduction is None:
                rhat = (r * row)[free]
            else:
                rr, kr = self._linked_system(poses, r, k)
                rhat = (rr * row[retained])[reduced_free]
            error = float(np.linalg.norm(rhat))
            psi = float(0.5 * (rhat @ rhat))
            if not math.isfinite(error) or not math.isfinite(psi):
                status.reason = FailureReason.NONFINITE
                raise ValueError("nonfinite residual merit")
            floor, pivot = 0.0, None
            if free.size:
                status.reason = FailureReason.FACTORIZATION
                if reduction is None:
                    kff = (
                        k[free][:, free].multiply(row[free, None]).multiply(dq[None, free]).tocsc()
                    )
                else:
                    kff = (
                        kr[reduced_free][:, reduced_free]
                        .multiply(row[free, None])
                        .multiply(dq[None, free])
                        .tocsc()
                    )
                lu, pivot = _factor_scaled(kff)
                floor = _scaled_roundoff_floor(
                    kff,
                    np.array([p.displacement_m for p in poses]),
                    free,
                    scale.length_m,
                    self._members,
                    self._frames,
                )
                if not math.isfinite(floor):
                    status.reason = FailureReason.NONFINITE
                    raise ValueError("nonfinite diagnostic floor")
            # C02: never use the diagnostic floor to relax equilibrium.
            converged = error <= equilibrium_rtol
            if converged and self._has_releases:
                hidden, _ = release_balance(self._members, responses, free, row, scale.work_J)
                if math.hypot(error, hidden) > _EQUILIBRIUM_RTOL:
                    # Do not pretend the retained residual meets the full equilibrium
                    # condition. No automatic tolerance change, correction or retry.
                    iterations.append(
                        Iteration(tuple(r), error, floor, pivot, None, None, None, None)
                    )
                    raise LocalReleaseFailure(
                        'GLOBAL_TOLERANCE_HOLD', f'free={error:.17g}, hidden={hidden:.17g}'
                    )
            if converged and strict_resultant:
                status.reason = FailureReason.RESULTANT_NONFINITE
                resultant = evaluate_resultants(
                    poses, f, internal, r, rhat, free, scale, floor, index, _EQUILIBRIUM_RTOL
                )
                status.resultants.append(resultant)
                finite = (
                    resultant.finite
                    and math.isfinite(resultant.force_error)
                    and math.isfinite(resultant.moment_error)
                )
                converged = (
                    finite
                    and resultant.force_error <= _EQUILIBRIUM_RTOL
                    and resultant.moment_error <= _EQUILIBRIUM_RTOL
                )
                if not converged:
                    status.after_resultant_rejection = True
                    terminal = None
                    if not finite:
                        terminal = (FailureReason.RESULTANT_NONFINITE, "nonfinite resultant")
                    elif not np.any(rhat):
                        terminal = (
                            FailureReason.RESULTANT_UNRESOLVABLE,
                            "unresolvable resultant at zero free residual",
                        )
                    elif index == limit:
                        terminal = (FailureReason.RESULTANT_LIMIT, "resultant iteration limit")
                    if terminal is not None:
                        status.reason, detail = terminal
                        iterations.append(
                            Iteration(tuple(r), error, floor, pivot, None, None, None, None)
                        )
                        raise ValueError(detail)
            if converged:
                iterations.append(Iteration(tuple(r), error, floor, pivot, None, None, None, None))
                state = CommittedState3D(
                    parent.generation + 1,
                    time,
                    poses,
                    tuple(x.trial_state for x in responses),
                    tuple(applied),
                )
                return FiberStep3D(
                    parent,
                    state,
                    responses,
                    tuple(r),
                    scale,
                    tuple(iterations),
                    tuple(trials),
                    tuple(status.resultants),
                )
            if index == limit:
                iterations.append(Iteration(tuple(r), error, floor, pivot, None, None, None, None))
                status.reason = FailureReason.ITERATION_LIMIT
                raise ValueError("Newton iteration limit")
            status.reason = FailureReason.INVALID_DIRECTION
            z, slope, backward, linear = actual_direction(kff, rhat, lu)
            iterations.append(
                Iteration(
                    tuple(r),
                    error,
                    floor,
                    pivot,
                    slope,
                    -float(rhat @ rhat),
                    backward,
                    tuple(linear),
                )
            )
            delta = np.zeros_like(f)
            delta[free] = dq[free] * z
            if not np.isfinite(delta).all():
                status.reason = FailureReason.NONFINITE
                raise ValueError("nonfinite Newton increment")
            for cut in range(16):
                alpha = 0.5**cut
                bound = psi + _ARMIJO_SLOPE_FRACTION * alpha * slope
                trial_psi, trial_error, raw = None, None, None
                accepted = False
                problem = None
                try:
                    if reduction is None:
                        trial = _trial_poses(poses, alpha * delta)
                    else:
                        trial = reduction.expand_poses(
                            _trial_poses(
                                tuple(poses[i] for i in reduction.retained_nodes),
                                alpha * delta[retained],
                            )
                        )
                    if domain_screen is not None:
                        check = domain_screen(self._members, trial, parent.histories, dt)
                        if check["status"] == "PRECHECK_OUTSIDE_DOMAIN":
                            trials.append(
                                SearchTrial(
                                    index,
                                    alpha,
                                    slope,
                                    psi,
                                    bound,
                                    None,
                                    None,
                                    None,
                                    False,
                                    "PRECHECK_OUTSIDE_DOMAIN",
                                )
                            )
                            continue
                        if check["status"] != "ELIGIBLE":
                            raise LocalReleaseFailure("GLOBAL_TRIAL_DOMAIN_HOLD", check["status"])
                    trial_internal, trial_k, _ = assemble_fiber(
                        trial, self._members, parent.histories, dt_s=dt
                    )
                    if nodal_moments:
                        trial_r, trial_k, _ = _spatial_wrench_system(
                            trial, trial_internal, trial_k, f, nodal_moments
                        )
                        raw = tuple(trial_r)
                    else:
                        raw = tuple(trial_internal - f)
                    if reduction is None:
                        scaled = (np.asarray(raw) * row)[free]
                    else:
                        trial_rr, _ = self._linked_system(trial, raw, trial_k)
                        scaled = (trial_rr * row[retained])[reduced_free]
                    trial_error = float(np.linalg.norm(scaled))
                    trial_psi = float(0.5 * (scaled @ scaled))
                    if not math.isfinite(trial_error) or not math.isfinite(trial_psi):
                        problem = TrialError(
                            TrialErrorKind.NUMERICAL,
                            "NonfiniteTrial",
                            "nonfinite trial residual merit",
                        )
                    accepted = armijo_accept(psi, slope, alpha, trial_psi)
                    reason = "armijo" if accepted else "unresolved_or_insufficient_decrease"
                except Exception as exc:
                    if (
                        isinstance(exc, LocalReleaseFailure)
                        or domain_screen is not None
                        or (self._has_springs and _is_integrity_error(exc))
                    ):
                        status.contaminated = True
                        trials.append(
                            SearchTrial(
                                index,
                                alpha,
                                slope,
                                psi,
                                bound,
                                trial_psi,
                                trial_error,
                                raw,
                                False,
                                str(exc),
                                _trial_error(exc),
                            )
                        )
                        raise  # a failed private local solve is not a global line-search retry
                    known = isinstance(exc, _TRIAL_ERRORS)
                    if not path and not known:
                        raise
                    reason = str(exc)
                    problem = _trial_error(exc)
                    if path and (not known or problem.kind is TrialErrorKind.INTEGRITY):
                        status.contaminated = True
                        trials.append(
                            SearchTrial(
                                index,
                                alpha,
                                slope,
                                psi,
                                bound,
                                trial_psi,
                                trial_error,
                                raw,
                                accepted,
                                reason,
                                problem,
                            )
                        )
                        raise
                status.contaminated |= problem is not None
                trials.append(
                    SearchTrial(
                        index,
                        alpha,
                        slope,
                        psi,
                        bound,
                        trial_psi,
                        trial_error,
                        raw,
                        accepted,
                        reason,
                        problem,
                    )
                )
                if accepted:
                    # Trial histories are discarded. Only the pose becomes the next iterate.
                    poses = trial
                    break
            else:
                status.reason = (
                    FailureReason.CONTAMINATED_ARMIJO_EXHAUSTED
                    if status.contaminated
                    else FailureReason.CLEAN_ARMIJO_EXHAUSTED
                )
                raise ValueError("Newton trial rejected by line search")
        raise AssertionError("unreachable Newton loop")
