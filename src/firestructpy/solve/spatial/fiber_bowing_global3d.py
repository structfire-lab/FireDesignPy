"""Dense ambient fiber-bowing global research solver; no production registration.

Independent nodal virtual work and transaction: docs/FIBER_BOWING_GLOBAL_SCOPE.md.
Reuse mixed_global3d input helpers and S3A's fresh left-spatial tangent. External
wrenches have fixed spatial components; fixed couples are not generally conservative.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import math
from dataclasses import dataclass

import numpy as np

from firestructpy.elements.bowing.failure_diagnostics import BowingRejectedTrial, BowingTrialLocation
from firestructpy.elements.bowing.fiber_bowing_corotational3d import FiberBowingCorotational3D
from firestructpy.elements.bowing.fiber_bowing_history3d import BowingPathFailure, BowingResearchScopeError
from ...elements.frame3d_reference import NodePose3D
from firestructpy.elements.mixed.fiber_bowing3d import _immutable
from ..spatial.mixed_global3d import ResearchAssembly, ResearchMember, _array, _positive


class BowingGlobalFailure(RuntimeError):  # noqa: N818 - preserve existing exception API
    """Numerical diagnostic, not a physical failure verdict or accepted state."""

    def __init__(self, reason, *, member_index=None, singular_ratio=None, local_attempts=()):
        super().__init__(reason)
        self.reason = reason
        self.member_index = member_index
        self.singular_ratio = singular_ratio
        self.local_attempts = tuple(local_attempts)
        self.rejected_trials = ()


@dataclass(frozen=True, slots=True)
class GlobalBowingAttempt:
    start_fraction: float
    end_fraction: float
    depth: int
    time_s: float
    reason: str
    member_index: int | None = None
    rejected_trials: tuple['GlobalBowingRejectedTrial', ...] = ()


class BowingGlobalPathFailure(BowingGlobalFailure):
    def __init__(self, reason, attempts):
        super().__init__(reason)
        self.attempts = tuple(attempts)
        self.rejected_trials = tuple(t for a in attempts for t in a.rejected_trials)


@dataclass(frozen=True, slots=True)
class GlobalBowingRejectedTrial:
    location: BowingTrialLocation
    member_index: int
    local_trial: BowingRejectedTrial


@dataclass(frozen=True, slots=True, eq=False)
class GlobalBowingState:
    generation: int
    time_s: float
    poses: tuple
    histories: tuple
    nodal_wrench_N_Nm: np.ndarray
    residual_N_Nm: np.ndarray
    responses: tuple
    scaled_residual: float
    iterations: int
    singular_ratio: float | None
    line_search_halvings: tuple[int, ...]
    rejected_trials: tuple[GlobalBowingRejectedTrial, ...] = ()


@dataclass(frozen=True, slots=True, eq=False)
class GlobalBowingPathResult:
    base_state: GlobalBowingState
    final_state: GlobalBowingState
    accepted_states: tuple[GlobalBowingState, ...]
    attempts: tuple[GlobalBowingAttempt, ...]


_RETRY = frozenset(
    (
        'GLOBAL_ITERATION_LIMIT',
        'GLOBAL_LINE_SEARCH_EXHAUSTED',
        'INTERNAL_ITERATION_LIMIT',
        'INTERNAL_LINE_SEARCH_EXHAUSTED',
    )
)


class FiberBowingGlobal3D:
    """Single-threaded research model; whole fixed nodes, nodal loads only."""

    def __init__(self, nodes_m, members, fixed_nodes, *, recover_trial_strain=False):
        if type(recover_trial_strain) is not bool:
            raise ValueError('recover_trial_strain must be bool')
        self._recover_trial_strain = recover_trial_strain
        raw = np.asarray(nodes_m)
        if raw.ndim != 2 or not 2 <= len(raw) <= 32:
            raise ValueError('2–32 nodes required')
        nodes = _array(raw, (len(raw), 3), 'nodes')
        self._members = tuple(members)
        fixed = tuple(fixed_nodes)
        if (
            not fixed
            or any(type(i) is not int or not 0 <= i < len(nodes) for i in fixed)
            or len(set(fixed)) != len(fixed)
            or len(fixed) == len(nodes)
        ):
            raise ValueError('nonempty proper fixed-node subset required')
        if not 1 <= len(self._members) <= 64:
            raise ValueError('1–64 members required')
        if any(type(m) is not ResearchMember for m in self._members):
            raise ValueError('exact ResearchMember required')
        if len({id(m.element) for m in self._members}) != len(self._members):
            raise ValueError('unique element owners required')
        poses = tuple(NodePose3D.initial(p) for p in nodes)
        adjacent = [set() for _ in poses]
        for m in self._members:
            if (
                type(m.i) is not int
                or type(m.j) is not int
                or m.i == m.j
                or not 0 <= m.i < len(poses)
                or not 0 <= m.j < len(poses)
                or type(m.element) is not FiberBowingCorotational3D
            ):
                raise ValueError('invalid bowing member')
            if (
                poses[m.i].reference_position_m != m.element.frame.origin_m
                or poses[m.j].reference_position_m != m.element.frame.end_m
            ):
                raise ValueError('member frame does not match nodes')
            adjacent[m.i].add(m.j)
            adjacent[m.j].add(m.i)
        for i, j in self._additional_topology_edges():
            adjacent[i].add(j)
            adjacent[j].add(i)
        reached = set(fixed)
        while True:
            new = reached.union(*(adjacent[i] for i in reached))
            if new == reached:
                break
            reached = new
        if len(reached) != len(poses) or any(not a for a in adjacent):
            raise ValueError('unsupported or isolated component')
        self._fixed = tuple(sorted(fixed))
        self._free = np.array(
            [6 * i + j for i in range(len(poses)) if i not in fixed for j in range(6)], dtype=int
        )
        zero = _immutable(np.zeros((len(poses), 6)))
        self._state = GlobalBowingState(
            0,
            0.0,
            poses,
            tuple(m.element.initialize_state() for m in self._members),
            zero,
            zero,
            (),
            0.0,
            0,
            None,
            (),
        )

    def _additional_topology_edges(self):
        """Explicit research subclasses may supply validated constraint edges."""
        return ()

    @property
    def state(self):
        return self._state

    def _loads(self, nodal):
        return _array(nodal, (len(self.state.poses), 6), 'nodal wrench').copy()

    @staticmethod
    def _local_budget(value):
        if type(value) is not int or not 0 <= value <= 50:
            raise ValueError('invalid local iteration limit')

    def assemble_trial(self, poses, nodal_wrench_N_Nm, *, dt_s, local_max_iterations=50):
        """Read-only trial from committed parent, without local subdivision."""
        self._local_budget(local_max_iterations)
        return self._assemble(
            self.state,
            tuple(poses),
            self._loads(nodal_wrench_N_Nm),
            _positive(dt_s, 'dt_s'),
            local_max_iterations,
        )

    def _assemble(self, parent, poses, load, dt, local_budget):
        if (
            len(poses) != len(parent.poses)
            or any(
                type(p) is not NodePose3D or p.reference_position_m != old.reference_position_m
                for p, old in zip(poses, parent.poses, strict=True)
            )
            or any(poses[i] != parent.poses[i] for i in self._fixed)
        ):
            raise ValueError('invalid trial poses or fixed-node motion')
        residual = -load.ravel().copy()
        tangent = np.zeros((residual.size, residual.size))
        responses, histories = [], []
        rejected = []

        def failure(reason, **kwargs):
            error = BowingGlobalFailure(reason, **kwargs)
            error.assembly_rejections = tuple(rejected)
            return error

        for k, (m, old) in enumerate(zip(self._members, parent.histories, strict=True)):
            pair = poses[m.i], poses[m.j]
            try:
                out = m.element.evaluate(
                    *pair,
                    old,
                    dt_s=dt,
                    max_iterations=local_budget,
                    **({'recover_trial_strain': True} if self._recover_trial_strain else {}),
                )
            except BowingResearchScopeError as exc:
                # This admission failure is a terminal numerical diagnostic, not collapse.
                raise failure('ELEMENT_RESEARCH_SCOPE', member_index=k) from exc
            except BowingPathFailure as exc:
                rejected.extend((k, t) for a in exc.attempts for t in a.rejected_trials)
                raise failure(exc.reason, member_index=k, local_attempts=exc.attempts) from exc
            if (
                out.base_state is not old
                or out.poses != pair
                or out.trial_state.owner is not old.owner
                or len(out.path.attempts) != 1
            ):
                raise failure('ELEMENT_LINEAGE', member_index=k)
            ids = np.r_[6 * m.i + np.arange(6), 6 * m.j + np.arange(6)]
            residual[ids] += out.internal_force_N_Nm
            # Fresh spatial derivative; do not substitute the symmetric chart Hessian.
            tangent[np.ix_(ids, ids)] += out.spatial_tangent
            rejected.extend((k, t) for t in out.local_response.rejected_trials)
            responses.append(out)
            histories.append(out.trial_state)
        if not np.isfinite(residual).all() or not np.isfinite(tangent).all():
            raise failure('NONFINITE_ASSEMBLY')
        return ResearchAssembly(
            _immutable(residual), _immutable(tangent), tuple(responses), tuple(histories)
        )

    def _target(self, time_s, nodal, force_scale_N, length_scale_m, max_iterations, local_budget):
        time = _positive(time_s, 'time_s')
        if time <= self.state.time_s:
            raise ValueError('strictly increasing time required')
        if type(max_iterations) is not int or not 0 <= max_iterations <= 30:
            raise ValueError('invalid global iteration limit')
        self._local_budget(local_budget)
        F = _positive(force_scale_N, 'force_scale_N')
        L = _positive(length_scale_m, 'length_scale_m')
        work = F * L
        if not math.isfinite(work) or work <= 0:
            raise ValueError('invalid work scale')
        scale = np.tile([L] * 3 + [1.0] * 3, len(self.state.poses))
        row = scale / work
        if not np.isfinite(row).all() or np.any(row <= 0):
            raise ValueError('invalid residual scale')
        return time, self._loads(nodal), scale, row

    def _solve(self, parent, time, load, scale, row, budget, local_budget):
        free = self._free
        poses = parent.poses
        dt = time - parent.time_s
        halvings = []
        rejected = []

        def failure(reason, **kwargs):
            error = BowingGlobalFailure(reason, **kwargs)
            error.rejected_trials = tuple(rejected)
            return error

        def evaluate(candidate, location):
            try:
                assembly = self._assemble(parent, candidate, load, dt, local_budget)
            except BowingGlobalFailure as exc:
                exc.bowing_global_location = location
                rejected.extend(
                    GlobalBowingRejectedTrial(location, k, t)
                    for k, t in getattr(exc, 'assembly_rejections', ())
                )
                exc.rejected_trials = tuple(rejected)
                raise
            rejected.extend(
                GlobalBowingRejectedTrial(location, k, t)
                for k, response in enumerate(assembly.responses)
                for t in response.local_response.rejected_trials
            )
            return assembly

        a = evaluate(poses, BowingTrialLocation('initial', 0, None))
        for iteration in range(budget + 1):
            r = (row * a.residual)[free]
            norm = float(np.linalg.norm(r))
            K = (row[:, None] * a.tangent * scale[None, :])[np.ix_(free, free)]
            if not math.isfinite(norm) or not np.isfinite(K).all():
                raise failure('NONFINITE_SCALED_SYSTEM')
            try:
                sv = np.linalg.svd(K, compute_uv=False)
            except np.linalg.LinAlgError as exc:
                raise failure('GLOBAL_SVD_FAILURE') from exc
            ratio = float(sv[-1] / sv[0]) if sv[0] > 0 else 0.0
            if ratio <= 1e-12 or not math.isfinite(ratio):
                raise failure('SINGULAR_GLOBAL_TANGENT', singular_ratio=ratio)
            if norm <= 1e-9:
                return GlobalBowingState(
                    parent.generation + 1,
                    time,
                    poses,
                    a.trial_histories,
                    _immutable(load),
                    _immutable(a.residual.reshape(-1, 6)),
                    a.responses,
                    norm,
                    iteration,
                    ratio,
                    tuple(halvings),
                    tuple(rejected),
                )
            if iteration == budget:
                raise failure('GLOBAL_ITERATION_LIMIT')
            delta = np.zeros_like(scale)
            try:
                delta[free] = scale[free] * np.linalg.solve(K, -r)
            except np.linalg.LinAlgError as exc:
                raise failure('GLOBAL_LINEAR_SOLVE_FAILURE') from exc
            if not np.isfinite(delta).all():
                raise failure('NONFINITE_GLOBAL_INCREMENT')
            last_rejected_error = None
            for j in range(13):
                step = (delta * 2.0 ** (-j)).reshape(-1, 6)
                if max(np.linalg.norm(v[3:]) for v in step) >= math.pi:
                    continue
                pair = tuple(
                    p.trial(v[:3], v[3:]) if i not in self._fixed else p
                    for i, (p, v) in enumerate(zip(poses, step, strict=True))
                )
                try:
                    trial = evaluate(
                        pair, BowingTrialLocation('line_search', iteration, 2.0 ** (-j))
                    )
                except BowingGlobalFailure as exc:
                    if exc.reason not in _RETRY:
                        raise
                    if getattr(exc, 'assembly_rejections', ()):
                        last_rejected_error = exc
                    continue
                trial_norm = np.linalg.norm((row * trial.residual)[free])
                if trial_norm < norm:
                    poses, a = pair, trial
                    halvings.append(j)
                    break
            else:
                raise failure('GLOBAL_LINE_SEARCH_EXHAUSTED') from last_rejected_error
        raise AssertionError('unreachable')

    def _publish(self, parent, state):
        if self.state is not parent:
            raise BowingGlobalFailure('PARENT_CHANGED')
        self._state = state

    def advance(
        self,
        time_s,
        nodal_wrench_N_Nm,
        *,
        force_scale_N,
        length_scale_m,
        max_iterations=30,
        local_max_iterations=50,
    ):
        parent = self.state
        time, load, scale, row = self._target(
            time_s,
            nodal_wrench_N_Nm,
            force_scale_N,
            length_scale_m,
            max_iterations,
            local_max_iterations,
        )
        result = self._solve(parent, time, load, scale, row, max_iterations, local_max_iterations)
        self._publish(parent, result)
        return result

    def advance_path(
        self,
        time_s,
        nodal_wrench_N_Nm,
        *,
        force_scale_N,
        length_scale_m,
        max_iterations=30,
        local_max_iterations=50,
        max_depth=6,
        max_attempts=127,
    ):
        """Bisect whole-model load targets and publish only after every leaf succeeds."""
        parent = self.state
        time, load, scale, row = self._target(
            time_s,
            nodal_wrench_N_Nm,
            force_scale_N,
            length_scale_m,
            max_iterations,
            local_max_iterations,
        )
        if (
            type(max_depth) is not int
            or not 0 <= max_depth <= 6
            or type(max_attempts) is not int
            or not 1 <= max_attempts <= 127
        ):
            raise ValueError('invalid global path policy')
        attempts, leaves = [], []
        duration = time - parent.time_s

        def visit(left, right, depth, state):
            if self.state is not parent:
                raise BowingGlobalPathFailure('PARENT_CHANGED', attempts)
            if len(attempts) >= max_attempts:
                raise BowingGlobalPathFailure('GLOBAL_PATH_ATTEMPT_LIMIT', attempts)
            t = time if right == 1.0 else parent.time_s + duration * right
            if not state.time_s < t <= time or (right < 1.0 and t >= time):
                raise BowingGlobalPathFailure('GLOBAL_PATH_TIME_RESOLUTION', attempts)
            f = load if right == 1.0 else (1.0 - right) * parent.nodal_wrench_N_Nm + right * load
            if not np.isfinite(f).all():
                raise BowingGlobalPathFailure('GLOBAL_PATH_NONFINITE_LOAD', attempts)
            try:
                result = self._solve(state, t, f, scale, row, max_iterations, local_max_iterations)
            except BowingGlobalFailure as exc:
                attempts.append(
                    GlobalBowingAttempt(
                        left, right, depth, t, exc.reason, exc.member_index, exc.rejected_trials
                    )
                )
                if exc.reason not in _RETRY:
                    raise BowingGlobalPathFailure(exc.reason, attempts) from exc
                if depth == max_depth:
                    raise BowingGlobalPathFailure(
                        'GLOBAL_PATH_DEPTH_LIMIT:' + exc.reason, attempts
                    ) from exc
                mid = (left + right) / 2.0
                return visit(mid, right, depth + 1, visit(left, mid, depth + 1, state))
            attempts.append(
                GlobalBowingAttempt(
                    left, right, depth, t, 'PASS', rejected_trials=result.rejected_trials
                )
            )
            leaves.append(result)
            return result

        final = visit(0.0, 1.0, 0, parent)
        result = GlobalBowingPathResult(parent, final, tuple(leaves), tuple(attempts))
        self._publish(parent, final)
        return result
