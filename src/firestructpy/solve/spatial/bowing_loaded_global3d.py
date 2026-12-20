"""Ambient loaded bowing research assembly and atomic whole-model load paths.

See docs/BOWING_LOADED_GLOBAL_SCOPE.md. The existing nodal-only solver is not changed.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from ...core.errors import InputError, IntegrationError, NumericalFailure
from firestructpy.elements.bowing.failure_diagnostics import BowingRejectedTrial, BowingTrialLocation
from firestructpy.elements.bowing.loaded_equilibrium import evaluate_loaded_bowing
from firestructpy.elements.bowing.fiber_bowing_equilibrium3d import BowingEquilibriumFailure
from firestructpy.elements.bowing.fiber_bowing_history3d import BowingResearchScopeError
from ...elements.frame3d_reference import NodePose3D
from firestructpy.elements.mixed.fiber_bowing3d import _immutable
from ..spatial.fiber_bowing_global3d import _RETRY, BowingGlobalFailure, FiberBowingGlobal3D
from ..spatial.mixed_global3d import ResearchAssembly, _array, _positive


class LoadedGlobalFailure(BowingGlobalFailure):
    """Numerical failure with member, local iteration history and original cause."""

    def __init__(self, reason, *, member_index=None, singular_ratio=None, local_history=()):
        super().__init__(reason, member_index=member_index, singular_ratio=singular_ratio)
        self.local_history = tuple(local_history)
        self.bowing_global_location = None
        self.rejected_trials = ()


@dataclass(frozen=True, slots=True)
class LoadedGlobalRejectedTrial:
    member_index: int
    global_location: BowingTrialLocation
    local_trial: BowingRejectedTrial


@dataclass(frozen=True, slots=True)
class LoadedGlobalAttempt:
    start_fraction: float
    end_fraction: float
    depth: int
    time_s: float
    reason: str
    member_index: int | None = None
    local_history: tuple = ()
    location: BowingTrialLocation | None = None
    rejected_trials: tuple[LoadedGlobalRejectedTrial, ...] = ()


class LoadedGlobalPathFailure(LoadedGlobalFailure):
    """Attempt metadata only; no partially accepted path is published."""

    def __init__(self, reason, attempts):
        super().__init__(reason)
        self.attempts = tuple(attempts)


@dataclass(frozen=True, slots=True, eq=False)
class LoadedGlobalState:
    generation: int
    time_s: float
    poses: tuple
    histories: tuple
    nodal_wrench_N_Nm: np.ndarray
    distributed_loads_N_m: np.ndarray
    residual_N_Nm: np.ndarray
    responses: tuple
    scaled_residual: float
    iterations: int
    singular_ratio: float | None
    line_search_halvings: tuple[int, ...]
    rejected_trials: tuple[LoadedGlobalRejectedTrial, ...] = ()


@dataclass(frozen=True, slots=True, eq=False)
class LoadedGlobalPathResult:
    base_state: LoadedGlobalState
    final_state: LoadedGlobalState
    accepted_states: tuple[LoadedGlobalState, ...]
    attempts: tuple[LoadedGlobalAttempt, ...]


class LoadedBowingGlobal3D(FiberBowingGlobal3D):
    """Reuse research topology/scaling; separate explicit affine distributed-load API.

    The distributed array is (member, end i/j, spatial xyz), in N/m of reference length.
    Optional witnessed local trial rejection; no local substeps.
    """

    def __init__(self, nodes_m, members, fixed_nodes, *, recover_trial_strain=False):
        if type(recover_trial_strain) is not bool:
            raise ValueError('recover_trial_strain must be bool')
        self._recover_loaded_trial_strain = recover_trial_strain
        super().__init__(nodes_m, members, fixed_nodes)
        s = self.state
        self._state = LoadedGlobalState(
            s.generation,
            s.time_s,
            s.poses,
            s.histories,
            s.nodal_wrench_N_Nm,
            _immutable(np.zeros((len(self._members), 2, 3))),
            s.residual_N_Nm,
            (),
            0.0,
            0,
            None,
            (),
        )

    def _distributed(self, value):
        return _array(value, (len(self._members), 2, 3), 'distributed loads').copy()

    def assemble_trial(
        self, poses, nodal_wrench_N_Nm, *, distributed_loads_N_m, dt_s, local_max_iterations=50
    ):
        """Read-only fixed-parent trial, including all member loads exactly once."""
        self._local_budget(local_max_iterations)
        return self._assemble(
            self.state,
            tuple(poses),
            self._loads(nodal_wrench_N_Nm),
            self._distributed(distributed_loads_N_m),
            _positive(dt_s, 'dt_s'),
            local_max_iterations,
        )

    def _evaluate_member(self, index, member, pair, parent, density, dt, local_budget):
        """Internal research assembly seam; default evaluator remains unchanged."""
        return evaluate_loaded_bowing(
            member.element,
            *pair,
            parent,
            dt_s=dt,
            start_N_m=density[0],
            end_N_m=density[1],
            max_iterations=local_budget,
            recover_trial_strain=self._recover_loaded_trial_strain,
        )

    def _assemble(
        self, parent, poses, load, distributed, dt, local_budget, *, rejected=None, location=None
    ):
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
        for k, (m, old, q) in enumerate(
            zip(self._members, parent.histories, distributed, strict=True)
        ):
            pair = poses[m.i], poses[m.j]

            def collect(records, member_index):
                if rejected is not None:
                    rejected.extend(
                        LoadedGlobalRejectedTrial(member_index, location, v) for v in records
                    )

            try:
                out = self._evaluate_member(k, m, pair, old, q, dt, local_budget)
            except BowingResearchScopeError as exc:
                raise LoadedGlobalFailure('ELEMENT_RESEARCH_SCOPE', member_index=k) from exc
            except BowingEquilibriumFailure as exc:
                collect(exc.rejected_trials, k)
                raise LoadedGlobalFailure(
                    exc.reason, member_index=k, local_history=exc.history
                ) from exc
            except InputError as exc:
                collect(getattr(exc, "bowing_rejected_trials", ()), k)
                raise LoadedGlobalFailure(
                    'MATERIAL_INPUT:' + exc.code,
                    member_index=k,
                    local_history=getattr(exc, 'bowing_local_history', ()),
                ) from exc
            except (IntegrationError, NumericalFailure) as exc:
                collect(getattr(exc, "bowing_rejected_trials", ()), k)
                raise LoadedGlobalFailure(
                    'MATERIAL_NUMERICAL:' + exc.code,
                    member_index=k,
                    local_history=getattr(exc, 'bowing_local_history', ()),
                ) from exc
            except (np.linalg.LinAlgError, FloatingPointError, OverflowError) as exc:
                raise LoadedGlobalFailure('NUMERICAL_EXCEPTION', member_index=k) from exc
            collect(out.rejected_trials, k)
            if (
                out.base_state is not old
                or out.poses != pair
                or out.trial_state.owner is not old.owner
                or out.trial_state.elapsed_s != old.elapsed_s + dt
            ):
                raise LoadedGlobalFailure('ELEMENT_LINEAGE', member_index=k)
            ids = np.r_[6 * m.i + np.arange(6), 6 * m.j + np.arange(6)]
            # The loaded response already subtracts the distributed force.
            residual[ids] += out.net_nodal_force_N_Nm
            tangent[np.ix_(ids, ids)] += out.spatial_tangent
            responses.append(out)
            histories.append(out.trial_state)
        if not np.isfinite(residual).all() or not np.isfinite(tangent).all():
            raise LoadedGlobalFailure('NONFINITE_ASSEMBLY')
        return ResearchAssembly(
            _immutable(residual), _immutable(tangent), tuple(responses), tuple(histories)
        )

    def _solve(self, parent, time, load, distributed, scale, row, budget, local_budget):
        rejected = []
        try:
            result = self._solve_impl(
                parent, time, load, distributed, scale, row, budget, local_budget, rejected
            )
        except LoadedGlobalFailure as exc:
            exc.rejected_trials = tuple(rejected)
            raise
        return replace(result, rejected_trials=tuple(rejected))

    def _iteration_residual(self, poses, assembly, row):
        return (row * assembly.residual)[self._free]

    def _iteration_system(self, poses, assembly, row, scale):
        return (row[:, None] * assembly.tangent * scale[None, :])[np.ix_(self._free, self._free)]

    def _increment_poses(self, poses, step):
        return tuple(
            p.trial(v[:3], v[3:]) if i not in self._fixed else p
            for i, (p, v) in enumerate(zip(poses, step, strict=True))
        )

    def _solve_impl(
        self, parent, time, load, distributed, scale, row, budget, local_budget, rejected
    ):
        free, poses = self._free, parent.poses
        dt = time - parent.time_s
        halvings = []

        def evaluate(candidate, location):
            try:
                if self._recover_loaded_trial_strain:
                    return self._assemble(
                        parent,
                        candidate,
                        load,
                        distributed,
                        dt,
                        local_budget,
                        rejected=rejected,
                        location=location,
                    )
                return self._assemble(parent, candidate, load, distributed, dt, local_budget)
            except LoadedGlobalFailure as exc:
                exc.bowing_global_location = location
                raise

        a = evaluate(poses, BowingTrialLocation('initial', 0, None))
        for iteration in range(budget + 1):
            r = self._iteration_residual(poses, a, row)
            norm = float(np.linalg.norm(r))
            K = self._iteration_system(poses, a, row, scale)
            if not math.isfinite(norm) or not np.isfinite(K).all():
                raise LoadedGlobalFailure('NONFINITE_SCALED_SYSTEM')
            try:
                sv = np.linalg.svd(K, compute_uv=False)
            except np.linalg.LinAlgError as exc:
                raise LoadedGlobalFailure('GLOBAL_SVD_FAILURE') from exc
            ratio = float(sv[-1] / sv[0]) if sv[0] > 0 else 0.0
            if ratio <= 1e-12 or not math.isfinite(ratio):
                raise LoadedGlobalFailure('SINGULAR_GLOBAL_TANGENT', singular_ratio=ratio)
            if norm <= 1e-9:
                return LoadedGlobalState(
                    parent.generation + 1,
                    time,
                    poses,
                    a.trial_histories,
                    _immutable(load),
                    _immutable(distributed),
                    _immutable(a.residual.reshape(-1, 6)),
                    a.responses,
                    norm,
                    iteration,
                    ratio,
                    tuple(halvings),
                )
            if iteration == budget:
                raise LoadedGlobalFailure('GLOBAL_ITERATION_LIMIT')
            delta = np.zeros_like(scale)
            try:
                delta[free] = scale[free] * np.linalg.solve(K, -r)
            except np.linalg.LinAlgError as exc:
                raise LoadedGlobalFailure('GLOBAL_LINEAR_SOLVE_FAILURE') from exc
            if not np.isfinite(delta).all():
                raise LoadedGlobalFailure('NONFINITE_GLOBAL_INCREMENT')
            last_error = None
            for j in range(13):
                fraction = 2.0 ** (-j)
                step = (delta * fraction).reshape(-1, 6)
                if max(np.linalg.norm(v[3:]) for v in step) >= math.pi:
                    continue
                pair = self._increment_poses(poses, step)
                try:
                    trial = evaluate(pair, BowingTrialLocation('line_search', iteration, fraction))
                except LoadedGlobalFailure as exc:
                    if exc.reason not in _RETRY:
                        raise
                    last_error = exc
                    continue
                if np.linalg.norm(self._iteration_residual(pair, trial, row)) < norm:
                    poses, a = pair, trial
                    halvings.append(j)
                    break
            else:
                raise LoadedGlobalFailure('GLOBAL_LINE_SEARCH_EXHAUSTED') from last_error
        raise AssertionError('unreachable')

    def advance(
        self,
        time_s,
        nodal_wrench_N_Nm,
        *,
        distributed_loads_N_m,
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
        distributed = self._distributed(distributed_loads_N_m)
        result = self._solve(
            parent, time, load, distributed, scale, row, max_iterations, local_max_iterations
        )
        self._publish(parent, result)
        return result

    def advance_path(
        self,
        time_s,
        nodal_wrench_N_Nm,
        *,
        distributed_loads_N_m,
        force_scale_N,
        length_scale_m,
        max_iterations=30,
        local_max_iterations=50,
        max_depth=6,
        max_attempts=127,
    ):
        """Interpolate both load fields; publish only the completely successful path."""
        parent = self.state
        time, load, scale, row = self._target(
            time_s,
            nodal_wrench_N_Nm,
            force_scale_N,
            length_scale_m,
            max_iterations,
            local_max_iterations,
        )
        distributed = self._distributed(distributed_loads_N_m)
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
                raise LoadedGlobalPathFailure('PARENT_CHANGED', attempts)
            if len(attempts) >= max_attempts:
                raise LoadedGlobalPathFailure('GLOBAL_PATH_ATTEMPT_LIMIT', attempts)
            t = time if right == 1.0 else parent.time_s + duration * right
            if not state.time_s < t <= time or (right < 1.0 and t >= time):
                raise LoadedGlobalPathFailure('GLOBAL_PATH_TIME_RESOLUTION', attempts)
            f = load if right == 1.0 else (1.0 - right) * parent.nodal_wrench_N_Nm + right * load
            q = (
                distributed
                if right == 1.0
                else (1.0 - right) * parent.distributed_loads_N_m + right * distributed
            )
            if not np.isfinite(f).all() or not np.isfinite(q).all():
                raise LoadedGlobalPathFailure('GLOBAL_PATH_NONFINITE_LOAD', attempts)
            try:
                result = self._solve(
                    state, t, f, q, scale, row, max_iterations, local_max_iterations
                )
            except LoadedGlobalFailure as exc:
                attempts.append(
                    LoadedGlobalAttempt(
                        left,
                        right,
                        depth,
                        t,
                        exc.reason,
                        exc.member_index,
                        exc.local_history,
                        exc.bowing_global_location,
                        exc.rejected_trials,
                    )
                )
                if exc.reason not in _RETRY:
                    raise LoadedGlobalPathFailure(exc.reason, attempts) from exc
                if depth == max_depth:
                    raise LoadedGlobalPathFailure(
                        'GLOBAL_PATH_DEPTH_LIMIT:' + exc.reason, attempts
                    ) from exc
                mid = (left + right) / 2.0
                return visit(mid, right, depth + 1, visit(left, mid, depth + 1, state))
            attempts.append(
                LoadedGlobalAttempt(
                    left, right, depth, t, 'PASS', rejected_trials=result.rejected_trials
                )
            )
            leaves.append(result)
            return result

        final = visit(0.0, 1.0, 0, parent)
        result = LoadedGlobalPathResult(parent, final, tuple(leaves), tuple(attempts))
        self._publish(parent, final)
        return result
