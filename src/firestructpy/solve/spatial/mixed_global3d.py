"""Small ambient research assembly; net mixed loads are included exactly once.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

# Internal algorithm references: docs/MIXED_GLOBAL_RESEARCH_SCOPE.md and
# docs/MIXED_GLOBAL_PATH_SCOPE.md. No third-party solver source adopted.
import math
from dataclasses import dataclass

import numpy as np

from firestructpy.elements.mixed.corotational3d import MixedCorotationalElement3D
from firestructpy.elements.mixed.distributed3d import evaluate_mixed_distributed

from ...elements.fiber_corotational3d import AmbientFiberElement3D
from ...elements.force_based_section3d import ForceBasedFailure
from ...elements.frame3d_reference import NodePose3D


class MixedGlobalFailure(RuntimeError):
    """Numerical failure, never a physical failure verdict."""


def _array(value, shape, name):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
        raise ValueError(f'invalid {name}')
    a = np.asarray(a, dtype=float)
    if not np.isfinite(a).all():
        raise ValueError(f'nonfinite {name}')
    return a


def _positive(x, name):
    if (
        isinstance(x, (bool, np.bool_))
        or not isinstance(x, (int, float, np.number))
        or not np.isrealobj(x)
        or not math.isfinite(x)
        or x <= 0
    ):
        raise ValueError(f'invalid {name}')
    return float(x)


@dataclass(frozen=True, slots=True)
class GlobalPathAttempt:
    start_fraction: float
    end_fraction: float
    depth: int
    time_s: float
    status: str


@dataclass(frozen=True, slots=True, eq=False)
class GlobalPathResult:
    base_state: "ResearchState"
    final_state: "ResearchState"
    accepted_states: tuple
    attempts: tuple[GlobalPathAttempt, ...]


class MixedGlobalPathFailure(MixedGlobalFailure):
    """Diagnostic attempts only; no partial path state is published."""

    def __init__(self, reason, attempts):
        super().__init__(reason)
        self.attempts = tuple(attempts)


@dataclass(frozen=True, slots=True, eq=False)
class ResearchMember:
    i: int
    j: int
    element: object


@dataclass(frozen=True, slots=True, eq=False)
class ResearchState:
    generation: int
    time_s: float
    poses: tuple
    histories: tuple
    _nodal_wrench: bytes
    _distributed: bytes
    _residual: bytes
    responses: tuple
    scaled_residual: float
    iterations: int

    @property
    def nodal_wrench_N_Nm(self):
        return np.frombuffer(self._nodal_wrench, dtype=float).reshape(-1, 6)

    @property
    def distributed_N_m(self):
        return np.frombuffer(self._distributed, dtype=float).reshape(-1, 3)

    @property
    def residual_N_Nm(self):
        """Net residual; fixed-node entries are support reactions."""
        return np.frombuffer(self._residual, dtype=float).reshape(-1, 6)


@dataclass(frozen=True, slots=True, eq=False)
class ResearchAssembly:
    residual: np.ndarray
    tangent: np.ndarray
    responses: tuple
    trial_histories: tuple


class MixedGlobalResearch3D:
    """Isolated dense research solver, full fixed-node supports only, no resume."""

    def __init__(self, nodes_m, members, fixed_nodes):
        raw = np.asarray(nodes_m)
        if raw.ndim != 2 or not 2 <= len(raw) <= 32:
            raise ValueError('2–32 nodes required')
        nodes = _array(raw, (len(raw), 3), 'nodes')
        self._members = tuple(members)
        fixed = tuple(fixed_nodes)
        if (
            not fixed
            or len(set(fixed)) != len(fixed)
            or any(type(i) is not int or not 0 <= i < len(nodes) for i in fixed)
            or len(fixed) == len(nodes)
        ):
            raise ValueError('nonempty proper fixed-node subset required')
        if not self._members or len(self._members) > 64:
            raise ValueError('1–64 members required')
        if any(type(m) is not ResearchMember for m in self._members):
            raise ValueError('exact ResearchMember required')
        if len({id(m.element) for m in self._members}) != len(self._members):
            raise ValueError('unique element owners required')
        poses = tuple(NodePose3D.initial(p) for p in nodes)
        adjacency = [set() for _ in poses]
        for m in self._members:
            if (
                type(m.i) is not int
                or type(m.j) is not int
                or m.i == m.j
                or not 0 <= m.i < len(poses)
                or not 0 <= m.j < len(poses)
                or type(m.element) not in (AmbientFiberElement3D, MixedCorotationalElement3D)
            ):
                raise ValueError('invalid member')
            if (
                poses[m.i].reference_position_m != m.element.frame.origin_m
                or poses[m.j].reference_position_m != m.element.frame.end_m
            ):
                raise ValueError('member frame does not match nodes')
            adjacency[m.i].add(m.j)
            adjacency[m.j].add(m.i)
        reached = set(fixed)
        while True:
            new = reached.union(*(adjacency[i] for i in reached))
            if new == reached:
                break
            reached = new
        if len(reached) != len(poses) or any(not a for a in adjacency):
            raise ValueError('unsupported or isolated component')
        self._fixed = tuple(sorted(fixed))
        self._free = np.array(
            [6 * i + j for i in range(len(poses)) if i not in fixed for j in range(6)], dtype=int
        )
        self._state = ResearchState(
            0,
            0.0,
            poses,
            tuple(m.element.initialize_state() for m in self._members),
            np.zeros((len(poses), 6)).tobytes(),
            np.zeros((len(self._members), 3)).tobytes(),
            np.zeros((len(poses), 6)).tobytes(),
            (),
            0.0,
            0,
        )

    @property
    def state(self):
        return self._state

    def _loads(self, nodal, distributed):
        f = _array(nodal, (len(self.state.poses), 6), 'nodal wrench').copy()
        q = _array(distributed, (len(self._members), 3), 'distributed load').copy()
        for m, value in zip(self._members, q, strict=True):
            if type(m.element) is AmbientFiberElement3D and np.any(value != 0):
                raise ValueError('distributed load on displacement element unsupported')
        return f, q

    def assemble_trial(self, poses, nodal_wrench_N_Nm, distributed_N_m, *, dt_s):
        """Read-only trial using the current committed parent; no publication."""
        parent = self.state
        f, q = self._loads(nodal_wrench_N_Nm, distributed_N_m)
        dt = _positive(dt_s, 'dt_s')
        return self._assemble(parent, tuple(poses), f, q, dt)

    def _assemble(self, parent, poses, f, q, dt):
        if (
            len(poses) != len(parent.poses)
            or any(
                type(p) is not NodePose3D or p.reference_position_m != old.reference_position_m
                for p, old in zip(poses, parent.poses, strict=True)
            )
            or any(poses[i] != parent.poses[i] for i in self._fixed)
        ):
            raise ValueError('invalid trial poses or fixed-node motion')
        residual = -f.ravel().copy()
        tangent = np.zeros((residual.size, residual.size))
        responses, histories = [], []
        for m, old, load in zip(self._members, parent.histories, q, strict=True):
            pair = poses[m.i], poses[m.j]
            if type(m.element) is MixedCorotationalElement3D:
                out = evaluate_mixed_distributed(m.element, *pair, load, old, dt_s=dt)
                local = out.local_response
                wrench = out.residual_N_Nm  # already net of distributed load
            else:
                out = m.element.evaluate(*pair, old, dt_s=dt)
                local = out
                wrench = out.internal_force_N_Nm
            if local.base_state is not old or out.poses != pair:
                raise MixedGlobalFailure('ELEMENT_LINEAGE')
            ids = np.r_[6 * m.i + np.arange(6), 6 * m.j + np.arange(6)]
            residual[ids] += wrench
            tangent[np.ix_(ids, ids)] += out.spatial_tangent
            responses.append(out)
            histories.append(local.trial_state)
        if not np.isfinite(residual).all() or not np.isfinite(tangent).all():
            raise MixedGlobalFailure('NONFINITE_ASSEMBLY')
        return ResearchAssembly(
            np.frombuffer(residual.tobytes(), dtype=float),
            np.frombuffer(tangent.tobytes(), dtype=float).reshape(tangent.shape),
            tuple(responses),
            tuple(histories),
        )

    def advance(
        self,
        time_s,
        nodal_wrench_N_Nm,
        distributed_N_m,
        *,
        force_scale_N,
        length_scale_m,
        max_iterations=30,
    ):
        """Absolute target loads; every Newton trial uses the unchanged parent."""
        parent = self.state
        time, f, q, scale, row = self._target(
            parent,
            time_s,
            nodal_wrench_N_Nm,
            distributed_N_m,
            force_scale_N,
            length_scale_m,
            max_iterations,
        )
        result = self._solve_target(parent, time, f, q, scale, row, max_iterations)
        self._publish(parent, result)
        return result

    def _publish(self, parent, result):
        if self.state is not parent:
            raise MixedGlobalFailure('PARENT_CHANGED')
        self._state = result

    def _target(
        self, parent, time_s, nodal, distributed, force_scale_N, length_scale_m, max_iterations
    ):
        time = _positive(time_s, 'time_s')
        if time <= parent.time_s:
            raise ValueError('strictly increasing time required')
        if type(max_iterations) is not int or not 1 <= max_iterations <= 30:
            raise ValueError('invalid iteration limit')
        f, q = self._loads(nodal, distributed)
        F = _positive(force_scale_N, 'force_scale_N')
        L = _positive(length_scale_m, 'length_scale_m')
        work = F * L
        if not math.isfinite(work) or work <= 0:
            raise ValueError('invalid work scale')
        scale = np.tile([L] * 3 + [1.0] * 3, len(parent.poses))
        row = scale / work
        if not np.isfinite(row).all() or np.any(row <= 0.0):
            raise ValueError('invalid residual scale')
        return time, f, q, scale, row

    def _solve_target(self, parent, time, f, q, scale, row, max_iterations):
        """Solve from an explicit parent, without changing the public state."""
        free = self._free
        poses = parent.poses
        dt = time - parent.time_s
        for iteration in range(max_iterations + 1):
            a = self._assemble(parent, poses, f, q, dt)
            r = (row * a.residual)[free]
            norm = float(np.linalg.norm(r))
            K = (row[:, None] * a.tangent * scale[None, :])[np.ix_(free, free)]
            if not math.isfinite(norm) or not np.isfinite(K).all():
                raise MixedGlobalFailure('NONFINITE_SCALED_SYSTEM')
            sv = np.linalg.svd(K, compute_uv=False)
            if sv[-1] <= 1e-12 * sv[0] or sv[0] == 0:
                raise MixedGlobalFailure('SINGULAR_GLOBAL_TANGENT')
            if norm <= 1e-9:
                return ResearchState(
                    parent.generation + 1,
                    time,
                    poses,
                    a.trial_histories,
                    f.tobytes(),
                    q.tobytes(),
                    a.residual.tobytes(),
                    a.responses,
                    norm,
                    iteration,
                )
            if iteration == max_iterations:
                raise MixedGlobalFailure('GLOBAL_ITERATION_LIMIT')
            delta = np.zeros_like(scale)
            delta[free] = scale[free] * np.linalg.solve(K, -r)
            accepted = False
            for j in range(13):
                step = (delta * 2.0 ** (-j)).reshape(-1, 6)
                if max(np.linalg.norm(v[3:]) for v in step) >= math.pi:
                    continue
                candidate = tuple(
                    p.trial(v[:3], v[3:]) if i not in self._fixed else p
                    for i, (p, v) in enumerate(zip(poses, step, strict=True))
                )
                try:
                    trial = self._assemble(parent, candidate, f, q, dt)
                except ForceBasedFailure as exc:
                    if str(exc) not in ('MIXED_LINE_SEARCH_EXHAUSTED', 'MIXED_ITERATION_LIMIT'):
                        raise
                    continue
                trial_norm = np.linalg.norm((row * trial.residual)[free])
                if trial_norm < norm:
                    poses = candidate
                    accepted = True
                    break
            if not accepted:
                raise MixedGlobalFailure('GLOBAL_LINE_SEARCH_EXHAUSTED')
        raise AssertionError('unreachable')

    def advance_path(
        self,
        time_s,
        nodal_wrench_N_Nm,
        distributed_N_m,
        *,
        force_scale_N,
        length_scale_m,
        max_iterations=30,
        max_depth=8,
        max_attempts=511,
    ):
        """Bisect absolute dead-load targets; publish exactly once on full success."""
        parent = self.state
        time, f, q, scale, row = self._target(
            parent,
            time_s,
            nodal_wrench_N_Nm,
            distributed_N_m,
            force_scale_N,
            length_scale_m,
            max_iterations,
        )
        if (
            type(max_depth) is not int
            or not 0 <= max_depth <= 8
            or type(max_attempts) is not int
            or not 1 <= max_attempts <= 511
        ):
            raise ValueError('invalid global path policy')
        start_f, start_q = parent.nodal_wrench_N_Nm, parent.distributed_N_m
        duration = time - parent.time_s
        attempts, leaves = [], []
        retry_global = {'GLOBAL_ITERATION_LIMIT', 'GLOBAL_LINE_SEARCH_EXHAUSTED'}
        retry_local = {'MIXED_ITERATION_LIMIT', 'MIXED_LINE_SEARCH_EXHAUSTED'}

        def visit(left, right, depth, state):
            if self.state is not parent:
                raise MixedGlobalPathFailure('PARENT_CHANGED', attempts)
            if len(attempts) >= max_attempts:
                raise MixedGlobalPathFailure('GLOBAL_PATH_ATTEMPT_LIMIT', attempts)
            t = time if right == 1.0 else parent.time_s + duration * right
            if not state.time_s < t <= time or (right < 1.0 and t >= time):
                raise MixedGlobalPathFailure('GLOBAL_PATH_TIME_RESOLUTION', attempts)
            ff = f if right == 1.0 else (1.0 - right) * start_f + right * f
            qq = q if right == 1.0 else (1.0 - right) * start_q + right * q
            if not np.isfinite(ff).all() or not np.isfinite(qq).all():
                raise MixedGlobalPathFailure('GLOBAL_PATH_NONFINITE_LOAD', attempts)
            try:
                result = self._solve_target(state, t, ff, qq, scale, row, max_iterations)
            except (MixedGlobalFailure, ForceBasedFailure) as exc:
                reason = str(exc)
                attempts.append(GlobalPathAttempt(left, right, depth, t, reason))
                retry = retry_local if isinstance(exc, ForceBasedFailure) else retry_global
                if reason not in retry:
                    raise MixedGlobalPathFailure(reason, attempts) from exc
                if depth == max_depth:
                    raise MixedGlobalPathFailure(
                        'GLOBAL_PATH_DEPTH_LIMIT: ' + reason, attempts
                    ) from exc
                mid = (left + right) / 2.0
                middle = visit(left, mid, depth + 1, state)
                return visit(mid, right, depth + 1, middle)
            attempts.append(GlobalPathAttempt(left, right, depth, t, 'PASS'))
            leaves.append(result)
            return result

        final = visit(0.0, 1.0, 0, parent)
        result = GlobalPathResult(parent, final, tuple(leaves), tuple(attempts))
        self._publish(parent, final)
        return result
