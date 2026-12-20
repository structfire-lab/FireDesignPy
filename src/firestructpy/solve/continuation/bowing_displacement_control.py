"""Independent ambient displacement-control research path for loaded bowing.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import math
from dataclasses import dataclass

import numpy as np

from firestructpy.elements.bowing.distributed_work import distributed_bowing_work
from firestructpy.elements.bowing.failure_diagnostics import BowingTrialLocation
from firestructpy.elements.mixed.fiber_bowing3d import _immutable
from ..spatial.bowing_loaded_global3d import LoadedBowingGlobal3D, LoadedGlobalFailure, LoadedGlobalState
from ..spatial.fiber_bowing_global3d import _RETRY


@dataclass(frozen=True, slots=True)
class DisplacementIteration:
    iteration: int
    factor: float
    residual_norm: float
    augmented_ratio: float
    tangent_ratio: float
    displacement_error_m: float
    halvings: int | None


@dataclass(frozen=True, slots=True, eq=False)
class DisplacementResult:
    state: LoadedGlobalState
    factor: float
    history: tuple[DisplacementIteration, ...]


def condensed_member_pattern_column(element, response, density):
    """Fixed-pose distributed-load derivative after native Bowing condensation."""
    local = element._history.element
    work = distributed_bowing_work(
        element.frame,
        *response.poses,
        response.trial_state.internal_coordinates,
        bubbles=local.bubbles,
        stations=len(local.rule),
        start_N_m=density[0],
        end_N_m=density[1],
    )
    g = work.generalized_force
    J = response.assembly.chart_hessian
    s, U = local.coordinate_scale[7:], local.energy_scale_J
    A = J[12:, 12:] * s[:, None] * s[None, :] / U
    return -g[:12] + (J[:12, 12:] * s) @ np.linalg.solve(A, s * g[12:] / U)


def condensed_pattern_column(model, assembly, nodal_pattern, distributed_pattern):
    """Exact fixed-pose factor derivative after local equilibrium condensation."""
    f = model._loads(nodal_pattern)
    q = model._distributed(distributed_pattern)
    result = -f.ravel().copy()
    for member, response, density in zip(model._members, assembly.responses, q, strict=True):
        if not np.any(density):
            continue
        element = member.element
        column = condensed_member_pattern_column(element, response, density)
        ids = np.r_[6 * member.i + np.arange(6), 6 * member.j + np.arange(6)]
        result[ids] += column
    if not np.isfinite(result).all():
        raise LoadedGlobalFailure('NONFINITE_PATTERN_COLUMN')
    return _immutable(result)


def _real(value, name):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.number))
        or not np.isrealobj(value)
        or not math.isfinite(value)
    ):
        raise ValueError(f'invalid {name}')
    return float(value)


class DisplacementControlledBowing3D(LoadedBowingGlobal3D):
    """One free spatial translation, constant plus proportional dead loads.

    Ordinary load control is inherited unchanged. No arc length or stability verdict.
    """

    def _iteration_pattern_column(self, poses, assembly, row, nodal_pattern, distributed_pattern):
        return (row * condensed_pattern_column(self, assembly, nodal_pattern, distributed_pattern))[
            self._free
        ]

    def advance_displacement(
        self,
        time_s,
        *,
        node,
        axis,
        target_m,
        previous_factor,
        constant_nodal,
        nodal_pattern,
        constant_distributed,
        distributed_pattern,
        force_scale_N,
        length_scale_m,
        max_iterations=30,
        local_max_iterations=50,
    ):
        parent = self.state
        if (
            type(node) is not int
            or not 0 <= node < len(parent.poses)
            or node in self._fixed
            or type(axis) is not int
            or not 0 <= axis < 3
            or 6 * node + axis not in self._free
        ):
            raise ValueError('control must be a free spatial translation')
        target = _real(target_m, 'target_m')
        factor = _real(previous_factor, 'previous_factor')
        f0, fp = self._loads(constant_nodal), self._loads(nodal_pattern)
        q0, qp = self._distributed(constant_distributed), self._distributed(distributed_pattern)
        time, _, scale, row = self._target(
            time_s, f0, force_scale_N, length_scale_m, max_iterations, local_max_iterations
        )
        if not np.array_equal(f0 + factor * fp, parent.nodal_wrench_N_Nm) or not np.array_equal(
            q0 + factor * qp, parent.distributed_loads_N_m
        ):
            raise ValueError('previous factor must reproduce parent loads exactly')
        if not np.any(fp) and not np.any(qp):
            raise ValueError('nonzero proportional load required')
        free = self._free
        control = int(np.flatnonzero(free == 6 * node + axis)[0])
        L = scale[6 * node + axis]
        dt = time - parent.time_s
        history, rejected, halvings = [], [], []
        poses = parent.poses

        def evaluate(candidate, lam, location):
            f, q = f0 + lam * fp, q0 + lam * qp
            try:
                if not np.isfinite(f).all() or not np.isfinite(q).all():
                    raise LoadedGlobalFailure('NONFINITE_CONTROL_LOAD')
                a = self._assemble(
                    parent,
                    candidate,
                    f,
                    q,
                    dt,
                    local_max_iterations,
                    rejected=rejected,
                    location=location,
                )
            except LoadedGlobalFailure as exc:
                exc.bowing_global_location = location
                raise
            r = np.r_[
                self._iteration_residual(candidate, a, row),
                (candidate[node].displacement_m[axis] - target) / L,
            ]
            return a, r, f, q

        def ratio(K):
            sv = np.linalg.svd(K, compute_uv=False)
            return float(sv[-1] / sv[0]) if sv[0] > 0.0 else 0.0

        try:
            a, r, f, q = evaluate(poses, factor, BowingTrialLocation('initial', 0, None))
            for iteration in range(max_iterations + 1):
                K = self._iteration_system(poses, a, row, scale)
                p = self._iteration_pattern_column(poses, a, row, fp, qp)
                border = np.zeros((len(free) + 1, len(free) + 1))
                border[:-1, :-1], border[:-1, -1] = K, p
                border[-1, control] = 1.0
                norm = float(np.linalg.norm(r))
                if not math.isfinite(norm) or not np.isfinite(border).all():
                    raise LoadedGlobalFailure('NONFINITE_CONTROL_SYSTEM')
                ar, kr = ratio(border), ratio(K)
                entry = (iteration, factor, norm, ar, kr, float(r[-1] * L))
                if ar <= 1e-12:
                    history.append(DisplacementIteration(*entry, None))
                    raise LoadedGlobalFailure('SINGULAR_CONTROL_TANGENT', singular_ratio=ar)
                if norm <= 1e-9:
                    history.append(DisplacementIteration(*entry, None))
                    state = LoadedGlobalState(
                        parent.generation + 1,
                        time,
                        poses,
                        a.trial_histories,
                        _immutable(f),
                        _immutable(q),
                        _immutable(a.residual.reshape(-1, 6)),
                        a.responses,
                        float(np.linalg.norm(r[:-1])),
                        iteration,
                        kr,
                        tuple(halvings),
                        tuple(rejected),
                    )
                    self._publish(parent, state)
                    return DisplacementResult(state, factor, tuple(history))
                if iteration == max_iterations:
                    history.append(DisplacementIteration(*entry, None))
                    raise LoadedGlobalFailure('CONTROL_ITERATION_LIMIT')
                dx = np.linalg.solve(border, -r)
                if not np.isfinite(dx).all():
                    raise LoadedGlobalFailure('NONFINITE_CONTROL_INCREMENT')
                delta = np.zeros_like(scale)
                delta[free] = scale[free] * dx[:-1]
                last = None
                for j in range(13):
                    fraction = 2.0 ** (-j)
                    step = (fraction * delta).reshape(-1, 6)
                    if max(np.linalg.norm(v[3:]) for v in step) >= math.pi:
                        continue
                    candidate = self._increment_poses(poses, step)
                    lam = factor + fraction * dx[-1]
                    try:
                        trial = evaluate(
                            candidate, lam, BowingTrialLocation('line_search', iteration, fraction)
                        )
                    except LoadedGlobalFailure as exc:
                        if exc.reason not in _RETRY:
                            raise
                        last = exc
                        continue
                    if np.linalg.norm(trial[1]) < norm:
                        poses, factor = candidate, float(lam)
                        a, r, f, q = trial
                        halvings.append(j)
                        history.append(DisplacementIteration(*entry, j))
                        break
                else:
                    history.append(DisplacementIteration(*entry, None))
                    raise LoadedGlobalFailure('CONTROL_LINE_SEARCH_EXHAUSTED') from last
        except (np.linalg.LinAlgError, FloatingPointError, OverflowError) as exc:
            error = LoadedGlobalFailure('CONTROL_NUMERICAL_EXCEPTION')
            error.control_history = tuple(history)
            error.rejected_trials = tuple(rejected)
            raise error from exc
        except LoadedGlobalFailure as exc:
            exc.control_history = tuple(history)
            exc.rejected_trials = tuple(rejected)
            raise
        raise AssertionError('unreachable')
