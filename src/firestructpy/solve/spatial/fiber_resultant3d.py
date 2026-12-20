"""Resultant diagnostics for the registered ambient 4 m cantilever fixtures.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class ResultantEvaluation:
    iteration: int
    force_N: tuple[float, ...]
    moment_Nm: tuple[float, ...]
    force_scale_N: float
    work_scale_J: float
    force_error: float
    moment_error: float
    scaled_residual: float
    rho: tuple[float, ...]
    max_rho: float
    operator_norms: tuple[float, float]
    sufficient_budgets: tuple[float | None, float | None]
    self_equilibrium_budgets: tuple[float | None, float | None]
    roundoff_floor: float
    floor_times_norm: tuple[float, float]
    scaled_internal_force: tuple[float, ...]
    scaled_internal_moment: tuple[float, ...]
    force_closure: tuple[float, ...]
    moment_closure: tuple[float, ...]
    finite: bool
    reason: str


def validate_resultant_scope(poses, members, free, length_m):
    """Check the registered reference family, including rotated and shifted instances."""
    node_count = len(poses)
    if length_m != 4.0 or node_count not in (2, 5, 11) or any(i < 6 for i in free):
        raise ValueError("strict resultant requires a registered 4 m rooted cantilever")
    reference = np.array([p.reference_position_m for p in poses])
    direction = (reference[-1] - reference[0]) / length_m
    expected = (
        reference[0] + (length_m * np.arange(node_count) / (node_count - 1))[:, None] * direction
    )
    edges = {(m.i, m.j) for m in members}
    permitted_counts = (3, 5, 7) if node_count == 5 else (5,)
    if (
        np.linalg.norm(direction) != 1.0
        or not np.array_equal(expected, reference)
        or len(members) != node_count - 1
        or edges != {(i, i + 1) for i in range(node_count - 1)}
        or any(len(m.element.rule) not in permitted_counts for m in members)
    ):
        raise ValueError("strict resultant requires a registered 4 m rooted cantilever")


def _budget(limit, norm, internal_error=0.0):
    return (limit - internal_error) / norm if norm and internal_error <= limit else None


def evaluate_resultants(
    poses, loads, internal, residual, rhat, free, scale, floor, iteration, limit
):
    """Evaluate the actual external resultants and the two free residual maps."""
    x = np.array([pose.position_m for pose in poses])
    arms = x - x[0]
    a = arms / scale.length_m
    rho = np.linalg.norm(a, axis=1)
    external = loads.copy()
    reaction = residual.copy()
    reaction[free] = 0.0
    external += reaction
    f6 = external.reshape(-1, 6)
    i6 = internal.reshape(-1, 6)
    force = f6[:, :3].sum(axis=0)
    moment = (np.cross(arms, f6[:, :3]) + f6[:, 3:]).sum(axis=0)
    bf, bm = force / scale.force_N, moment / scale.work_J
    int_f = i6[:, :3].sum(axis=0) / scale.force_N
    int_m = (np.cross(arms, i6[:, :3]) + i6[:, 3:]).sum(axis=0) / scale.work_J
    force_error = float(np.linalg.norm(force) / scale.force_N)
    moment_error = float(np.linalg.norm(moment) / scale.work_J)

    n = len(x)
    identity = np.repeat(np.eye(3)[None, :, :], n, axis=0)
    zeros = np.zeros((n, 3, 3))
    ax, ay, az = a.T
    skew = np.zeros_like(zeros)
    skew[:, 0, 1], skew[:, 0, 2] = -az, ay
    skew[:, 1, 0], skew[:, 1, 2] = az, -ax
    skew[:, 2, 0], skew[:, 2, 1] = -ay, ax
    force_map = np.concatenate((identity, zeros), axis=2).transpose(1, 0, 2).reshape(3, -1)
    moment_map = np.concatenate((skew, identity), axis=2).transpose(1, 0, 2).reshape(3, -1)
    maps = (force_map[:, free], moment_map[:, free])
    finite = (
        math.isfinite(force_error)
        and math.isfinite(moment_error)
        and all(np.isfinite(v).all() for v in (rho, int_f, int_m))
    )
    norms = (
        tuple(float(np.linalg.norm(m, ord=2)) if free.size else 0.0 for m in maps)
        if finite
        else (math.nan, math.nan)
    )
    nominal = tuple(_budget(limit, v) for v in norms) if finite else (None, None)
    with_internal = (
        tuple(
            _budget(limit, v, float(np.linalg.norm(i)))
            for v, i in zip(norms, (int_f, int_m), strict=True)
        )
        if finite
        else (None, None)
    )
    reason = (
        "NONFINITE"
        if not finite
        else "ACCEPTED"
        if force_error <= limit and moment_error <= limit
        else "C02_ONLY"
    )
    return ResultantEvaluation(
        iteration,
        tuple(force),
        tuple(moment),
        scale.force_N,
        scale.work_J,
        force_error,
        moment_error,
        float(np.linalg.norm(rhat)),
        tuple(rho),
        float(np.max(rho)),
        norms,
        nominal,
        with_internal,
        floor,
        tuple(floor * v for v in norms),
        tuple(int_f),
        tuple(int_m),
        tuple(bf - int_f + maps[0] @ rhat),
        tuple(bm - int_m + maps[1] @ rhat),
        finite,
        reason,
    )
