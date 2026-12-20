"""FD#65 fixed-support spatial Newton candidate, dead translational forces only.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from firestructpy.elements.corotational3d import response, strain_energy_J
from firestructpy.elements.frame3d_reference import NodePose3D

from .frame3d_reference import assemble_reference

_EQUILIBRIUM_RTOL = 1e-9
_COORDINATE_ROUNDOFF_FACTOR = 2.0
_ARMIJO_SLOPE_FRACTION = 1e-4
_POTENTIAL_ROUNDOFF_FACTOR = 64.0


@dataclass(frozen=True)
class NewtonResult:
    poses: tuple
    residual_N_Nm: np.ndarray
    iterations: int
    scaled_residual_history: tuple
    pivot_ratio_history: tuple
    scaled_backward_error_history: tuple
    scaled_roundoff_floor: float
    scaled_residual_tolerance: float
    converged_at_roundoff_floor: bool
    acceptance_history: tuple[str, ...]


def assemble_spatial(poses, members, frames):
    n = 6 * len(poses)
    r = np.zeros(n)
    rows, cols, values = [], [], []
    for m, frame in zip(members, frames, strict=True):
        e = response(frame, m.section, poses[m.i], poses[m.j])
        ids = np.r_[6 * m.i + np.arange(6), 6 * m.j + np.arange(6)]
        r[ids] += e.internal_force_N_Nm
        rows.extend(np.repeat(ids, 12))
        cols.extend(np.tile(ids, 12))
        values.extend(e.spatial_tangent.ravel())
    return r, coo_matrix((values, (rows, cols)), shape=(n, n)).tocsr()


def _factor_scaled(kff):
    """Numerical resolution guard; not a physical stability criterion."""
    if kff.shape[0] == 0 or not np.isfinite(kff.data).all():
        raise ValueError("invalid reduced tangent")
    magnitude = float(np.max(np.abs(kff.data), initial=0.0))
    if magnitude == 0.0:
        raise ValueError("zero reduced tangent; no physical verdict")
    try:
        lu = splu(kff)
    except RuntimeError as exc:
        raise ValueError("singular spatial tangent; no physical verdict") from exc
    pivot = np.abs(lu.U.diagonal())
    # A working-precision pivot guard, not a rank proof or condition estimator.
    # Scale by the matrix and U magnitude to account for elimination growth.
    scale = max(magnitude, float(np.max(np.abs(lu.U.data), initial=0.0)))
    if not np.isfinite(pivot).all() or not math.isfinite(scale):
        raise ValueError("nonfinite tangent factorization")
    if pivot.min() <= np.finfo(float).eps * kff.shape[0] * scale:
        raise ValueError("unresolved spatial tangent pivot; no physical verdict")
    return lu, float(pivot.min() / pivot.max())


def _scaled_roundoff_floor(kff, displacements_m, free, length_scale_m, members, frames):
    """Propagate incident-member resolution in the work-conjugate system."""
    translation_scales = np.zeros(len(displacements_m))
    for member, frame in zip(members, frames, strict=True):
        relative_displacement = displacements_m[member.j] - displacements_m[member.i]
        scale = (frame.length_m + math.hypot(*relative_displacement)) / length_scale_m
        translation_scales[member.i] = max(translation_scales[member.i], scale)
        translation_scales[member.j] = max(translation_scales[member.j], scale)
    coordinate_scale = np.where(free % 6 < 3, translation_scales[free // 6], 1.0)
    return float(
        _COORDINATE_ROUNDOFF_FACTOR
        * np.finfo(float).eps
        * np.linalg.norm(abs(kff) @ coordinate_scale)
    )


def _member_energies_J(poses, members, frames):
    return tuple(
        strain_energy_J(frame, member.section, poses[member.i], poses[member.j])
        for member, frame in zip(members, frames, strict=True)
    )


def solve_dead_forces(
    nodes_m, members, loads, fixed_dofs, *, force_scale_N, length_scale_m, max_iterations=30
):
    """One load target, no follower loads/couples, no release or collapse verdict.

    Residual convergence uses the D1 relative equilibrium envelope of 1e-9
    with a reported working-precision floor. Armijo backtracking uses total
    potential energy, with a nonincreasing scaled residual test at its
    working-precision limit. Report each accepted step's criterion, scaled
    LU pivot ratios and backward errors.
    A pivot guard rejects unresolved systems, including zero-residual mechanisms.
    Only full rotational fixity or fully free rotations are supported at a node.
    Translation components may be fixed independently. A declared force scale
    cannot loosen equilibrium relative to the actual nonzero applied-force norm.
    Failure leaves the caller's initial input unchanged; no regularization.
    """
    members = tuple(members)
    nodes = tuple(nodes_m)
    _, frames = assemble_reference(nodes, members)
    poses = tuple(NodePose3D.initial(p) for p in nodes)
    f = np.asarray(loads, dtype=float)
    n = len(poses) * 6
    if f.shape != (n,) or not np.isfinite(f).all() or np.any(f.reshape(-1, 6)[:, 3:]):
        raise ValueError("finite dead translational forces only")
    if not all(math.isfinite(x) and x > 0 for x in (force_scale_N, length_scale_m)):
        raise ValueError("positive declared force and length scales required")
    if type(max_iterations) is not int or max_iterations < 1:
        raise ValueError("positive iteration limit required")
    fixed = tuple(fixed_dofs)
    if any(type(i) is not int or not 0 <= i < n for i in fixed) or len(set(fixed)) != len(fixed):
        raise ValueError("invalid fixed DOF")
    fixed_set = set(fixed)
    for i in range(len(poses)):
        rotational = sum(6 * i + j in fixed_set for j in (3, 4, 5))
        if rotational not in (0, 3):
            raise ValueError("partial finite-rotation fixity unsupported")
    free = np.setdiff1d(np.arange(n), fixed)
    applied_norm = math.hypot(*f)
    if not math.isfinite(applied_norm):
        raise ValueError("nonfinite applied-force norm")
    effective_force = min(force_scale_N, applied_norm) if applied_norm > 0.0 else force_scale_N
    dq = np.tile([length_scale_m] * 3 + [1.0] * 3, len(poses))
    work = effective_force * length_scale_m
    if not math.isfinite(work) or work <= 0:
        raise ValueError("invalid work scale")
    row = dq / work
    if not np.isfinite(row).all() or np.any(row <= 0.0):
        raise ValueError("invalid work-conjugate row scaling")
    history, pivots, backward_errors = [], [], []
    acceptance_history = []
    forces_N = f.reshape(-1, 6)[:, :3]
    for iteration in range(max_iterations + 1):
        internal, k = assemble_spatial(poses, members, frames)
        r = internal - f
        error = float(np.linalg.norm((r * row)[free]))
        if not math.isfinite(error):
            raise ValueError("nonfinite residual")
        history.append(error)
        displacements_m = np.array([pose.displacement_m for pose in poses])
        roundoff_floor = 0.0
        if free.size:
            kff = k[free][:, free].multiply(row[free, None]).multiply(dq[None, free]).tocsc()
            lu, pivot_ratio = _factor_scaled(kff)
            pivots.append(pivot_ratio)
            roundoff_floor = _scaled_roundoff_floor(
                kff,
                displacements_m,
                free,
                length_scale_m,
                members,
                frames,
            )
            if not math.isfinite(roundoff_floor):
                raise ValueError("nonfinite equilibrium roundoff floor")
        # Equilibrium alone does not establish an admissible nonsingular solve.
        tolerance = max(_EQUILIBRIUM_RTOL, roundoff_floor)
        if error <= tolerance:
            return NewtonResult(
                poses,
                r,
                iteration,
                tuple(history),
                tuple(pivots),
                tuple(backward_errors),
                roundoff_floor,
                tolerance,
                error > _EQUILIBRIUM_RTOL,
                tuple(acceptance_history),
            )
        if iteration == max_iterations:
            break
        rhs = -(row * r)[free]
        step = lu.solve(rhs)
        residual = kff @ step - rhs
        denominator = float(np.max(np.asarray(abs(kff).sum(axis=1)))) * np.linalg.norm(
            step, ord=np.inf
        ) + np.linalg.norm(rhs, ord=np.inf)
        if not math.isfinite(denominator) or denominator <= 0.0:
            raise ValueError("invalid linear backward error denominator")
        backward = float(np.linalg.norm(residual, ord=np.inf) / denominator)
        if not math.isfinite(backward):
            raise ValueError("nonfinite linear backward error")
        backward_errors.append(backward)
        delta = np.zeros(n)
        delta[free] = dq[free] * step
        if not np.isfinite(delta).all():
            raise ValueError("nonfinite Newton increment")
        slope_J = float(r @ delta)
        if not math.isfinite(slope_J) or slope_J >= 0.0:
            raise ValueError("Newton direction does not descend in potential; no physical verdict")
        energies_J = _member_energies_J(poses, members, frames)
        if not all(map(math.isfinite, energies_J)):
            raise ValueError("nonfinite Newton parent energy")
        resolution_factor = _POTENTIAL_ROUNDOFF_FACTOR * np.finfo(float).eps
        energy_resolution_J = math.fsum(
            resolution_factor * abs(energy_J) for energy_J in energies_J
        ) + math.fsum(np.abs((resolution_factor * forces_N) * displacements_m).flat)
        if not math.isfinite(energy_resolution_J):
            raise ValueError("nonfinite Newton potential resolution")

        for cut in range(16):
            alpha = 0.5**cut
            steps = (alpha * delta).reshape(-1, 6)
            predicted_decrease_J = -alpha * slope_J
            try:
                trial = tuple(p.trial(s[:3], s[3:]) for p, s in zip(poses, steps, strict=True))
                if predicted_decrease_J <= energy_resolution_J:
                    trial_internal, _ = assemble_spatial(trial, members, frames)
                    trial_error = np.linalg.norm(((trial_internal - f) * row)[free])
                    if not math.isfinite(trial_error) or trial_error > error:
                        continue
                    criterion = "scaled_residual"
                else:
                    trial_energies_J = _member_energies_J(trial, members, frames)
                    if not all(map(math.isfinite, trial_energies_J)):
                        continue
                    trial_displacements_m = np.array([pose.displacement_m for pose in trial])
                    external_work_J = math.fsum(
                        (forces_N * (trial_displacements_m - displacements_m)).flat
                    )
                    # Difference member energies before summing to reduce cancellation.
                    potential_change_J = math.fsum(
                        [new - old for new, old in zip(trial_energies_J, energies_J, strict=True)]
                        + [-external_work_J]
                    )
                    if (
                        not math.isfinite(potential_change_J)
                        or potential_change_J > -_ARMIJO_SLOPE_FRACTION * predicted_decrease_J
                    ):
                        continue
                    criterion = "armijo"
            except (OverflowError, ValueError):
                continue
            poses = trial
            acceptance_history.append(criterion)
            break
        else:
            raise ValueError("Newton trial rejected by line search; no physical verdict")
    raise ValueError("Newton iteration limit; no physical verdict")
