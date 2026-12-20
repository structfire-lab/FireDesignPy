"""Private ambient path subdivision and retry; the driver owns publication.

Origin: existing FireStructPy FD#77 / D1-2 path at 2f9d291 (2026).
Existing numerical algorithm moved without new mechanical derivation or external source.
The caller retains the lock, public state, failure wrapping and final publication.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import math

import numpy as np


def solve_private_path(
    public,
    time,
    target,
    *,
    attempts,
    leaves,
    declared,
    max_iterations,
    strict_resultant,
    max_depth,
    make_scale,
    state_fingerprint,
    solve_attempt,
    validate_path_step,
    failure_phase,
    failure_reason,
    newton_failure,
    failure_info,
    path_attempt,
):
    """Return a private endpoint; append attempts and leaves even on failure."""

    def solve_interval(parent, end_time, end_load, depth, parent_id):
        attempt_id = len(attempts)
        start_load = parent.loads_N_Nm
        endpoint = tuple(end_load)
        fingerprint = state_fingerprint(parent)
        scale = None
        result = None
        phase = failure_phase.INPUT
        try:
            scale = make_scale(end_load, *declared)
            phase = failure_phase.SOLVE
            result = solve_attempt(
                parent,
                end_time,
                end_load,
                scale,
                max_iterations,
                path=True,
                strict_resultant=strict_resultant,
            )
            phase = failure_phase.PUBLICATION
            validate_path_step(parent, result, end_time, end_load)
        except Exception as exc:
            if phase is failure_phase.SOLVE and isinstance(exc, newton_failure):
                cause = exc
            else:
                reason = {
                    failure_phase.INPUT: failure_reason.INPUT,
                    failure_phase.PUBLICATION: failure_reason.PUBLICATION,
                    failure_phase.SOLVE: failure_reason.UNKNOWN,
                }[phase]
                cause = newton_failure(
                    str(exc),
                    parent,
                    scale,
                    () if result is None else result.iterations,
                    () if result is None else result.trials,
                    failure=failure_info(phase, reason),
                    resultants=() if result is None else result.resultants,
                )
            attempts.append(
                path_attempt(
                    attempt_id,
                    parent_id,
                    depth,
                    parent.time_s,
                    end_time,
                    start_load,
                    endpoint,
                    parent.generation,
                    fingerprint,
                    scale,
                    cause.iterations,
                    cause.trials,
                    cause.failure,
                    str(cause),
                    cause.resultants,
                )
            )
            if not cause.failure.retryable or depth == max_depth:
                if cause is exc:
                    raise
                raise cause from exc
            mid_time = parent.time_s + (end_time - parent.time_s) / 2.0
            start = np.asarray(start_load)
            with np.errstate(over="ignore", invalid="ignore"):
                mid_load = start + (end_load - start) / 2.0
            if not (
                math.isfinite(mid_time)
                and parent.time_s < mid_time < end_time
                and np.isfinite(mid_load).all()
            ):
                raise newton_failure(
                    "invalid subdivision midpoint",
                    parent,
                    scale,
                    cause.iterations,
                    cause.trials,
                    failure=failure_info(
                        failure_phase.SUBDIVISION, failure_reason.INVALID_MIDPOINT
                    ),
                    resultants=cause.resultants,
                ) from exc
            mid_load = np.frombuffer(mid_load.tobytes(), dtype=np.float64)
        else:
            attempts.append(
                path_attempt(
                    attempt_id,
                    parent_id,
                    depth,
                    parent.time_s,
                    end_time,
                    start_load,
                    endpoint,
                    parent.generation,
                    fingerprint,
                    scale,
                    result.iterations,
                    result.trials,
                    None,
                    None,
                    result.resultants,
                )
            )
            leaves.append(result)
            return result.state
        mid = solve_interval(parent, mid_time, mid_load, depth + 1, attempt_id)
        return solve_interval(mid, end_time, end_load, depth + 1, attempt_id)

    return solve_interval(public, time, target, 0, None)
