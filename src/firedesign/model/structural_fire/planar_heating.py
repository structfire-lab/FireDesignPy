"""Continue a preloaded planar frame across a bound thermal history."""

from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np

from firestructpy.solve.fiber_nonlinear2d import NonlinearState, NonlinearStep
from firestructpy.solve.fiber_path2d import PathResult, PathTarget, Stepper, StepPolicy
from firestructpy.thermal.binding import ThermalBinding

from ..structural_fire.planar_frame import PlanarTransfer


@dataclass(frozen=True, slots=True)
class PlanarHeating:
    """Only a successful request exposes steps at source knots and the target."""

    path: PathResult
    endpoints: tuple[NonlinearStep, ...]


def _material_target(binding: ThermalBinding, target: PathTarget) -> PathTarget:
    """Preserve exact constants for material trials while retaining raw exchange samples."""
    samples = dict(target.temperature_C)
    # The pinned reader's weighted sum can move even equal inputs by one ULP.
    # Use only exact equality of the actual space-time cell corner values.
    for name, (field, positions, indices) in binding._loaded.items():
        data = field.arrays
        k, upper, _ = field._bracket(data["time_s"], target.time_s)
        temperatures = data["temperature_C"]
        values = samples[name].copy()
        for row, position in enumerate(positions):
            i = j = 0
            if field.mode == "stations":
                i, j, _ = field._bracket(data["s_m"], position)
            reference = temperatures[i, k, indices]
            same = (
                (reference == temperatures[i, upper, indices])
                & (reference == temperatures[j, k, indices])
                & (reference == temperatures[j, upper, indices])
            )
            values[row, same] = reference[same]
        samples[name] = np.frombuffer(values.tobytes(), dtype=values.dtype).reshape(values.shape)
    return replace(target, temperature_C=MappingProxyType(samples))


def advance_heating(
    transfer: PlanarTransfer,
    time_s: float,
    *,
    parent: NonlinearState,
    trials_per_target: int = 512,
    strict_balance: bool = False,
    refine_once: bool = False,
) -> PlanarHeating:
    """Hold the accepted load and publish once, after all thermal targets succeed.

    Failed requests retain trial counts and rejection diagnostics. Brackets
    describe the discarded branch, not the frame's visible generation.
    With refine_once=True each failed finite linear solve may retry its
    residual once using the same LU. The option lasts only for this request.
    """
    policy = StepPolicy(
        max_iterations=30, max_trials=trials_per_target, strict_balance=strict_balance,
        refine_once=refine_once,
    )
    if not 1 <= policy.max_trials <= StepPolicy().max_trials:
        raise ValueError("trial budget must be positive and within the default limit")
    binding = transfer.binding
    analysis = binding.analysis
    with analysis._lock:
        if parent is not analysis.committed or parent.generation < 1:
            raise ValueError("current equilibrated planar parent required")
        targets = binding.heating_targets(time_s)
        branch = analysis.fork()
    stepper = Stepper(branch, policy)
    endpoints = []
    accepted = []
    rejected = []
    trials = 0
    for target in targets:
        endpoint = None

        def observe(_first, fine):
            nonlocal endpoint
            endpoint = fine

        result = stepper.run(_material_target(binding, target), on_accept=observe)
        trials += result.trials
        rejected.extend(result.rejected)
        if result.status != "TARGET_REACHED":
            failed = PathResult(result.status, parent, (), trials, tuple(rejected), result.event)
            return PlanarHeating(failed, ())
        state = branch.committed
        if (
            endpoint is None
            or endpoint.state is not state
            or result.state is not state
            or state.time_s != target.time_s
            or state.load_factor != parent.load_factor
        ):
            raise RuntimeError("inconsistent thermal endpoint")
        binding.verify_state(state)
        accepted.extend(result.accepted)
        endpoints.append(endpoint)

    path = PathResult("TARGET_REACHED", branch.committed, tuple(accepted), trials, tuple(rejected))
    heating = PlanarHeating(path, tuple(endpoints))
    analysis._publish(parent, path.state)
    return heating
