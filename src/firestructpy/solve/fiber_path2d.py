"""Bounded load and heating continuation using accepted K0 equilibria."""

# Origin: existing FireStructPy K0 implementation (FS#5); relocation only.
# Original mechanical derivation and source records are unchanged.

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np

from .._immutable import _immutable_array
from ..core.errors import IntegrationError, NumericalFailure
from ..core.numbers import validate_bool, validate_integer, validate_real, validate_temperature
from .buckling import tangent_stability
from .fiber_nonlinear2d import NonlinearAnalysis, NonlinearState, NonlinearStep
from .nonlinear import StructuralEquilibriumError
from .sparse_equilibrium import reduce_tangent


@dataclass(frozen=True, slots=True)
class PathTarget:
    phase: str
    time_s: float
    load_factor: float
    temperature_C: Mapping[str, np.ndarray]


@dataclass(frozen=True, slots=True)
class StepPolicy:
    """Limits for one target and the local coarse/fine comparison."""

    error_tolerance: float = 0.002
    maximum_temperature_step_C: float = 50.0
    maximum_fraction: float = 0.25
    minimum_fraction: float = 1.0 / 65536
    event_resolution_C: float = 0.05
    max_trials: int = 512
    max_iterations: int = 40
    require_positive_tangent: bool = True
    strict_balance: bool = False
    refine_once: bool = False

    def __post_init__(self) -> None:
        for key in (
            "error_tolerance",
            "maximum_temperature_step_C",
            "maximum_fraction",
            "minimum_fraction",
            "event_resolution_C",
        ):
            object.__setattr__(self, key, validate_real(getattr(self, key), key))
        for key in ("max_trials", "max_iterations"):
            object.__setattr__(self, key, validate_integer(getattr(self, key), key))
        validate_bool(self.require_positive_tangent, "require_positive_tangent")
        validate_bool(self.strict_balance, "strict_balance")
        validate_bool(self.refine_once, "refine_once")
        if not (
            0 < self.error_tolerance < 1
            and 0 < self.minimum_fraction < self.maximum_fraction <= 1
            and 0 < self.event_resolution_C <= self.maximum_temperature_step_C
            and self.max_trials
            and self.max_iterations
        ):
            raise ValueError("invalid path step policy")


@dataclass(frozen=True, slots=True)
class PathPoint:
    fraction: float
    time_s: float
    load_factor: float
    maximum_temperature_C: float


@dataclass(frozen=True, slots=True)
class AcceptedPoint:
    point: PathPoint
    generation: int
    scaled_endpoint_error: float


@dataclass(frozen=True, slots=True)
class EventRecord:
    """A rejected trial/window bracket relative to the last accepted history."""

    lower: PathPoint
    upper: PathPoint
    reason: str
    detail: str


@dataclass(frozen=True, slots=True, eq=False)
class PathResult:
    status: str
    state: NonlinearState
    accepted: tuple[AcceptedPoint, ...]
    trials: int
    rejected: tuple[EventRecord, ...]
    event: EventRecord | None = None


@dataclass(slots=True)
class _Ledger:
    trials: int = 0
    accepted: list[AcceptedPoint] = field(default_factory=list)
    rejected: list[EventRecord] = field(default_factory=list)


class _Rejected(ArithmeticError):
    def __init__(self, point, reason, detail):
        self.point = point
        self.reason = reason
        super().__init__(detail)


_HISTORY_FIELDS = ("strain_plastic", "strain_creep", "strain_plastic_accumulated")
_REFERENCE_KNOTS_C = (*range(100, 1200, 100), 750, 860)


def _maximum_abs(values):
    return float(np.max(abs(values), initial=0.0))


def _endpoint_error(coarse: NonlinearStep, fine: NonlinearStep, length_m: float) -> float:
    differences = (coarse.state.displacement_glb - fine.state.displacement_glb).reshape(-1, 3)
    error = _maximum_abs(differences * np.array([1 / length_m, 1 / length_m, 1.0]))
    for name, response in coarse.assembled.member_responses.items():
        reference = fine.assembled.member_responses[name]
        for first, second in zip(response.station_results, reference.station_results, strict=True):
            resultant_error = (first.force_basic - second.force_basic) / [1e6, 1e6 * length_m]
            error = max(
                error,
                _maximum_abs(resultant_error),
                _maximum_abs(first.stress_Pa - second.stress_Pa) / 1e8,
            )
            for a, b in zip(first.trial_state.blocks, second.trial_state.blocks, strict=True):
                for descriptor in a.schema.fields:
                    if descriptor.name in _HISTORY_FIELDS:
                        difference = a.field(descriptor.name) - b.field(descriptor.name)
                        error = max(error, _maximum_abs(difference) / 0.01)
    return error


def _windows(previous, target):
    """Split at crossed material-curve knots used by the FS04 reference path."""
    boundaries = {0.0, 1.0}
    for name, start in previous.items():
        end = target[name]
        for knot in _REFERENCE_KNOTS_C:
            crosses = (np.minimum(start, end) < knot) & (knot < np.maximum(start, end))
            boundaries.update((knot - start[crosses]) / (end[crosses] - start[crosses]))
    merged = [0.0]
    for value in sorted(boundaries):
        if value - merged[-1] > 1e-14 and 1.0 - value > 1e-14:
            merged.append(float(value))
    merged.append(1.0)
    return list(zip(merged[:-1], merged[1:], strict=True))


class Stepper:
    """Commit the fine branch only when the complete interval passes its checks.

    Preload changes load at constant time and temperature. Heating advances
    time at constant load. Each target linearly interpolates its fiber temperatures.
    """

    def __init__(self, analysis: NonlinearAnalysis, policy: StepPolicy = StepPolicy()) -> None:
        self.analysis = analysis
        self.policy = policy
        extent = np.ptp(np.stack(tuple(analysis._domain.coordinates_glb_m.values())), axis=0)
        self._length_m = float(np.hypot(*extent))
        if not 0 < self._length_m < np.inf:
            raise ValueError("path error scaling needs a finite nonzero model extent")

    def run(
        self,
        target: PathTarget,
        *,
        on_accept: Callable[[NonlinearStep, NonlinearStep], None] | None = None,
    ) -> PathResult:
        """Advance a target and notify an observer after publishing each fine interval."""
        if on_accept is not None and not callable(on_accept):
            raise TypeError("on_accept must be callable")
        base = self.analysis.fork()
        origin = base.committed
        start_temperatures = {name: member.temperature_C for name, member in origin.members.items()}
        end_temperatures = self._target_temperatures(target, origin, start_temperatures)
        end_time_s = float(target.time_s)
        end_load_factor = float(target.load_factor)
        maximum_change_C = max(
            _maximum_abs(end_temperatures[k] - start_temperatures[k]) for k in start_temperatures
        )
        time_change_s = end_time_s - origin.time_s
        load_change = end_load_factor - origin.load_factor
        if not np.isfinite((maximum_change_C, time_change_s, load_change)).all():
            raise ValueError("target path increment is not finite")
        ledger = _Ledger()

        def inputs(fraction):
            if fraction == 1.0:
                temperatures, time_s, load_factor = end_temperatures, end_time_s, end_load_factor
            else:
                temperatures = {
                    name: value + (end_temperatures[name] - value) * fraction
                    for name, value in start_temperatures.items()
                }
                time_s = origin.time_s + time_change_s * fraction
                load_factor = origin.load_factor + load_change * fraction
            point = PathPoint(
                fraction,
                time_s,
                load_factor,
                max(float(value.max()) for value in temperatures.values()),
            )
            return point, temperatures

        def step(branch, fraction):
            point, temperatures = inputs(fraction)
            if ledger.trials >= self.policy.max_trials:
                raise _Rejected(point, "TRIAL_BUDGET", "trial budget exhausted")
            trial = branch.fork()
            dt_s = point.time_s - trial.committed.time_s
            if target.phase == "heating" and dt_s <= 0:
                raise _Rejected(point, "CLOCK_RESOLUTION", "heating time cannot advance")
            ledger.trials += 1
            try:
                result = trial.advance(
                    point.load_factor,
                    temperatures,
                    dt_s=dt_s,
                    max_iterations=self.policy.max_iterations,
                    strict_balance=self.policy.strict_balance,
                    refine_once=self.policy.refine_once,
                )
                if self.policy.require_positive_tangent:
                    self._require_stable(result, point)
            except _Rejected:
                raise
            except StructuralEquilibriumError as exc:
                raise _Rejected(point, "EQUILIBRIUM", str(exc)) from exc
            except (ValueError, IntegrationError) as exc:
                raise _Rejected(point, "TRIAL_DOMAIN", str(exc)) from exc
            except (ArithmeticError, NumericalFailure, np.linalg.LinAlgError) as exc:
                raise _Rejected(point, "NUMERICAL", str(exc)) from exc
            return trial, result, point

        pending = _windows(start_temperatures, end_temperatures)[::-1]
        while pending:
            lower, upper = pending.pop()
            span = upper - lower
            middle = lower + span / 2
            thermal_span_C = maximum_change_C * span
            can_split = lower < middle < upper and span / 2 >= self.policy.minimum_fraction
            if span > self.policy.maximum_fraction or (
                thermal_span_C > self.policy.maximum_temperature_step_C
            ):
                if can_split:
                    pending.extend(((middle, upper), (lower, middle)))
                    continue
                rejected = _Rejected(inputs(upper)[0], "STEP_LIMIT", "step caps require finer grid")
                return self._event(base, ledger, inputs(lower)[0], rejected)
            try:
                _, coarse, _ = step(base, upper)
                halfway, first, midpoint = step(base, middle)
                endpoint, fine, end = step(halfway, upper)
                error = _endpoint_error(coarse, fine, self._length_m)
                if not np.isfinite(error) or error > self.policy.error_tolerance:
                    raise _Rejected(end, "LOCAL_PATH_DISCREPANCY", f"coarse/fine error {error:.6g}")
            except _Rejected as rejected:
                thermal_resolution = (
                    target.phase == "heating"
                    and (thermal_span_C <= self.policy.event_resolution_C)
                    and maximum_change_C > 0
                )
                if (
                    rejected.reason in {"TRIAL_BUDGET", "CLOCK_RESOLUTION"}
                    or not can_split
                    or thermal_resolution
                ):
                    return self._event(base, ledger, inputs(lower)[0], rejected)
                ledger.rejected.append(
                    EventRecord(inputs(lower)[0], rejected.point, rejected.reason, str(rejected))
                )
                pending.extend(((middle, upper), (lower, middle)))
                continue

            self.analysis._publish(base.committed, fine.state)
            if on_accept is not None:
                on_accept(first, fine)
                if self.analysis.committed is not fine.state:
                    raise StructuralEquilibriumError("step observer changed the committed parent")
            ledger.accepted.extend(
                (
                    AcceptedPoint(midpoint, first.state.generation, error),
                    AcceptedPoint(end, fine.state.generation, error),
                )
            )
            base = endpoint
        return PathResult(
            "TARGET_REACHED",
            base.committed,
            tuple(ledger.accepted),
            ledger.trials,
            tuple(ledger.rejected),
        )

    def _target_temperatures(self, target, origin, previous):
        time_s = validate_real(target.time_s, "time_s")
        factor = validate_real(target.load_factor, "load_factor")
        if set(target.temperature_C) != set(previous):
            raise ValueError("target temperatures must cover exactly the model members")
        current = {}
        for name, old in previous.items():
            values = target.temperature_C[name]
            if type(values) is not np.ndarray or values.dtype != np.float64:
                raise ValueError(f"target temperature array has invalid dtype for {name!r}")
            if values.shape != old.shape:
                raise ValueError(f"target temperature array has invalid shape for {name!r}")
            current[name] = _immutable_array(values, np.float64)
            validate_temperature(current[name].ravel())
        if target.phase == "preload":
            if (
                time_s != origin.time_s
                or factor == origin.load_factor
                or any(not np.array_equal(current[k], previous[k]) for k in previous)
            ):
                raise ValueError("preload changes only the load factor")
        elif target.phase == "heating":
            if time_s <= origin.time_s or factor != origin.load_factor:
                raise ValueError("heating requires advancing time and a constant load factor")
        else:
            raise ValueError("path phase must be 'preload' or 'heating'")
        return current

    def _require_stable(self, result: NonlinearStep, point: PathPoint) -> None:
        transform = self.analysis._domain.transformation
        if not transform.independent_dofs:
            return
        if result.assembled.tangent_glb is None:
            raise ArithmeticError("stable heating requires a tangent")
        tangent = reduce_tangent(result.assembled.tangent_glb, transform)
        size = tangent.shape[0]
        inertia = tangent_stability(
            tangent.to_dense(), tuple(range(size)), self.analysis._scale, tol=1e-12
        )
        if inertia["negative"] or inertia["near_zero"]:
            raise _Rejected(point, "TANGENT_NOT_POSITIVE", str(inertia))

    def _event(self, base, ledger, lower, rejected):
        if self.analysis.committed is not base.committed:
            raise StructuralEquilibriumError("path evaluation lost its committed parent")
        event = EventRecord(lower, rejected.point, rejected.reason, str(rejected))
        status = (
            "PATH_LIMIT"
            if rejected.reason in {"TRIAL_BUDGET", "CLOCK_RESOLUTION", "STEP_LIMIT"}
            else "NUMERICAL_BRACKET"
        )
        return PathResult(
            status,
            base.committed,
            tuple(ledger.accepted),
            ledger.trials,
            tuple((*ledger.rejected, event)),
            event,
        )


__all__ = [
    'PathTarget',
    'StepPolicy',
    'PathPoint',
    'AcceptedPoint',
    'EventRecord',
    'PathResult',
    'Stepper',
]
