"""Experimental fixed-support displacement control; separate owner of public K0 states."""

# Origin: existing FireStructPy K0 implementation (FS#5); relocation only.
# Original mechanical derivation and source records are unchanged.

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from threading import Lock
from time import monotonic
from types import MappingProxyType

import numpy as np

from ..core.numbers import validate_dt, validate_real
from ..domain.dof import Dof
from ..domain.structural_domain import Assembled, Domain
from .fiber_nonlinear2d import FiberMember, NonlinearAnalysis, NonlinearState

MAX_DOF = 128
MAX_CORRECTIONS = 20
WALL_LIMIT_S = 30.0
CONDITION_LIMIT = 1e12
FORCE_ATOL = 1e-7
FORCE_RTOL = 1e-12
CONTROL_ATOL_M = 1e-12
CONTROL_RTOL = 1e-10
INCREMENT_FLOOR_M = 1e-6


class DisplacementControlError(RuntimeError):
    """Rejected numerical trial, not a physical collapse classification."""


def frozen(values):
    """Make an independent float64 snapshot backed by immutable bytes."""
    array = np.array(values, dtype=np.float64, copy=True, order="C")
    return np.frombuffer(array.tobytes(), dtype=np.float64).reshape(array.shape)


def finite_array(values, shape, name):
    if (
        type(values) is not np.ndarray
        or values.dtype != np.float64
        or values.shape != shape
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"{name} requires finite float64 array of shape {shape}")
    return values


def check_time(start):
    if monotonic() - start >= WALL_LIMIT_S:
        raise DisplacementControlError("cooperative wall limit")


@dataclass(frozen=True, slots=True, eq=False)
class BorderedTrial:
    """Pure trial response from the supplied coordinates and unchanged parent."""

    internal_reduced: np.ndarray
    tangent_reduced: np.ndarray
    payload: object = None


@dataclass(frozen=True, slots=True, eq=False)
class BorderedStep:
    reduced_displacement: np.ndarray
    load_factor: float
    trial: BorderedTrial
    residual_reduced: np.ndarray
    control_residual_m: float
    corrections: int
    condition_number: float
    force_limits: np.ndarray
    control_limit_m: float


def solve_bordered(
    evaluate: Callable[[np.ndarray, float], BorderedTrial],
    initial_q: np.ndarray,
    initial_factor: float,
    reference_force: np.ndarray,
    control_gradient: np.ndarray,
    target_m: float,
    force_scale: np.ndarray,
    coordinate_scale: np.ndarray,
) -> BorderedStep:
    """Solve one fixed-control increment. Caller supplies a pure parent-bound evaluator."""
    start = monotonic()
    if type(initial_q) is not np.ndarray or initial_q.ndim != 1:
        raise ValueError("initial_q must be one-dimensional")
    n = initial_q.size
    if not 1 <= n <= MAX_DOF:
        raise ValueError("reduced size outside prototype limit")
    q = finite_array(initial_q, (n,), "initial_q").copy()
    p = frozen(finite_array(reference_force, (n,), "reference_force"))
    c = frozen(finite_array(control_gradient, (n,), "control_gradient"))
    scale = frozen(finite_array(force_scale, (n,), "force_scale"))
    dq_scale = frozen(finite_array(coordinate_scale, (n,), "coordinate_scale"))
    if not np.any(p) or not np.any(c) or np.any(scale <= 0) or np.any(dq_scale <= 0):
        raise ValueError("zero load/control projection or nonpositive scale")
    factor = validate_real(initial_factor, "initial_factor")
    target = validate_real(target_m, "target_m")
    parent_control = float(c @ q)
    if not np.isfinite(parent_control):
        raise ValueError("nonfinite parent control")
    u_scale = max(abs(target - parent_control), INCREMENT_FLOOR_M)
    control_limit = CONTROL_ATOL_M + CONTROL_RTOL * max(
        abs(target), abs(parent_control), INCREMENT_FLOOR_M
    )
    rows = np.r_[1 / scale, 1 / u_scale]
    cols = np.r_[dq_scale, 1.0]
    pivot_floor = 64 * np.finfo(np.float64).eps * (n + 1)
    if not np.isfinite(rows).all() or not np.isfinite(cols).all():
        raise ValueError("nonfinite scaling")
    for iteration in range(MAX_CORRECTIONS + 1):
        check_time(start)
        trial = evaluate(frozen(q), factor)
        check_time(start)
        if type(trial) is not BorderedTrial:
            raise ValueError("expected BorderedTrial")
        internal = finite_array(trial.internal_reduced, (n,), "internal_reduced")
        stiffness = finite_array(trial.tangent_reduced, (n, n), "tangent_reduced")
        applied = factor * p
        residual = internal - applied
        g = float(c @ q - target)
        limits = FORCE_ATOL + FORCE_RTOL * np.maximum(
            scale, np.maximum(abs(internal), abs(applied))
        )
        border = np.empty((n + 1, n + 1))
        border[:n, :n] = stiffness
        border[:n, n] = -p
        border[n, :n] = c
        border[n, n] = 0
        scaled = rows[:, None] * border * cols
        rhs = -rows * np.r_[residual, g]
        if not all(np.isfinite(a).all() for a in (limits, residual, scaled, rhs)):
            raise DisplacementControlError("nonfinite bordered equation")
        singular = np.linalg.svd(scaled, compute_uv=False)
        if (
            not np.isfinite(singular).all()
            or singular[0] <= 0
            or singular[-1] <= pivot_floor * singular[0]
        ):
            raise DisplacementControlError("rank-deficient bordered tangent")
        condition = float(singular[0] / singular[-1])
        if condition > CONDITION_LIMIT:
            raise DisplacementControlError("ill-conditioned bordered tangent")
        check_time(start)
        if np.all(abs(residual) <= limits) and abs(g) <= control_limit:
            return BorderedStep(
                frozen(q),
                factor,
                trial,
                frozen(residual),
                g,
                iteration,
                condition,
                frozen(limits),
                control_limit,
            )
        if iteration == MAX_CORRECTIONS:
            break
        correction = np.linalg.solve(scaled, rhs)
        balance = abs(scaled @ correction - rhs)
        bound = pivot_floor * (abs(scaled) @ abs(correction) + abs(rhs))
        if (
            not np.isfinite(correction).all()
            or not np.isfinite(balance).all()
            or not np.isfinite(bound).all()
            or np.any(balance > bound)
        ):
            raise DisplacementControlError("bordered linear residual")
        q += dq_scale * correction[:n]
        factor += float(correction[n])
        if not np.isfinite(q).all() or not np.isfinite(factor):
            raise DisplacementControlError("nonfinite Newton correction")
        check_time(start)
    raise DisplacementControlError("Newton correction limit")


@dataclass(frozen=True, slots=True, eq=False)
class DisplacementControlledStep:
    parent: NonlinearState
    state: NonlinearState
    assembled: Assembled
    reaction_glb: np.ndarray
    target_m: float
    achieved_m: float
    bordered: BorderedStep


class DisplacementControlAnalysis:
    """Independent virgin-state owner; never publishes into NonlinearAnalysis."""

    def __init__(
        self,
        domain: Domain,
        members: Mapping[str, FiberMember],
        control: Mapping[tuple[str, Dof], float],
    ) -> None:
        if type(domain) is not Domain:
            raise ValueError("expected a finalized Domain")
        transform = domain.transformation
        if transform.independent_dofs != domain.dofs.free_dofs or np.any(transform.offset != 0):
            raise ValueError("only homogeneous fixed supports without ties")
        n = len(transform.independent_dofs)
        if not 1 <= n <= MAX_DOF:
            raise ValueError("reduced size outside prototype limit")
        if any(type(m) is not FiberMember or m.corotational for m in members.values()):
            raise ValueError("only fixed-frame K0 fiber members")
        # The public virgin constructor validates member topology and initializes states.
        parent = NonlinearAnalysis(domain, members).committed
        independent = np.array(transform.independent_dofs, dtype=np.int64)
        weights = np.zeros(domain.dofs.n_total)
        for (node, dof), weight in control.items():
            if type(dof) is not Dof or dof not in (Dof.UX, Dof.UY):
                raise ValueError("control must be a physical translation")
            index = domain.dofs.index(node, dof)
            if index not in transform.independent_dofs:
                raise ValueError("control must refer to an independent translation")
            weights[index] = validate_real(weight, "control_weight")
        c = transform.project(weights)
        p = transform.project(domain.reference_load_glb)
        if not np.any(c) or not np.any(p):
            raise ValueError("zero load/control projection")
        lengths = [
            float(np.linalg.norm(domain.coordinates_glb_m[j] - domain.coordinates_glb_m[i]))
            for group in domain.groups
            for i, j in group.connectivity
        ]
        length = max(lengths)
        if not np.isfinite(length) or length <= 0:
            raise ValueError("invalid reference length")
        rotations = np.zeros(domain.dofs.n_total, dtype=bool)
        for node in domain.dofs.node_ids:
            rotations[domain.dofs.index(node, Dof.RZ)] = True
        load = domain.reference_load_glb
        pref = max(
            1.0,
            float(np.max(abs(load[~rotations]), initial=0.0)),
            float(np.max(abs(load[rotations]), initial=0.0)) / length,
        )
        moments = max(1.0, pref * length)
        self._force_scale = frozen(np.where(rotations[independent], moments, pref))
        self._coordinate_per_m = frozen(np.where(rotations[independent], 1 / length, 1.0))
        self._control = frozen(c)
        self._reference = frozen(p)
        self._transform = frozen(transform.matrix.to_dense())
        self._independent = independent
        self._domain = domain
        self._committed = parent
        self._lock = Lock()

    @property
    def committed(self) -> NonlinearState:
        return self._committed

    @property
    def domain(self) -> Domain:
        return self._domain

    def advance_displacement(
        self,
        target_displacement_m: float,
        temperature_C: Mapping[str, np.ndarray],
        *,
        dt_s: float = 0.0,
    ) -> DisplacementControlledStep:
        """Evaluate all trials from one parent and atomically publish only accepted state."""
        target = validate_real(target_displacement_m, "target_displacement_m")
        dt = validate_dt(dt_s)
        with self._lock:
            start = monotonic()
            parent = self._committed
            time = parent.time_s + dt
            if not np.isfinite(time) or (dt > 0 and time <= parent.time_s):
                raise ValueError("positive time increment must advance the finite clock")
            if set(temperature_C) != set(parent.members):
                raise ValueError("temperatures must cover exactly the member IDs")
            members = {}
            for name, member in parent.members.items():
                temp = frozen(
                    finite_array(temperature_C[name], member.temperature_C.shape, "temperature_C")
                )
                if dt == 0 and not np.array_equal(temp, member.temperature_C):
                    raise ValueError("changed temperatures require positive time increment")
                members[name] = replace(
                    member, temperature_C=temp, temperature_committed_C=member.temperature_C
                )
            inputs = MappingProxyType(members)
            transform = self._domain.transformation
            q0 = parent.displacement_glb[self._independent]
            u_scale = max(abs(target - float(self._control @ q0)), INCREMENT_FLOOR_M)

            def evaluate(q, factor):
                displacement = frozen(transform.expand(q))
                assembled = self._domain.evaluate(
                    inputs, displacement, dt_s=dt, load_factor=factor, has_tangent=True
                )
                if assembled.tangent_glb is None:
                    raise DisplacementControlError("missing requested tangent")
                if set(assembled.member_responses) != set(inputs):
                    raise DisplacementControlError("missing member response")
                for name, member in inputs.items():
                    stations = assembled.member_responses[name].station_results
                    if len(stations) != len(member.committed) or any(
                        result.base_state is not base
                        for result, base in zip(stations, member.committed, strict=True)
                    ):
                        raise DisplacementControlError("trial did not retain committed parent")
                stiffness = self._transform.T @ assembled.tangent_glb.to_dense() @ self._transform
                return BorderedTrial(
                    transform.project(assembled.internal_force_glb), stiffness, assembled
                )

            result = solve_bordered(
                evaluate,
                q0,
                parent.load_factor,
                self._reference,
                self._control,
                target,
                self._force_scale,
                self._coordinate_per_m * u_scale,
            )
            assembled = result.trial.payload
            displacement = frozen(transform.expand(result.reduced_displacement))
            reaction = frozen(assembled.internal_force_glb - assembled.external_force_glb)
            if not np.isfinite(displacement).all() or not np.isfinite(reaction).all():
                raise DisplacementControlError("nonfinite accepted displacement or reaction")
            committed_members = {
                name: replace(
                    member,
                    committed=tuple(
                        station.trial_state
                        for station in assembled.member_responses[name].station_results
                    ),
                    temperature_committed_C=member.temperature_C,
                )
                for name, member in inputs.items()
            }
            state = NonlinearState(
                parent.generation + 1,
                time,
                result.load_factor,
                displacement,
                MappingProxyType(committed_members),
            )
            step = DisplacementControlledStep(
                parent,
                state,
                assembled,
                reaction,
                target,
                float(self._control @ result.reduced_displacement),
                result,
            )
            check_time(start)
            self._committed = state
            return step


__all__ = [
    'MAX_DOF',
    'MAX_CORRECTIONS',
    'WALL_LIMIT_S',
    'CONDITION_LIMIT',
    'FORCE_ATOL',
    'FORCE_RTOL',
    'CONTROL_ATOL_M',
    'CONTROL_RTOL',
    'INCREMENT_FLOOR_M',
    'DisplacementControlError',
    'frozen',
    'finite_array',
    'check_time',
    'BorderedTrial',
    'BorderedStep',
    'solve_bordered',
    'DisplacementControlledStep',
    'DisplacementControlAnalysis',
]
