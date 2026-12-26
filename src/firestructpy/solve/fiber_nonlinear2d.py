"""Load-controlled sparse Newton equilibrium with immutable fiber-state commits."""

# Origin: existing FireStructPy K0 implementation (FS#5); relocation only.
# Original mechanical derivation and source records are unchanged.

from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, replace
from math import fsum
from threading import RLock
from types import MappingProxyType

import numpy as np

from .._immutable import _immutable_array
from ..core.errors import IntegrationError, NumericalFailure
from ..core.numbers import validate_bool, validate_dt, validate_integer, validate_real
from ..domain.dof import Dof
from ..domain.structural_domain import Assembled, Domain, MemberInput
from ..sections.fiber2d import FiberSection
from .nonlinear import StructuralEquilibriumError
from .sparse_equilibrium import reduce_tangent, solve_reduced
from .static import MechanismError


@dataclass(frozen=True, slots=True, eq=False)
class FiberMember:
    section: FiberSection
    order: int = 3
    corotational: bool = False
    axial_bubble: bool = False

    def __post_init__(self) -> None:
        if type(self.section) is not FiberSection or type(self.order) is not int:
            raise ValueError("a K0 section and an integer quadrature order are required")
        if not 2 <= self.order <= 8:
            raise ValueError("member quadrature order must be between two and eight")
        validate_bool(self.corotational, "corotational")
        validate_bool(self.axial_bubble, "axial_bubble")
        if self.axial_bubble and (
            not self.corotational or not self.section._supports_group_batch()
        ):
            raise ValueError("axial midpoint requires corotational steel history")


@dataclass(frozen=True, slots=True, eq=False)
class NonlinearState:
    generation: int
    time_s: float
    load_factor: float
    displacement_glb: np.ndarray
    members: Mapping[str, MemberInput]


@dataclass(frozen=True, slots=True, eq=False)
class NonlinearStep:
    state: NonlinearState
    assembled: Assembled
    reaction_glb: np.ndarray
    residual_reduced: np.ndarray
    iterations: int
    backtracks: int


_REJECTED_TRIAL = (ValueError, ArithmeticError, IntegrationError, NumericalFailure)


def _balanced(domain: Domain, displacement, assembled: Assembled) -> bool:
    """Absolute component limits for nodal loads and direct supports in the current plane."""
    force_limit_N = 1e-6
    moment_limit_Nm = 1e-6
    external = assembled.external_force_glb
    residual = assembled.internal_force_glb - external
    fixed = set(domain.dofs.fixed_dofs)
    forces_x, forces_y, moments = [], [], []
    for node, (x, y) in domain.coordinates_glb_m.items():
        indices = [domain.dofs.index(node, d) for d in (Dof.UX, Dof.UY, Dof.RZ)]
        for index, limit in zip(
            indices, (force_limit_N, force_limit_N, moment_limit_Nm), strict=True
        ):
            if index not in fixed and abs(residual[index]) > limit:
                return False
        x += displacement[indices[0]]
        y += displacement[indices[1]]
        fx, fy, mz = (external[i] + (residual[i] if i in fixed else 0.0) for i in indices)
        forces_x.append(fx)
        forces_y.append(fy)
        moments.append(mz + x * fy - y * fx)
    return (
        abs(fsum(forces_x)) <= force_limit_N
        and abs(fsum(forces_y)) <= force_limit_N
        and abs(fsum(moments)) <= moment_limit_Nm
    )


class NonlinearAnalysis:
    """Advance one prescribed load factor and temperature field at a time.

    Supports and reference loads belong to the domain. Each iteration and line
    search uses the same immutable committed station states. A successful call
    publishes one complete generation without automatic time or load subdivision.
    """

    def __init__(self, domain: Domain, members: Mapping[str, FiberMember]) -> None:
        expected = {name for group in domain.groups for name in group.element_ids}
        if set(members) != expected or any(
            type(member) is not FiberMember for member in members.values()
        ):
            raise ValueError("member definitions must match the domain element IDs")
        initial = {}
        layout_shapes = {}
        for group in domain.groups:
            for name in group.element_ids:
                member = members[name]
                section = member.section
                temperatures = [material.reference_temperature_C for material in section.materials]
                fiber_temperatures = np.asarray(temperatures)[section.layout.material_index]
                current = _immutable_array(
                    np.tile(fiber_temperatures, (member.order, 1)), np.float64
                )
                initial[name] = MemberInput(
                    section,
                    tuple(section.initialize_state() for _ in range(member.order)),
                    current,
                    current,
                    member.corotational,
                    member.axial_bubble,
                )
                layout_shapes[name] = current.shape
        lengths = [
            float(np.hypot(*(domain.coordinates_glb_m[second] - domain.coordinates_glb_m[first])))
            for group in domain.groups
            for first, second in group.connectivity
        ]
        if any(length <= 0 or not np.isfinite(length) for length in lengths):
            raise ValueError("members require positive finite reference lengths")
        rotation_scale_per_m = 1.0 / max(lengths)
        if not np.isfinite(rotation_scale_per_m):
            raise ValueError("reference member length is too small to scale rotation")
        scale = np.ones(domain.dofs.n_total)
        for node_id in domain.dofs.node_ids:
            scale[domain.dofs.index(node_id, Dof.RZ)] = rotation_scale_per_m
        self._domain = domain
        self._shapes = MappingProxyType(layout_shapes)
        self._independent = np.array(domain.transformation.independent_dofs, dtype=np.int64)
        self._scale = _immutable_array(scale[self._independent], np.float64)
        self._committed = NonlinearState(
            0,
            0.0,
            0.0,
            _immutable_array(np.zeros(domain.dofs.n_total), np.float64),
            MappingProxyType(initial),
        )
        self._initial = self._committed
        self._lock = RLock()

    @property
    def committed(self) -> NonlinearState:
        return self._committed

    @property
    def domain(self) -> Domain:
        """Return the finalized input topology, constraints and reference loads."""
        return self._domain

    def fork(self) -> "NonlinearAnalysis":
        """Start an independent analysis from the current immutable generation."""
        with self._lock:
            branch = copy(self)
            branch._lock = RLock()
            return branch

    def snapshot(self) -> bytes:
        """Export the committed generation as a versioned, model-bound checkpoint."""
        from .fiber_checkpoint2d import encode_checkpoint

        with self._lock:
            return encode_checkpoint(self._domain, self._initial, self._committed)

    def restore(self, checkpoint: bytes) -> NonlinearState:
        """Restore a compatible committed checkpoint as one atomic publication."""
        from .fiber_checkpoint2d import decode_checkpoint

        with self._lock:
            state = decode_checkpoint(self._domain, self._initial, checkpoint)
            self._committed = state
            return state

    def _publish(self, parent: NonlinearState, state: NonlinearState) -> None:
        with self._lock:
            if self._committed is not parent:
                raise StructuralEquilibriumError("evaluation lost its committed parent")
            self._committed = state

    def advance(
        self,
        load_factor: float,
        temperature_C: Mapping[str, np.ndarray],
        *,
        dt_s: float = 0.0,
        force_rtol: float = 1e-9,
        force_atol: float = 1e-3,
        displacement_rtol: float = 1e-10,
        max_iterations: int = 40,
        max_backtracks: int = 24,
        strict_balance: bool = False,
        refine_once: bool = False,
    ) -> NonlinearStep:
        """Solve from the committed state and atomically publish only at equilibrium."""
        validate_bool(strict_balance, "strict_balance")
        validate_bool(refine_once, "refine_once")
        if strict_balance and (
            len(self._independent) != len(self._domain.dofs.free_dofs)
            or not all(m.corotational for m in self._initial.members.values())
        ):
            raise ValueError("strict balance requires corotational members and direct supports")
        factor = validate_real(load_factor, "load_factor")
        dt_s = validate_dt(dt_s)
        force_rtol = validate_real(force_rtol, "force_rtol")
        force_atol = validate_real(force_atol, "force_atol")
        displacement_rtol = validate_real(displacement_rtol, "displacement_rtol")
        max_iterations = validate_integer(max_iterations, "max_iterations")
        max_backtracks = validate_integer(max_backtracks, "max_backtracks", maximum=52)
        if not (0 < force_rtol < 1 and force_atol > 0 and 0 < displacement_rtol < 1):
            raise ValueError("invalid Newton force or displacement tolerances")
        if max_iterations == 0:
            raise ValueError("max_iterations must be positive")
        if set(temperature_C) != set(self._shapes):
            raise ValueError("temperatures must cover exactly the domain element IDs")
        frozen_temperatures = {}
        for name, shape in self._shapes.items():
            values = temperature_C[name]
            if (
                type(values) is not np.ndarray
                or values.dtype != np.float64
                or values.shape != shape
                or not np.isfinite(values).all()
            ):
                raise ValueError(f"invalid station temperature array for member {name!r}")
            frozen_temperatures[name] = _immutable_array(values, np.float64)

        with self._lock:
            parent = self._committed
            time_s = parent.time_s + dt_s
            if not np.isfinite(time_s) or (dt_s > 0 and time_s <= parent.time_s):
                raise ValueError("positive time increment must advance the finite clock")
            members = {
                name: replace(
                    member,
                    temperature_C=frozen_temperatures[name],
                    temperature_committed_C=member.temperature_C,
                )
                for name, member in parent.members.items()
            }
            step = self._solve(
                parent,
                members,
                time_s=time_s,
                dt_s=dt_s,
                load_factor=factor,
                force_rtol=force_rtol,
                force_atol=force_atol,
                displacement_rtol=displacement_rtol,
                max_iterations=max_iterations,
                max_backtracks=max_backtracks,
                strict_balance=strict_balance,
                refine_once=refine_once,
            )
            self._publish(parent, step.state)
            return step

    def _solve(
        self,
        parent,
        members,
        *,
        time_s,
        dt_s,
        load_factor,
        force_rtol,
        force_atol,
        displacement_rtol,
        max_iterations,
        max_backtracks,
        strict_balance=False,
        refine_once=False,
    ):
        transform = self._domain.transformation
        reduced = parent.displacement_glb[self._independent]

        def norm(values):
            return float(np.max(abs(values), initial=0.0))

        def evaluate(candidate, has_tangent):
            displacement = transform.expand(candidate)
            result = self._domain.evaluate(
                members,
                displacement,
                dt_s=dt_s,
                load_factor=load_factor,
                has_tangent=has_tangent,
            )
            residual = transform.project(result.external_force_glb - result.internal_force_glb)
            measure = norm(residual * self._scale)
            if not np.isfinite(measure):
                raise ArithmeticError("nonfinite projected equilibrium residual")
            return displacement, result, residual, measure

        applied = transform.project(load_factor * self._domain.reference_load_glb)
        force_limit = force_atol + force_rtol * max(1.0, norm(applied * self._scale))
        if not np.isfinite(force_limit):
            raise ArithmeticError("nonfinite Newton force scale")
        backtracks = 0
        for iteration in range(max_iterations + 1):
            displacement, assembled, residual, measure = evaluate(reduced, True)
            if assembled.tangent_glb is None:
                raise ArithmeticError("Newton evaluation omitted its requested tangent")
            tangent = reduce_tangent(assembled.tangent_glb, transform)
            try:
                correction = solve_reduced(tangent, residual, refine_once=refine_once)
            except MechanismError as exc:
                raise StructuralEquilibriumError("unresolved reduced tangent") from exc
            displacement_scale = 1.0 + norm(reduced / self._scale)
            correction_measure = norm(correction / self._scale)
            if not np.isfinite(displacement_scale) or not np.isfinite(correction_measure):
                raise ArithmeticError("nonfinite Newton displacement scale")
            correction_limit = displacement_rtol * displacement_scale
            converged = measure <= force_limit and correction_measure <= correction_limit
            if converged and (
                not strict_balance or _balanced(self._domain, displacement, assembled)
            ):
                committed_members = {}
                for name, member in members.items():
                    stations = assembled.member_responses[name].station_results
                    committed_members[name] = replace(
                        member,
                        committed=tuple(station.trial_state for station in stations),
                        temperature_committed_C=member.temperature_C,
                    )
                state = NonlinearState(
                    parent.generation + 1,
                    time_s,
                    load_factor,
                    _immutable_array(displacement, np.float64),
                    MappingProxyType(committed_members),
                )
                reaction = assembled.internal_force_glb - assembled.external_force_glb
                return NonlinearStep(
                    state,
                    assembled,
                    _immutable_array(reaction, np.float64),
                    _immutable_array(residual, np.float64),
                    iteration,
                    backtracks,
                )
            if iteration == max_iterations:
                if converged and strict_balance:
                    raise StructuralEquilibriumError("absolute planar balance not reached")
                break
            # When the force criterion already holds, still require a small
            # correction. This prevents accepting a large motion near a limit point.
            for backtrack in range(max_backtracks + 1):
                fraction = 2.0 ** (-backtrack)
                candidate = reduced + fraction * correction
                try:
                    _, _, _, next_measure = evaluate(candidate, False)
                except _REJECTED_TRIAL:
                    continue
                if next_measure <= force_limit or next_measure < (1 - 1e-4 * fraction) * measure:
                    reduced = candidate
                    backtracks += backtrack
                    break
            else:
                raise StructuralEquilibriumError("Newton line search exhausted")
        raise StructuralEquilibriumError("Newton iteration limit")


__all__ = [
    'FiberMember',
    'NonlinearState',
    'NonlinearStep',
    'NonlinearAnalysis',
]
