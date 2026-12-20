"""Immutable ambient history path around fixed-parent mixed equilibrium, research only.

Independent transaction contract: docs/FIBER_BOWING_HISTORY_SCOPE.md.
Constitutive law and virtual-work equations are reused, not rederived from external code.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import math
from dataclasses import dataclass

import numpy as np

from ...core.errors import InputError, IntegrationError, NumericalFailure
from ...materials.contracts import MaterialState
from ...sections.fiber3d import SectionState3D
from ..bowing.failure_diagnostics import BowingRejectedTrial
from ..bowing.fiber_bowing_equilibrium3d import (
    BowingEquilibriumFailure,
    BowingNewtonStep,
    FiberBowingEquilibrium,
    solve_fiber_bowing,
)
from ..coupled_elastic_bowing3d import _basic_vector
from ..enriched_section3d import _positive
from ..mixed.fiber_bowing3d import FiberBowingParent, MixedFiberBowing3D, _immutable


@dataclass(frozen=True, slots=True, eq=False)
class FiberBowingPathState:
    owner: 'FiberBowingHistory3D'
    basic_deformation: np.ndarray
    internal_coordinates: np.ndarray
    material_parent: FiberBowingParent
    elapsed_s: float


@dataclass(frozen=True, slots=True)
class BowingPathAttempt:
    start_fraction: float
    end_fraction: float
    reason: str
    history: tuple[BowingNewtonStep, ...]
    rejected_trials: tuple[BowingRejectedTrial, ...] = ()


class BowingResearchScopeError(ValueError):
    """Trial exceeds the existing small-local-strain/slope admission limits."""


class BowingPathFailure(RuntimeError):
    """Unaccepted path; diagnostic attempts only, never a partial material state."""

    def __init__(self, reason, attempts):
        super().__init__(reason)
        self.reason = reason
        self.attempts = tuple(attempts)


@dataclass(frozen=True, slots=True, eq=False)
class FiberBowingPathResult:
    parent: FiberBowingPathState
    trial_state: FiberBowingPathState
    final_leaf: FiberBowingEquilibrium
    attempts: tuple[BowingPathAttempt, ...]


@dataclass(frozen=True, slots=True, eq=False)
class FiberBowingHistory3D:
    """Fixed configuration; the caller, not this object, adopts accepted snapshots."""

    element: MixedFiberBowing3D

    def __post_init__(self):
        if type(self.element) is not MixedFiberBowing3D:
            raise ValueError('mixed fiber bowing research element required')
        if len(self.element.rule) == 5 and self.element.bubbles == 3:
            raise ValueError('underintegrated history discretization')

    def initialize_state(self):
        return FiberBowingPathState(
            self,
            _immutable(np.zeros(7)),
            _immutable(np.zeros(self.element.size - 7)),
            self.element.initialize_state(),
            0.0,
        )

    def _validate_parent(self, parent):
        el = self.element
        if (
            type(parent) is not FiberBowingPathState
            or parent.owner is not self
            or type(parent.material_parent) is not FiberBowingParent
            or parent.material_parent.element is not el
            or type(parent.elapsed_s) is not float
            or not math.isfinite(parent.elapsed_s)
            or parent.elapsed_s < 0
        ):
            raise ValueError('path-specific accepted parent required')
        d, x = parent.basic_deformation, parent.internal_coordinates
        for v, size in ((d, 7), (x, el.size - 7)):
            if (
                type(v) is not np.ndarray
                or v.shape != (size,)
                or v.dtype != np.float64
                or v.flags.writeable
                or not np.isfinite(v).all()
            ):
                raise ValueError('invalid accepted coordinates')
        nb = el.nz - 7
        z = np.r_[d, x[:nb]]
        stations = parent.material_parent.stations
        if type(stations) is not tuple or len(stations) != len(el.rule):
            raise ValueError('invalid accepted stations')
        for j, (s, old) in enumerate(zip(el._stations, stations, strict=True)):
            if (
                type(old) is not SectionState3D
                or old.section is not s
                or type(old.blocks) is not tuple
                or len(old.blocks) != len(s.materials)
            ):
                raise ValueError('invalid accepted station identity')
            y, zz = s.layout.centroid_loc_yz_m.T
            total = np.column_stack((np.ones(len(y)), zz, -y)) @ np.r_[x[nb + j], el.C[j] @ z]
            for m, idx, b in zip(s.materials, s._partitions(), old.blocks, strict=True):
                if (
                    type(b) is not MaterialState
                    or b.schema != m.schema
                    or b.parameter_definition != m.parameter_definition
                    or b.reference_temperature_C != m.reference_temperature_C
                    or not np.array_equal(b.material_point_id, s.layout.source_fiber_id[idx])
                    or not np.all(b.temperature_C == 20.0)
                    or not np.array_equal(b.field('strain_total'), total[idx])
                ):
                    raise ValueError('inconsistent accepted fiber state or coordinates')

    def advance(
        self,
        basic,
        parent,
        *,
        dt_s,
        substeps=1,
        max_bisections=0,
        max_iterations=50,
        recover_trial_strain=False,
    ):
        """Trial a linear basic-deformation path; final-leaf tangent is not path tangent."""
        if type(recover_trial_strain) is not bool:
            raise ValueError('recover_trial_strain must be bool')
        self._validate_parent(parent)
        target = _basic_vector(basic)
        duration = _positive(dt_s, 'dt_s')
        if (
            not math.isfinite(parent.elapsed_s + duration)
            or parent.elapsed_s + duration <= parent.elapsed_s
        ):
            raise ValueError('unrepresentable elapsed time')
        if (
            type(substeps) is not int
            or not 1 <= substeps <= 64
            or type(max_bisections) is not int
            or not 0 <= max_bisections <= 6
            or type(max_iterations) is not int
            or not 0 <= max_iterations <= 50
        ):
            raise ValueError('invalid path budget')
        el = self.element
        if abs(target[0] / el.length_m) > 0.01 or np.max(abs(target[[2, 3, 5, 6]])) > 0.2:
            raise BowingResearchScopeError('outside small-local-strain/slope research scope')
        attempts = []
        origin = parent.basic_deformation

        def leaf(start, end, old, depth):
            d = target if end == 1.0 else origin + end * (target - origin)
            history = ()
            rejected = ()
            retry = True
            cause = None
            try:
                result = solve_fiber_bowing(
                    el,
                    d,
                    old.material_parent,
                    dt_s=duration * (end - start),
                    initial_internal=old.internal_coordinates,
                    max_iterations=max_iterations,
                    **({'recover_trial_strain': True} if recover_trial_strain else {}),
                )
                history = result.history
                rejected = result.rejected_trials
                eigenvalue = result.reduced_bubble_min_eigenvalue
                if el.bubbles and eigenvalue is None:
                    reason = 'BUBBLE_STABILITY_UNAVAILABLE'
                elif el.bubbles and (not math.isfinite(eigenvalue) or eigenvalue <= 0):
                    reason = 'NONPOSITIVE_BUBBLE_HESSIAN'
                else:
                    attempts.append(
                        BowingPathAttempt(start, end, 'ACCEPTED_LEAF', history, rejected)
                    )
                    state = FiberBowingPathState(
                        self,
                        result.basic_deformation,
                        result.internal_coordinates,
                        result.trial_state,
                        parent.elapsed_s + duration * end,
                    )
                    return state, result
            except BowingEquilibriumFailure as error:
                reason, history = error.reason, error.history
                rejected = error.rejected_trials
                if rejected:
                    cause = error
            except InputError as error:
                reason, retry = 'MATERIAL_INPUT:' + error.code, False
                history = getattr(error, 'bowing_local_history', ())
                rejected = getattr(error, 'bowing_rejected_trials', ())
                cause = error
            except (IntegrationError, NumericalFailure) as error:
                reason = 'MATERIAL_NUMERICAL:' + error.code
                history = getattr(error, 'bowing_local_history', ())
                rejected = getattr(error, 'bowing_rejected_trials', ())
                cause = error
            except (np.linalg.LinAlgError, FloatingPointError, OverflowError):
                reason = 'NUMERICAL_EXCEPTION'
            attempts.append(BowingPathAttempt(start, end, reason, history, rejected))
            if not retry or depth == max_bisections:
                error = BowingPathFailure(reason, attempts)
                error.rejected_trials = tuple(t for a in attempts for t in a.rejected_trials)
                raise error from cause
            middle = (start + end) / 2
            mid_state, _ = leaf(start, middle, old, depth + 1)
            return leaf(middle, end, mid_state, depth + 1)

        state = parent
        for index in range(substeps):
            state, final = leaf(index / substeps, (index + 1) / substeps, state, 0)
        return FiberBowingPathResult(parent, state, final, tuple(attempts))
