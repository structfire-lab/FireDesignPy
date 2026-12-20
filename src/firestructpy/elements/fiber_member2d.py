"""Euler–Bernoulli fiber integration in fixed and corotating 2D frames."""

# Origin: existing FireStructPy K0 implementation (FS#5); relocation only.
# Original mechanical derivation and source records are unchanged.
from dataclasses import dataclass
from functools import lru_cache
from math import atan2, pi
from typing import TYPE_CHECKING

import numpy as np

from .._immutable import _immutable_array
from ..sections.fiber2d import FiberSection, SectionResult, SectionState
from ..thermoelastic import strain_matrix
from .axial_bubble2d import AxialMode, BubbleTrial, axial_gradient, evaluate_mode, solve_mode

if TYPE_CHECKING:
    from ..domain.structural_domain import MemberInput


_CHORD_GRADIENT = _immutable_array([[-1, 0, 0, 1, 0, 0], [0, -1, 0, 0, 1, 0]], np.float64)
_BASIC_COLUMNS = [3, 2, 5]


@dataclass(frozen=True, slots=True, eq=False)
class FiberMemberResponse:
    """Element-end forces and tangent in global (UX, UY, RZ) order per node."""

    force_glb: np.ndarray
    tangent_glb: np.ndarray | None
    station_results: tuple[SectionResult, ...]
    axial_mode: AxialMode | None = None


LinearFiberResponse = FiberMemberResponse


@lru_cache(maxsize=7)
def _stations(order: int) -> tuple[tuple[float, float], ...]:
    points, weights = np.polynomial.legendre.leggauss(order)
    return tuple(zip((points + 1.0) / 2.0, weights / 2.0, strict=True))


@lru_cache(maxsize=512)
def _reference_geometry(dx_m: float, dy_m: float, order: int, corotational: bool):
    reference = _immutable_array([dx_m, dy_m], np.float64)
    length_m = float(np.hypot(*reference))
    if not np.isfinite(length_m) or length_m <= 0.0:
        raise ValueError("member length must be positive and finite")
    matrices, weights = [], []
    for ratio, weight in _stations(order):
        interpolation = strain_matrix(length_m, ratio)
        matrices.append(interpolation[:, _BASIC_COLUMNS] if corotational else interpolation)
        weights.append(length_m * weight)
    transform = None
    if not corotational:
        cosine, sine = reference / length_m
        rotation = np.array([[cosine, sine, 0.0], [-sine, cosine, 0.0], [0.0, 0.0, 1.0]])
        transform = _immutable_array(np.kron(np.eye(2), rotation), np.float64)
    return reference, length_m, _immutable_array(matrices, np.float64), tuple(weights), transform


def _corotating_frame(reference, reference_length_m, displacement, has_tangent):
    gradient = _CHORD_GRADIENT
    chord_change = gradient @ displacement
    chord = reference + chord_change
    length_m = float(np.hypot(*chord))
    if not np.isfinite(length_m) or length_m <= 1e-8 * reference_length_m:
        raise ValueError("collapsed corotational chord")
    axial = chord / length_m
    transverse = np.array([-axial[1], axial[0]])
    original = reference / reference_length_m
    angle_rad = atan2(original[0] * axial[1] - original[1] * axial[0], original @ axial)
    if abs(angle_rad) >= pi - 1e-8:
        raise ValueError("corotational chord angle at branch cut")

    # Rationalized length difference preserves small extensions of long members.
    extension_m = (2 * (reference @ chord_change) + chord_change @ chord_change) / (
        length_m + reference_length_m
    )
    deformation = np.array([extension_m, displacement[2] - angle_rad, displacement[5] - angle_rad])
    if np.max(abs(deformation[1:])) > 0.35:
        raise ValueError("local rotation outside the corotational research domain")
    axial_gradient = axial @ gradient
    transverse_gradient = transverse @ gradient
    jacobian = np.vstack(
        (axial_gradient, -transverse_gradient / length_m, -transverse_gradient / length_m)
    )
    jacobian[1, 2] += 1.0
    jacobian[2, 5] += 1.0
    hessians = None
    if has_tangent:
        length_hessian = np.outer(transverse_gradient, transverse_gradient) / length_m
        end_rotation_hessian = (
            np.outer(axial_gradient, transverse_gradient)
            + np.outer(transverse_gradient, axial_gradient)
        ) / length_m**2
        hessians = length_hessian, end_rotation_hessian
    return deformation, jacobian, hessians


def evaluate_linear_fiber(
    coordinates_glb_m: np.ndarray,
    displacement_glb: np.ndarray,
    section: FiberSection,
    committed: tuple[SectionState, SectionState],
    temperature_C: np.ndarray,
    temperature_committed_C: np.ndarray,
    *,
    dt_s: float,
) -> LinearFiberResponse:
    """Evaluate the K0-4 fixed-frame member at two Gauss stations."""
    if len(committed) != 2:
        raise ValueError("the linear benchmark requires two station states")
    return evaluate_fiber_member(
        coordinates_glb_m,
        displacement_glb,
        section,
        committed,
        temperature_C,
        temperature_committed_C,
        dt_s=dt_s,
    )


def evaluate_fiber_member(
    coordinates_glb_m: np.ndarray,
    displacement_glb: np.ndarray,
    section: FiberSection,
    committed: tuple[SectionState, ...],
    temperature_C: np.ndarray,
    temperature_committed_C: np.ndarray,
    *,
    dt_s: float,
    corotational: bool = False,
    axial_bubble: bool = False,
    has_tangent: bool = True,
) -> FiberMemberResponse:
    """Evaluate a member at 2–8 Gauss stations without publishing state.

    Temperatures have one row per station and columns in the section layout order.
    Corotation includes the force-weighted second derivatives of the basic map.
    """
    trial = _member_trial(
        coordinates_glb_m,
        displacement_glb,
        section,
        committed,
        temperature_C,
        temperature_committed_C,
        corotational,
        has_tangent,
    )
    if type(axial_bubble) is not bool:
        raise TypeError("axial_bubble must be bool")
    if axial_bubble:
        if not corotational or not section._supports_group_batch():
            raise ValueError("axial midpoint requires corotational steel history")
        ratios = tuple(r for r, _ in _stations(len(committed)))
        gradient = axial_gradient(trial.length_m, ratios)

        def stations(strain):
            return section.evaluate_stations(
                strain,
                temperature_C,
                committed,
                temperature_committed_C,
                dt_s=dt_s,
                has_tangent=True,
            )

        def probe(x, iteration):
            return evaluate_mode(
                x, iteration, trial.strain, gradient, trial.matrices, trial.weights, stations
            )

        bubble = solve_mode(probe)
        return _integrate_member(trial, bubble.stations, has_tangent, bubble)
    station_results = section.evaluate_stations(
        trial.strain,
        temperature_C,
        committed,
        temperature_committed_C,
        dt_s=dt_s,
        has_tangent=has_tangent,
    )
    return _integrate_member(trial, station_results, has_tangent)


@dataclass(frozen=True, slots=True, eq=False)
class _MemberTrial:
    length_m: float
    matrices: np.ndarray
    weights: tuple[float, ...]
    jacobian: np.ndarray
    hessians: tuple[np.ndarray, np.ndarray] | None
    strain: np.ndarray


def _member_trial(
    coordinates_glb_m,
    displacement_glb,
    section,
    committed,
    temperature_C,
    temperature_committed_C,
    corotational,
    has_tangent,
):
    if type(section) is not FiberSection:
        raise ValueError("section must be a K0 FiberSection")
    if type(corotational) is not bool or type(has_tangent) is not bool:
        raise ValueError("member evaluation flags must be bool")
    order = len(committed)
    if not 2 <= order <= 8:
        raise ValueError("each member requires between two and eight station states")
    section_shape = (order, len(section.layout.fiber_id))
    for name, array, shape in (
        ("coordinates_glb_m", coordinates_glb_m, (2, 2)),
        ("displacement_glb", displacement_glb, (6,)),
        ("temperature_C", temperature_C, section_shape),
        ("temperature_committed_C", temperature_committed_C, section_shape),
    ):
        if (
            not isinstance(array, np.ndarray)
            or array.dtype != np.float64
            or array.shape != shape
            or not np.isfinite(array).all()
        ):
            raise ValueError(f"{name} must be a finite float64 array with shape {shape}")
    dx_m, dy_m = coordinates_glb_m[1] - coordinates_glb_m[0]
    reference, length_m, matrices, weights, jacobian = _reference_geometry(
        float(dx_m),
        float(dy_m),
        order,
        corotational,
    )
    hessians = None
    if corotational:
        deformation, jacobian, hessians = _corotating_frame(
            reference,
            length_m,
            displacement_glb,
            has_tangent,
        )
    else:
        deformation = jacobian @ displacement_glb
    return _MemberTrial(length_m, matrices, weights, jacobian, hessians, matrices @ deformation)


def evaluate_fiber_group(
    coordinates: np.ndarray,
    displacement: np.ndarray,
    members: tuple["MemberInput", ...],
    *,
    dt_s: float,
    has_tangent: bool,
) -> tuple[FiberMemberResponse, ...]:
    """Evaluate a group sharing a built-in steel-history section in one station batch."""
    if any(m.axial_bubble for m in members):
        raise ValueError("axial midpoint requires individual member evaluation")
    section = members[0].section
    if not section._supports_group_batch() or any(m.section is not section for m in members):
        raise ValueError("fiber group must share one steel-history section")
    trials = tuple(
        _member_trial(
            coords,
            u,
            section,
            m.committed,
            m.temperature_C,
            m.temperature_committed_C,
            m.corotational,
            has_tangent,
        )
        for coords, u, m in zip(coordinates, displacement, members, strict=True)
    )
    stations = section.evaluate_stations(
        np.concatenate(tuple(trial.strain for trial in trials)),
        np.concatenate(tuple(member.temperature_C for member in members)),
        tuple(state for member in members for state in member.committed),
        np.concatenate(tuple(member.temperature_committed_C for member in members)),
        dt_s=dt_s,
        has_tangent=has_tangent,
    )
    responses = []
    offset = 0
    for trial in trials:
        stop = offset + len(trial.weights)
        responses.append(_integrate_member(trial, stations[offset:stop], has_tangent))
        offset = stop
    return tuple(responses)


def _integrate_member(
    trial: _MemberTrial, station_results, has_tangent, bubble: BubbleTrial | None = None
) -> FiberMemberResponse:
    jacobian = trial.jacobian
    size = jacobian.shape[0]
    force = np.zeros(size)
    tangent = np.zeros((size, size)) if has_tangent else None
    for interpolation, weight_m, response in zip(
        trial.matrices, trial.weights, station_results, strict=True
    ):
        force += weight_m * (interpolation.T @ response.force_basic)
        if tangent is not None:
            station_tangent = response.tangent_basic
            if station_tangent is None:
                raise ArithmeticError("station omitted its requested tangent")
            tangent += weight_m * (interpolation.T @ station_tangent @ interpolation)
    force_glb = jacobian.T @ force
    tangent_glb = None
    if tangent is not None:
        if bubble is not None:
            # Linearize only at the equilibrated internal displacement.
            tangent -= np.outer(bubble.coupling_qb, bubble.coupling_bq) / bubble.mode.stiffness_N_m
        tangent_glb = jacobian.T @ tangent @ jacobian
        if trial.hessians is not None:
            length_hessian, rotation_hessian = trial.hessians
            tangent_glb += force[0] * length_hessian + (force[1] + force[2]) * rotation_hessian
        if not np.isfinite(tangent_glb).all():
            raise ArithmeticError("nonfinite member tangent")
        tangent_glb = _immutable_array(tangent_glb, np.float64)
    if not np.isfinite(force_glb).all():
        raise ArithmeticError("nonfinite member contribution")
    return FiberMemberResponse(
        _immutable_array(force_glb, np.float64),
        tangent_glb,
        station_results,
        None if bubble is None else bubble.mode,
    )


__all__ = [
    "FiberMemberResponse",
    "LinearFiberResponse",
    "evaluate_linear_fiber",
    "evaluate_fiber_member",
    "evaluate_fiber_group",
]
