"""Axial midpoint enrichment of a planar corotating steel member.

Status: research module. The local displacement is measured in metres
relative to the midpoint of the chord and vanishes at both ends.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from math import fsum, isfinite

import numpy as np

from .._immutable import _immutable_array
from ..condensed import extended_B
from ..sections.fiber2d import SectionResult


@dataclass(frozen=True, slots=True)
class AxialMode:
    displacement_m: float
    residual_N: float
    stiffness_N_m: float
    iterations: int


@dataclass(frozen=True, slots=True, eq=False)
class BubbleTrial:
    mode: AxialMode
    stations: tuple[SectionResult, ...]
    coupling_qb: np.ndarray
    coupling_bq: np.ndarray


@lru_cache(maxsize=256)
def axial_gradient(length_m: float, ratios: tuple[float, ...]) -> np.ndarray:
    """Reference derivative of 4r(1-r), from the existing extended EB operator."""
    if not isfinite(length_m) or length_m <= 0:
        raise ValueError("positive reference length required")
    if not 2 <= len(ratios) <= 8 or not all(0 < r < 1 for r in ratios):
        raise ValueError("interior quadrature stations required")
    return _immutable_array([extended_B(length_m, r)[0, -1] for r in ratios], np.float64)


def evaluate_mode(
    displacement_m: float,
    iterations: int,
    strain: np.ndarray,
    gradient: np.ndarray,
    matrices: np.ndarray,
    weights_m: tuple[float, ...],
    evaluate: Callable[[np.ndarray], tuple[SectionResult, ...]],
) -> BubbleTrial:
    """Evaluate the internal virtual work and both independent coupling blocks."""
    if not isfinite(displacement_m):
        raise ArithmeticError("nonfinite axial midpoint")
    extended = strain.copy()
    extended[:, 0] += gradient * displacement_m
    stations = evaluate(extended)
    forces, stiffnesses = [], []
    qb = np.zeros(3)
    bq = np.zeros(3)
    for g, b, w, result in zip(gradient, matrices, weights_m, stations, strict=True):
        tangent = result.tangent_basic
        if tangent is None:
            raise ArithmeticError("axial enrichment requires a section tangent")
        forces.append(w * g * result.force_basic[0])
        stiffnesses.append(w * g**2 * tangent[0, 0])
        qb += w * g * (b.T @ tangent[:, 0])
        bq += w * g * (tangent[0, :] @ b)
    residual = fsum(forces)
    stiffness = fsum(stiffnesses)
    if not np.isfinite([residual, stiffness, *qb, *bq]).all() or stiffness <= 0:
        raise ArithmeticError("unresolved axial midpoint stiffness")
    return BubbleTrial(
        AxialMode(displacement_m, residual, stiffness, iterations),
        stations,
        _immutable_array(qb, np.float64),
        _immutable_array(bq, np.float64),
    )


def solve_mode(evaluate: Callable[[float, int], BubbleTrial]) -> BubbleTrial:
    """Find zero internal work. Every probe uses the same parent material history."""
    current = evaluate(0.0, 0)
    for iteration in range(31):
        mode = current.mode
        if abs(mode.residual_N) <= 1e-7:
            return current
        if iteration == 30:
            break
        correction = -mode.residual_N / mode.stiffness_N_m
        for reduction in range(25):
            x = mode.displacement_m + correction * (0.5**reduction)
            if x == mode.displacement_m:
                break
            candidate = evaluate(x, iteration + 1)
            if abs(candidate.mode.residual_N) < abs(mode.residual_N):
                current = candidate
                break
        if current.mode is mode:
            raise ArithmeticError("axial midpoint line search exhausted")
    raise ArithmeticError("axial midpoint iteration limit")
