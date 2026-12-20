"""Failure-only numeric diagnostics for loaded mixed internal Newton.

Origin: S5B4A; see docs/BOWING_LOADED_FAILURE_SPECTRUM_SCOPE.md.
The scaled least singular direction is not a stability mode or a unique null vector.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class LoadedInternalSpectrum:
    scaled_coordinates: tuple[float, ...]
    scaled_residual: tuple[float, ...]
    singular_values: tuple[float, ...]
    singular_ratio: float
    rank: int
    least_right_direction: tuple[float, ...]
    block_norm_shares: tuple[float, float, float]
    station_forces: tuple
    station_tangents: tuple
    station_strains: tuple


@dataclass(frozen=True, slots=True)
class LoadedFailureSpectrum:
    attempted_scaled_coordinates: tuple[float | None, ...]
    last_evaluable: LoadedInternalSpectrum | None
    unavailable_reason: str | None = None


def internal_spectrum(element, assembly, coordinates):
    """Snapshot one evaluable assembly; coordinates are already dimensionless."""
    scale = element.coordinate_scale[7:]
    nb = element.nz - 7
    size = len(scale)
    x = np.asarray(coordinates, dtype=float)
    if x.shape != (size,) or not np.isfinite(x).all():
        raise ValueError("invalid scaled internal coordinates")
    matrix = assembly.chart_hessian[12:, 12:] * scale[:, None] * scale[None, :]
    matrix /= element.energy_scale_J
    residual = assembly.residual[12:] * scale / element.energy_scale_J
    if not np.isfinite(matrix).all() or not np.isfinite(residual).all():
        raise ValueError("nonfinite diagnostic system")
    _, values, vh = np.linalg.svd(matrix)
    direction = vh[-1].copy()
    # A sign convention aids comparison, but cannot remove null-space degeneracy.
    if direction[np.argmax(np.abs(direction))] < 0:
        direction *= -1
    ratio = float(values[-1] / values[0]) if values[0] > 0 else 0.0
    rank = int(np.count_nonzero(values > 1e-12 * values[0]))
    shares = tuple(float(v @ v) for v in (direction[:nb], direction[nb:-1], direction[-1:]))
    material = assembly.material
    return LoadedInternalSpectrum(
        tuple(map(float, x)),
        tuple(map(float, residual)),
        tuple(map(float, values)),
        ratio,
        rank,
        tuple(map(float, direction)),
        shares,
        tuple(tuple(map(float, s.force_basic)) for s in material.section_results),
        tuple(
            tuple(tuple(map(float, row)) for row in s.tangent_basic)
            for s in material.section_results
        ),
        tuple(tuple(map(float, row)) for row in material.station_strains),
    )


def attach_failure_spectrum(error, element, attempted, assembly, coordinates):
    """Best-effort numeric witness. Never replace the original numerical exception."""
    try:
        attempted_values = tuple(float(v) if np.isfinite(v) else None for v in attempted)
        witness = None if assembly is None else internal_spectrum(element, assembly, coordinates)
        error.bowing_internal_spectrum = LoadedFailureSpectrum(attempted_values, witness)
    except Exception as exc:  # diagnostics must not mask the original failure
        error.bowing_internal_spectrum = LoadedFailureSpectrum((), None, type(exc).__name__)
