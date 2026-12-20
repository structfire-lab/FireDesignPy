"""Numeric-only failure metadata for ambient bowing research.

Independent diagnostic contract: docs/FIBER_BOWING_FAILURE_DIAGNOSTICS_SCOPE.md.
No state handles or constitutive change. Witnessed trial-strain classification
supports the opt-in policy in fiber_bowing_equilibrium3d.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from dataclasses import dataclass

import numpy as np

from ...core.errors import InputError


@dataclass(frozen=True, slots=True)
class BowingTrialLocation:
    phase: str
    iteration: int
    step_fraction: float | None


@dataclass(frozen=True, slots=True)
class BowingStationDiagnostic:
    station_index: int
    station_xi: float
    centerline_strain: float | None
    curvature_y_1_m: float | None
    curvature_z_1_m: float | None
    min_fiber_strain: float | None
    max_fiber_strain: float | None
    nonfinite_fiber_count: int
    # Source IDs need not be globally unique; keep the station-local fiber index.
    matching_points: tuple[tuple[int, int, float | None], ...]


def station_diagnostic(index, xi, strain, layout, point_ids):
    """Reconstruct the rejected section's total strain; never evaluate material again."""

    def finite(value):
        return float(value) if np.isfinite(value) else None

    y, z = layout.centroid_loc_yz_m.T
    with np.errstate(over='ignore', invalid='ignore'):
        total = np.column_stack((np.ones(len(y)), z, -y)) @ strain
    valid = total[np.isfinite(total)]
    ids = set(point_ids)
    points = tuple(
        (i, int(fid), finite(total[i]))
        for i, fid in enumerate(layout.source_fiber_id)
        if int(fid) in ids
    )
    return BowingStationDiagnostic(
        index,
        float(xi),
        *map(finite, strain),
        float(valid.min()) if valid.size else None,
        float(valid.max()) if valid.size else None,
        int(total.size - valid.size),
        points,
    )


@dataclass(frozen=True, slots=True)
class BowingRejectedTrial:
    location: BowingTrialLocation
    station: BowingStationDiagnostic
    point_ids: tuple[int, ...]


def rejected_strain_trial(error):
    """Recognize only a witnessed ambient trial strain-domain violation."""
    if (
        type(error) is not InputError
        or error.code != 'STEEL_DOMAIN'
        or error.operation != 'steel_history'
        or error.field != 'strain_total'
        or error.detail != 'strain or committed history outside domain'
    ):
        return None
    location = getattr(error, 'bowing_local_location', None)
    station = getattr(error, 'bowing_station', None)
    if (
        type(location) is not BowingTrialLocation
        or location.phase != 'line_search'
        or location.step_fraction is None
        or type(station) is not BowingStationDiagnostic
        or station.nonfinite_fiber_count != 0
        or not error.point_ids
        or not station.matching_points
    ):
        return None
    points = station.matching_points
    if set(error.point_ids) != {p[1] for p in points} or any(
        p[2] is None or not np.isfinite(p[2]) or abs(p[2]) <= 0.15 for p in points
    ):
        return None
    return BowingRejectedTrial(location, station, tuple(error.point_ids))
