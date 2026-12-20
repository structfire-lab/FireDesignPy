"""Visibility-aware exchange lengths for simple two-dimensional cavity polygons.

Origin: Independent angular integration of the diffuse view-factor definition.
Ahn (2015), Section 6.1.2, Eq. (6.1), provides the underlying geometric definition.
Franssen and Gernay (2017), Section 3.1, DOI 10.1108/JSFE-07-2016-0010,
discusses occlusion in cavities. No third-party solver implementation is used.
Symbols: F is view factor and L is facet length in m per unit axial length.
One simple polygon only. Interior islands, openings and curved facets are unsupported.
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import IntegrationWarning, quad

from .radiosity import _real_array

_GEOMETRY_TOLERANCE = 1e-12
_CLOSURE_TOLERANCE = 1e-8
_MAX_EDGE = 64


def _cross(first, second):
    return first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]


def _line_parameter(origin, direction, other_origin, other_direction):
    denominator = _cross(direction, other_direction)
    with np.errstate(divide="ignore", invalid="ignore"):
        return _cross(other_origin-origin, other_direction) / denominator


def _intersect(first_start, first_end, second_start, second_end):
    """Closed segment intersection for normalized polygon simplicity validation."""
    first_direction = first_end-first_start
    second_direction = second_end-second_start
    signs = np.array([_cross(first_direction, second_start-first_start),
                      _cross(first_direction, second_end-first_start),
                      _cross(second_direction, first_start-second_start),
                      _cross(second_direction, first_end-second_start)])
    tolerance = _GEOMETRY_TOLERANCE
    if (min(signs[:2]) > tolerance or max(signs[:2]) < -tolerance
            or min(signs[2:]) > tolerance or max(signs[2:]) < -tolerance):
        return False
    return bool(np.all(np.maximum(np.minimum(first_start, first_end),
                                  np.minimum(second_start, second_end))
                       <= np.minimum(np.maximum(first_start, first_end),
                                     np.maximum(second_start, second_end))+tolerance))


def _interior_breaks(values):
    values = np.sort(np.asarray(values, dtype=np.float64))
    values = values[(values > _GEOMETRY_TOLERANCE) & (values < 1-_GEOMETRY_TOLERANCE)]
    return values[np.r_[True, np.diff(values) > _GEOMETRY_TOLERANCE]] if len(values) else values


def _polygon_geometry(vertex_loc_xy_m):
    vertex_loc_xy_m = _real_array(vertex_loc_xy_m, "VISIBILITY_VERTEX")
    if (vertex_loc_xy_m.ndim != 2 or vertex_loc_xy_m.shape[1] != 2
            or not 3 <= len(vertex_loc_xy_m) <= _MAX_EDGE):
        raise ValueError("HT_CAV_VISIBILITY_VERTEX_SHAPE_OR_EDGE_LIMIT")
    extent_m = float(np.max(np.ptp(vertex_loc_xy_m, axis=0)))
    if not np.isfinite(extent_m) or extent_m <= 0:
        raise ValueError("HT_CAV_VISIBILITY_EXTENT")
    normalized_vertices = (vertex_loc_xy_m-vertex_loc_xy_m[0])/extent_m
    normalized_ends = np.roll(normalized_vertices, -1, axis=0)
    normalized_directions = normalized_ends-normalized_vertices
    normalized_lengths = np.linalg.norm(normalized_directions, axis=1)
    if np.min(normalized_lengths) <= _GEOMETRY_TOLERANCE:
        raise ValueError("HT_CAV_VISIBILITY_EDGE_LENGTH")
    area_twice = float(np.sum(_cross(normalized_vertices, normalized_ends)))
    if abs(area_twice) <= _GEOMETRY_TOLERANCE:
        raise ValueError("HT_CAV_VISIBILITY_AREA")
    for first, second in itertools.combinations(range(len(normalized_vertices)), 2):
        if second == first+1 or (first == 0 and second == len(normalized_vertices)-1):
            continue
        if _intersect(
            normalized_vertices[first], normalized_ends[first],
            normalized_vertices[second], normalized_ends[second],
        ):
            raise ValueError("HT_CAV_VISIBILITY_NONSIMPLE_POLYGON")
    tangents = normalized_directions/normalized_lengths[:, None]
    previous = np.roll(tangents, 1, axis=0)
    if np.any((np.abs(_cross(previous, tangents)) <= _GEOMETRY_TOLERANCE)
              & (np.sum(previous*tangents, axis=1) < 0)):
        raise ValueError("HT_CAV_VISIBILITY_BACKTRACK")
    orientation = np.sign(area_twice)
    normals = orientation*np.column_stack((-tangents[:, 1], tangents[:, 0]))
    return (normalized_vertices, normalized_ends, normalized_directions,
            normalized_lengths, normals, orientation, extent_m)


def _exchange_length(first, second, normalized_vertices, normalized_ends,
                     normalized_directions, normals, orientation):
    """Integrate a visible angular interval then integrate along the source facet."""
    first_start, second_start = normalized_vertices[[first, second]]
    first_direction, second_direction = normalized_directions[[first, second]]
    first_normal, second_normal = normals[[first, second]]
    tolerance = _GEOMETRY_TOLERANCE
    second_endpoints = np.array([second_start, normalized_ends[second]])
    first_endpoints = np.array([first_start, normalized_ends[first]])
    if (np.max((second_endpoints-first_start) @ first_normal) <= tolerance
            or np.max((first_endpoints-second_start) @ second_normal) <= tolerance):
        return 0.0
    # Origin: Visibility changes at rays through polygon vertices.
    # Split source integration where the ordering of such rays can change.
    vertex_pairs = np.array(list(itertools.combinations(range(len(normalized_vertices)), 2)))
    ray_origins = normalized_vertices[vertex_pairs[:, 0]]
    ray_directions = normalized_vertices[vertex_pairs[:, 1]]-ray_origins
    source_breaks = _interior_breaks(_line_parameter(
        first_start, first_direction, ray_origins, ray_directions,
    ))
    blockers = np.ones(len(normalized_vertices), dtype=bool)
    blockers[[first, second]] = False
    blocker_starts = normalized_vertices[blockers]
    blocker_directions = normalized_directions[blockers]

    def source_integrand(source_coordinate):
        point = first_start+source_coordinate*first_direction
        rays = normalized_vertices-point
        # The target interval endpoints are at all vertex-projected shadow boundaries.
        target_breaks = _interior_breaks(_line_parameter(
            second_start, second_direction, point, rays,
        ))
        # A source-facing cutoff can also occur along the target edge.
        facing_denominator = float(second_direction @ first_normal)
        if abs(facing_denominator) > tolerance:
            target_breaks = _interior_breaks(np.r_[target_breaks,
                -((second_start-point) @ first_normal)/facing_denominator])
        if (point-second_start) @ second_normal <= 0:
            return 0.0
        bounds = np.r_[0., target_breaks, 1.]
        left, right = bounds[:-1], bounds[1:]
        targets = second_start+((left+right)/2)[:, None]*second_direction
        rays = targets-point
        facing = rays @ first_normal > 0
        # Strict interior ray/edge crossing excludes tangency of measure zero.
        ray_directions = rays[:, None, :]
        blocker_offsets = blocker_starts-point
        denominator = _cross(ray_directions, blocker_directions)
        with np.errstate(divide="ignore", invalid="ignore"):
            ray_parameter = _cross(blocker_offsets, blocker_directions)/denominator
            edge_parameter = _cross(blocker_offsets, ray_directions)/denominator
        blocked = np.any((ray_parameter > tolerance) & (ray_parameter < 1-tolerance)
                         & (edge_parameter > -tolerance) & (edge_parameter < 1+tolerance)
                         & (np.abs(denominator) > tolerance**2), axis=1)
        visible = facing & ~blocked
        if not np.any(visible):
            return 0.0
        start_rays = second_start+left[visible, None]*second_direction-point
        end_rays = second_start+right[visible, None]*second_direction-point
        start_unit = start_rays/np.linalg.norm(start_rays, axis=1)[:, None]
        end_unit = end_rays/np.linalg.norm(end_rays, axis=1)[:, None]
        # Origin: Integrate cos(theta)/2 over visible target angles exactly.
        return float(orientation*.5*np.sum(_cross(first_normal, end_unit-start_unit)))

    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        try:
            integral, error = quad(source_integrand, 0., 1., points=source_breaks,
                                   epsabs=2e-11, epsrel=2e-10, limit=300)
        except IntegrationWarning as exc:
            raise ValueError("HT_CAV_VISIBILITY_QUADRATURE") from exc
    if not np.isfinite(integral) or error > 1e-8 or integral < -1e-11:
        raise ValueError("HT_CAV_VISIBILITY_EXCHANGE_INTEGRAL")
    return max(0., integral)*float(np.linalg.norm(first_direction))


def visible_cavity_view_factors(vertex_loc_xy_m: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Return float64 lengths (n_edge,) m and factors (n_edge,n_edge), dimensionless.

    Input float64-convertible (n_edge,2) is local xy in m, cyclic zero-based rows.
    Rows emit and columns receive. CW and CCW are allowed, with implicit closure.
    Up to 64 straight facets in one simple ring. No islands or openings.
    Exchange lengths are symmetric by construction. Closure is checked, not repaired.
    This is a geometry-only candidate, not a mesh ownership or overlap certificate.
    """
    (normalized_vertices, normalized_ends, normalized_directions,
     normalized_lengths, normals, orientation, extent_m) = _polygon_geometry(vertex_loc_xy_m)
    n_edge = len(normalized_vertices)
    normalized_exchange_length = np.zeros((n_edge, n_edge), dtype=np.float64)
    for first, second in itertools.combinations(range(n_edge), 2):
        value = _exchange_length(first, second, normalized_vertices, normalized_ends,
                                 normalized_directions, normals, orientation)
        normalized_exchange_length[first, second] = value
        normalized_exchange_length[second, first] = value
    view_factors = normalized_exchange_length/normalized_lengths[:, None]
    if (not np.isfinite(view_factors).all() or np.any(view_factors > 1)
            or np.max(np.abs(view_factors.sum(axis=1)-1)) > _CLOSURE_TOLERANCE):
        raise ValueError("HT_CAV_VISIBILITY_VIEW_FACTOR_CLOSURE_OR_RANGE")
    return normalized_lengths*extent_m, view_factors
