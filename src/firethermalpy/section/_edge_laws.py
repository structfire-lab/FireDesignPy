"""Private, ordered TRI3 edge integration for HT-EXT G1."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
import math
import re
from types import MappingProxyType

import numpy as np

from ..fire import iso834


_PARAMETERS = {
    "iso834": {"h", "eps_m", "eps_f", "phi"},
    "robin": {"h", "gas_C", "radiant_C", "eps_m", "eps_f", "phi"},
    "ast": {"h", "ast_C", "eps", "definition_h", "definition_eps",
            "definition_offset", "definition_sigma"},
    "incident": {"h", "gas_C", "eps", "G", "alpha"},
    "absorbed": {"h", "gas_C", "eps", "absorbed_G"},
    "net": {"q"},
    "disabled": set(),
}
_POINTS = 0.5 * (1.0 + np.array([-math.sqrt(3 / 5), 0.0, math.sqrt(3 / 5)]))
_SHAPE = np.column_stack((1.0 - _POINTS, _POINTS))
_WEIGHTS = np.array([5 / 18, 4 / 9, 5 / 18])
for _array in (_POINTS, _SHAPE, _WEIGHTS):
    _array.setflags(write=False)


def _finite_number(value):
    if type(value) not in (int, float) and not isinstance(value, (np.integer, np.floating)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _coefficients(kind, parameters):
    if parameters.keys() != _PARAMETERS[kind]:
        raise ValueError("HT_EXT_LAW_PARAMETERS")
    if not all(type(v) in (int, float) and _finite_number(v) for v in parameters.values()):
        raise ValueError("HT_EXT_NONFINITE_LAW")
    for key in ("eps_m", "eps_f", "phi", "eps", "alpha", "definition_eps"):
        if key in parameters and not 0.0 <= parameters[key] <= 1.0:
            raise ValueError("HT_EXT_LAW_DOMAIN")
    for key in ("h", "definition_h", "G", "absorbed_G"):
        if key in parameters and parameters[key] < 0.0:
            raise ValueError("HT_EXT_LAW_DOMAIN")


def _radiative_difference(surface_K, environment_K):
    return ((surface_K - environment_K) * (surface_K + environment_K)
            * (surface_K**2 + environment_K**2))


def _edge_terms(kind, p, surface_C, kelvin, sigma, with_tangent):
    """Return outward heat flux and, when requested, its surface derivative.

    SRC-EC1 (3.2)–(3.3), HT-B01–B04 and HT-E01/E02 apply.
    The incident law applies absorptivity once and the absorbed law receives net absorption.
    """
    if kind in {"net", "disabled"}:
        flux = np.full(3, -p["q"] if kind == "net" else 0.0)
        return flux, (np.zeros(3) if with_tangent else None)
    surface_K = surface_C + kelvin
    if kind == "robin":
        emissivity = p["phi"] * p["eps_m"] * p["eps_f"]
        convective_C = p["gas_C"]
        radiation = _radiative_difference(surface_K, p["radiant_C"] + kelvin)
    elif kind == "ast":
        emissivity = p["eps"]
        convective_C = p["ast_C"]
        radiation = _radiative_difference(surface_K, convective_C + kelvin)
    else:
        emissivity = p["eps"]
        convective_C = p["gas_C"]
        radiation = surface_K**4
    flux = p["h"] * (surface_C - convective_C) + emissivity * sigma * radiation
    if kind == "incident":
        flux -= p["alpha"] * p["G"]
    elif kind == "absorbed":
        flux -= p["absorbed_G"]
    derivative = p["h"] + 4.0 * emissivity * sigma * surface_K**3 if with_tangent else None
    return flux, derivative


def _linear_ast_value(grid_s, values_C, time_s):
    """Endpoint-preserving linear interpolation from the existing A2 research law."""
    index = bisect_left(grid_s, time_s)
    if grid_s[index] == time_s:
        return values_C[index]
    weight = (time_s-grid_s[index-1])/(grid_s[index]-grid_s[index-1])
    return (1.0-weight)*values_C[index-1]+weight*values_C[index]


def _owned_ast_schedule(schedule, edges, support_s):
    """Own a finite, ordered AST-only series for every exterior AST occurrence."""
    if schedule is None:
        return ()
    if type(schedule) not in (tuple, list) or len(schedule) != 2:
        raise ValueError("HT_EXT_AST_SCHEDULE")
    grid, rows = schedule
    if (type(grid) not in (tuple, list) or len(grid) < 2
            or not all(type(v) in (int, float) and _finite_number(v) for v in grid)):
        raise ValueError("HT_EXT_AST_GRID")
    grid = tuple(map(float, grid))
    if ((grid[0], grid[-1]) != support_s or grid[0] != 0.
            or not all(0. < b-a < math.inf for a, b in zip(grid, grid[1:]))):
        raise ValueError("HT_EXT_AST_GRID")
    ast_edges = [(name, p) for name, _, kind, p in edges if kind == "ast"]
    if (not ast_edges or any(kind not in ("ast", "disabled") for _, _, kind, _ in edges)
            or type(rows) not in (tuple, list) or len(rows) != len(ast_edges)):
        raise ValueError("HT_EXT_AST_COVERAGE")
    owned = []
    for row, (name, p) in zip(rows, ast_edges, strict=True):
        if (type(row) not in (tuple, list) or len(row) != 2 or type(row[0]) is not str
                or row[0] != name
                or type(row[1]) not in (tuple, list) or len(row[1]) != len(grid)):
            raise ValueError("HT_EXT_AST_COVERAGE")
        values = row[1]
        if (not all(type(v) in (int, float) and _finite_number(v)
                    and v >= -p["definition_offset"] for v in values)
                or values[0] != p["ast_C"]):
            raise ValueError("HT_EXT_AST_VALUES")
        owned.append((name, tuple(map(float, values))))
    return grid, tuple(owned)


@dataclass(frozen=True, slots=True, init=False, eq=False)
class _EdgeLawSet:
    """Ordered per-edge laws with closed support and no public solver API."""

    _support_s: tuple
    _edges: tuple
    _ast_schedule: tuple

    def __init__(self, records, support_s, *, time_events_s=(), ast_schedule=None):
        if time_events_s:
            raise ValueError("HT_EXT_UNSUPPORTED_EVENT")
        if type(support_s) not in (list, tuple) or len(support_s) != 2:
            raise ValueError("HT_EXT_TIME_SUPPORT")
        low, high = support_s
        if not (_finite_number(low) and _finite_number(high) and low <= high):
            raise ValueError("HT_EXT_TIME_SUPPORT")
        edges = []
        ids = set()
        for record in records:
            if type(record) is not dict or record.keys() != {"id", "nodes", "kind", "parameters"}:
                raise ValueError("HT_EXT_LAW_RECORD")
            edge_id, kind = record["id"], record["kind"]
            nodes = record["nodes"]
            if type(edge_id) is not str or re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", edge_id) is None:
                raise ValueError("HT_EXT_EDGE_ID")
            if (type(nodes) not in (list, tuple) or len(nodes) != 2
                    or any(type(node) is not int or not 0 <= node < 2**63 for node in nodes)
                    or nodes[0] == nodes[1]):
                raise ValueError("HT_EXT_EDGE_NODE_ID")
            if edge_id in ids:
                raise ValueError("HT_EXT_DUPLICATE_LAW")
            ids.add(edge_id)
            if type(kind) is not str or kind not in _PARAMETERS:
                raise ValueError("HT_EXT_UNSUPPORTED_KIND")
            if type(record["parameters"]) is not dict:
                raise ValueError("HT_EXT_LAW_PARAMETERS")
            p = record["parameters"].copy()
            _coefficients(kind, p)
            edges.append((edge_id, tuple(nodes), kind, MappingProxyType(p)))
        object.__setattr__(self, "_support_s", (low, high))
        object.__setattr__(self, "_edges", tuple(edges))
        object.__setattr__(self, "_ast_schedule", _owned_ast_schedule(
            ast_schedule, edges, (low, high)))

    def _schedule_record(self):
        if not self._ast_schedule:
            return None
        grid, rows = self._ast_schedule
        return ["research.dynamic-ast/0.1", list(grid),
                [[name, list(values)] for name, values in rows]]

    def _edges_at(self, time_s):
        if not self._ast_schedule:
            if not any(kind == "iso834" for _, _, kind, _ in self._edges):
                return self._edges
            fire_C = float(iso834(time_s))
            return tuple(
                (name, nodes, "robin", dict(p, gas_C=fire_C, radiant_C=fire_C))
                if kind == "iso834" else (name, nodes, kind, p)
                for name, nodes, kind, p in self._edges
            )
        grid, rows = self._ast_schedule
        values = dict(rows)
        return tuple((name, nodes, kind, dict(p, ast_C=_linear_ast_value(
            grid, values[name], time_s)) if kind == "ast" else p)
                     for name, nodes, kind, p in self._edges)

    def evaluate(self, mesh, temperature_C, time_s, *, with_tangent, kelvin_offset, sigma):
        declared = tuple(tuple(pair) for pair in mesh.boundary_edge_nodes)
        if tuple(edge[1] for edge in self._edges) != declared:
            raise ValueError("HT_EXT_EDGE_BINDING")
        low, high = self._support_s
        if not _finite_number(time_s) or not low <= time_s <= high:
            raise ValueError("HT_EXT_TIME_SUPPORT")
        # Preserve the original parameter validation before sampling the owned time law.
        for _, _, kind, p in self._edges:
            _coefficients(kind, p)
        edges = self._edges_at(time_s)
        # Validate every sampled law before evaluating the first edge.
        for _, _, kind, p in edges:
            if self._ast_schedule:
                _coefficients(kind, p)
            if any(p[key] < -kelvin_offset for key in ("gas_C", "radiant_C", "ast_C") if key in p):
                raise ValueError("HT_EXT_LAW_DOMAIN")
            if kind == "ast" and (
                p["definition_h"], p["definition_eps"], p["definition_offset"], p["definition_sigma"]
            ) != (p["h"], p["eps"], kelvin_offset, sigma):
                raise ValueError("HT_EXT_AST_DEFINITION_MISMATCH")
        residual = np.empty((mesh.n_edge, 2))
        tangent = np.empty((mesh.n_edge, 2, 2)) if with_tangent else None
        for i, ((_, nodes, kind, p), length) in enumerate(
            zip(edges, mesh.edge_length_m, strict=True)
        ):
            surface_C = _SHAPE @ temperature_C[list(nodes)]
            flux, derivative = _edge_terms(kind, p, surface_C, kelvin_offset, sigma, with_tangent)
            # HT-E01/E02 integrate the residual and its consistent tangent in edge order.
            residual[i] = length * (_SHAPE.T @ (_WEIGHTS * flux))
            if tangent is not None:
                tangent[i] = length * (_SHAPE.T @ ((_WEIGHTS * derivative)[:, None] * _SHAPE))
        if not np.isfinite(residual).all() or (tangent is not None and not np.isfinite(tangent).all()):
            raise ValueError("HT_EXT_NONFINITE_EDGE_RESPONSE")
        return residual, tangent
