"""Map a TRI3 section temperature field to the shared FireExchange fiber layout.

IDs retain original zero-based thermal element indices; no remeshing or extrapolation occurs.
"""
from __future__ import annotations

import numpy as np

from .section import ThermalMesh


def to_fibers(mesh: ThermalMesh, times_s, temperature_C, role_by_material=None,
              exclude=(), *, element_roles=None):
    """Build member/0.1 fiber arrays from a nodal temperature history."""
    time_values = np.asarray(times_s, dtype=float)
    temperature_values = np.asarray(temperature_C, dtype=float)
    if (time_values.ndim != 1 or len(time_values) < 1
            or not np.isfinite(time_values).all()
            or not np.all(np.diff(time_values) > 0.0)
            or temperature_values.shape != (len(time_values), mesh.n_node)
            or not np.isfinite(temperature_values).all()
            or np.any(temperature_values < -273.15)):
        raise ValueError("invalid thermal field")
    if (role_by_material is None) == (element_roles is None):
        raise ValueError("specify exactly one role source")
    if element_roles is None:
        if set(role_by_material) != set(np.unique(mesh.tri_material_id)):
            raise ValueError("material role map incomplete")
        roles = np.asarray([str(role_by_material[value]) for value in mesh.tri_material_id])
    else:
        roles = np.asarray(element_roles, dtype=str)
        if roles.shape != (mesh.n_elem,) or np.any(roles == ""):
            raise ValueError("invalid element roles")
    selected = ~np.isin(roles, tuple(exclude))
    if not np.any(selected):
        raise ValueError("empty structural section")
    source_element_ids = np.flatnonzero(selected).astype(np.int64)
    selected_triangles = mesh.tri_nodes[selected]
    return {
        "time_s": time_values.copy(),
        "fiber_id": source_element_ids.copy(),
        "source_element_id": source_element_ids,
        "centroid_xy_m": mesh.node_loc_xy_m[selected_triangles].mean(axis=1),
        "area_m2": mesh.tri_area_m2[selected].copy(),
        "material_id": mesh.tri_material_id[selected].copy(),
        "material_role": roles[selected],
        "temperature_C": temperature_values[:, selected_triangles].mean(axis=2),
    }


def interpolate_time(field: dict[str, np.ndarray], time_s: float) -> np.ndarray:
    """Linearly interpolate the saved nodal/fiber field inside its recorded time range."""
    time_values = field["time_s"]
    temperatures = field["temperature_C"]
    if not np.isfinite(time_s) or not time_values[0] <= time_s <= time_values[-1]:
        raise ValueError("outside time range")
    index = np.searchsorted(time_values, time_s)
    if index == 0 or time_values[index] == time_s:
        return temperatures[index].copy()
    fraction = (time_s - time_values[index - 1]) / (time_values[index] - time_values[index - 1])
    return (1.0 - fraction) * temperatures[index - 1] + fraction * temperatures[index]
