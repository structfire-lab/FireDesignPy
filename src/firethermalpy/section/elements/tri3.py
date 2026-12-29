"""Geometry operators for ThermalT3, the linear three-node heat transfer triangle."""
from __future__ import annotations

import numpy as np


def tri3_geometry(node_loc_xy_m: np.ndarray, tri_nodes: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Return element areas [m2] and dimensionless conduction geometry matrices.

    ``node_loc_xy_m`` has shape ``(n_node, 2)`` and ``tri_nodes`` has shape
    ``(n_elem, 3)``. The output matrix is ``area * B.T @ B`` for each element.
    """
    corner = node_loc_xy_m[tri_nodes]
    x = corner[..., 0]
    y = corner[..., 1]
    twice_signed_area = (
        (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0])
        - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    )
    tri_area_m2 = 0.5 * np.abs(twice_signed_area)
    if np.any(tri_area_m2 <= 0.0):
        raise ValueError("triangle with zero area")
    next_corner = (1, 2, 0)
    previous_corner = (2, 0, 1)
    dN_dx = (y[:, next_corner] - y[:, previous_corner]) / twice_signed_area[:, None]
    dN_dy = (x[:, previous_corner] - x[:, next_corner]) / twice_signed_area[:, None]
    tri_conduction_geometry = tri_area_m2[:, None, None] * (
        dN_dx[:, :, None] * dN_dx[:, None, :]
        + dN_dy[:, :, None] * dN_dy[:, None, :]
    )
    return tri_area_m2, tri_conduction_geometry
