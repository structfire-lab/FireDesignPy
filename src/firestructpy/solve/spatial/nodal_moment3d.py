"""Spatial dead and body-fixed follower nodal couples, in N m.

Origin: virtual work M dot delta_theta in the spatial left-increment convention.
Independent derivation, not a transcription of a published load algorithm.
Rotation background only: Argyris (1982), doi:10.1016/0045-7825(82)90069-X,
Eqs. (230), (232), (233), R01/R03 rotation composition evidence. These examples
verify rotation order, not the virtual work or moment tangent used here.
See docs/development/FIBER_CONTINUATION_DEVELOPMENT.md for source mapping.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix


@dataclass(frozen=True, slots=True)
class NodalMoment3D:
    """One reference couple: global axes for dead, node material axes for follower."""

    node: int
    moment_Nm: tuple[float, float, float]
    mode: str = "dead"

    def __post_init__(self):
        raw = np.asarray(self.moment_Nm)
        if (
            type(self.node) is not int
            or self.node < 0
            or self.mode not in ("dead", "follower")
            or raw.shape != (3,)
            or raw.dtype.kind not in "fiu"
            or not np.isfinite(raw).all()
            or not np.any(raw)
        ):
            raise ValueError("invalid nodal moment")
        values = tuple(float(v) for v in raw)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite nodal moment")
        object.__setattr__(self, "moment_Nm", values)


def validate_moments(moments, n_node):
    """Snapshot a unique, immutable moment specification per loaded node."""
    moments = tuple(moments)
    if any(type(m) is not NodalMoment3D or m.node >= n_node for m in moments):
        raise ValueError("invalid nodal moment binding")
    if len({m.node for m in moments}) != len(moments):
        raise ValueError("one reference moment per node is supported")
    return moments


def moment_reference(poses, reference, moments):
    """Reference wrench and spatial derivative d(p)/d(delta_theta), unscaled by lambda."""
    load = np.array(reference, dtype=float, copy=True)
    rows, cols, values = [], [], []
    for item in moments:
        start = 6 * item.node + 3
        m = np.asarray(item.moment_Nm)
        # Independent virtual-work law: M is conjugate to the spatial rotation increment.
        # Dead couple derivative is zero; body-fixed couple rotates with the node.
        if item.mode == "follower":
            m = poses[item.node].rotation @ m
            # d(R m0) = delta_theta cross (R m0) = -skew(R m0) delta_theta.
            block = np.column_stack([np.cross(e, m) for e in np.eye(3)])
            for i, j in zip(*np.nonzero(block), strict=True):
                rows.append(start + i)
                cols.append(start + j)
                values.append(block[i, j])
        load[start : start + 3] += m
    tangent = coo_matrix((values, (rows, cols)), shape=(len(load), len(load))).tocsr()
    if not np.isfinite(load).all() or not np.isfinite(tangent.data).all():
        raise ValueError("nonfinite spatial moment response")
    return load, tangent
