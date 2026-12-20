"""Sparse fixed-support reference linear solver for the D1-1 development increment.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from firestructpy.elements.frame3d_reference import (
    ElasticSection3D,
    ReferenceFrame3D,
    global_reference_tangent,
    vector3,
)


@dataclass(frozen=True, slots=True)
class ReferenceMember:
    i: int
    j: int
    section: ElasticSection3D
    vecxz: tuple | None = None


def assemble_reference(nodes_m, members):
    """Return CSR and member frames; node identities are explicit list indices."""
    nodes = [vector3(node) for node in nodes_m]
    if not nodes:
        raise ValueError("empty node list")
    rows, cols, data, frames = [], [], [], []
    for member in members:
        if (
            type(member.i) is not int
            or type(member.j) is not int
            or not 0 <= member.i < len(nodes)
            or not 0 <= member.j < len(nodes)
            or member.i == member.j
        ):
            raise ValueError("invalid member endpoints")
        frame = ReferenceFrame3D.from_endpoints(nodes[member.i], nodes[member.j], member.vecxz)
        frames.append(frame)
        ids = np.r_[6 * member.i + np.arange(6), 6 * member.j + np.arange(6)]
        k = global_reference_tangent(frame, member.section)
        rows.extend(np.repeat(ids, 12))
        cols.extend(np.tile(ids, 12))
        data.extend(k.ravel())
    if not frames:
        raise ValueError("empty member list")
    k = coo_matrix((data, (rows, cols)), shape=(6 * len(nodes), 6 * len(nodes))).tocsr()
    k.eliminate_zeros()
    return k, tuple(frames)


def solve_fixed_reference(k, loads, fixed_dofs):
    """Homogeneous fixed constraints only. No stabilization or pseudoinverse."""
    f = np.asarray(loads, dtype=float)
    if k.shape != (len(f), len(f)) or f.ndim != 1 or not np.isfinite(f).all():
        raise ValueError("invalid load vector or matrix shape")
    if not np.isfinite(k.data).all():
        raise ValueError("nonfinite matrix")
    fixed = tuple(fixed_dofs)
    if any(type(i) is not int or not 0 <= i < len(f) for i in fixed) or len(set(fixed)) != len(
        fixed
    ):
        raise ValueError("invalid or duplicate fixed DOF")
    free = np.setdiff1d(np.arange(len(f)), fixed)
    u = np.zeros_like(f)
    if free.size:
        kff = k[free][:, free].tocsc()
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            try:
                u[free] = spsolve(kff, f[free])
            except (MatrixRankWarning, RuntimeError) as exc:
                raise ValueError("singular reference system") from exc
        if not np.isfinite(u).all():
            raise ValueError("nonfinite reference solution")
    residual = k @ u - f
    if not np.isfinite(residual).all():
        raise ValueError("nonfinite residual")
    return u, residual
