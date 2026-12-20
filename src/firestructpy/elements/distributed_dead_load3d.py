"""Uniform global dead force on an assumed reference-length Hermite centerline.

Independent virtual-work derivation in CONSISTENT_DISTRIBUTED_LOAD_SCOPE.md.
This kernel does not modify internal section strains or solve/commit any state.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

# Independent Hermite centerline virtual-work derivation; see
# docs/development/CONSISTENT_DISTRIBUTED_LOAD_SCOPE.md. Existing SO(3) chart reused.
import math
from dataclasses import dataclass

import numpy as np

from .corotational3d import _deformation_and_basis_jets, _dot, _Jet, _skew
from .frame3d_reference import NodePose3D, ReferenceFrame3D


@dataclass(frozen=True, slots=True)
class DistributedDeadLoadResponse:
    work_J: float
    _force: bytes
    _spatial: bytes
    _chart: bytes

    @property
    def external_force_N_Nm(self):
        return np.frombuffer(self._force, dtype=np.float64)

    @property
    def spatial_tangent(self):
        return np.frombuffer(self._spatial, dtype=np.float64).reshape(12, 12)

    @property
    def chart_hessian(self):
        return np.frombuffer(self._chart, dtype=np.float64).reshape(12, 12)


def uniform_dead_load(frame, pose_i, pose_j, force_N_m):
    """External wrench and its spatial derivative; q is fixed in global axes.

    Integrate displacement from the reference centerline per unit reference
    length. The cubic transverse field uses the existing relative log rotations.
    The integrated centerline offset from the current chord midpoint is
    L0/12 Q.T @ [0, rz_i-rz_j, -ry_i+ry_j]. The spatial tangent is not the
    chart Hessian: convert each nodal rotational block by -skew(M)/2.
    """
    raw = np.asarray(force_N_m)
    if (
        type(frame) is not ReferenceFrame3D
        or type(pose_i) is not NodePose3D
        or type(pose_j) is not NodePose3D
        or raw.shape != (3,)
        or raw.dtype.kind not in 'fiu'
        or not np.isfinite(raw).all()
    ):
        raise ValueError('finite global uniform dead force and reference poses required')
    q = np.asarray(raw, dtype=float)
    if not np.isfinite(q).all():
        raise ValueError('nonfinite uniform dead force')
    d, local_basis = _deformation_and_basis_jets(frame, pose_i, pose_j)
    basis = local_basis @ frame.basis
    length = frame.length_m
    midpoint = np.array(
        [
            0.5
            * (
                pose_i.displacement_m[k]
                + pose_j.displacement_m[k]
                + _Jet.variable(k)
                + _Jet.variable(6 + k)
            )
            for k in range(3)
        ],
        dtype=object,
    )
    offset = length / 12 * np.array([_Jet(0.0), d[5] - d[11], -d[4] + d[10]], dtype=object)
    work = length * _dot(q, midpoint + basis.T @ offset)
    spatial = work.h.copy()
    for block in (slice(3, 6), slice(9, 12)):
        spatial[block, block] -= 0.5 * _skew(work.g[block])
    if not (
        math.isfinite(work.v)
        and np.isfinite(work.g).all()
        and np.isfinite(work.h).all()
        and np.isfinite(spatial).all()
    ):
        raise ValueError('nonfinite distributed dead load response')
    return DistributedDeadLoadResponse(
        work.v, work.g.tobytes(), spatial.tobytes(), work.h.tobytes()
    )
