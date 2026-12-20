"""Research: variational reference-axis mixed uniform dead load, no registration.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

# Independent stationary incremental potential and load sensitivity derivation;
# see docs/MIXED_DISTRIBUTED_SCOPE.md. Do not add the external load kernel twice.
from dataclasses import dataclass

import numpy as np

from ..corotational3d import _deformation_and_basis_jets, _skew
from ..distributed_dead_load3d import uniform_dead_load
from ..enriched_section3d import _vector
from ..fiber_corotational3d import _BASIC
from ..frame3d_reference import NodePose3D
from ..mixed.corotational3d import MixedCorotationalElement3D
from ..mixed.section3d import MixedSectionResponse, evaluate_mixed


@dataclass(frozen=True, slots=True, eq=False)
class MixedDistributedResponse:
    local_response: MixedSectionResponse
    poses: tuple
    _local_load: bytes
    _deformation: bytes
    _residual: bytes
    _chart: bytes
    _spatial: bytes
    _centroid: bytes

    @property
    def force_local_N_m(self):
        return np.frombuffer(self._local_load, dtype=np.float64)

    @property
    def basic_deformation(self):
        return np.frombuffer(self._deformation, dtype=np.float64)

    @property
    def residual_N_Nm(self):
        """Net element wrench; includes this distributed load exactly once."""
        return np.frombuffer(self._residual, dtype=np.float64)

    @property
    def chart_hessian(self):
        return np.frombuffer(self._chart, dtype=np.float64).reshape(12, 12)

    @property
    def spatial_tangent(self):
        return np.frombuffer(self._spatial, dtype=np.float64).reshape(12, 12)

    @property
    def effective_load_centroid_m(self):
        """Mean position of assumed integrated displacement field, not exact centerline."""
        return np.frombuffer(self._centroid, dtype=np.float64)


def evaluate_mixed_distributed(
    element, pose_i, pose_j, force_global_N_m, parent, *, dt_s, max_iterations=50
):
    """Pure trial at fixed parent. Not an internal force or separate external load API."""
    if (
        type(element) is not MixedCorotationalElement3D
        or type(pose_i) is not NodePose3D
        or type(pose_j) is not NodePose3D
    ):
        raise ValueError('exact mixed corotational element and poses required')
    element._local._validate(parent)
    q = _vector(force_global_N_m, 3, 'force_global_N_m')
    frame = element.frame
    jets, basis_local = _deformation_and_basis_jets(frame, pose_i, pose_j)
    basis = basis_local @ frame.basis
    d_jets = [jets[i] for i in _BASIC]
    q_jets = basis @ q
    d = np.array([x.v for x in d_jets])
    ql = np.array([x.v for x in q_jets])
    B = np.stack([x.g for x in d_jets])
    H = np.stack([x.h for x in d_jets])
    J = np.stack([x.g for x in q_jets])
    Hq = np.stack([x.h for x in q_jets])
    r = evaluate_mixed(element._local, d, ql, parent, dt_s=dt_s, max_iterations=max_iterations)
    w = uniform_dead_load(frame, pose_i, pose_j, q)
    Q, g = r.internal_basic_force, r.load_gradient_m2
    residual = B.T @ Q + J.T @ g - w.external_force_N_Nm
    chart = (
        B.T @ r.basic_tangent @ B
        + B.T @ r.basic_load_tangent @ J
        + J.T @ r.load_basic_tangent @ B
        + J.T @ r.load_tangent @ J
        + np.einsum('a,aij->ij', Q, H)
        + np.einsum('a,aij->ij', g, Hq)
        - w.chart_hessian
    )
    spatial = chart.copy()
    for block in (slice(3, 6), slice(9, 12)):
        spatial[block, block] -= 0.5 * _skew(residual[block])
    R = np.array([[x.v for x in row] for row in basis])
    L = frame.length_m
    offset = L / 12 * np.array([0.0, d[3] - d[6], -d[2] + d[5]])
    centroid = 0.5 * (np.asarray(pose_i.position_m) + pose_j.position_m) + R.T @ (offset - g / L)
    if not all(np.isfinite(a).all() for a in (d, ql, residual, chart, spatial, centroid)):
        raise ValueError('nonfinite mixed distributed response')
    return MixedDistributedResponse(
        r,
        (pose_i, pose_j),
        ql.tobytes(),
        d.tobytes(),
        residual.tobytes(),
        chart.tobytes(),
        spatial.tobytes(),
        centroid.tobytes(),
    )
