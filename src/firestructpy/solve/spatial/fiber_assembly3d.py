"""Ambient 3D fiber trial assembly and released-coordinate balance diagnostics.

Origin: existing FireStructPy FD#77 ambient Newton and D1-3 release implementation,
relocated from solve/fiber_corotational3d.py at ecc61d7. No new mechanical
formulation or independent derivation; existing provenance remains applicable.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import numpy as np
from scipy.sparse import coo_matrix

from firestructpy.elements.connections.released_fiber3d import ReleasedFiberElement3D

from ...elements.fiber_corotational3d import FiberLineageError
from ..releases.local_release import LocalReleaseFailure


def assemble_fiber(poses, members, histories, *, dt_s):
    n = 6 * len(poses)
    internal = np.zeros(n)
    rows, cols, values, responses = [], [], [], []
    for member, parent in zip(members, histories, strict=True):
        pair = poses[member.i], poses[member.j]
        out = member.element.evaluate(*pair, parent, dt_s=dt_s)
        if out.base_state is not parent or out.poses != pair:
            raise FiberLineageError("element response lineage mismatch")
        ids = np.r_[6 * member.i + np.arange(6), 6 * member.j + np.arange(6)]
        internal[ids] += out.internal_force_N_Nm
        rows.extend(np.repeat(ids, 12))
        cols.extend(np.tile(ids, 12))
        values.extend(out.spatial_tangent.ravel())
        responses.append(out)
    k = coo_matrix((values, (rows, cols)), shape=(n, n)).tocsr()
    if not np.isfinite(internal).all() or not np.isfinite(k.data).all():
        raise ValueError("nonfinite assembled fiber response")
    return internal, k, tuple(responses)


def release_balance(members, responses, free, row, work_J):
    """Actual hidden residual and assembled Schur-correction diagnostic.

    All quantities are converted from each element's own work scale to the
    global work scale. No correction is applied to the published wrench.
    """
    hidden = []
    correction = np.zeros(len(row))
    for member, out in zip(members, responses, strict=True):
        el = member.element
        if type(el) is not ReleasedFiberElement3D:
            continue
        if el.local_solver != "scalar":
            raise LocalReleaseFailure('INTEGRITY', 'global scalar solver selection required')
        record = out.local_iterations[0]
        local_work = el.force_scale_N * el.length_scale_m
        hidden.append(float(record['released_residual']) * local_work / work_J)
        dq = np.tile([el.length_scale_m] * 3 + [1.0] * 3, 2)
        ids = np.r_[6 * member.i + np.arange(6), 6 * member.j + np.arange(6)]
        correction[ids] += np.asarray(record['retained_residual_correction']) * local_work / dq
    correction *= np.asarray(row)
    if not np.isfinite(hidden).all() or not np.isfinite(correction).all():
        raise LocalReleaseFailure('NONFINITE', 'global release diagnostic')
    return float(np.linalg.norm(hidden)), float(np.linalg.norm(correction[free]))
