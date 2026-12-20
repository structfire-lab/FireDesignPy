"""Opt-in elastic spatial assembly; scalar production assembly is unchanged.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix

from firestructpy.elements.elastic_batch3d import response_batch


def assemble_elastic_batch(poses, members, frames, *, batch_size=64, timing=None):
    """Bound temporary derivative memory by batch_size, preserve member order."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('positive integer batch_size required')
    poses, members, frames = tuple(poses), tuple(members), tuple(frames)
    if len(members) != len(frames):
        raise ValueError('member/frame count mismatch')
    n = 6 * len(poses)
    force = np.zeros(n)
    rows, cols, values = [], [], []
    evaluate_s = 0.0
    start = perf_counter()
    for start_index in range(0, len(members), batch_size):
        group = members[start_index : start_index + batch_size]
        if any(not 0 <= m.i < len(poses) or not 0 <= m.j < len(poses) for m in group):
            raise ValueError('member node index out of range')
        tick = perf_counter()
        e = response_batch(
            frames[start_index : start_index + batch_size],
            [m.section for m in group],
            [poses[m.i] for m in group],
            [poses[m.j] for m in group],
        )
        evaluate_s += perf_counter() - tick
        indices = np.array(
            [[*range(6 * m.i, 6 * m.i + 6), *range(6 * m.j, 6 * m.j + 6)] for m in group]
        )
        np.add.at(force, indices.ravel(), e.internal_force_N_Nm.ravel())
        rows.append(np.repeat(indices, 12, axis=1).ravel())
        cols.append(np.tile(indices, (1, 12)).ravel())
        values.append(e.spatial_tangent.ravel())
    tangent = (
        coo_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
        ).tocsr()
        if values
        else coo_matrix((n, n)).tocsr()
    )
    if timing is not None:
        timing.update(element_evaluation_s=evaluate_s, assembly_s=perf_counter() - start)
    return force, tangent
