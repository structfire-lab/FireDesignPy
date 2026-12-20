"""Experimental sparse bordered-system diagnostic, NOT a production rank certificate.

Origin: existing _continuation_core bordered Newton and D1-4 B3 scope.
The 1-norm inverse estimate is a lower bound, not proof of good conditioning.
No dense SVD replacement is enabled in production.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csc_matrix, issparse
from scipy.sparse.linalg import LinearOperator, onenormest, splu

from ..continuation._continuation_core import CONDITION_LIMIT, EPS, ContinuationFailure


@dataclass(frozen=True)
class SparseBorderResult:
    correction: np.ndarray
    condition_lower_estimate: float
    pivot_ratio: float
    componentwise_backward_error: float
    factor_nnz: int


def solve_sparse_border(matrix, rhs):
    """Solve one sparse bordered system with explicit numerical diagnostics.

    Reject a small pivot, excessive lower condition estimate or backward error.
    A successful result does not establish full rank at working precision or stability.
    """
    if not issparse(matrix) or matrix.dtype.kind not in 'fiu':
        raise ValueError('real sparse matrix required')
    a = csc_matrix(matrix, dtype=float, copy=True)
    a.sum_duplicates()
    a.eliminate_zeros()
    n = a.shape[0]
    b = np.asarray(rhs)
    if (
        n < 2
        or a.shape != (n, n)
        or b.shape != (n,)
        or b.dtype.kind not in 'fiu'
        or not np.isfinite(a.data).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError('invalid bordered system')
    b = b.astype(float, copy=True)
    try:
        lu = splu(a)
    except RuntimeError as exc:
        raise ContinuationFailure('SPARSE_BORDER_FACTORIZATION') from exc
    pivots = np.abs(lu.U.diagonal())
    scale = max(np.max(np.abs(a.data), initial=0.0), np.max(np.abs(lu.U.data), initial=0.0))
    if not np.isfinite(scale) or not np.isfinite(pivots).all() or pivots.min() <= EPS * n * scale:
        raise ContinuationFailure('SPARSE_BORDER_PIVOT')
    inverse = LinearOperator(
        a.shape,
        matvec=lu.solve,
        rmatvec=lambda x: lu.solve(x, 'T'),
        matmat=lu.solve,
        rmatmat=lambda x: lu.solve(x, 'T'),
        dtype=float,
    )
    norm_a = float(np.max(np.asarray(abs(a).sum(axis=0))))
    lower = norm_a * float(onenormest(inverse, t=1))
    if not np.isfinite(lower) or lower > CONDITION_LIMIT:
        raise ContinuationFailure('SPARSE_BORDER_CONDITION_ESTIMATE')
    x = lu.solve(b)
    row = a.getrow(n - 1).tocsr()
    # Keep componentwise threshold no looser than the existing 128 DOF prototype.
    floor = 64 * EPS * min(n, 129)
    for refinement in range(4):
        if row.nnz == 1:
            x[row.indices[0]] = b[-1] / row.data[0]
        r = b - a @ x
        denom = abs(a) @ abs(x) + abs(b)
        if not all(np.isfinite(v).all() for v in (x, r, denom)):
            break
        if np.all(abs(r) <= floor * denom):
            err = np.divide(abs(r), denom, out=np.zeros_like(r), where=denom > 0.0)
            return SparseBorderResult(
                x, lower, float(pivots.min() / pivots.max()), float(err.max()), lu.L.nnz + lu.U.nnz
            )
        if refinement < 3:
            x += lu.solve(r)
    raise ContinuationFailure('SPARSE_BORDER_BACKWARD_ERROR')
