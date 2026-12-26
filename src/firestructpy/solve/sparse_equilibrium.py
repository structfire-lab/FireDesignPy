"""Fixed-load linear equilibrium through sparse affine reduction and SuperLU."""

# Origin: existing FireStructPy K0 implementation (FS#5); relocation only.
# Original mechanical derivation and source records are unchanged.

from dataclasses import dataclass

import numpy as np

from .._immutable import _immutable_array
from ..assembly import CSRMatrix, SparseSystem
from ..domain.constraints import Transformation
from .static import MechanismError


@dataclass(frozen=True, slots=True, eq=False)
class SparseSolution:
    """Displacement, signed global residual and its independent-coordinate projection."""

    displacement_glb: np.ndarray
    reaction_glb: np.ndarray
    residual_reduced: np.ndarray
    tangent_reduced: CSRMatrix


def _scipy_csr(matrix: CSRMatrix):
    try:
        from scipy.sparse import csr_matrix
    except ImportError as exc:
        raise ImportError("K0 sparse equilibrium requires SciPy with SuperLU") from exc
    return csr_matrix((matrix.data, matrix.indices, matrix.indptr), shape=matrix.shape)


def reduce_tangent(matrix: CSRMatrix, transformation: Transformation) -> CSRMatrix:
    """Project a global tangent as P.T @ K @ P, preserving nonsymmetric entries."""
    projection = transformation.matrix
    if matrix.shape != (projection.shape[0], projection.shape[0]):
        raise ValueError("stiffness dimensions do not match the transformation")
    basis = _scipy_csr(projection)
    reduced = (basis.T @ _scipy_csr(matrix) @ basis).tocsr()
    reduced.eliminate_zeros()
    reduced.sort_indices()
    return CSRMatrix(reduced.data, reduced.indices, reduced.indptr, reduced.shape)


def solve_reduced(tangent: CSRMatrix, rhs: np.ndarray, *, refine_once: bool = False) -> np.ndarray:
    """Allow one optional LU correction only on a finite failed residual check."""
    if type(refine_once) is not bool:
        raise ValueError("refine_once must be a boolean")
    size = tangent.shape[0]
    if tangent.shape != (size, size) or rhs.shape != (size,) or not np.isfinite(rhs).all():
        raise ValueError("a square reduced tangent and matching finite force are required")
    if size == 0:
        return np.empty(0)
    reduced = _scipy_csr(tangent)
    from scipy.sparse.linalg import splu

    # Equilibrate rows and columns before checking numerical pivots. The pivot
    # check detects unresolved equations and does not classify structural stability.
    row_max = abs(reduced).max(axis=1).toarray().ravel()
    if (row_max == 0).any():
        raise MechanismError("zero row in reduced stiffness")
    scaled = reduced.tocoo(copy=True)
    scaled.data /= row_max[scaled.row]
    col_max = abs(scaled).max(axis=0).toarray().ravel()
    if (col_max == 0).any():
        raise MechanismError("zero column in reduced stiffness")
    scaled.data /= col_max[scaled.col]
    scaled_rhs = rhs / row_max
    if not np.isfinite(scaled_rhs).all():
        raise ArithmeticError("nonfinite equilibrated force vector")
    scaled = scaled.tocsc()
    try:
        factor = splu(scaled)
    except RuntimeError as exc:
        raise MechanismError("reduced stiffness factorization failed") from exc
    pivot_floor = 64 * np.finfo(np.float64).eps * size
    pivots = factor.U.diagonal()
    if not np.isfinite(pivots).all() or (abs(pivots) <= pivot_floor).any():
        raise MechanismError("numerically unresolved reduced stiffness pivot")
    scaled_solution = factor.solve(scaled_rhs)
    balance = abs(scaled @ scaled_solution - scaled_rhs)
    scale = abs(scaled) @ abs(scaled_solution) + abs(scaled_rhs)
    solution = scaled_solution / col_max
    if (
        not np.isfinite(balance).all()
        or not np.isfinite(scale).all()
        or not np.isfinite(solution).all()
    ):
        raise ArithmeticError("sparse solve failed the scaled residual check")
    if (balance > pivot_floor * scale).any():
        if not refine_once or not np.isfinite(scaled_solution).all():
            raise ArithmeticError("sparse solve failed the scaled residual check")
        # One step of iterative refinement using the same factorization.
        # The componentwise test applies before and after undoing column scaling.
        updated = scaled_solution + factor.solve(scaled_rhs - scaled @ scaled_solution)
        solution = updated / col_max
        for matrix, x, b in ((scaled, updated, scaled_rhs), (reduced, solution, rhs)):
            error = abs(matrix @ x - b)
            magnitude = abs(matrix) @ abs(x) + abs(b)
            if not all(np.isfinite(v).all() for v in (x, error, magnitude)) or (
                error > pivot_floor * magnitude
            ).any():
                raise ArithmeticError("sparse correction failed the residual check")
    return solution


def solve_sparse(system: SparseSystem, transformation: Transformation) -> SparseSolution:
    """Solve ``P.T @ (K @ (offset + P @ q) - force) = 0`` using optional SciPy."""
    matrix = system.stiffness
    tangent = reduce_tangent(matrix, transformation)
    rhs = transformation.project(system.force - matrix @ transformation.offset)
    displacement = transformation.expand(solve_reduced(tangent, rhs))
    reaction = matrix @ displacement - system.force
    residual = transformation.project(reaction)
    if not all(np.isfinite(value).all() for value in (displacement, reaction, residual)):
        raise ArithmeticError("nonfinite linear equilibrium result")
    return SparseSolution(
        _immutable_array(displacement, np.float64),
        _immutable_array(reaction, np.float64),
        _immutable_array(residual, np.float64),
        tangent,
    )


__all__ = [
    'SparseSolution',
    'reduce_tangent',
    'solve_reduced',
    'solve_sparse',
]
