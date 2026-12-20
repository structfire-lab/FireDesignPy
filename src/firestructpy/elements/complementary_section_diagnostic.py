"""Bounded complementary-energy diagnostic; no production tangent or state publication.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

# Independent EPP complementary-energy witness, not a third-party implementation.
# See docs/FORCE_BASED_RANK_DIAGNOSTIC_SCOPE.md and force_based_section3d interpolation.
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, minimize

from .enriched_section3d import _vector
from .force_based_section3d import (
    _MAP,
    ForceBasedFailure,
    ForceBasedSectionElement,
    force_interpolation,
)


@dataclass(frozen=True, slots=True, eq=False)
class ComplementaryDiagnostic:
    independent_force: tuple
    station_strains: tuple
    section_results: tuple
    tangent_ranks: tuple
    equilibrium_error: float
    compatibility_error: float
    stress_error: float
    active_fibers: tuple


def diagnose_complementary(element, basic_deformation, force_local_N_m, parent, *, dt_s):
    """Solve finite-station EPP complementary QP, then verify primal KKT with real fibers.

    No inverse of a singular section tangent is used. A feasible strain witness is
    not a unique strain solution, or a continuation state. Bounded small diagnostic.
    """
    if type(element) is not ForceBasedSectionElement:
        raise ValueError('exact diagnostic element required')
    element._validate(parent)
    d = _MAP @ _vector(basic_deformation, 7, 'basic_deformation')
    q = _vector(force_local_N_m, 3, 'force_local_N_m')
    L = element.length_m
    sec = element._stations[0]
    n, m = len(sec.layout.fiber_id), len(element.rule)
    if n > 64:
        raise ValueError('diagnostic limited to 64 fibers per section')
    y, z = sec.layout.centroid_loc_yz_m.T
    radius = max(np.max(abs(y)), np.max(abs(z)))
    if radius <= 0:
        raise ForceBasedFailure('ZERO_SECTION_RADIUS')
    B = np.column_stack((np.ones(n), z, -y))
    A = sec.layout.area_m2
    E, fy = np.empty(n), np.empty(n)
    for j, mat in enumerate(sec.materials):
        idx = sec.layout.material_index == j
        vals = dict(mat.parameter_definition.values)
        E[idx], fy[idx] = vals['elastic_modulus_ref_Pa'], vals['yield_strength_ref_Pa']
    force = float(A @ fy)
    e0 = float(max(fy / E))
    if not np.isfinite([force, e0, force * L * e0]).all() or min(force, e0, L) <= 0:
        raise ValueError('invalid diagnostic scale')
    scale = np.array([force, force * radius, force * radius])
    qs = scale[[0, 1, 2, 1, 2]]
    es = e0 / np.array([1.0, radius, radius])
    ep = np.empty((m, n))
    C, p = np.zeros((3 * m, m * n + 5)), np.zeros(3 * m)
    H, c = np.zeros(m * n + 5), np.zeros(m * n + 5)
    energy = force * L * e0
    c[-5:] = -d[:5] * qs / energy
    compat = np.zeros((5, 3 * m))
    for i, ((t, w), s, old) in enumerate(
        zip(element.rule, element._stations, parent.stations, strict=True)
    ):
        for j, block in enumerate(old.blocks):
            if not np.all(block.temperature_C == 20.0):
                raise ValueError('ambient parent required')
            idx = s.layout.material_index == j
            ep[i, idx] = block.field('strain_plastic')
        # Invoke original material validation before independent optimization.
        s.evaluate(parent.station_strains[i], np.full(n, 20.0), old, np.full(n, 20.0), dt_s=dt_s)
        b, part = force_interpolation(L, t, q)
        row, col = slice(3 * i, 3 * i + 3), slice(n * i, n * i + n)
        C[row, col] = B.T * (A * fy)[None, :] / scale[:, None]
        C[row, -5:] = -b * qs[None, :] / scale[:, None]
        p[row] = part / scale
        H[col] = L * w * A * fy**2 / E / energy
        c[col] = L * w * A * ep[i] * fy / energy
        compat[:, row] = L * w * b.T * es[None, :]
    lo = np.r_[-np.ones(m * n), np.full(5, -np.inf)]
    hi = -lo
    res = minimize(
        lambda x: 0.5 * np.dot(H * x, x) + c @ x,
        np.zeros(m * n + 5),
        jac=lambda x: H * x + c,
        method='SLSQP',
        bounds=Bounds(lo, hi),
        constraints=[LinearConstraint(C, p, p)],
        options={'ftol': 1e-13, 'maxiter': 500},
    )
    if not res.success:
        raise ForceBasedFailure('COMPLEMENTARY_OPTIMIZER_FAILED: ' + str(res.message))
    # Refine the optimizer's active set via equality-constrained quadratic KKT.
    # Least squares is ONLY for this independent algebraic witness, not stiffness.
    active = np.flatnonzero(abs(res.x[: m * n]) >= 1.0 - 1e-7)
    free = np.setdiff1d(np.arange(len(H)), active)
    x = np.zeros_like(H)
    x[active] = np.sign(res.x[active])
    Cf = C[:, free]
    K = np.block([[np.diag(H[free]), Cf.T], [Cf, np.zeros((len(p), len(p)))]])
    rhs = np.r_[-c[free], p - C[:, active] @ x[active]]
    sol = np.linalg.lstsq(K, rhs, rcond=1e-12)[0]
    x[free] = sol[: len(free)]
    if np.max(abs(C @ x - p)) > 1e-10 or np.max(abs(x[: m * n])) > 1.0 + 1e-10:
        raise ForceBasedFailure('COMPLEMENTARY_ACTIVE_SET_UNVERIFIED')
    # Recover compatible strain witness: elastic equality / plastic inequality.
    # Include all compatible station strains in a single LP (zero objective).
    eq, er, ub, ur = list(compat / (L * e0)), list(d[:5] / (L * e0)), [], []
    for i in range(m):
        for j in range(n):
            k = i * n + j
            row = np.zeros(3 * m)
            row[3 * i : 3 * i + 3] = B[j] * es / e0
            val = (ep[i, j] + fy[j] * x[k] / E[j]) / e0
            if k not in active:
                eq.append(row)
                er.append(val)
            elif x[k] > 0:
                ub.append(-row)
                ur.append(-val)
            else:
                ub.append(row)
                ur.append(val)
    lp = linprog(
        np.zeros(3 * m),
        A_eq=eq,
        b_eq=er,
        A_ub=ub or None,
        b_ub=ur or None,
        bounds=[(None, None)] * (3 * m),
        method='highs',
        options={'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9},
    )
    if not lp.success:
        raise ForceBasedFailure('COMPLEMENTARY_STRAIN_WITNESS_FAILED: ' + str(lp.message))
    strains = lp.x.reshape(m, 3) * es
    Q = np.r_[x[-5:] * qs, d[5] * element.rigidity_Nm2 / L]
    results, ranks = [], []
    se, fe = 0.0, 0.0
    for i, ((t, _), s, old) in enumerate(
        zip(element.rule, element._stations, parent.stations, strict=True)
    ):
        r = s.evaluate(strains[i], np.full(n, 20.0), old, np.full(n, 20.0), dt_s=dt_s)
        b, part = force_interpolation(L, t, q)
        fe = max(fe, float(np.max(abs((r.force_basic - b @ Q[:5] - part) / scale))))
        se = max(se, float(np.max(abs(r.stress_Pa / fy - x[i * n : (i + 1) * n]))))
        Kscaled = r.tangent_basic * es[:, None] * es[None, :] / (force * e0)
        ranks.append(int(np.linalg.matrix_rank(Kscaled, tol=1e-10)))
        results.append(r)
    ce = float(np.max(abs(compat @ lp.x - d[:5])) / (L * e0))
    if fe > 1e-9 or ce > 1e-9 or se > 1e-8:
        raise ForceBasedFailure('COMPLEMENTARY_KKT_VERIFICATION_FAILED')
    return ComplementaryDiagnostic(
        tuple(Q.tolist()),
        tuple(map(tuple, strains.tolist())),
        tuple(results),
        tuple(ranks),
        fe,
        ce,
        se,
        tuple(int(sum(i * n <= k < (i + 1) * n for k in active)) for i in range(m)),
    )
