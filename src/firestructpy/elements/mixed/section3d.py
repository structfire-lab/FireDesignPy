"""Small-strain mixed station equilibrium/compatibility research; not a global element.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

# Extends our force_based_section3d equilibrium interpolation (literature background:
# Spacone, Filippou & Taucer 1996; see its citation and FORCE_BASED_SECTION_SCOPE.md).
# Simultaneous weighted saddle-point equations are an independent derivation, not
# an implementation of the cited paper's algorithm. See docs/MIXED_SECTION_SCOPE.md.
from dataclasses import dataclass

import numpy as np

from ...core.errors import InputError
from ..enriched_section3d import _vector
from ..force_based_section3d import (
    _MAP,
    ForceBasedFailure,
    ForceBasedSectionElement,
    ForceBasedState,
    force_interpolation,
)


@dataclass(frozen=True, slots=True, eq=False)
class MixedSectionResponse:
    base_state: ForceBasedState
    trial_state: ForceBasedState
    section_results: tuple
    _tangent: bytes
    equilibrium_error: float
    compatibility_error: float
    station_ranks: tuple
    mixed_relative_singular_value: float
    iterations: int
    _load_gradient: bytes
    _load_tangent: bytes
    _basic_load_tangent: bytes
    _load_basic_tangent: bytes

    @property
    def load_gradient_m2(self):
        return np.frombuffer(self._load_gradient, dtype=np.float64)

    @property
    def load_tangent(self):
        return np.frombuffer(self._load_tangent, dtype=np.float64).reshape(3, 3)

    @property
    def basic_load_tangent(self):
        return np.frombuffer(self._basic_load_tangent, dtype=np.float64).reshape(7, 3)

    @property
    def load_basic_tangent(self):
        return np.frombuffer(self._load_basic_tangent, dtype=np.float64).reshape(3, 7)

    @property
    def independent_tangent(self):
        return np.frombuffer(self._tangent, dtype=np.float64).reshape(6, 6)

    @property
    def basic_tangent(self):
        return np.frombuffer(
            (_MAP.T @ self.independent_tangent @ _MAP).tobytes(), dtype=np.float64
        ).reshape(7, 7)

    @property
    def internal_basic_force(self):
        return _MAP.T @ self.trial_state.independent_force


def _solve(J, rhs):
    if not np.isfinite(J).all() or not np.isfinite(rhs).all():
        raise ForceBasedFailure('MIXED_NONFINITE_SYSTEM')
    sv = np.linalg.svd(J, compute_uv=False)
    ratio = float(sv[-1] / sv[0]) if sv[0] > 0 else 0.0
    if not np.isfinite(ratio) or ratio <= 1e-12:
        raise ForceBasedFailure('MIXED_SINGULAR_JACOBIAN')
    x = np.linalg.solve(J, rhs)
    if not np.isfinite(x).all():
        raise ForceBasedFailure('MIXED_NONFINITE_INCREMENT')
    return x, ratio


def evaluate_mixed(element, basic_deformation, force_local_N_m, parent, *, dt_s, max_iterations=50):
    """Simultaneously solve station strains and forces, retaining the fixed parent."""
    if type(element) is not ForceBasedSectionElement:
        raise ValueError('exact research element required')
    element._validate(parent)
    if type(max_iterations) is not int or not 1 <= max_iterations <= 100:
        raise ValueError('max_iterations must be integer in [1,100]')
    d = _MAP @ _vector(basic_deformation, 7, 'basic_deformation')
    q = _vector(force_local_N_m, 3, 'force_local_N_m')
    L = element.length_m
    sec = element._stations[0]
    n, m = len(sec.layout.fiber_id), len(element.rule)
    radius = float(np.max(abs(sec.layout.centroid_loc_yz_m)))
    if radius <= 0:
        raise ForceBasedFailure('ZERO_SECTION_RADIUS')
    E, fy = np.empty(n), np.empty(n)
    for j, mat in enumerate(sec.materials):
        idx = sec.layout.material_index == j
        vals = dict(mat.parameter_definition.values)
        E[idx], fy[idx] = vals['elastic_modulus_ref_Pa'], vals['yield_strength_ref_Pa']
    force, e0 = float(sec.layout.area_m2 @ fy), float(max(fy / E))
    fs = force * np.array([1.0, radius, radius])
    es = e0 / np.array([1.0, radius, radius])
    qs = fs[[0, 1, 2, 1, 2]]
    ds = L * e0 * force / qs
    if not np.isfinite(np.r_[fs, es, qs, ds]).all() or min(*fs, *es, *ds) <= 0:
        raise ValueError('invalid mixed scales')
    temp = np.full(n, 20.0)
    if any(not np.all(b.temperature_C == 20.0) for s in parent.stations for b in s.blocks):
        raise ValueError('ambient parent required')
    B = [force_interpolation(L, t, q) for t, _ in element.rule]
    P = [
        np.column_stack([force_interpolation(L, t, u)[1] for u in np.eye(3)])
        for t, _ in element.rule
    ]
    x = np.r_[(parent.station_strains / es).ravel(), parent.independent_force[:5] / qs]
    size = 3 * m + 5

    def evaluate(x):
        J, residual = np.zeros((size, size)), np.zeros(size)
        Q = x[-5:] * qs
        v = np.zeros(5)
        results = []
        ranks = []
        eq = 0.0
        for i, (((_, w), s, old), (b, part)) in enumerate(
            zip(zip(element.rule, element._stations, parent.stations, strict=True), B, strict=True)
        ):
            ix = slice(3 * i, 3 * i + 3)
            strain = x[ix] * es
            r = s.evaluate(strain, temp, old, temp, dt_s=dt_s)
            re = (r.force_basic - b @ Q - part) / fs
            eq = max(eq, float(np.max(abs(re))))
            residual[ix] = w * re
            ks = r.tangent_basic * es[None, :] / fs[:, None]
            coupling = b * qs[None, :] / fs[:, None]
            J[ix, ix] = w * ks
            J[ix, -5:] = -w * coupling
            J[-5:, ix] = -w * coupling.T
            v += L * w * (b.T @ strain)
            results.append(r)
            ranks.append(int(np.linalg.matrix_rank(ks, tol=1e-10)))
        residual[-5:] = (d[:5] - v) / ds
        ce = float(np.max(abs(residual[-5:])))
        norm = float(np.linalg.norm(residual))
        if not np.isfinite([eq, ce, norm]).all():
            raise ForceBasedFailure('MIXED_NONFINITE_RESIDUAL')
        return residual, J, eq, ce, norm, tuple(results), tuple(ranks)

    values = evaluate(x)
    for it in range(max_iterations + 1):
        residual, J, eq, ce, norm, results, ranks = values
        if max(eq, ce) <= 1e-10:
            rhs = np.zeros((size, 8))
            rhs[-5:, :5] = -np.diag(1 / ds)
            for i, ((_, w), p) in enumerate(zip(element.rule, P, strict=True)):
                rhs[3 * i : 3 * i + 3, 5:] = w * p / fs[:, None]
            derivative, ratio = _solve(J, rhs)
            K = np.zeros((6, 6))
            K[:5, :5] = qs[:, None] * derivative[-5:, :5]
            Qq = np.zeros((6, 3))
            Qq[:5] = qs[:, None] * derivative[-5:, 5:]
            g, gq, gd = np.zeros(3), np.zeros((3, 3)), np.zeros((3, 6))
            for i, ((_, w), p) in enumerate(zip(element.rule, P, strict=True)):
                ix = slice(3 * i, 3 * i + 3)
                de = es[:, None] * derivative[ix, :]
                g -= L * w * (p.T @ (x[ix] * es))
                gq -= L * w * (p.T @ de[:, 5:])
                gd[:, :5] -= L * w * (p.T @ de[:, :5])
            K[5, 5] = element.rigidity_Nm2 / L
            Q = np.r_[x[-5:] * qs, d[5] * K[5, 5]]
            strains = x[:-5].reshape(m, 3) * es
            if not all(np.isfinite(a).all() for a in (Q, K, strains, Qq, g, gq, gd)):
                raise ForceBasedFailure("MIXED_NONFINITE_RESULT")
            trial = ForceBasedState(
                element, tuple(r.trial_state for r in results), strains.tobytes(), Q.tobytes()
            )
            return MixedSectionResponse(
                parent,
                trial,
                results,
                K.tobytes(),
                eq,
                ce,
                ranks,
                ratio,
                it,
                g.tobytes(),
                gq.tobytes(),
                (_MAP.T @ Qq).tobytes(),
                (gd @ _MAP).tobytes(),
            )
        if it == max_iterations:
            break
        delta, _ = _solve(J, -residual)
        for cut in range(24):
            trial = x + 2.0 ** (-cut) * delta
            try:
                tv = evaluate(trial)
            except InputError as exc:
                if exc.code != "STEEL_DOMAIN" or exc.field not in (
                    "strain_total",
                    "strain_plastic_accumulated",
                ):
                    raise
                continue
            if tv[4] < norm:
                # Do not accept a non-invertible intermediate chart.
                try:
                    _solve(tv[1], np.zeros(size))
                except ForceBasedFailure:
                    continue
                x, values = trial, tv
                break
        else:
            raise ForceBasedFailure('MIXED_LINE_SEARCH_EXHAUSTED')
    raise ForceBasedFailure('MIXED_ITERATION_LIMIT')
