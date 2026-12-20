"""Small-strain local enrichment diagnostic; not registered with global solvers.

See ENRICHED_SECTION_EQUILIBRIUM_SCOPE.md. Basic DOFs and section signs match
fiber_corotational3d. q is a constant force per reference length in LOCAL axes.
The caller must separately account for the standard nodal load work; this
module solves only the additional internal modes and returns internal force.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

# Independent polynomial bubble and Schur condensation derivation; see
# docs/development/ENRICHED_SECTION_EQUILIBRIUM_SCOPE.md.
import math
from dataclasses import dataclass

import numpy as np

from ..materials.steel_batch import SteelHistoryMaterial
from ..sections.fiber3d import FiberSection3D, SectionState3D
from .fiber_corotational3d import basic_interpolation, lobatto_rule


class EnrichmentFailure(RuntimeError):
    """Local numerical failure, not a physical failure or a published trial."""


def _vector(value, size, name):
    x = np.asarray(value)
    if x.shape != (size,) or x.dtype.kind not in 'fiu':
        raise ValueError(f'{name}: real vector of length {size} required')
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError(f'{name}: finite vector required')
    return x.copy()


def _positive(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f'{name}: positive real required')
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name}: positive finite real required')
    return float(value)


def enrichment_interpolation(length_m, station):
    """Strain per internal displacement amplitude (m) in x,y,z order."""
    length = _positive(length_m, 'length_m')
    if (
        isinstance(station, (bool, np.bool_))
        or not isinstance(station, (int, float, np.integer, np.floating))
        or not math.isfinite(station)
        or not 0 <= station <= 1
    ):
        raise ValueError('station must be in [0,1]')
    t = float(station)
    c = (2.0 - 12.0 * t + 12.0 * t * t) / length / length
    return np.array([[(1.0 - 2.0 * t) / length, 0.0, 0.0], [0.0, 0.0, -c], [0.0, c, 0.0]])


@dataclass(frozen=True, slots=True, eq=False)
class EnrichedSectionState:
    element: 'EnrichedSectionElement'
    stations: tuple[SectionState3D, ...]
    _amplitudes: bytes

    @property
    def amplitudes_m(self):
        return np.frombuffer(self._amplitudes, dtype=np.float64)


@dataclass(frozen=True, slots=True, eq=False)
class EnrichedSectionResponse:
    base_state: EnrichedSectionState
    trial_state: EnrichedSectionState
    section_results: tuple
    iterations: int
    scaled_local_residual: float
    _force: bytes
    _tangent: bytes
    _local_residual: bytes

    @property
    def internal_basic_force(self):
        return np.frombuffer(self._force, dtype=np.float64)

    @property
    def condensed_basic_tangent(self):
        return np.frombuffer(self._tangent, dtype=np.float64).reshape(7, 7)

    @property
    def local_residual_N(self):
        return np.frombuffer(self._local_residual, dtype=np.float64)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class EnrichedSectionElement:
    """Three bubble amplitudes, independently owned ambient section stations.

    No global assembly, finite rotation, state publication or release coupling.
    K_aa must be positive definite and reasonably conditioned after diagonal
    equilibration. Local equilibrium alone does not certify pointwise equilibrium.
    """

    length_m: float
    rigidity_Nm2: float
    rule: tuple
    _stations: tuple[FiberSection3D, ...]

    def __init__(self, length_m, section, rigidity_Nm2, count=5):
        if type(section) is not FiberSection3D or any(
            type(m) is not SteelHistoryMaterial for m in section.materials
        ):
            raise ValueError('ambient SteelHistoryMaterial FiberSection3D required')
        if type(count) is not int or count not in (5, 7):
            raise ValueError('5 or 7 Lobatto stations required for enrichment')
        rule = lobatto_rule(count)
        object.__setattr__(self, 'length_m', _positive(length_m, 'length_m'))
        object.__setattr__(self, 'rigidity_Nm2', _positive(rigidity_Nm2, 'rigidity_Nm2'))
        object.__setattr__(self, 'rule', rule)
        object.__setattr__(
            self,
            '_stations',
            tuple(FiberSection3D(section.layout, section.materials) for _ in rule),
        )

    def initialize_state(self):
        return EnrichedSectionState(
            self, tuple(s.initialize_state() for s in self._stations), np.zeros(3).tobytes()
        )

    def _validate_parent(self, parent):
        if (
            type(parent) is not EnrichedSectionState
            or parent.element is not self
            or type(parent.stations) is not tuple
            or len(parent.stations) != len(self.rule)
            or type(parent._amplitudes) is not bytes
            or len(parent._amplitudes) != 24
            or not np.isfinite(parent.amplitudes_m).all()
        ):
            raise ValueError('complete parent for this enrichment element required')
        for s, old in zip(self._stations, parent.stations, strict=True):
            if (
                type(old) is not SectionState3D
                or old.section is not s
                or any(not np.all(b.temperature_C == 20.0) for b in old.blocks)
            ):
                raise ValueError('wrong station owner or nonambient parent')

    def _evaluate(self, d, a, parent, dt_s):
        f, K, results = np.zeros(10), np.zeros((10, 10)), []
        for (t, w), s, old in zip(self.rule, self._stations, parent.stations, strict=True):
            B, torsion = basic_interpolation(self.length_m, t)
            C = np.column_stack((B, enrichment_interpolation(self.length_m, t)))
            temp = np.full(len(s.layout.fiber_id), 20.0)
            out = s.evaluate(C @ np.r_[d, a], temp, old, temp, dt_s=dt_s)
            f += self.length_m * w * (C.T @ out.force_basic)
            K += self.length_m * w * (C.T @ out.tangent_basic @ C)
            results.append(out)
        f[:7] += self.length_m * self.rigidity_Nm2 * (torsion @ d) * torsion
        K[:7, :7] += self.length_m * self.rigidity_Nm2 * np.outer(torsion, torsion)
        if not np.isfinite(f).all() or not np.isfinite(K).all():
            raise EnrichmentFailure('NONFINITE_LOCAL_RESPONSE')
        return f, K, tuple(results)

    @staticmethod
    def _solve_local(K, rhs):
        diag = np.diag(K)
        if not np.isfinite(K).all() or np.any(diag <= 0.0):
            raise EnrichmentFailure('NONPOSITIVE_LOCAL_TANGENT')
        s = np.sqrt(diag)
        normalized = K / s[:, None] / s[None, :]
        # The section tangent is symmetric by construction. Do not silently
        # regularize an unsupported or singular material branch.
        if (
            not np.allclose(normalized, normalized.T, rtol=1e-12, atol=1e-12)
            or np.min(np.linalg.eigvalsh(normalized)) <= 1e-12
        ):
            raise EnrichmentFailure('SINGULAR_OR_ILL_CONDITIONED_LOCAL_TANGENT')
        rhs_scaled = rhs / s if rhs.ndim == 1 else rhs / s[:, None]
        result = np.linalg.solve(normalized, rhs_scaled)
        result = result / s if rhs.ndim == 1 else result / s[:, None]
        if not np.isfinite(result).all():
            raise EnrichmentFailure('NONFINITE_LOCAL_INCREMENT')
        return result

    def evaluate(self, basic_deformation, force_local_N_m, parent, *, dt_s, max_iterations=20):
        """Solve internal modes at fixed basic deformation and constant local q.

        All trial evaluations start at `parent`, including backtracking. The
        final trial is returned only after local residual and tangent checks.
        Caller-selected accepted history is passed explicitly in the next call.
        """
        self._validate_parent(parent)
        d = _vector(basic_deformation, 7, 'basic_deformation')
        q = _vector(force_local_N_m, 3, 'force_local_N_m')
        if type(max_iterations) is not int or not 1 <= max_iterations <= 100:
            raise ValueError('max_iterations must be an integer in [1,100]')
        g = self.length_m * q * np.array([1.0 / 6, 1.0 / 30, 1.0 / 30])
        scale = max(1.0, float(np.linalg.norm(g)))
        if not np.isfinite(g).all() or not math.isfinite(scale):
            raise ValueError('nonfinite local load scale')
        a = parent.amplitudes_m.copy()
        f, K, results = self._evaluate(d, a, parent, dt_s)
        for iteration in range(max_iterations + 1):
            r = f[7:] - g
            norm = float(np.linalg.norm(r)) / scale
            if norm <= 1e-10:
                condensed = K[:7, :7] - K[:7, 7:] @ self._solve_local(K[7:, 7:], K[7:, :7])
                if not np.isfinite(condensed).all():
                    raise EnrichmentFailure('NONFINITE_CONDENSED_TANGENT')
                trial = EnrichedSectionState(
                    self, tuple(x.trial_state for x in results), a.tobytes()
                )
                return EnrichedSectionResponse(
                    parent,
                    trial,
                    results,
                    iteration,
                    norm,
                    f[:7].tobytes(),
                    condensed.tobytes(),
                    r.tobytes(),
                )
            if iteration == max_iterations:
                break
            delta = self._solve_local(K[7:, 7:], -r)
            for cut in range(12):
                candidate = a + (0.5**cut) * delta
                fc, Kc, rc = self._evaluate(d, candidate, parent, dt_s)
                if np.linalg.norm(fc[7:] - g) / scale < norm:
                    a, f, K, results = candidate, fc, Kc, rc
                    break
            else:
                raise EnrichmentFailure('LOCAL_LINE_SEARCH_EXHAUSTED')
        raise EnrichmentFailure('LOCAL_ITERATION_LIMIT')
