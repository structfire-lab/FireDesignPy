"""Isolated small-strain force-based diagnostic. No global solver registration.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

# Literature background: Spacone, Filippou & Taucer (1996), EESD 25, 711-725.
# doi:10.1002/(SICI)1096-9845(199607)25:7<711::AID-EQE576>3.0.CO;2-9.
# Equilibrium/compatibility/flexibility principle; abstracts reviewed, implementation
# independently derived. See docs/FORCE_BASED_SECTION_SCOPE.md and provenance register.
import math
from dataclasses import dataclass

import numpy as np

from ..materials.steel_batch import SteelHistoryMaterial
from ..sections.fiber3d import FiberSection3D, SectionResult3D, SectionState3D
from .enriched_section3d import _positive, _vector
from .fiber_corotational3d import lobatto_rule


class ForceBasedFailure(RuntimeError):
    """Numerical/constitutive inversion failure, not physical collapse."""


# Independent conjugate coordinates: extension, i-y, i-z, j-y, j-z, twist.
_MAP = np.eye(7)[[0, 2, 3, 5, 6, 4]]
_MAP[5, 1] = -1.0
_MAP.setflags(write=False)


def force_interpolation(length_m, station, force_local_N_m):
    """Return b (3x5) and particular section force in N,Nm,Nm."""
    L = _positive(length_m, 'length_m')
    if (
        isinstance(station, (bool, np.bool_))
        or not isinstance(station, (int, float, np.integer, np.floating))
        or not math.isfinite(station)
        or not 0 <= station <= 1
    ):
        raise ValueError('station must be in [0,1]')
    t = float(station)
    q = _vector(force_local_N_m, 3, 'force_local_N_m')
    b = np.array(
        [[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, t - 1.0, 0.0, t, 0.0], [0.0, 0.0, t - 1.0, 0.0, t]]
    )
    p = t * t - t + 1.0 / 6
    part = np.array([q[0] * L * (0.5 - t), -q[2] * L * L * p / 2, q[1] * L * L * p / 2])
    if not np.isfinite(part).all():
        raise ValueError('nonfinite particular force')
    return b, part


def _spd_solve(K, rhs):
    diag = np.diag(K)
    if not np.isfinite(K).all() or np.any(diag <= 0.0):
        raise ForceBasedFailure('NONPOSITIVE_TANGENT')
    s = np.sqrt(diag)
    A = K / s[:, None] / s[None, :]
    if not np.allclose(A, A.T, rtol=1e-12, atol=1e-12) or np.min(np.linalg.eigvalsh(A)) <= 1e-12:
        raise ForceBasedFailure('SINGULAR_OR_ILL_CONDITIONED_TANGENT')
    x = np.linalg.solve(A, rhs / s if rhs.ndim == 1 else rhs / s[:, None])
    x = x / s if rhs.ndim == 1 else x / s[:, None]
    if not np.isfinite(x).all():
        raise ForceBasedFailure('NONFINITE_INCREMENT')
    return x


def _ambient(section):
    if type(section) is not FiberSection3D or any(
        type(m) is not SteelHistoryMaterial for m in section.materials
    ):
        raise ValueError('ambient SteelHistoryMaterial FiberSection3D required')


@dataclass(frozen=True, slots=True, eq=False)
class SectionInverse:
    result: SectionResult3D
    _strain: bytes
    _flexibility: bytes
    scaled_residual: float
    iterations: int
    roundoff_limited: bool = False
    roundoff_allowance: float = 0.0

    @property
    def strain_basic(self):
        return np.frombuffer(self._strain, dtype=np.float64)

    @property
    def flexibility(self):
        return np.frombuffer(self._flexibility, dtype=np.float64).reshape(3, 3)


def _zero_force_roundoff(section, parent, result, strain, scale, delta):
    """Limited stagnation screen for exact-zero, fully elastic unloading only.

    Estimate cancellation in b@strain - plastic_old and force summation. This is
    not a constitutive correction or a certified forward error bound.
    """
    y, z = section.layout.centroid_loc_yz_m.T
    b = np.column_stack((np.ones(len(y)), z, -y))
    E = np.empty(len(y))
    fy = np.empty(len(y))
    plastic = np.empty(len(y))
    for mat, idx, old, response in zip(
        section.materials,
        section._partitions(),
        parent.blocks,
        result.material_response,
        strict=True,
    ):
        vals = dict(mat.parameter_definition.values)
        E[idx] = vals['elastic_modulus_ref_Pa']
        fy[idx] = vals['yield_strength_ref_Pa']
        plastic[idx] = old.field('strain_plastic')
        if not np.all(response.tangent_Pa == E[idx]):
            return 0.0
    eps = np.finfo(np.float64).eps
    strain_scale = max(fy / E) / scale
    if np.any(abs(delta) > 8 * eps * np.maximum(abs(strain), strain_scale)):
        return 0.0
    magnitude = E * (abs(b) @ abs(strain) + abs(plastic)) + abs(result.stress_Pa)
    allowance = 8 * eps * np.linalg.norm((abs(b).T @ (section.layout.area_m2 * magnitude)) / scale)
    cap = 1e-13 * float(section.layout.area_m2 @ fy)
    return float(min(allowance, cap)) if np.isfinite(allowance) else 0.0


def invert_section(section, target, parent, initial_strain, *, dt_s, max_iterations=30):
    """Invert N,My,Mz using fixed parent material history, no stiffness floor."""
    _ambient(section)
    if (
        type(parent) is not SectionState3D
        or parent.section is not section
        or any(not np.all(b.temperature_C == 20.0) for b in parent.blocks)
    ):
        raise ValueError('ambient section parent required')
    if type(max_iterations) is not int or not 1 <= max_iterations <= 100:
        raise ValueError('max_iterations must be integer in [1,100]')
    f = _vector(target, 3, 'target')
    e = _vector(initial_strain, 3, 'initial_strain')
    radius = float(np.max(np.abs(section.layout.centroid_loc_yz_m)))
    if radius <= 0.0:
        raise ForceBasedFailure('ZERO_SECTION_RADIUS')
    scale = np.array([1.0, radius, radius])
    denom = max(1.0, float(np.linalg.norm(f / scale)))
    if not math.isfinite(denom):
        raise ValueError('nonfinite force scale')
    temp = np.full(len(section.layout.fiber_id), 20.0)

    def evaluate(v):
        r = section.evaluate(v, temp, parent, temp, dt_s=dt_s)
        err = float(np.linalg.norm((r.force_basic - f) / scale)) / denom
        # Reject singular branches even at exact equilibrium (no unique inverse).
        F = _spd_solve(r.tangent_basic, np.eye(3))
        return r, err, F

    r, norm, F = evaluate(e)
    for it in range(max_iterations + 1):
        if norm <= 1e-11:
            return SectionInverse(r, e.tobytes(), F.tobytes(), norm, it)
        if it == max_iterations:
            break
        delta = F @ (f - r.force_basic)
        for cut in range(20):
            ec = e + 0.5**cut * delta
            try:
                rc, nc, Fc = evaluate(ec)
            except ForceBasedFailure:
                continue
            if nc < norm:
                e, r, norm, F = ec, rc, nc, Fc
                break
        else:
            if np.all(f == 0.0):
                allowance = _zero_force_roundoff(section, parent, r, e, scale, delta)
                if allowance > 0.0 and norm <= 1e-11 + allowance:
                    return SectionInverse(r, e.tobytes(), F.tobytes(), norm, it, True, allowance)
            raise ForceBasedFailure('SECTION_LINE_SEARCH_EXHAUSTED')
    raise ForceBasedFailure('SECTION_ITERATION_LIMIT')


@dataclass(frozen=True, slots=True, eq=False)
class ForceBasedState:
    element: 'ForceBasedSectionElement'
    stations: tuple[SectionState3D, ...]
    _strains: bytes
    _forces: bytes

    @property
    def station_strains(self):
        return np.frombuffer(self._strains, dtype=np.float64).reshape(-1, 3)

    @property
    def independent_force(self):
        return np.frombuffer(self._forces, dtype=np.float64)


@dataclass(frozen=True, slots=True, eq=False)
class ForceBasedResponse:
    base_state: ForceBasedState
    trial_state: ForceBasedState
    inversions: tuple[SectionInverse, ...]
    _deformation: bytes
    _flexibility: bytes
    _tangent: bytes
    scaled_compatibility_residual: float
    iterations: int

    @property
    def independent_deformation(self):
        return np.frombuffer(self._deformation, dtype=np.float64)

    @property
    def flexibility(self):
        return np.frombuffer(self._flexibility, dtype=np.float64).reshape(6, 6)

    @property
    def independent_tangent(self):
        return np.frombuffer(self._tangent, dtype=np.float64).reshape(6, 6)

    @property
    def internal_basic_force(self):
        return np.frombuffer(
            (_MAP.T @ self.trial_state.independent_force).tobytes(), dtype=np.float64
        )

    @property
    def basic_tangent(self):
        return np.frombuffer(
            (_MAP.T @ self.independent_tangent @ _MAP).tobytes(), dtype=np.float64
        ).reshape(7, 7)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class ForceBasedSectionElement:
    length_m: float
    rigidity_Nm2: float
    rule: tuple
    _stations: tuple[FiberSection3D, ...]

    def __init__(self, length_m, section, rigidity_Nm2, count=5):
        _ambient(section)
        if type(count) is not int or count not in (5, 7):
            raise ValueError('5 or 7 Lobatto stations required')
        object.__setattr__(self, 'length_m', _positive(length_m, 'length_m'))
        object.__setattr__(self, 'rigidity_Nm2', _positive(rigidity_Nm2, 'rigidity_Nm2'))
        object.__setattr__(self, 'rule', lobatto_rule(count))
        object.__setattr__(
            self,
            '_stations',
            tuple(FiberSection3D(section.layout, section.materials) for _ in self.rule),
        )

    def initialize_state(self):
        return ForceBasedState(
            self,
            tuple(s.initialize_state() for s in self._stations),
            np.zeros((len(self.rule), 3)).tobytes(),
            np.zeros(6).tobytes(),
        )

    def _validate(self, parent):
        if (
            type(parent) is not ForceBasedState
            or parent.element is not self
            or type(parent.stations) is not tuple
            or len(parent.stations) != len(self.rule)
            or type(parent._strains) is not bytes
            or len(parent._strains) != len(self.rule) * 24
            or type(parent._forces) is not bytes
            or len(parent._forces) != 48
            or not np.isfinite(parent.station_strains).all()
            or not np.isfinite(parent.independent_force).all()
        ):
            raise ValueError('complete parent for this element required')
        for s, old in zip(self._stations, parent.stations, strict=True):
            if type(old) is not SectionState3D or old.section is not s:
                raise ValueError('wrong station owner')

    def _evaluate(self, Q, q, parent, dt_s):
        v, F, inversions = np.zeros(6), np.zeros((6, 6)), []
        for i, ((t, w), s, old) in enumerate(
            zip(self.rule, self._stations, parent.stations, strict=True)
        ):
            b, part = force_interpolation(self.length_m, t, q)
            r = invert_section(s, b @ Q[:5] + part, old, parent.station_strains[i], dt_s=dt_s)
            v[:5] += self.length_m * w * (b.T @ r.strain_basic)
            F[:5, :5] += self.length_m * w * (b.T @ r.flexibility @ b)
            inversions.append(r)
        F[5, 5] = self.length_m / self.rigidity_Nm2
        v[5] = F[5, 5] * Q[5]
        K = _spd_solve(F, np.eye(6))
        if not np.isfinite(v).all():
            raise ForceBasedFailure('NONFINITE_COMPATIBILITY')
        return v, F, K, tuple(inversions)

    def _response(self, Q, parent, values, norm, it):
        v, F, K, inv = values
        trial = ForceBasedState(
            self,
            tuple(r.result.trial_state for r in inv),
            np.stack([r.strain_basic for r in inv]).tobytes(),
            Q.tobytes(),
        )
        return ForceBasedResponse(
            parent, trial, inv, v.tobytes(), F.tobytes(), K.tobytes(), norm, it
        )

    def evaluate_force(self, independent_force, force_local_N_m, parent, *, dt_s):
        self._validate(parent)
        Q = _vector(independent_force, 6, 'independent_force')
        q = _vector(force_local_N_m, 3, 'force_local_N_m')
        return self._response(Q, parent, self._evaluate(Q, q, parent, dt_s), 0.0, 0)

    def evaluate(self, basic_deformation, force_local_N_m, parent, *, dt_s, max_iterations=30):
        """Outer compatibility solve; every section trial uses the original parent."""
        self._validate(parent)
        d = _MAP @ _vector(basic_deformation, 7, 'basic_deformation')
        q = _vector(force_local_N_m, 3, 'force_local_N_m')
        if type(max_iterations) is not int or not 1 <= max_iterations <= 100:
            raise ValueError('max_iterations must be integer in [1,100]')
        scales = np.array([1.0, *([self.length_m] * 5)])
        denom = max(1e-3, float(np.linalg.norm(d * scales)))
        if not math.isfinite(denom):
            raise ValueError('nonfinite deformation scale')
        Q = parent.independent_force.copy()
        values = self._evaluate(Q, q, parent, dt_s)
        for it in range(max_iterations + 1):
            v, F, K, inv = values
            norm = float(np.linalg.norm((v - d) * scales)) / denom
            if norm <= 1e-10:
                return self._response(Q, parent, values, norm, it)
            if it == max_iterations:
                break
            delta = K @ (d - v)
            for cut in range(20):
                Qc = Q + 0.5**cut * delta
                try:
                    vc = self._evaluate(Qc, q, parent, dt_s)
                except ForceBasedFailure:
                    continue
                if np.linalg.norm((vc[0] - d) * scales) / denom < norm:
                    Q, values = Qc, vc
                    break
            else:
                raise ForceBasedFailure('COMPATIBILITY_LINE_SEARCH_EXHAUSTED')
        raise ForceBasedFailure('COMPATIBILITY_ITERATION_LIMIT')
