"""Ambient mixed fiber-bowing residual and Jacobian, not a production element.

Independent derivation: docs/FIBER_BOWING_MIXED_SCOPE.md, coordinates and virtual work.
Background: Spacone et al. (1996), Crisfield (1990); prior abstract-level provenance in
AMBIENT_MIXED_RESEARCH_REFERENCES.md. No external element algorithm is reproduced.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss

from ...core.errors import InputError, IntegrationError, NumericalFailure
from ...sections.fiber3d import FiberSection3D, SectionResult3D, SectionState3D
from ..bowing.failure_diagnostics import station_diagnostic
from ..coupled_elastic_bowing3d import _basic_vector, _basis, _matrices
from ..enriched_section3d import _positive, _vector
from ..fiber_corotational3d import lobatto_rule
from ..force_based_section3d import _ambient


def _immutable(array):
    return np.frombuffer(np.asarray(array, dtype=np.float64).tobytes(), dtype=np.float64).reshape(
        array.shape
    )


@dataclass(frozen=True, slots=True, eq=False)
class FiberBowingParent:
    element: 'MixedFiberBowing3D'
    stations: tuple[SectionState3D, ...]


@dataclass(frozen=True, slots=True, eq=False)
class FiberBowingAssembly:
    """Off-equilibrium evaluation; section trials are not accepted element states."""

    parent: FiberBowingParent
    section_results: tuple[SectionResult3D, ...]
    residual: np.ndarray
    jacobian: np.ndarray
    extension_m: float
    station_strains: np.ndarray
    coordinate_scale: np.ndarray
    energy_scale_J: float

    @property
    def scaled_residual(self):
        return _immutable(self.residual * self.coordinate_scale / self.energy_scale_J)

    @property
    def scaled_jacobian(self):
        scale = self.coordinate_scale
        return _immutable(self.jacobian * scale[:, None] * scale[None, :] / self.energy_scale_J)


class MixedFiberBowing3D:
    """Seven basic DOFs, internal bubbles, independent axial strains, common tensile N."""

    def __init__(self, length_m, section, rigidity_Nm2, *, bubbles=3, stations=7):
        self.length_m = _positive(length_m, 'length_m')
        self.rigidity_Nm2 = _positive(rigidity_Nm2, 'rigidity_Nm2')
        _ambient(section)
        if type(bubbles) is not int or not 0 <= bubbles <= 3:
            raise ValueError('0 to 3 bubbles per plane required')
        if type(stations) is not int or stations not in (5, 7, 12):
            raise ValueError('5/7 Lobatto or 12 Gauss stations required')
        self.bubbles = bubbles
        self.nz = 7 + 2 * bubbles
        self.size = self.nz + stations + 1
        if stations == 12:
            t, w = leggauss(12)
            self.rule = tuple(zip((t + 1) / 2, w / 2, strict=True))
        else:
            self.rule = lobatto_rule(stations)
        # Distinct section identities prevent accidental station history exchange.
        self._stations = tuple(FiberSection3D(section.layout, section.materials) for _ in self.rule)
        L = self.length_m
        radius = float(np.max(np.abs(section.layout.centroid_loc_yz_m)))
        if radius <= 0:
            raise ValueError('positive section radius required')
        E, fy = np.empty(len(section.layout.fiber_id)), np.empty(len(section.layout.fiber_id))
        for m, idx in zip(section.materials, section._partitions(), strict=True):
            values = dict(m.parameter_definition.values)
            E[idx], fy[idx] = values['elastic_modulus_ref_Pa'], values['yield_strength_ref_Pa']
        e0, force = float(np.max(fy / E)), float(section.layout.area_m2 @ fy)
        self.energy_scale_J = L * e0 * force
        scales = np.r_[L * e0, np.full(self.nz - 1, L * e0 / radius), np.full(stations, e0), force]
        if (
            not np.isfinite(np.r_[scales, self.energy_scale_J]).all()
            or min(*scales, self.energy_scale_J) <= 0
        ):
            raise ValueError('invalid coordinate scales')
        self.coordinate_scale = _immutable(scales)
        basis = _basis(bubbles)
        gram, _ = _matrices(bubbles)
        G = np.zeros((self.nz, self.nz))
        C = np.zeros((stations, 2, self.nz))
        for plane, ids in enumerate(
            ([2, 5, *range(7, 7 + bubbles)], [3, 6, *range(7 + bubbles, self.nz)])
        ):
            G[np.ix_(ids, ids)] = L * gram
            for j, (t, _) in enumerate(self.rule):
                C[j, plane, ids] = [p.deriv(2)(t) / L for p in basis]
        twist = np.zeros(self.nz)
        twist[[1, 4]] = [-1.0, 1.0]
        self.G = _immutable(G)
        self.C = _immutable(C)
        self.Kt = _immutable(self.rigidity_Nm2 / L * np.outer(twist, twist))
        if not all(np.isfinite(a).all() for a in (self.G, self.C, self.Kt)):
            raise ValueError('nonfinite geometry operators')

    def initialize_state(self):
        return FiberBowingParent(self, tuple(s.initialize_state() for s in self._stations))

    def assemble(self, basic, modes, axial_strains, axial_force_N, parent, *, dt_s):
        """Evaluate [z, eta, N] residual/J from one fixed ambient parent.

        r_z leading rows are basic-force candidates, not equilibrated forces until
        every internal residual vanishes. No Newton, condensation or commit here.
        """
        d = _basic_vector(basic)
        L = self.length_m
        if abs(d[0] / L) > 0.01 or np.max(np.abs(d[[2, 3, 5, 6]])) > 0.2:
            raise ValueError('outside small-local-strain/slope research scope')
        z = np.r_[d, _vector(modes, 2 * self.bubbles, 'modes')]
        eta = _vector(axial_strains, len(self.rule), 'axial_strains')
        N = _vector([axial_force_N], 1, 'axial_force_N')[0]
        if (
            type(parent) is not FiberBowingParent
            or parent.element is not self
            or type(parent.stations) is not tuple
            or len(parent.stations) != len(self.rule)
            or any(
                type(old) is not SectionState3D
                or old.section is not s
                or any(not np.all(b.temperature_C == 20.0) for b in old.blocks)
                for s, old in zip(self._stations, parent.stations, strict=True)
            )
        ):
            raise ValueError('station-specific ambient parent required')
        a = z[0] + 0.5 * z @ self.G @ z
        g = self.G @ z
        g[0] += 1.0
        nz = self.nz
        r, J = np.zeros(self.size), np.zeros((self.size, self.size))
        r[:nz] = self.Kt @ z + N * g
        r[-1] = a
        # One differentiation of N*g supplies the only local geometric term.
        J[:nz, :nz] = self.Kt + N * self.G
        J[:nz, -1] = J[-1, :nz] = g
        results, strains = [], []
        for j, ((xi, w), C, s, old) in enumerate(
            zip(self.rule, self.C, self._stations, parent.stations, strict=True)
        ):
            ell, k = L * w, nz + j
            strain = np.r_[eta[j], C @ z]
            temp = np.full(len(s.layout.fiber_id), 20.0)
            try:
                sr = s.evaluate(strain, temp, old, temp, dt_s=dt_s)
            except (InputError, IntegrationError, NumericalFailure) as exc:
                exc.bowing_station = station_diagnostic(j, xi, strain, s.layout, exc.point_ids)
                raise
            f, D = sr.force_basic, sr.tangent_basic
            r[:nz] += ell * (C.T @ f[1:])
            r[k] = ell * (f[0] - N)
            r[-1] -= ell * eta[j]
            J[:nz, :nz] += ell * (C.T @ D[1:, 1:] @ C)
            J[:nz, k] = ell * (C.T @ D[1:, 0])
            J[k, :nz] = ell * (D[0, 1:] @ C)
            J[k, k] = ell * D[0, 0]
            J[k, -1] = J[-1, k] = -ell
            results.append(sr)
            strains.append(strain)
        if not np.isfinite(a) or not all(np.isfinite(v).all() for v in (r, J, strains)):
            raise ValueError('nonfinite mixed assembly')
        return FiberBowingAssembly(
            parent,
            tuple(results),
            _immutable(r),
            _immutable(J),
            float(a),
            _immutable(np.array(strains)),
            self.coordinate_scale,
            self.energy_scale_J,
        )
