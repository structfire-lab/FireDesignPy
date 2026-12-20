"""Independent exact planar small-slope elastic beam-column boundary solution.

Prescribed constant compression (positive) or tension (negative); no production
solver or nonlinear element registration. Work conjugate end actions are
[-V_i,-M_i,V_j,M_j] for [v_i,theta_i,v_j,theta_j].

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

# Independent derivation of EI*d^4v/ds^4 + P*d^2v/ds^2 = q.
# See docs/ELASTIC_STABILITY_REFERENCE_SCOPE.md; no third-party source adopted.
from dataclasses import dataclass
from numbers import Real

import numpy as np
from scipy.linalg import expm


@dataclass(frozen=True)
class ElasticStabilityReference:
    length_m: float
    rigidity_N_m2: float
    compression_N: float
    uniform_load_N_m: float = 0.0

    def __post_init__(self):
        vals = (self.length_m, self.rigidity_N_m2, self.compression_N, self.uniform_load_N_m)
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) for v in vals):
            raise ValueError('real scalar input required')
        if not np.isrealobj(vals) or not np.all(np.isfinite(vals)):
            raise ValueError('finite real input required')
        if self.length_m <= 0 or self.rigidity_N_m2 <= 0:
            raise ValueError('positive length and rigidity required')
        if not np.isfinite(self.p) or abs(self.p) > 16 or not np.isfinite(self.q):
            raise ValueError('outside nondimensional research scope')

    @property
    def p(self):
        return (self.compression_N / self.rigidity_N_m2) * self.length_m**2

    @property
    def q(self):
        return (self.uniform_load_N_m / self.rigidity_N_m2) * self.length_m**3

    def _transfer(self, station):
        # augmented constant forcing, dimensionless coordinate xi = s/L
        matrix = np.array(
            [
                [0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, -self.p, 0.0, -1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, -self.q],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        )
        return expm(float(station) * matrix)

    def _initial_maps(self):
        """Affine initial state as function of physical end DOFs."""
        end = self._transfer(1.0)
        block = end[:2, 2:4]
        if np.linalg.cond(block) > 1e10:
            raise ValueError('ill-conditioned boundary elimination')
        scale = np.diag([1 / self.length_m, 1.0, 1 / self.length_m, 1.0])
        initial = np.zeros((5, 5))
        initial[:2, :4] = scale[:2]
        initial[2:4, :4] = np.linalg.solve(block, scale[2:] - end[:2, :2] @ scale[:2])
        initial[2:4, 4] = np.linalg.solve(block, -end[:2, 4])
        initial[4, 4] = 1.0
        return initial, end

    def end_system(self):
        """Return K and affine r0 such that end residual = K @ dofs + r0."""
        initial, end = self._initial_maps()
        final = end @ initial
        L, EI = self.length_m, self.rigidity_N_m2
        actions = np.vstack(
            [-initial[3] * EI / L**2, -initial[2] * EI / L, final[3] * EI / L**2, final[2] * EI / L]
        )
        return actions[:, :4], actions[:, 4]

    def sections(self, dofs, stations):
        """Rows [v_m, slope_rad, M_Nm, generalized_shear_N, physical_shear_N].

        Stations are normalized reference coordinates. Physical shear here means
        -EI*v''' = V + P*v', not the generalized boundary force V.
        """
        d = np.asarray(dofs)
        x = np.asarray(stations)
        if (
            d.shape != (4,)
            or x.ndim != 1
            or not len(x)
            or not np.isrealobj(d)
            or not np.isrealobj(x)
            or not np.all(np.isfinite(d))
            or not np.all(np.isfinite(x))
            or np.any(x < 0)
            or np.any(x > 1)
        ):
            raise ValueError('invalid end dofs or normalized stations')
        initial, _ = self._initial_maps()
        state = initial @ np.r_[d, 1.0]
        values = np.array([(self._transfer(t) @ state)[:4] for t in x])
        values *= [
            self.length_m,
            1.0,
            self.rigidity_N_m2 / self.length_m,
            self.rigidity_N_m2 / self.length_m**2,
        ]
        return np.column_stack([values, values[:, 3] + self.compression_N * values[:, 1]])
