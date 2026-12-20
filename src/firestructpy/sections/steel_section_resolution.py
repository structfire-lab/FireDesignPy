"""Research deformation-controlled quadrature screen; not a member strength model.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad_vec

from ..materials.steel_batch import SteelHistoryMaterial
from .fiber3d import FiberSection3D
from .steel_section_quadrature import chs_section, h_section, rhs_section

E_PA = 210e9
FY_PA = 275e6
YIELD_STRAIN = FY_PA / E_PA
LEVELS = (1, 2, 4, 8, 16, 32)


@dataclass(frozen=True)
class ResearchProfile:
    name: str
    shape: str
    depth_m: float
    width_m: float
    wall_m: float
    flange_m: float
    radius_m: float
    torsion_m4: float
    length_m: float

    @property
    def area_m2(self):
        h, b, t, f, r = self.depth_m, self.width_m, self.wall_m, self.flange_m, self.radius_m
        if self.shape == 'H':
            return 2 * b * f + (h - 2 * f) * t + (4 - np.pi) * r * r
        if self.shape == 'RHS':
            return h * b - (h - 2 * t) * (b - 2 * t) - (4 - np.pi) * (r * r - (r - t) ** 2)
        return np.pi / 4 * (h * h - (h - 2 * t) ** 2)

    def geometry(self, subdivisions, *, region_rules=None):
        if self.shape == 'H':
            return h_section(
                self.depth_m,
                self.width_m,
                self.wall_m,
                self.flange_m,
                fillet_radius_m=self.radius_m,
                subdivisions=subdivisions,
                region_rules=region_rules,
            )
        if self.shape == 'RHS':
            return rhs_section(
                self.depth_m,
                self.width_m,
                self.wall_m,
                outer_radius_m=self.radius_m,
                subdivisions=subdivisions,
                region_rules=region_rules,
            )
        return chs_section(
            self.depth_m, self.wall_m, subdivisions=subdivisions, region_rules=region_rules
        )


# Nominal dimensions, not as-built specimens. W circular root proxy uses kdes - tf.
_IN = 0.0254
PROFILES = (
    ResearchProfile(
        'w10x68_sharp', 'H', 10.4 * _IN, 10.1 * _IN, 0.47 * _IN, 0.77 * _IN, 0.0, 3.56 * _IN**4, 1.6
    ),
    ResearchProfile(
        'w10x68_root_proxy',
        'H',
        10.4 * _IN,
        10.1 * _IN,
        0.47 * _IN,
        0.77 * _IN,
        0.50 * _IN,
        3.56 * _IN**4,
        1.6,
    ),
    ResearchProfile('rhs250x150x8', 'RHS', 0.25, 0.15, 0.008, 0.0, 0.020, 5050e-8, 2.5),
    ResearchProfile(
        'chs219p1x8',
        'CHS',
        0.2191,
        0.2191,
        0.008,
        0.0,
        0.0,
        np.pi / 32 * (0.2191**4 - 0.2031**4),
        2.5,
    ),
)
# [axial strain, ky*half_width, kz*half_depth] / yield strain.
PATHS = {
    'strong': (
        (0, 0, 0),
        (-0.2, 0, 0.6),
        (-0.4, 0, 1.3),
        (-0.4, 0, 2.5),
        (-0.2, 0, 0.2),
        (-0.4, 0, -1.4),
        (0, 0, -2.4),
        (0, 0, 0),
    ),
    'weak': (
        (0, 0, 0),
        (-0.2, 0.6, 0),
        (-0.4, 1.3, 0),
        (-0.4, 2.5, 0),
        (-0.2, 0.2, 0),
        (-0.4, -1.4, 0),
        (0, -2.4, 0),
        (0, 0, 0),
    ),
    'biaxial': (
        (0, 0, 0),
        (-0.2, 0.4, 0.6),
        (-0.4, 1.3, 0.8),
        (-0.4, 0.7, 2.1),
        (-0.2, -0.9, 0.2),
        (-0.4, -1.4, -0.7),
        (0, 0.6, -2.4),
        (0, 0, 0),
    ),
}


def _point_history(basis, path):
    """Independent normalized pointwise return map, no material API."""
    p = np.zeros(basis.shape[0])
    acc = p.copy()
    history = []
    for deformation in path:
        total = basis @ deformation
        trial = total - p
        stress = np.clip(trial, -1.0, 1.0)
        delta = trial - stress
        p = p + delta
        acc = acc + abs(delta)
        active = abs(delta) > 1e-12
        history.append((total, stress, p, acc, active))
    return history


def _strip_halfwidth(profile, x, axis):
    """Independent exact occupied half-width intervals at a signed strip coordinate."""
    x = abs(x)
    a, b = profile.depth_m / 2, profile.width_m / 2
    t, r = profile.wall_m, profile.radius_m
    if profile.shape == 'CHS':
        return np.sqrt(max(0.0, a * a - x * x)), np.sqrt(max(0.0, (a - t) ** 2 - x * x))
    if profile.shape == 'RHS':
        if axis == 'weak':
            a, b = b, a

        def width(half, other, radius):
            if x >= half:
                return 0.0
            if x <= half - radius:
                return other
            return other - radius + np.sqrt(max(0.0, radius**2 - (x - half + radius) ** 2))

        return width(a, b, r), width(a - t, b - t, r - t)
    clear = a - profile.flange_m
    web = t / 2
    if axis == 'strong':
        if x >= clear:
            return b, 0.0
        if r and x > clear - r:
            return web + r - np.sqrt(max(0.0, r * r - (x - clear + r) ** 2)), 0.0
        return web, 0.0
    if x <= web:
        return a, 0.0
    if r and x < web + r:
        return a, clear - r + np.sqrt(max(0.0, r * r - (x - web - r) ** 2))
    return a, clear


def continuous_path(profile, axis):
    """Adaptive one-dimensional exact strip geometry; normalized resultant and area integrals."""
    a, b = profile.depth_m / 2, profile.width_m / 2
    half = a if axis == 'strong' else b
    t, r = profile.wall_m, profile.radius_m
    if profile.shape == 'H':
        breaks = (
            (a - profile.flange_m - r, a - profile.flange_m)
            if axis == 'strong'
            else (t / 2, t / 2 + r)
        )
    elif profile.shape == 'RHS':
        breaks = (half - r, half - t)
    else:
        breaks = (half - t,)
    path = np.asarray(PATHS[axis])
    # At fixed x the strain path is affine. Locate all yield transitions exactly by splitting
    # piecewise affine plastic strain; this avoids relying on adaptive sampling of jumps.
    coef = path[:, 2] * -1 if axis == 'strong' else path[:, 1]
    segments = [(-1.0, 1.0, 0.0, 0.0)]  # interval, plastic intercept, plastic slope
    points = set(
        v
        for v in (-1.0, 0.0, 1.0, *[v / half for v in breaks], *[-v / half for v in breaks])
        if -1 <= v <= 1
    )
    for axial, slope in zip(path[:, 0], coef, strict=True):
        updated = []
        for lo, hi, pi, ps in segments:
            ti, ts = axial - pi, slope - ps
            cuts = [lo, hi]
            if ts != 0:
                cuts += [v for v in ((1 - ti) / ts, (-1 - ti) / ts) if lo < v < hi]
            cuts = sorted(cuts)
            points.update(cuts)
            for left, right in zip(cuts[:-1], cuts[1:], strict=True):
                trial = ti + ts * (left + right) / 2
                if abs(trial) > 1:
                    updated.append((left, right, axial - np.sign(trial), slope))
                else:
                    updated.append((left, right, pi, ps))
        segments = updated

    def integrand(x):
        basis = np.array([[1.0, x if axis == 'weak' else 0.0, -x if axis == 'strong' else 0.0]])
        h = _point_history(basis, path)
        outer, inner = _strip_halfwidth(profile, x * half, axis)
        weight = 2 * (outer - inner) * half
        values = [
            [v[1][0], v[1][0] * basis[0, 1], v[1][0] * basis[0, 2], float(v[4][0]), v[3][0]]
            for v in h
        ]
        return weight * np.asarray(values)

    result, error = quad_vec(integrand, -1, 1, points=sorted(points), epsabs=1e-12, epsrel=1e-9)
    area, _ = quad_vec(
        lambda x: 2 * half * np.subtract(*_strip_halfwidth(profile, x * half, axis)),
        -1,
        1,
        points=sorted(points),
        epsabs=1e-13,
        epsrel=1e-10,
    )
    if abs(area / profile.area_m2 - 1) > 1e-10:
        raise RuntimeError('independent strip area mismatch')
    if not np.isfinite(result).all() or error / area > 1e-7:
        raise RuntimeError('continuous integration unresolved')
    return result / area, float(error / area)


def discrete_path(profile, subdivisions, path_name, *, region_rules=None):
    """Actual section evaluation against independent point histories and stress integrals."""
    geometry = profile.geometry(subdivisions, region_rules=region_rules)
    layout = geometry.layout
    area = layout.area_m2
    a, b = geometry.depth_m / 2, geometry.width_m / 2
    y, z = layout.centroid_loc_yz_m.T
    basis = np.column_stack((np.ones(len(y)), z / b, -y / a))
    path = np.asarray(PATHS[path_name])
    independent = _point_history(basis, path)
    material = SteelHistoryMaterial('steel', 'research', FY_PA, E_PA)
    section = FiberSection3D(layout, (material,))
    parent = section.initialize_state()
    temperature = np.full(len(y), 20.0)
    metrics, tangents = [], []
    max_stress, max_strain = 0.0, 0.0
    for deformation, (_total, stress, plastic, acc, active) in zip(path, independent, strict=True):
        snapshot = tuple(
            parent.blocks[0].field(key).tobytes()
            for key in ('strain_total', 'strain_plastic', 'strain_plastic_accumulated')
        )
        result = section.evaluate(
            YIELD_STRAIN * deformation / np.array([1.0, b, a]),
            temperature,
            parent,
            temperature,
            dt_s=1.0,
        )
        block = result.trial_state.blocks[0]
        max_stress = max(max_stress, float(np.max(abs(result.stress_Pa - stress * FY_PA))))
        max_strain = max(
            max_strain,
            float(np.max(abs(block.field('strain_plastic') - plastic * YIELD_STRAIN))),
            float(np.max(abs(block.field('strain_plastic_accumulated') - acc * YIELD_STRAIN))),
        )
        assert max_stress <= 1e-4 and max_strain <= 1e-12
        expected = (basis.T @ (area * stress)) * FY_PA * np.array([1.0, b, a])
        np.testing.assert_allclose(result.force_basic, expected, rtol=1e-10, atol=1e-6)
        assert snapshot == tuple(
            parent.blocks[0].field(key).tobytes()
            for key in ('strain_total', 'strain_plastic', 'strain_plastic_accumulated')
        )
        actual_active = (
            abs(block.field('strain_plastic') - parent.blocks[0].field('strain_plastic'))
            > 1e-12 * YIELD_STRAIN
        )
        assert np.array_equal(actual_active, active)
        metrics.append(
            [
                *(result.force_basic / (FY_PA * profile.area_m2 * np.array([1.0, b, a]))),
                float(area @ actual_active / area.sum()),
                float(
                    area @ block.field('strain_plastic_accumulated') / (area.sum() * YIELD_STRAIN)
                ),
            ]
        )
        scale = np.array([1.0, b, a])
        tangents.append(result.tangent_basic / (E_PA * area.sum() * np.outer(scale, scale)))
        parent = result.trial_state
    return np.asarray(metrics), np.asarray(tangents), max_stress, max_strain
