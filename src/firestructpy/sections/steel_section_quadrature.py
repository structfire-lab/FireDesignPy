"""Positive area quadrature for explicit symmetric steel section geometry (research only).

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from dataclasses import dataclass
from numbers import Real

import numpy as np

from .fiber3d import FiberLayout3D


def _dimension(value, name, *, zero=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f'{name}: real dimension required')
    value = float(value)
    if not np.isfinite(value) or value < 0 or (not zero and value == 0):
        raise ValueError(f'{name}: invalid dimension')
    return value


def _rule(start, stop, subdivisions):
    width = (stop - start) / subdivisions
    centers = start + width * (np.arange(subdivisions) + 0.5)
    points = (centers[:, None] + width * np.array([-1.0, 1.0]) / (2 * np.sqrt(3.0))).ravel()
    return points, np.full(2 * subdivisions, width / 2)


@dataclass(frozen=True, slots=True)
class SteelSectionQuadrature:
    """Explicit geometry bounds and integration points, not a catalogue or torsion model."""

    shape: str
    depth_m: float
    width_m: float
    subdivisions: int
    layout: FiberLayout3D
    # subdivisions is the fallback; named overrides are sorted immutable pairs.
    region_subdivisions: tuple[tuple[str, tuple[int, int]], ...] = ()


@dataclass(frozen=True, slots=True)
class SteelSectionProperties:
    area_m2: float
    centroid_y_m: float
    centroid_z_m: float
    inertia_y_m4: float
    inertia_z_m4: float
    product_inertia_m4: float
    elastic_modulus_y_m3: float
    elastic_modulus_z_m3: float
    plastic_modulus_y_m3: float
    plastic_modulus_z_m3: float


def section_properties(section):
    """Centroidal moments and symmetric-section moduli; extreme dimensions are geometric."""
    if type(section) is not SteelSectionQuadrature:
        raise ValueError('SteelSectionQuadrature required')
    area = section.layout.area_m2
    y, z = section.layout.centroid_loc_yz_m.T
    total = float(area.sum())
    cy, cz = float(area @ y / total), float(area @ z / total)
    y, z = y - cy, z - cz
    iy, iz = float(area @ (z * z)), float(area @ (y * y))
    values = (
        total,
        cy,
        cz,
        iy,
        iz,
        float(area @ (y * z)),
        iy / (section.width_m / 2 + abs(cz)),
        iz / (section.depth_m / 2 + abs(cy)),
        float(area @ abs(z)),
        float(area @ abs(y)),
    )
    if not np.isfinite(values).all() or min(total, iy, iz) <= 0:
        raise ValueError('invalid section moments')
    return SteelSectionProperties(*values)


class _Quadrature:
    def __init__(self, subdivisions, region_rules=None, *, allowed=()):
        if type(subdivisions) is not int or not 1 <= subdivisions <= 32:
            raise ValueError('subdivisions must be an integer in 1..32')
        self.n = subdivisions
        self.parts = []
        if region_rules is None:
            region_rules = {}
        if type(region_rules) is not dict or any(key not in allowed for key in region_rules):
            raise ValueError('unknown region or invalid region rule mapping')
        for rule in region_rules.values():
            if (
                type(rule) is not tuple
                or len(rule) != 2
                or any(type(n) is not int or not 1 <= n <= 32 for n in rule)
            ):
                raise ValueError('region rule must be a pair of integers in 1..32')
        self.rules = dict(region_rules)

    def counts(self, region):
        return self.rules.get(region, (self.n, self.n))

    def add(self, y, z, area_m2):
        self.parts.append(np.column_stack((y.ravel(), z.ravel(), area_m2.ravel())))

    def rectangle(self, y0, y1, z0, z1, region):
        if y1 == y0 or z1 == z0:
            return
        ny, nz = self.counts(region)
        y, wy = _rule(y0, y1, ny)
        z, wz = _rule(z0, z1, nz)
        yy, zz = np.meshgrid(y, z, indexing='ij')
        self.add(yy, zz, wy[:, None] * wz)

    def sector(self, cy, cz, inner, outer, sy, sz, region):
        nr, nt = self.counts(region)
        r, wr = _rule(inner, outer, nr)
        theta, wt = _rule(0.0, np.pi / 2, nt)
        rr, tt = np.meshgrid(r, theta, indexing='ij')
        self.add(sy * (cy + rr * np.cos(tt)), sz * (cz + rr * np.sin(tt)), rr * wr[:, None] * wt)

    def fillet(self, web_half_m, clear_half_m, radius_m, sy, sz):
        # From flange toward web: a=r(1-cos theta), b_max=r(1-sin theta).
        nt, nu = self.counts('fillet')
        theta, wt = _rule(0.0, np.pi / 2, nt)
        unit, wu = _rule(0.0, 1.0, nu)
        a = radius_m * (1 - np.cos(theta))
        bmax = radius_m * np.cos(theta) ** 2 / (1 + np.sin(theta))
        b = bmax[:, None] * unit
        y = np.broadcast_to(clear_half_m - a[:, None], b.shape)
        self.add(
            sy * y, sz * (web_half_m + b), (radius_m * np.sin(theta) * wt * bmax)[:, None] * wu
        )

    def finish(self, shape, depth_m, width_m):
        data = np.concatenate(self.parts)
        count = len(data)
        layout = FiberLayout3D(
            tuple(f'{shape}-{i:06d}' for i in range(count)),
            np.arange(count, dtype=np.int64),
            data[:, :2],
            data[:, 2],
            np.zeros(count, dtype=np.int64),
        )
        return SteelSectionQuadrature(
            shape, depth_m, width_m, self.n, layout, tuple(sorted(self.rules.items()))
        )


def h_section(
    depth_m, width_m, web_m, flange_m, *, fillet_radius_m=0.0, subdivisions=4, region_rules=None
):
    """H with optional region rules: flange/web (y,z), fillet (angle,unit)."""
    h, b, tw, tf = (
        _dimension(v, n)
        for v, n in zip(
            (depth_m, width_m, web_m, flange_m), ('depth', 'width', 'web', 'flange'), strict=True
        )
    )
    r = _dimension(fillet_radius_m, 'fillet_radius', zero=True)
    clear = h / 2 - tf
    if clear <= 0 or tw >= b or r > min(clear, (b - tw) / 2):
        raise ValueError('H dimensions overlap or fillet exceeds available root region')
    q = _Quadrature(subdivisions, region_rules, allowed=('flange', 'web', 'fillet'))
    q.rectangle(-h / 2, -clear, -b / 2, b / 2, 'flange')
    q.rectangle(clear, h / 2, -b / 2, b / 2, 'flange')
    q.rectangle(-clear, clear, -tw / 2, tw / 2, 'web')
    if r:
        for sy in (-1, 1):
            for sz in (-1, 1):
                q.fillet(tw / 2, clear, r, sy, sz)
    return q.finish('h', h, b)


def rhs_section(depth_m, width_m, wall_m, *, outer_radius_m=0.0, subdivisions=4, region_rules=None):
    """RHS with optional flange/web (y,z) and corner (radius,angle) rules."""
    h, b, t = (
        _dimension(v, n)
        for v, n in zip((depth_m, width_m, wall_m), ('depth', 'width', 'wall'), strict=True)
    )
    r = _dimension(outer_radius_m, 'outer_radius', zero=True)
    if 2 * t >= min(h, b) or (r and not t <= r <= min(h, b) / 2):
        raise ValueError('invalid RHS wall or corner radius')
    q = _Quadrature(subdivisions, region_rules, allowed=('flange', 'web', 'corner'))
    cy, cz = h / 2 - r, b / 2 - r
    if not r:
        q.rectangle(-h / 2, -h / 2 + t, -b / 2, b / 2, 'flange')
        q.rectangle(h / 2 - t, h / 2, -b / 2, b / 2, 'flange')
        q.rectangle(-h / 2 + t, h / 2 - t, -b / 2, -b / 2 + t, 'web')
        q.rectangle(-h / 2 + t, h / 2 - t, b / 2 - t, b / 2, 'web')
    else:
        q.rectangle(-h / 2, -h / 2 + t, -cz, cz, 'flange')
        q.rectangle(h / 2 - t, h / 2, -cz, cz, 'flange')
        q.rectangle(-cy, cy, -b / 2, -b / 2 + t, 'web')
        q.rectangle(-cy, cy, b / 2 - t, b / 2, 'web')
        for sy in (-1, 1):
            for sz in (-1, 1):
                q.sector(cy, cz, r - t, r, sy, sz, 'corner')
    return q.finish('rhs', h, b)


def chs_section(diameter_m, wall_m, *, subdivisions=4, region_rules=None):
    """Circular annulus; optional annulus (radius,angle) rule per quadrant."""
    d = _dimension(diameter_m, 'diameter')
    t = _dimension(wall_m, 'wall')
    if 2 * t >= d:
        raise ValueError('CHS requires a positive inner radius')
    q = _Quadrature(subdivisions, region_rules, allowed=('annulus',))
    for sy in (-1, 1):
        for sz in (-1, 1):
            q.sector(0.0, 0.0, d / 2 - t, d / 2, sy, sz, 'annulus')
    return q.finish('chs', d, d)
