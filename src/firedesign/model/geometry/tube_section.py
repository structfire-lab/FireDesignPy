"""Ideal uniform-wall RHS/SHS and CHS section quadrature.

Origin: independent rectangular and annular area integrals and Gauss quadrature.
No manufacturer profile, torsion model, material law or thermal binding.
"""

import math
from dataclasses import dataclass

import numpy as np

from firestructpy.sections.fiber3d import FiberLayout3D

from ..geometry.h_section import HSectionProperties, _gauss_cells, _positive


@dataclass(frozen=True, slots=True)
class RectangularTubeGeometry:
    depth_m: float
    width_m: float
    thickness_m: float
    outer_radius_m: float = 0.0

    def __post_init__(self):
        for name in ('depth_m', 'width_m', 'thickness_m', 'outer_radius_m'):
            object.__setattr__(
                self, name, _positive(getattr(self, name), name, zero=name == 'outer_radius_m')
            )
        d, b, t, r = self.depth_m, self.width_m, self.thickness_m, self.outer_radius_m
        if t >= min(d, b) / 2 or (r and not t <= r <= min(d, b) / 2):
            raise ValueError('positive hollow core and valid concentric corner required')
        if any(a - t == a or a - t <= 0 for a in (d / 2, b / 2)) or (r and r - t == r):
            raise ValueError('unrepresentable inner boundary')

    def rectangles(self):
        """Nonoverlapping strips: (width, height, center y, center z)."""
        d, b, t, r = self.depth_m, self.width_m, self.thickness_m, self.outer_radius_m
        cut = r or t
        return (
            (b - 2 * r, t, 0.0, (d - t) / 2),
            (b - 2 * r, t, 0.0, -(d - t) / 2),
            (t, d - 2 * cut, (b - t) / 2, 0.0),
            (t, d - 2 * cut, -(b - t) / 2, 0.0),
        )

    def properties(self):
        area = iy = iz = 0.0
        for w, h, y, z in self.rectangles():
            a = w * h
            area += a
            iy += a * (h * h / 12 + z * z)
            iz += a * (w * w / 12 + y * y)
        r, t = self.outer_radius_m, self.thickness_m
        if r:
            ri = r - t
            # Radial moments integral rho**k d rho, using factored differences.
            a = t * (r + ri) / 2 * math.pi / 2
            q = t * (r * r + r * ri + ri * ri) / 3
            i = t * (r + ri) * (r * r + ri * ri) * math.pi / 16
            y, z = self.width_m / 2 - r, self.depth_m / 2 - r
            area += 4 * a
            iy += 4 * (a * z * z + 2 * z * q + i)
            iz += 4 * (a * y * y + 2 * y * q + i)
        return _properties(area, iy, iz)


@dataclass(frozen=True, slots=True)
class CircularTubeGeometry:
    diameter_m: float
    thickness_m: float

    def __post_init__(self):
        for name in ('diameter_m', 'thickness_m'):
            object.__setattr__(self, name, _positive(getattr(self, name), name))
        r, t = self.diameter_m / 2, self.thickness_m
        if t >= r or r - t == r:
            raise ValueError('positive representable hollow core required')

    def properties(self):
        r, t = self.diameter_m / 2, self.thickness_m
        ri = r - t
        area = math.pi * t * (r + ri)
        inertia = math.pi / 4 * t * (r + ri) * (r * r + ri * ri)
        return _properties(area, inertia, inertia)


def _properties(a, iy, iz):
    return HSectionProperties(
        _positive(a, 'area_m2'), _positive(iy, 'Iy_m4'), _positive(iz, 'Iz_m4')
    )


@dataclass(frozen=True, slots=True)
class TubeQuadrature:
    straight_cells: int = 8
    thickness_cells: int = 1
    quadrant_cells: int = 2

    def __post_init__(self):
        for n in (self.straight_cells, self.thickness_cells, self.quadrant_cells):
            if type(n) is not int or not 1 <= n <= 64:
                raise ValueError('tube quadrature subdivisions must be integers in [1,64]')


def tube_section_layout(geometry, quadrature: TubeQuadrature):
    """Positive weighted points in straight strips and quarter annuli."""
    if type(geometry) not in (RectangularTubeGeometry, CircularTubeGeometry):
        raise ValueError('explicit tube geometry required')
    if type(quadrature) is not TubeQuadrature:
        raise ValueError('explicit TubeQuadrature required')
    q = quadrature
    rectangles = geometry.rectangles() if type(geometry) is RectangularTubeGeometry else ()
    r = geometry.outer_radius_m if rectangles else geometry.diameter_m / 2
    t = geometry.thickness_m
    count = (
        sum(w > 0 and h > 0 for w, h, _, _ in rectangles) * 4 * q.straight_cells
        + (96 * q.quadrant_cells if r else 0)
    ) * q.thickness_cells
    if count > 100_000:
        raise ValueError('quadrature exceeds 100000 fiber candidate limit')
    rows, weights, ids = [], [], []

    def add(region, y, z, area):
        ids.append(f'{region}-{len(ids)}')
        rows.append((y, z))
        weights.append(area)

    for k, (w, h, y0, z0) in enumerate(rectangles):
        if not w or not h:
            continue
        ny, nz = (
            (q.straight_cells, q.thickness_cells)
            if k < 2
            else (q.thickness_cells, q.straight_cells)
        )
        for y, wy in _gauss_cells(-w / 2, w / 2, ny, 2):
            for z, wz in _gauss_cells(-h / 2, h / 2, nz, 2):
                add(f'wall-{k}', y0 + y, z0 + z, wy * wz)
    if r:
        cy, cz = (geometry.width_m / 2 - r, geometry.depth_m / 2 - r) if rectangles else (0.0, 0.0)
        for sy in (-1, 1):
            for sz in (-1, 1):
                for angle, wa in _gauss_cells(0.0, math.pi / 2, q.quadrant_cells, 12):
                    # Integrate in distance from outer boundary, not absolute radii.
                    for offset, wr in _gauss_cells(0.0, t, q.thickness_cells, 2):
                        rho = r - offset
                        add(
                            f'corner-{sy}-{sz}',
                            sy * (cy + rho * math.cos(angle)),
                            sz * (cz + rho * math.sin(angle)),
                            rho * wa * wr,
                        )
    yz, a = np.asarray(rows), np.asarray(weights)
    if len(a) != count or not np.isfinite(yz).all() or not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError('unrepresentable tube quadrature')
    p = geometry.properties()
    y, z = yz.T
    # Reject points rounded onto a surface, including extremely thin walls.
    if rectangles:

        def inside(depth, width, radius):
            ay, az = np.abs(y), np.abs(z)
            if radius == 0:
                return (ay < width / 2) & (az < depth / 2)
            dy = np.maximum(ay - (width / 2 - radius), 0.0)
            dz = np.maximum(az - (depth / 2 - radius), 0.0)
            return np.hypot(dy, dz) < radius

        d, b = geometry.depth_m, geometry.width_m
        outside_inner = ~inside(d - 2 * t, b - 2 * t, max(0.0, r - t))
        within_outer = inside(d, b, r)
        # Closed inner boundary must also be excluded.
        ri = max(0.0, r - t)
        if ri:
            dy = np.maximum(np.abs(y) - (b / 2 - r), 0.0)
            dz = np.maximum(np.abs(z) - (d / 2 - r), 0.0)
            outside_inner &= np.hypot(dy, dz) > ri
        else:
            outside_inner &= (np.abs(y) > b / 2 - t) | (np.abs(z) > d / 2 - t)
    else:
        rho = np.hypot(y, z)
        within_outer, outside_inner = rho < r, rho > r - t
    if not np.all(within_outer & outside_inner):
        raise ValueError('quadrature point rounded onto or outside material boundary')
    if not np.allclose(
        (a.sum(), a @ (z * z), a @ (y * y)), (p.area_m2, p.Iy_m4, p.Iz_m4), rtol=1e-10, atol=0
    ):
        raise ValueError('tube quadrature does not reproduce elastic properties')
    b, d = (
        (geometry.width_m, geometry.depth_m)
        if rectangles
        else (geometry.diameter_m, geometry.diameter_m)
    )
    if (
        max(
            abs(a @ y) / p.area_m2 / b,
            abs(a @ z) / p.area_m2 / d,
            abs(a @ (y * z)) / p.area_m2 / b / d,
        )
        > 1e-12
    ):
        raise ValueError('tube quadrature is not centroidal and principal-axis aligned')
    return FiberLayout3D(
        tuple(ids), np.arange(count, dtype=np.int64), yz, a, np.zeros(count, dtype=np.int64)
    )
