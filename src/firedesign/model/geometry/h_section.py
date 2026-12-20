"""Symmetric H-section quadrature and paired M1 ambient inputs.

Origin: independent integration of rectangular regions and circular root fillets.
Reuse existing FiberLayout3D, FiberSection3D and SteelHistoryMaterial contracts.
"""

import math
from dataclasses import dataclass
from functools import lru_cache
from numbers import Real

import numpy as np
from numpy.polynomial.legendre import leggauss

from firestructpy.elements.frame3d_reference import ElasticSection3D
from firestructpy.materials.steel_batch import SteelHistoryMaterial
from firestructpy.sections.fiber3d import FiberLayout3D, FiberSection3D

from ..ambient.adapter import AmbientSectionInput


def _positive(value, name, *, zero=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds float64 range") from exc
    if not math.isfinite(value) or value < 0 or (not zero and value == 0):
        raise ValueError(f"invalid {name}")
    return value


@dataclass(frozen=True, slots=True)
class HSectionProperties:
    area_m2: float
    Iy_m4: float
    Iz_m4: float


@dataclass(frozen=True, slots=True)
class HSectionGeometry:
    """Ideal symmetric section: depth along local z, width along local y, in m."""

    depth_m: float
    width_m: float
    web_thickness_m: float
    flange_thickness_m: float
    root_radius_m: float = 0.0

    def __post_init__(self):
        for name in (
            "depth_m",
            "width_m",
            "web_thickness_m",
            "flange_thickness_m",
            "root_radius_m",
        ):
            object.__setattr__(
                self, name, _positive(getattr(self, name), name, zero=name == "root_radius_m")
            )
        if self.web_thickness_m >= self.width_m or self.flange_thickness_m >= self.depth_m / 2:
            raise ValueError("positive web clear depth and flange overhang required")
        if self.root_radius_m > min(
            (self.width_m - self.web_thickness_m) / 2, self.depth_m / 2 - self.flange_thickness_m
        ):
            raise ValueError("root radius exceeds available fillet region")

    def properties(self) -> HSectionProperties:
        """Analytical properties of the rectangle and circular-patch union."""
        d, b, tw, tf, r = (
            self.depth_m,
            self.width_m,
            self.web_thickness_m,
            self.flange_thickness_m,
            self.root_radius_m,
        )
        h, z0, y0 = d - 2 * tf, d / 2 - tf, tw / 2
        # Each root patch is a square minus a quarter disk. Its inward coordinates
        # u,v originate at the intersection of the nominal web and flange surfaces.
        try:
            a = (1 - math.pi / 4) * r**2
            q = (5 / 6 - math.pi / 4) * r**3
            i = (1 - 5 * math.pi / 16) * r**4
            area = 2 * b * tf + h * tw + 4 * a
            iy = 2 * b * tf * (tf**2 / 12 + ((d - tf) / 2) ** 2) + tw * h**3 / 12
            iz = 2 * tf * b**3 / 12 + h * tw**3 / 12
            iy += 4 * (z0 * z0 * a - 2 * z0 * q + i)
            iz += 4 * (y0 * y0 * a + 2 * y0 * q + i)
        except OverflowError as exc:
            raise ValueError("section properties exceed float64 range") from exc
        return HSectionProperties(
            _positive(area, "area_m2"), _positive(iy, "Iy_m4"), _positive(iz, "Iz_m4")
        )


@dataclass(frozen=True, slots=True)
class HSectionQuadrature:
    """Subcell counts. Each rectangular subcell uses a 2x2 Gauss rule."""

    flange_width_cells: int = 4
    flange_thickness_cells: int = 1
    web_width_cells: int = 1
    web_depth_cells: int = 8
    fillet_cells: int = 1

    def __post_init__(self):
        for n in (
            self.flange_width_cells,
            self.flange_thickness_cells,
            self.web_width_cells,
            self.web_depth_cells,
            self.fillet_cells,
        ):
            if type(n) is not int or not 1 <= n <= 64:
                raise ValueError("quadrature subdivisions must be integers in [1, 64]")


@lru_cache(maxsize=2)
def _rule(order):
    points, weights = leggauss(order)
    return tuple(zip(points.tolist(), weights.tolist(), strict=True))


def _gauss_cells(lo, hi, count, order):
    half = (hi - lo) / (2 * count)
    for cell in range(count):
        middle = lo + (2 * cell + 1) * half
        for point, weight in _rule(order):
            yield middle + half * point, half * weight


def h_section_layout(geometry: HSectionGeometry, quadrature: HSectionQuadrature):
    """Return a positive weighted layout; source IDs are scoped to this layout."""
    if type(geometry) is not HSectionGeometry or type(quadrature) is not HSectionQuadrature:
        raise ValueError("explicit H-section geometry and quadrature required")
    d, b, tw, tf, r = (
        geometry.depth_m,
        geometry.width_m,
        geometry.web_thickness_m,
        geometry.flange_thickness_m,
        geometry.root_radius_m,
    )
    f = quadrature
    count = (
        8 * f.flange_width_cells * f.flange_thickness_cells
        + 4 * f.web_width_cells * f.web_depth_cells
        + 96 * f.fillet_cells**2 * (r > 0)
    )
    if count > 100_000:
        raise ValueError("quadrature exceeds 100000 fiber candidate limit")
    properties = geometry.properties()
    rows, weights, ids = [], [], []

    def add(region, index, y, z, area):
        ids.append(f"{region}-{index}")
        rows.append((y, z))
        weights.append(area)

    # Non-overlapping upper/lower flanges and centered web.
    for region, width, lo, hi, ny, nz in (
        ("flange-top", b, d / 2 - tf, d / 2, f.flange_width_cells, f.flange_thickness_cells),
        ("flange-bottom", b, -d / 2, -d / 2 + tf, f.flange_width_cells, f.flange_thickness_cells),
        ("web", tw, -d / 2 + tf, d / 2 - tf, f.web_width_cells, f.web_depth_cells),
    ):
        y_rule = tuple(_gauss_cells(-width / 2, width / 2, ny, 2))
        z_rule = tuple(_gauss_cells(lo, hi, nz, 2))
        index = 0
        for y, wy in y_rule:
            for z, wz in z_rule:
                add(region, index, y, z, wy * wz)
                index += 1
    if r:
        # u=r(1-cos theta), 0<v<r(1-sin theta). Stable forms avoid cancellation
        # near tangent points. du=r sin(theta) dtheta.
        angles = tuple(_gauss_cells(0.0, math.pi / 2, f.fillet_cells, 12))
        for sy in (-1, 1):
            for sz in (-1, 1):
                index = 0
                for theta, wtheta in angles:
                    u = 2 * r * math.sin(theta / 2) ** 2
                    height = r * math.cos(theta) ** 2 / (1 + math.sin(theta))
                    for v, wv in _gauss_cells(0.0, height, f.fillet_cells, 2):
                        add(
                            f"root-{sy}-{sz}",
                            index,
                            sy * (tw / 2 + u),
                            sz * (d / 2 - tf - v),
                            r * math.sin(theta) * wtheta * wv,
                        )
                        index += 1
    yz, area = np.asarray(rows, dtype=np.float64), np.asarray(weights, dtype=np.float64)
    if not np.isfinite(yz).all() or not np.isfinite(area).all() or np.any(area <= 0):
        raise ValueError("unrepresentable quadrature geometry")
    y, z = yz.T
    measured = (area.sum(), area @ (z * z), area @ (y * y))
    exact = (properties.area_m2, properties.Iy_m4, properties.Iz_m4)
    if not np.allclose(measured, exact, rtol=1e-10, atol=0):
        raise ValueError("quadrature does not reproduce analytical elastic properties")
    normalized = (
        abs(area @ y) / properties.area_m2 / b,
        abs(area @ z) / properties.area_m2 / d,
        abs(area @ (y * z)) / properties.area_m2 / b / d,
    )
    if not all(math.isfinite(v) and v <= 1e-12 for v in normalized):
        raise ValueError("quadrature is not centroidal and principal-axis aligned")
    return FiberLayout3D(
        tuple(ids), np.arange(count, dtype=np.int64), yz, area, np.zeros(count, dtype=np.int64)
    )


@dataclass(frozen=True, slots=True)
class AmbientHSection:
    geometry: HSectionGeometry
    quadrature: HSectionQuadrature
    properties: HSectionProperties
    reference: ElasticSection3D
    ambient: AmbientSectionInput


def prepare_h_section(
    geometry: HSectionGeometry,
    quadrature: HSectionQuadrature,
    material: SteelHistoryMaterial,
    *,
    shear_modulus_Pa: float,
    torsion_constant_m4: float,
    integration_points: int = 5,
):
    """Create paired M1 inputs using the same E, area, moments and explicit GJ."""
    if type(material) is not SteelHistoryMaterial:
        raise ValueError("exact SteelHistoryMaterial required")
    if type(integration_points) is not int or integration_points not in (3, 5, 7):
        raise ValueError("Lobatto integration point count must be 3, 5 or 7")
    G_Pa = _positive(shear_modulus_Pa, "shear_modulus_Pa")
    J_m4 = _positive(torsion_constant_m4, "torsion_constant_m4")
    layout = h_section_layout(geometry, quadrature)
    properties = geometry.properties()
    E_Pa = dict(material.parameter_definition.values)["elastic_modulus_ref_Pa"]
    reference = ElasticSection3D(
        E_Pa, G_Pa, properties.area_m2, properties.Iy_m4, properties.Iz_m4, J_m4
    )
    ambient = AmbientSectionInput(
        FiberSection3D(layout, (material,)), G_Pa * J_m4, integration_points
    )
    return AmbientHSection(geometry, quadrature, properties, reference, ambient)
