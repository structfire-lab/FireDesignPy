"""Explicit source-unit to SI conversion and proper section-axis rotation.

Origin: R12A structural work order, HS03-A; synthetic research only.
Status: research module. No production catalog, material selection or export.
"""

from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np

from .fiber3d import FiberLayout3D

# Source axis labels describe the actual property axis, not a catalog column name.
_DIMENSION = {
    'depth': 1,
    'width': 1,
    'web': 1,
    'flange': 1,
    'wall': 1,
    'radius': 1,
    'centroid_y': 1,
    'centroid_z': 1,
    'area': 2,
    'Wel_y': 3,
    'Wel_z': 3,
    'Wpl_y': 3,
    'Wpl_z': 3,
    'Iy': 4,
    'Iz': 4,
    'Iyz': 4,
    'It': 4,
    'Iw': 6,
    'mass': 0,
}
_SIGNED = frozenset(('centroid_y', 'centroid_z', 'Iyz'))
_AXIS_MAP = {
    'centroid_y': ('centroid_z', 1),
    'centroid_z': ('centroid_y', -1),
    'Iy': ('Iz', 1),
    'Iz': ('Iy', 1),
    'Iyz': ('Iyz', -1),
    'Wel_y': ('Wel_z', 1),
    'Wel_z': ('Wel_y', 1),
    'Wpl_y': ('Wpl_z', 1),
    'Wpl_z': ('Wpl_y', 1),
}
_SUFFIX = {0: 'kg_m', 1: 'm', 2: 'm2', 3: 'm3', 4: 'm4', 6: 'm6'}


@dataclass(frozen=True, slots=True)
class RawQuantity:
    name: str
    value: float
    unit: str


@dataclass(frozen=True, slots=True)
class RawRecord:
    record_id: str
    edition: str
    locator: str
    shape: str
    rights: str
    axes: str
    quantities: tuple[RawQuantity, ...]
    synthetic: bool = True


@dataclass(frozen=True, slots=True)
class SIQuantity:
    name: str
    value: float
    unit: str


@dataclass(frozen=True, slots=True)
class SIRecord:
    source: RawRecord
    quantities: tuple[SIQuantity, ...]
    axes: str = 'M1'


def _unit_scale(unit: str, dimension: int) -> float:
    if dimension == 0 and unit == 'kg/m':
        return 1.0
    for prefix, scale in (('mm', 0.001), ('cm', 0.01), ('m', 1.0)):
        suffix = '' if dimension == 1 else str(dimension)
        if dimension > 0 and unit == prefix + suffix:
            return scale**dimension
    raise ValueError('source unit does not match property dimension')


def to_si_record(raw: RawRecord) -> SIRecord:
    """Convert exactly once; preserve original provenance and never infer missing values."""
    if type(raw) is not RawRecord or raw.synthetic is not True:
        raise ValueError('only synthetic RawRecord inputs are admitted in this research scope')
    metadata = (raw.record_id, raw.edition, raw.locator, raw.shape, raw.rights)
    if any(type(value) is not str or not value.strip() for value in metadata):
        raise ValueError('complete source metadata required')
    if raw.axes not in ('research', 'M1'):
        raise ValueError('explicit source axes required')
    if type(raw.quantities) is not tuple or not raw.quantities:
        raise ValueError('nonempty immutable quantity sequence required')
    converted = []
    seen = set()
    for item in raw.quantities:
        if type(item) is not RawQuantity or item.name not in _DIMENSION or item.name in seen:
            raise ValueError('unknown or duplicate source property')
        seen.add(item.name)
        if isinstance(item.value, (bool, np.bool_)) or not isinstance(item.value, Real):
            raise ValueError('real numeric source value required')
        dimension = _DIMENSION[item.name]
        value = float(item.value) * _unit_scale(item.unit, dimension)
        if not isfinite(value) or (item.name not in _SIGNED and value < 0):
            raise ValueError('invalid source quantity')
        name, sign = (
            _AXIS_MAP.get(item.name, (item.name, 1)) if raw.axes == 'research' else (item.name, 1)
        )
        unit = _SUFFIX[dimension]
        converted.append(SIQuantity(f'{name}_{unit}', sign * value, unit))
    return SIRecord(raw, tuple(converted))


def research_to_m1_layout(layout: FiberLayout3D) -> FiberLayout3D:
    """Rotate coordinates about local x, preserving ordered physical fiber identities."""
    if type(layout) is not FiberLayout3D:
        raise ValueError('FiberLayout3D required')
    y, z = layout.centroid_loc_yz_m.T
    return FiberLayout3D(
        layout.fiber_id,
        layout.source_fiber_id,
        np.column_stack((-z, y)),
        layout.area_m2,
        layout.material_index,
    )


def research_to_m1_vector(vector: np.ndarray) -> np.ndarray:
    """Map [axial, y, z] generalized strains or resultants by Q=diag(1,R)."""
    value = np.asarray(vector, dtype=np.float64)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError('finite three-component vector required')
    return np.array((value[0], -value[2], value[1]))


def research_to_m1_tangent(tangent: np.ndarray) -> np.ndarray:
    """Map the conjugate tangent by Q K Q transpose without symmetrization."""
    value = np.asarray(tangent, dtype=np.float64)
    if value.shape != (3, 3) or not np.isfinite(value).all():
        raise ValueError('finite 3x3 tangent required')
    rotation = np.array(((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)))
    return rotation @ value @ rotation.T


@dataclass(frozen=True, slots=True)
class GeometryComparison:
    """Keep the ledger and independent geometry separate, even when they disagree."""

    source: SIRecord
    geometry: tuple[SIQuantity, ...]
    relative_tolerance: float
    discrepancies: tuple[str, ...]
    calculated_mass_kg_m: float
    status: str


def compare_geometry(
    source: SIRecord,
    geometry: tuple[SIQuantity, ...],
    *,
    density_kg_m3: float,
    relative_tolerance: float,
) -> GeometryComparison:
    """Synthetic screen only; missing or inconsistent comparison data stays HOLD."""
    if type(source) is not SIRecord:
        raise ValueError('SIRecord required')
    if type(geometry) is not tuple or not geometry:
        raise ValueError('independent geometry tuple required')
    if isinstance(density_kg_m3, bool) or not isfinite(density_kg_m3) or density_kg_m3 <= 0:
        raise ValueError('positive finite density required')
    if not isfinite(relative_tolerance) or not 0 <= relative_tolerance < 1:
        raise ValueError('relative tolerance must be in [0,1)')
    ledger = {item.name: item for item in source.quantities}
    calculated = {}
    for item in geometry:
        if (
            type(item) is not SIQuantity
            or item.name in calculated
            or item.name not in ledger
            or item.unit != ledger[item.name].unit
            or not isfinite(item.value)
        ):
            raise ValueError('invalid independent geometry property')
        calculated[item.name] = item
    if 'area_m2' not in calculated or calculated['area_m2'].value <= 0:
        raise ValueError('positive independent area required')
    mass = calculated['area_m2'].value * density_kg_m3
    if not isfinite(mass):
        raise ValueError('nonfinite calculated mass')
    differences = []
    # Source mass and calculated rho*A are reported separately. It/Iw remain unapproved.
    excluded = {'mass_kg_m', 'It_m4', 'Iw_m6'}
    for name, item in ledger.items():
        if name in excluded:
            continue
        if name not in calculated:
            differences.append(name)
            continue
        actual = calculated[name].value
        scale = max(abs(item.value), abs(actual))
        if abs(actual - item.value) > relative_tolerance * scale:
            differences.append(name)
    status = 'HOLD' if differences else 'SYNTHETIC_SCREEN_ONLY'
    return GeometryComparison(
        source, geometry, relative_tolerance, tuple(differences), mass, status
    )
