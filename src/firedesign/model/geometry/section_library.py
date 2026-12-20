"""Explicit common single-steel section definitions and named paired catalog.

Origin: existing M1 H-section builder and tube area quadrature. No solver changes.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from firestructpy.elements.frame3d_reference import ElasticSection3D
from firestructpy.materials.steel_batch import SteelHistoryMaterial
from firestructpy.sections.fiber3d import FiberSection3D

from ..ambient.adapter import AmbientSectionInput
from ..geometry.h_section import HSectionGeometry, HSectionQuadrature, _positive, prepare_h_section
from ..geometry.tube_section import (
    CircularTubeGeometry,
    RectangularTubeGeometry,
    TubeQuadrature,
    tube_section_layout,
)


@dataclass(frozen=True, slots=True)
class SectionDefinition:
    geometry: HSectionGeometry | CircularTubeGeometry | RectangularTubeGeometry
    quadrature: HSectionQuadrature | TubeQuadrature
    material: SteelHistoryMaterial
    shear_modulus_Pa: float
    torsion_constant_m4: float
    integration_points: int = 5


@dataclass(frozen=True, slots=True)
class SectionCatalog:
    reference: Mapping[str, ElasticSection3D]
    ambient: Mapping[str, AmbientSectionInput]


def prepare_section_catalog(definitions: Mapping[str, SectionDefinition]) -> SectionCatalog:
    """Deterministic paired mappings. All supplied keys must be used by M1 adapter."""
    if not isinstance(definitions, Mapping) or not definitions:
        raise ValueError('nonempty named section definitions required')
    if any(
        type(k) is not str or not k.strip() or type(v) is not SectionDefinition
        for k, v in definitions.items()
    ):
        raise ValueError('nonempty string keys and explicit SectionDefinition required')
    reference, ambient = {}, {}
    for key in sorted(definitions):
        definition = definitions[key]
        g, q, m = definition.geometry, definition.quadrature, definition.material
        G = _positive(definition.shear_modulus_Pa, 'shear_modulus_Pa')
        J = _positive(definition.torsion_constant_m4, 'torsion_constant_m4')
        n = definition.integration_points
        if type(m) is not SteelHistoryMaterial or type(n) is not int or n not in (3, 5, 7):
            raise ValueError('exact steel material and 3, 5 or 7 integration points required')
        _positive(G * J, 'rigidity_Nm2')
        if type(g) is HSectionGeometry:
            pair = prepare_h_section(
                g, q, m, shear_modulus_Pa=G, torsion_constant_m4=J, integration_points=n
            )
            reference[key], ambient[key] = pair.reference, pair.ambient
        else:
            layout = tube_section_layout(g, q)
            p = g.properties()
            E = dict(m.parameter_definition.values)['elastic_modulus_ref_Pa']
            reference[key] = ElasticSection3D(E, G, p.area_m2, p.Iy_m4, p.Iz_m4, J)
            ambient[key] = AmbientSectionInput(FiberSection3D(layout, (m,)), G * J, n)
    return SectionCatalog(MappingProxyType(reference), MappingProxyType(ambient))
