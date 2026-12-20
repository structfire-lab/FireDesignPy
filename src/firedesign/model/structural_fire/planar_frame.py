"""Prepare an independent planar analysis from a projected ambient XZ subframe.

The section grid is the target TRI3 partition. Its cell IDs are the exchange
source element IDs. Donor triangle contributions remain in the projection.
No spatial material state, support, load or integration-point value is copied.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType

import numpy as np

from fireexchange import MemberField, MemberFrame
from firestructpy.assembly import NodalLoad
from firestructpy.domain import Dof, ElementDofSpec, Support
from firestructpy.domain.structural_domain import Domain
from firestructpy.sections.fiber2d import FiberLayout, FiberSection, SectionMaterial
from firestructpy.solve.fiber_nonlinear2d import (
    FiberMember,
    NonlinearAnalysis,
    NonlinearState,
    NonlinearStep,
)
from firestructpy.thermal.binding import FieldRef, ThermalBinding

from ..ambient import Association
from ..ambient.mesh import AmbientMemberRun
from ..thermal_transfer.member_temperature import SpanExposure
from ..thermal_transfer.projected_member import _archive_fields
from ..thermal_transfer.projected_station import _structural_order
from ..thermal_transfer.projected_subframe import ProjectedMemberInput, _projection_plans
from ..thermal_transfer.tri3_temperature import Tri3Projection

# Global (X, Z, -Y) with positive counterclockwise planar rotation.
_TO_PLANE = ((1, 0, 0), (0, 0, 1), (0, -1, 0))


@dataclass(frozen=True, slots=True)
class PlanarSection:
    """Explicit planar laws in block order and their source material IDs."""

    revision: str
    material_ids: tuple[int, ...]
    materials: tuple[SectionMaterial, ...]
    order: int
    axial_bubble: bool = False

    def __post_init__(self):
        if type(self.axial_bubble) is not bool:
            raise TypeError("axial_bubble must be bool")
        if (
            type(self.material_ids) is not tuple
            or type(self.materials) is not tuple
            or len(self.materials) != len(self.material_ids)
            or any(type(i) is not int or i < 0 for i in self.material_ids)
            or len(set(self.material_ids)) != len(self.material_ids)
        ):
            raise ValueError("one distinct material ID per planar law required")


@dataclass(frozen=True, slots=True)
class PlanarTransfer:
    ambient_parent: Association
    binding: ThermalBinding
    exposure_by_element: Mapping[str, SpanExposure]
    projection_by_member: Mapping[str, Tri3Projection]

    def advance_ambient(
        self,
        factor: float,
        *,
        parent: NonlinearState,
        max_iterations: int = 30,
        strict_balance: bool = False,
    ) -> NonlinearStep:
        """Advance a mechanical load at the planar root's exact ignition temperatures."""
        analysis = self.binding.analysis
        with analysis._lock:
            if parent is not analysis.committed or parent.time_s != 0:
                raise ValueError("current planar parent at ignition required")
            self.binding.verify_state(parent)
            temperatures = {key: item.temperature_C for key, item in parent.members.items()}
            if any(not np.all(row == 20.0) for row in temperatures.values()):
                raise ValueError("ambient loading requires a 20 degree Celsius state")
            return analysis.advance(
                factor, temperatures, max_iterations=max_iterations, strict_balance=strict_balance
            )


def _planar_frame(frame):
    axes = frame.basis @ np.transpose(_TO_PLANE)
    origin = _TO_PLANE @ frame.origin_m
    if origin[2] != 0.0 or axes[0, 2] != 0.0:
        raise ValueError("expected a member in the global XZ plane")
    direction = axes[0]
    normal = np.array([0.0, 0.0, 1.0])
    basis = np.array([direction, np.cross(normal, direction), normal])
    rotation = basis[1:] @ axes[1:].T
    return MemberFrame(
        origin, basis, rotation @ frame.xy_to_yz, rotation @ frame.offset_yz_m
    ), rotation


def _planar_section(owned, projection, law_map, spec, rotation):
    if law_map != {key: i for i, key in enumerate(spec.material_ids)}:
        raise ValueError("inconsistent material assignment")
    first = owned[0][3][0]
    for _, _, segment, bindings in owned:
        if segment.section_revision != spec.revision:
            raise ValueError("section revision mismatch")
        for binding in bindings:
            ids, _ = _structural_order(projection, binding, law_map)
            if ids != tuple(first["source_fiber_id"]) or tuple(binding["fiber_id"]) != tuple(
                first["fiber_id"]
            ):
                raise ValueError("prismatic member requires a consistent fiber roster")
    layout = FiberLayout(
        tuple(first["fiber_id"]),
        np.asarray(first["source_fiber_id"], dtype=np.int64),
        np.asarray(first["centroid_loc_yz_m"]) @ rotation.T,
        np.asarray(first["area_m2"], dtype=np.float64),
        np.asarray(first["material_index"], dtype=np.int64),
    )
    return FiberSection(layout, spec.materials)


def _span_field(mesh, span, frame, rotation, spec, projection, fields, times, roles):
    cells = projection.fibers
    ids = [cell.fiber_id for cell in cells]
    return MemberField(
        member_id=mesh.member_id,
        section_id=spec.revision,
        length_m=mesh.length_m,
        frame=frame,
        mode="uniform" if span.uniform else "stations",
        station_ids=tuple(a.station_id for a in span.archives),
        source_sha256=tuple(a.archive_sha256 for a in span.archives),
        mesh_sha256=projection.mesh_sha256,
        excluded_area_m2=projection.excluded_area_m2,
        arrays=dict(
            s_m=[a.station_m for a in span.archives],
            time_s=times,
            centroid_yz_m=np.asarray([c.centroid_yz_m for c in cells]) @ rotation.T,
            area_m2=[c.area_m2 for c in cells],
            fiber_id=ids,
            source_element_id=ids,
            material_id=[c.material_id for c in cells],
            material_role=[roles[c.material_id] for c in cells],
            temperature_C=np.stack([fields[a.path, a.archive_sha256][1] for a in span.archives]),
        ),
    )


def _field_refs(folder, plan, spec, times, initial, members, refs, exposures):
    mesh, _, spans, target, law_map, owned = plan
    frame, rotation = _planar_frame(target["frame"])
    projections, fields = _archive_fields(spans, target, times, initial, full_grid=True)
    if len(projections) != 1 or target["excluded_material_ids"]:
        raise ValueError("one complete source mesh per planar member required")
    projection = next(iter(projections.values()))
    section = _planar_section(owned, projection, law_map, spec, rotation)
    roles = {code: spec.materials[i].material_id for code, i in law_map.items()}
    source_ids = tuple(map(int, section.layout.source_fiber_id))
    keys = tuple((code, roles[code]) for code in spec.material_ids)
    # Two sides of an exposure cut may have different fields at exactly the same station.
    for index, span in enumerate(spans):
        field = _span_field(mesh, span, frame, rotation, spec, projection, fields, times, roles)
        directory = folder / str(index)
        field.write(directory)
        manifest = sha256((directory / "manifest.json").read_bytes()).hexdigest()
        arrays = sha256((directory / "arrays.npz").read_bytes()).hexdigest()
        for interval, owner, _, _ in owned:
            if owner is not span:
                continue
            eid = interval.element_id
            refs[eid] = FieldRef(
                directory,
                manifest,
                arrays,
                mesh.member_id,
                spec.revision,
                mesh.length_m,
                frame,
                field.station_ids,
                field.source_sha256,
                projection.mesh_sha256,
                interval.s_start_m,
                interval.s_end_m,
                source_ids,
                keys,
            )
            members[eid] = FiberMember(
                section, spec.order, corotational=True, axial_bubble=spec.axial_bubble
            )
            exposures[eid] = span.exposure
    return projection


def prepare_planar_frame(
    run: AmbientMemberRun,
    point,
    inputs: Iterable[ProjectedMemberInput],
    *,
    expected_parent: Association,
    times_s,
    sections: Mapping[str, PlanarSection],
    supports: Iterable[Support],
    loads: Iterable[NodalLoad],
) -> PlanarTransfer:
    """Bind complete source grids to actual planar Gauss points without advancing time.

    Supply independent supports and loads in planar UX, UY, RZ. The spatial
    accepted point identifies geometry and fibers, never the planar preload.
    """
    sections = dict(sections)
    supports, loads = tuple(supports), tuple(loads)
    _, plans, times, initial = _projection_plans(run, point, inputs, expected_parent, times_s, 20.0)
    if set(sections) != set(run.mesh.meshes) or any(
        type(s) is not PlanarSection for s in sections.values()
    ):
        raise ValueError("one planar section per member required")
    geometry = run.mesh.geometry
    coords = {}
    for node in geometry.nodes:
        x, y, z = node.reference_position_m
        if y != 0.0:
            raise ValueError("expected nodes in the global XZ plane")
        coords[node.key] = (x, z)
    group = ElementDofSpec(
        "planar",
        tuple(m.key for m in geometry.members),
        tuple((m.i_node_key, m.j_node_key) for m in geometry.members),
        (Dof.UX, Dof.UY, Dof.RZ),
    )
    domain = Domain(coords, (group,), supports, loads)
    members, refs, exposures, projections = {}, {}, {}, {}
    with TemporaryDirectory() as folder:
        for index, plan in enumerate(plans):
            key = plan[1]
            projections[key] = _field_refs(
                Path(folder) / str(index),
                plan,
                sections[key],
                times,
                initial,
                members,
                refs,
                exposures,
            )
        analysis = NonlinearAnalysis(domain, members)
        binding = ThermalBinding(analysis, refs)
        binding.verify_state(analysis.committed)
    if run.capture(point).association != expected_parent:
        raise ValueError("ambient parent changed during planar transfer")
    return PlanarTransfer(
        expected_parent, binding, MappingProxyType(exposures), MappingProxyType(projections)
    )
