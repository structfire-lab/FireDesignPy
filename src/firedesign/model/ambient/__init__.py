"""Research model/result association. Logical keys must match the declared Solver keys."""

from dataclasses import asdict, dataclass
from hashlib import sha256

from fireexchange.accepted_journal import _json, result_roster
from fireexchange.ambient_results import AmbientResultPacket
from structdesignpy.elements.frame3d import ReferenceFrame3D
from structdesignpy.elements.stateful import FiberBowingAdapter, FiberForceBasedAdapter
from structdesignpy.solvers.ambient_session import AmbientSession
from structdesignpy.solvers.mixed import MixedAmbientSession
from structdesignpy.solvers.spatial_nonlinear import SpatialModel

from .. import ModelGeometry


def spatial_model(model, members, supports, *, links=(), planar_xy=False):
    """Build one exact spatial member per Modeler member. No implicit subdivision."""
    if type(model) is not ModelGeometry:
        raise TypeError("ModelGeometry required")
    members = tuple(members)
    supplied = sorted((m.element_id, m.nodes) for m in members)
    if supplied != [(m.key, (m.i_node_key, m.j_node_key)) for m in model.members]:
        raise ValueError("ordered topology mismatch")
    return SpatialModel(
        {n.key: n.reference_position_m for n in model.nodes},
        members,
        tuple(supports),
        links=tuple(links),
        planar_xy=planar_xy,
    )


def reference_frame(element):
    if type(element) is FiberForceBasedAdapter:
        start, end = element.reference_endpoints_m
        return ReferenceFrame3D.from_endpoints(start, end, (0.0, 0.0, 1.0))
    return element.element.frame if type(element) is FiberBowingAdapter else element.frame


def section_pin(element):
    """Fibre geometry, material roster and basis. Excludes loading and solution state."""
    frame = reference_frame(element)
    planar = type(element) is FiberForceBasedAdapter
    if planar or type(element) is FiberBowingAdapter:
        element = element.element
    layout = element.section.layout
    body = dict(
        basis=frame.basis.tolist(),
        position=[frame.origin_m, frame.end_m],
        fibers=list(layout.fiber_id),
        source_ids=layout.source_fiber_id.tolist(),
        yz_m=layout.centroid_loc_yz_m.tolist(),
        area_m2=layout.area_m2.tolist(),
        law_index=layout.material_index.tolist(),
        materials=[asdict(law.identity) for law in element.section.laws],
    )
    if planar:
        body.update(formulation="force-based-xy", stations=element.rule)
        return sha256(b'firedesign.planar-section/0.1\0' + _json(body)).hexdigest()
    return sha256(b'firedesign.section-association/0.1\0' + _json(body)).hexdigest()


@dataclass(frozen=True, slots=True)
class Association:
    model_sha256: str
    roster_sha256: str
    packet_sha256: str
    generation: int


def associate(model, session, point, *, run_id, expected_sections):
    """Recompute actual current DTO under lock. Never accepts a caller's detached state."""
    receipt, _ = _associated_result(
        model, session, point, run_id=run_id, expected_sections=expected_sections
    )
    return receipt


def _associated_result(model, session, point, *, run_id, expected_sections):
    """Return the receipt and the exact detached body checked in the same read."""
    if type(model) is not ModelGeometry or type(session) not in (
        AmbientSession,
        MixedAmbientSession,
    ):
        raise TypeError("exact geometry and session required")
    with session._lock:
        if point is None or session.current is not point or session._advancing:
            raise ValueError("current root required")
        if type(session) is AmbientSession:
            elements = {m.element_id: m.element for _, g in session._model._groups for m in g}
            body = session.result(point)
        else:
            elements = {m.definition.element_id: m.definition for m in point.chart.graph.members}
            elements.update({m.element_id: m.element for m in session._members})
            body = session.result(point, run_id=run_id)
        packet = AmbientResultPacket.from_body(body)
        actual = {n["node_id"]: tuple(n["reference_position_m"]) for n in body["nodes"]}
        if (
            actual != {n.key: n.reference_position_m for n in model.nodes}
            or body["run_id"] != run_id
        ):
            raise ValueError("node geometry or run mismatch")
        expected = {m.key: (m.i_node_key, m.j_node_key) for m in model.members}
        if expected != {m["element_id"]: tuple(m["nodes"]) for m in body["members"]}:
            raise ValueError("ordered topology mismatch")
        sections = {
            m["element_id"]: (m["section_revision"], section_pin(elements[m["element_id"]]))
            for m in body["members"]
        }
        if sections != expected_sections:
            raise ValueError("section or material identity mismatch")
        geometry = dict(nodes=model.reference_node_digest, members=expected, sections=sections)
        receipt = Association(
            sha256(_json(geometry)).hexdigest(),
            sha256(_json(result_roster(body))).hexdigest(),
            packet.sha256,
            point.generation,
        )
        return receipt, body
