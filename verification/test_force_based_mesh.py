"""Exercise the logical XY beam, load splitting, identity and accepted outputs."""

from dataclasses import replace

import numpy as np
import pytest

from firedesign.model import Member, ModelGeometry, ReferenceNode
from firedesign.model.ambient import section_pin, spatial_model
from firedesign.model.ambient_mesh import AmbientMemberRun, AmbientMesh, PlanarForceSpec
from firedesign.recorder import CommonAmbientRecorder
from fireexchange.result_archive import verify_archive
from structdesignpy.assembly import NodalLoad
from structdesignpy.core import Dof, Support
from structdesignpy.elements.fiber_bowing_load import AffineReferenceForce
from structdesignpy.materials.ambient import LinearElasticMaterial
from structdesignpy.sections.ambient_fiber import AmbientFiberSection
from structdesignpy.sections.fiber_geometry import FiberLayout3D


def beam(cuts=(), reverse=False):
    geometry = ModelGeometry(
        "test",
        (ReferenceNode("a", (0, 0, 2)), ReferenceNode("b", (4, 0, 2))),
        (Member("span", *("ba" if reverse else "ab")),),
    )
    mesh = AmbientMesh(geometry, {"span": cuts})
    layout = FiberLayout3D(
        ("bottom", "top"),
        np.arange(2),
        np.array([[-0.15, 0], [0.15, 0]]),
        np.array([0.005, 0.005]),
        np.zeros(2, dtype=np.int64),
    )
    loads = [(0, 0, 0), (0, -1200, 0)]
    spec = PlanarForceSpec(
        AmbientFiberSection(layout, (LinearElasticMaterial(200e9),)),
        "steel",
        1e5,
        reference=AffineReferenceForce(*(loads[::-1] if reverse else loads)),
    )
    return mesh, spec


FIX = tuple(Support("a", d) for d in (Dof.UX, Dof.UY, Dof.RZ))


def test_xy_opt_in_and_ordered_load_split():
    mesh, spec = beam((1.0,))
    members = mesh.force_based_members({"span": spec})
    with pytest.raises(ValueError, match="planar_xy"):
        spatial_model(mesh.geometry, members, FIX)
    assert spatial_model(mesh.geometry, members, FIX, planar_xy=True).planar_xy
    a, b = (m.element for m in members)
    assert a.member_load.reference.end_N_m == b.member_load.reference.start_N_m == (0, -300, 0)
    assert a.plane_z_m == 2
    change = mesh.force_based_members({"span": replace(spec, station_count=7)})
    assert section_pin(a) != section_pin(change[0].element)
    with pytest.raises(ValueError, match="linear geometry"):
        replace(spec, pdelta=True)
    with pytest.raises(ValueError, match="one planar"):
        mesh.force_based_members({})


@pytest.mark.parametrize("reverse", [False, True])
def test_current_net_actions_and_two_sided_cut(tmp_path, reverse, monkeypatch):
    mesh, spec = beam((2.0,), reverse)
    members = mesh.force_based_members({"span": spec})
    middle = mesh.meshes["span"].nodes[1].node_id
    run = AmbientMemberRun(
        mesh,
        members,
        FIX,
        [NodalLoad(middle, Dof.UY, -1500.0)],
        planar_xy=True,
        run_id="cut",
        force_scale_N=5000.0,
        length_scale_m=4.0,
    )
    session = run.session
    writer = CommonAmbientRecorder(session, tmp_path / "archive", run_id=run.run_id)
    zero = session.advance(0.0, parent=None)
    writer.append(zero)
    point = session.advance(1.0, parent=zero)
    writer.append(point)
    seal = writer.finish()
    assert verify_archive(tmp_path / "archive", expected_sha256=seal)["count"] == 2
    with pytest.raises(ValueError, match="current root"):
        run.capture(zero)

    def forbid(*args):
        raise AssertionError("accepted output must not replay constitutive trials")

    monkeypatch.setattr(LinearElasticMaterial, "evaluate", forbid)
    snap = run.capture(point)
    assert snap.association.generation == 2
    reactions = {(r.node, r.dof): r.value for r in snap.reactions}
    assert reactions["a", "UY"] == pytest.approx(3900)
    assert reactions["a", "RZ"] == pytest.approx(9400)
    first, last = snap.members[0].segments
    assert first.basis == last.basis == "NET"
    left, right = first.stations[-1], last.stations[0]
    assert left.s_m == right.s_m == 2
    assert left.moment_z_Nm == pytest.approx(right.moment_z_Nm)
    assert abs(right.shear_y_N - left.shear_y_N) == pytest.approx(1500)
    assert session.current is point
    end = next(node for node in snap.nodes if node.key == "b")
    expected = -(1200 * 4**4 * 11 / 120 + 1500 * 2**2 * (3 * 4 - 2) / 6) / 45e6
    assert end.displacement_m[1] == pytest.approx(expected)
    assert snap == run.capture(point)
