"""Compare an XY force-based portal to independently assembled elastic EB members."""

import math

import numpy as np
import pytest

from firedesign.model import Member, ModelGeometry, ReferenceNode
from firedesign.model.ambient_mesh import AmbientMemberRun, AmbientMesh, PlanarForceSpec
from firedesign.recorder import CommonAmbientRecorder
from fireexchange.result_archive import verify_archive
from structdesignpy.assembly import NodalLoad
from structdesignpy.core import Dof, Support
from structdesignpy.elements.frame2d import ElasticFrame2D
from structdesignpy.materials.ambient import LinearElasticMaterial
from structdesignpy.sections.ambient_fiber import AmbientFiberSection
from structdesignpy.sections.fiber_geometry import FiberLayout3D
from structdesignpy.solvers.linear_static import LinearMember, LinearStaticModel, solve_linear_static


@pytest.mark.parametrize("split", [False, True])
def test_gravity_sway_reversal(tmp_path, split):
    nodes = {"L": (0.0, 0.0), "A": (0.0, 4.0), "B": (5.0, 4.0), "R": (5.0, 0.0)}
    ends = {"columnL": ("L", "A"), "beam": ("A", "B"), "columnR": ("R", "B")}
    geometry = ModelGeometry(
        "portal",
        [ReferenceNode(k, (*v, 1.0)) for k, v in nodes.items()],
        [Member(key, *pair) for key, pair in ends.items()],
    )
    mesh = AmbientMesh(geometry, {k: (1.5,) if split else () for k in ends})
    layout = FiberLayout3D(
        ("a", "b"),
        np.arange(2),
        np.array([[-0.15, 0], [0.15, 0]]),
        np.full(2, 0.005),
        np.zeros(2, dtype=np.int64),
    )
    spec = PlanarForceSpec(
        AmbientFiberSection(layout, (LinearElasticMaterial(200e9),)), "steel", 1e5
    )
    fixed = [Support(n, d) for n in ("L", "R") for d in (Dof.UX, Dof.UY, Dof.RZ)]
    gravity = [NodalLoad("A", Dof.UY, -25000.0), NodalLoad("B", Dof.UY, -18000.0)]
    run = AmbientMemberRun(
        mesh,
        mesh.force_based_members(dict.fromkeys(ends, spec)),
        fixed,
        [NodalLoad("A", Dof.UX, 12000.0)],
        fixed_loads=gravity,
        planar_xy=True,
        run_id="portal",
        force_scale_N=5e4,
        length_scale_m=5.0,
    )
    reference = LinearStaticModel(
        tuple(nodes),
        [
            LinearMember(
                key, (i, j), ElasticFrame2D(nodes[i], nodes[j], 200e9, 0.01, 0.01 * 0.15**2)
            )
            for key, (i, j) in ends.items()
        ],
        fixed,
    )
    writer = CommonAmbientRecorder(run.session, tmp_path / "portal", run_id=run.run_id)
    parent = None
    for factor in (0.0, 1.0, -1.0, 0.0):
        step = run.session.advance(factor, parent=parent)
        snapshot = run.capture(step)
        writer.append(step)
        solution = solve_linear_static(
            reference, [*gravity, NodalLoad("A", Dof.UX, 12000.0 * factor)]
        ).equilibrium
        assert snapshot.association.generation == step.generation
        for node in snapshot.nodes:
            if node.key in nodes:
                rot = node.rotation_rows
                for dof, value in zip(
                    (Dof.UX, Dof.UY, Dof.RZ),
                    (*node.displacement_m[:2], math.atan2(rot[1][0], rot[0][0])),
                    strict=True,
                ):
                    idx = reference.dofs.index(node.key, dof)
                    assert value == pytest.approx(
                        solution.displacement_glb[idx], rel=1e-9, abs=1e-12
                    )
                if node.key == "A":
                    print(
                        "split", split, "factor", factor, "A UX mm", node.displacement_m[0] * 1000
                    )
        reactions = {(r.node, r.dof): r.value for r in snapshot.reactions}
        for support in fixed:
            idx = reference.dofs.index(support.node_id, support.dof)
            assert reactions[support.node_id, support.dof.name] == pytest.approx(
                solution.reaction_glb[idx], abs=1e-6, rel=1e-9
            )
        if parent is not None:
            with pytest.raises(ValueError):
                writer.append(parent)
            assert run.session.current is step
        parent = step
    assert verify_archive(tmp_path / "portal", expected_sha256=writer.finish())["count"] == 4
