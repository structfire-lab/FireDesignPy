"""Transfer a direct TRI3 history into one preloaded planar steel cantilever."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from firedesign.model import Member, ModelGeometry, ReferenceNode
from firedesign.model.ambient_mesh import AmbientMemberRun, AmbientMesh, FiberMemberSpec
from firedesign.model.member_temperature import SpanExposure
from firedesign.model.projected_member import NodalSectionArchive, ProjectedSpan
from firedesign.model.projected_subframe import ProjectedMemberInput
from firedesign.model.structural_fire.planar_cuts import capture_steel_cuts
from firedesign.model.structural_fire.planar_fibers import capture_steel_fibers
from firedesign.model.structural_fire.planar_frame import (
    PlanarSection,
    prepare_planar_frame,
)
from firedesign.model.structural_fire.planar_heating import advance_heating
from fireexchange import MemberFrame
from firestructpy.assembly import NodalLoad
from firestructpy.domain import Dof, Support
from firestructpy.materials.steel_batch import SteelHistoryMaterial
from firethermalpy import RobinRadiation, ThermalMesh, ThermalSolver
from firethermalpy.materials import code_table, steel
from firethermalpy.section.history import solve_history, verify_history
from structdesignpy.elements.spatial import SPATIAL_DOFS
from structdesignpy.materials.ambient import LinearElasticMaterial
from structdesignpy.sections.ambient_fiber import AmbientFiberSection
from structdesignpy.sections.fiber_geometry import FiberLayout3D

TIMES = (0.0, 30.0, 60.0, 90.0, 120.0)
LENGTH = 2.0
LOAD = 1000.0


def partition():
    # Local y across the width, z up. Mirror diagonals about both axes.
    yz = np.array([(y, z) for z in (-0.08, 0, 0.08) for y in (-0.05, 0, 0.05)])
    cells = np.array(
        [
            [0, 1, 3],
            [1, 4, 3],
            [1, 2, 5],
            [1, 5, 4],
            [3, 4, 7],
            [3, 7, 6],
            [4, 5, 7],
            [5, 8, 7],
        ]
    )
    return yz, cells


def thermal_model():
    yz, cells = partition()
    # Only the two bottom edges exchange heat. The other edges are insulated.
    mesh = ThermalMesh(yz, cells, [3] * 8, [[0, 1], [1, 2]])
    return ThermalSolver(
        mesh,
        {3: code_table(steel)},
        RobinRadiation(500.0, 500.0, 25.0, 0.0),
        relative_conduction=True,
    )


def heat():
    model = thermal_model()
    return model, solve_history(model, 20.0, TIMES, 2.0)


def prepare(model, history, expected_digest, folder):
    """Use the fixed section definition independently of the donor geometry."""
    verify_history(model, history, expected_digest=expected_digest)
    # A different, self-consistent donor must also match the intended inputs.
    verify_history(thermal_model(), history, expected_digest=expected_digest)
    yz, cells = partition()
    mesh = model.mesh
    if (
        history.times_s != TIMES
        or history.max_dt_s != 2.0
        or not np.all(history.temperatures_c[0] == 20.0)
    ):
        raise ValueError("expected the specified steel partition, times and ignition")
    path = folder / "steel.npz"
    with path.open("xb") as output:
        np.savez(
            output,
            nodes_m=mesh.node_loc_xy_m,
            triangles=mesh.tri_nodes,
            material_id=mesh.tri_material_id,
            time_s=history.times_s,
            temperature_C=history.temperatures_c,
        )
    source = NodalSectionArchive(
        "uniform", LENGTH / 2, path, sha256(path.read_bytes()).hexdigest()
    )
    span = ProjectedSpan(
        0.0, LENGTH, SpanExposure("bottom", "gas", True), True, (source,)
    )
    frame = MemberFrame((0, 0, 0), np.eye(3), np.eye(2), (0, 0))
    ids = np.arange(8, dtype=np.int64)
    target = ProjectedMemberInput(
        "beam", frame, (span,), yz[cells], ids, [3] * 8, (), {3: 0}
    )
    # Each triangle has area (0.05 m)(0.08 m)/2. Reverse the layout to check IDs.
    order = ids[::-1].copy()
    layout = FiberLayout3D(
        tuple(f"steel-{i}" for i in order),
        order,
        yz[cells[order]].mean(axis=1),
        np.full(8, 0.002),
        np.zeros(8, dtype=np.int64),
    )
    section = AmbientFiberSection(layout, (LinearElasticMaterial(200e9),))
    geometry = ModelGeometry(
        "cantilever",
        (ReferenceNode("A", (0, 0, 0)), ReferenceNode("B", (LENGTH, 0, 0))),
        (Member("beam", "A", "B"),),
    )
    ambient = AmbientMesh(geometry, {"beam": ()})
    spec = FiberMemberSpec(section, "solid-v1", 8e5, 3, vecxz=(0, 0, 1))
    run = AmbientMemberRun(
        ambient,
        ambient.fiber_members({"beam": spec}),
        [Support("A", d) for d in SPATIAL_DOFS],
        [NodalLoad("B", Dof.UZ, -LOAD)],
        run_id="cantilever",
        force_scale_N=2e6,
        length_scale_m=LENGTH,
    )
    origin = run.session.advance(0, parent=None)
    law = SteelHistoryMaterial("steel", "S355", 355e6, 200e9)
    return prepare_planar_frame(
        run,
        origin,
        [target],
        expected_parent=run.capture(origin).association,
        times_s=TIMES,
        sections={"beam": PlanarSection("solid-v1", (3,), (law,), 3)},
        supports=[Support("A", d) for d in (Dof.UX, Dof.UY, Dof.RZ)],
        loads=[NodalLoad("B", Dof.UY, -LOAD)],
    )


def observe(transfer, step, history):
    result = capture_steel_cuts(transfer, step)
    actions = result.frame.actions
    points = capture_steel_fibers(transfer, step).fibers
    yz, cells = partition()
    frame = history.temperatures_c[history.times_s.index(actions.time_s)]
    # For an affine TRI3 field the cell mean is the arithmetic mean of its vertices.
    expected = frame[cells].mean(axis=1)
    errors = []
    for p in points:
        fid = p.source_fiber_id
        y, z = yz[cells[fid]].mean(axis=0)
        np.testing.assert_allclose(
            [p.y_m, p.z_m, p.area_m2], [z, -y, 0.002], rtol=0, atol=1e-15
        )
        errors.append(abs(expected[fid] - p.temperature_C))
    if {(p.station, p.source_fiber_id) for p in points} != {
        (s, i) for s in range(3) for i in range(8)
    } or len(points) != 24:
        raise ValueError("incomplete station roster")
    np.testing.assert_allclose(errors, 0, rtol=0, atol=1e-11)
    nodes = {n.node: n for n in actions.nodes}
    tip = nodes["B"]
    fixed = nodes["A"].support
    # Moment of the downward tip load about A uses the current horizontal lever arm.
    np.testing.assert_allclose(
        [fixed.x_N, fixed.y_N, fixed.moment_Nm],
        [0, LOAD, LOAD * (LENGTH + tip.ux_m)],
        rtol=0,
        atol=1e-6,
    )
    mid = result.elements[0].resultants.at(0.5)
    np.testing.assert_allclose(mid.moment_Nm, -fixed.moment_Nm / 2, rtol=0, atol=1e-6)
    if actions.time_s == 0.0:
        # Euler-Bernoulli cantilever under an end load. Use the actual
        # centroid quadrature for I = sum(A z²), not the solid rectangle.
        inertia = 0.002 * np.sum(yz[cells].mean(axis=1)[:, 1] ** 2)
        linear_tip = -LOAD * LENGTH**3 / (3 * 200e9 * inertia)
        np.testing.assert_allclose(tip.uy_m, linear_tip, rtol=1e-7, atol=0)
    return {
        "time_s": actions.time_s,
        "generation": actions.generation,
        "tip_mm": 1000 * tip.uy_m,
        "max_error_C": float(max(errors)),
        "min_C": float(min(expected)),
        "max_C": float(max(expected)),
        "support_N": fixed.y_N,
        "support_Nm": fixed.moment_Nm,
        "midspan_Nm": mid.moment_Nm,
    }


def run(review_factory=None):
    model, history = heat()
    digest = history.digest
    with TemporaryDirectory() as folder:
        transfer = prepare(model, history, digest, Path(folder))
    review = review_factory(transfer) if review_factory else None
    analysis = transfer.binding.analysis
    step = transfer.advance_ambient(1, parent=analysis.committed, strict_balance=True)
    rows = []
    for t in TIMES:
        if t:
            path = advance_heating(transfer, t, parent=step.state, strict_balance=True)
            if path.path.status != "TARGET_REACHED":
                raise RuntimeError(path.path.status)
            step = path.endpoints[-1]
        rows.append(observe(transfer, step, history))
        if review:
            review.capture(step)
    return digest, rows, review


if __name__ == "__main__":
    receipt, states, _ = run()
    print("History SHA-256", receipt)
    for state in states:
        print(state)
