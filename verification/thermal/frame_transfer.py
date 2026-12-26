"""Transfer independent section solves to a planar steel frame, then audit each fiber."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from structdesignpy.elements.spatial import SPATIAL_DOFS

from examples.results.heated_cantilever import TIMES
from firedesign.model import Member, ModelGeometry, ReferenceNode
from firedesign.model.ambient_mesh import AmbientMemberRun, AmbientMesh, FiberMemberSpec
from firedesign.model.member_temperature import SpanExposure
from firedesign.model.projected_member import ProjectedSpan
from firedesign.model.projected_subframe import ProjectedMemberInput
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
from firethermalpy import RobinRadiation, ThermalSolver
from firethermalpy.section.history import solve_history, verify_history

from .frame_case import FrameCase
from .h_profile import HGrid
from .section_resolution import (
    E,
    grid,
    independent_means,
    make_archive,
    model,
    section,
)
from .thermal_curvature import strain


def prepare(case, *, donor=4, target=2, dt_s=2.0, times_s=TIMES, emissivity=0.0):
    """Build an installed transfer from explicit thermal archives. SI and °C."""
    if type(case) is not FrameCase:
        raise ValueError("FrameCase required")
    if type(emissivity) not in (float, int) or not 0 <= emissivity <= 1:
        raise ValueError("Invalid effective emissivity")
    if type(times_s) is not tuple or len(times_s) < 2 or times_s[0] != 0:
        raise ValueError("Expected immutable output grid from ignition")
    h_section = isinstance(target, HGrid)
    if h_section != isinstance(donor, HGrid):
        raise ValueError("Use matching section families")
    if h_section:
        if target.geometry != donor.geometry or target.sides != donor.sides:
            raise ValueError("Inconsistent H section or heating perimeter")
        if donor.sides == 3 and any(c is not None for c in case.columns_C):
            raise ValueError("Three-sided exposure is defined for beams only")
        donor.properties()
        target.properties()
    nodes, lines = case.geometry()
    geometry = ModelGeometry(
        "roof",
        tuple(ReferenceNode(k, v) for k, v in nodes.items()),
        tuple(Member(k, a, b) for k, (a, b, _) in lines.items()),
    )
    cuts = {
        k: tuple(
            (3 if k.startswith("C") else (1 if case.windows_m is None else 0.5))
            * j
            / case.subdivisions(k)
            for j in range(1, case.subdivisions(k))
        )
        for k in lines
    }
    mesh = AmbientMesh(geometry, cuts)
    solid, vertices = section(target)
    ids = np.arange(len(vertices), dtype=np.int64)
    spec, sections, plans = {}, {}, []
    law = SteelHistoryMaterial("steel", "S355", 355e6, E)
    revision = f"solid-{target}"
    if h_section:
        from hashlib import sha256

        revision = "sharp-h-" + sha256(vertices.astype("<f8").tobytes()).hexdigest()
    fields = {}
    means = {}
    for temp in sorted({v for _, _, pair in lines.values() for v in (pair or (20.0,))}):
        solver = model(donor, gas=temp)
        if emissivity:
            solver = ThermalSolver(
                solver.mesh,
                solver.materials,
                RobinRadiation(temp, temp, 25.0, emissivity),
                relative_conduction=True,
            )
        history = solve_history(solver, 20.0, times_s, dt_s)
        verify_history(solver, history, expected_digest=history.digest)
        fields[temp] = (solver, history)
        # Polygon intersection and integration of each donor plane, independent of
        # the transfer's interpolation weights. Local width flips on these axes.
        for reflect in (False, True):
            means[temp, reflect] = independent_means(
                history, donor, target, reflect=reflect
            )
    with TemporaryDirectory() as folder:
        for k, (a, b, pair) in lines.items():
            beam = k.startswith("H")
            rot = np.diag([-1, -1, 1]) if case.reverse else np.eye(3)
            frame = MemberFrame(
                nodes[a],
                rot if beam else ((0, 0, 1), (0, -1, 0), (1, 0, 0)),
                np.eye(2) if beam and not case.reverse else ((-1, 0), (0, 1)),
                (0, 0),
            )
            length = mesh.meshes[k].length_m
            exposure = SpanExposure(
                (f"h{donor.sides}" if h_section else ("bottom" if beam else "minus_x"))
                if pair
                else "cold",
                "gas" if pair else None,
                pair is not None,
            )
            # Equal endpoint histories define a uniform field. Keep the source
            # identity check for genuinely different stations.
            if pair is None or pair[0] == pair[1]:
                sources = ((length / 2, 20.0 if pair is None else pair[0]),)
            else:
                sources = ((0.0, pair[0]), (length, pair[1]))
            archives = tuple(
                make_archive(Path(folder), *fields[t], s, k + str(j), pair is not None)
                for j, (s, t) in enumerate(sources)
            )
            plans.append(
                ProjectedMemberInput(
                    k,
                    frame=frame,
                    target_vertices_yz_m=vertices,
                    target_fiber_id=ids,
                    target_material_id=[3] * len(ids),
                    excluded_material_ids=(),
                    spans=(
                        ProjectedSpan(
                            0.0, length, exposure, len(sources) == 1, archives
                        ),
                    ),
                    law_index_by_material={3: 0},
                )
            )
            spec[k] = FiberMemberSpec(
                solid, revision, 8e5, 3, vecxz=(0, 0, 1) if beam else (1, 0, 0)
            )
            sections[k] = PlanarSection(revision, (3,), (law,), 3)
        bases = tuple(k for k in nodes if k.startswith("B"))

        def supports(dofs, vertical):
            return [
                Support(k, d)
                for k in bases
                for d in dofs
                if not (case.vertical_guides and k != "B1" and d == vertical)
            ]

        def loads(dof):
            return [NodalLoad(f"M{i}", dof, -p) for i, p in enumerate(case.loads_N)] + [
                NodalLoad(f"R{i}", dof, -case.outer_gravity_N)
                for i in (0, len(case.loads_N))
                if case.outer_gravity_N
            ]

        run = AmbientMemberRun(
            mesh,
            mesh.fiber_members(spec),
            supports(SPATIAL_DOFS, Dof.UZ),
            loads(Dof.UZ),
            run_id="roof",
            force_scale_N=2e6,
            length_scale_m=2.0,
        )
        origin = run.session.advance(0, parent=None)
        transfer = prepare_planar_frame(
            run,
            origin,
            plans,
            expected_parent=run.capture(origin).association,
            times_s=times_s,
            sections=sections,
            supports=supports((Dof.UX, Dof.UY, Dof.RZ), Dof.UY),
            loads=loads(Dof.UY),
        )
    return transfer, means


def audit(case, means, response, index, *, target=None):
    """Query physical locations from reference coordinates, not donor station numbers."""
    actions = response.frame.actions
    nodes = {n.node: n for n in actions.nodes}
    refs = {k: np.array([v.x_m - v.ux_m, v.y_m - v.uy_m]) for k, v in nodes.items()}
    coords, _ = case.geometry()
    expected = {}
    direction = {}
    # Sum the actual member-end actions at every rigid roof joint, including
    # the common column exactly once. The support reactions are separate.
    roof = {k: [] for k in coords if k.startswith("R")}
    nf = next(iter(means.values())).shape[1]
    for e in actions.elements:
        a, b = refs[e.start], refs[e.end]
        beam = abs(b[0] - a[0]) > 1.0e-8
        direction[e.element] = 1 if beam and b[0] > a[0] else -1
        for key, force in ((e.start, e.start_action), (e.end, e.end_action)):
            if key in roof:
                roof[key].append((force.x_N, force.y_N, force.moment_Nm))
        for j, xi in enumerate((-np.sqrt(0.6), 0.0, np.sqrt(0.6))):
            x, y = (a + b + xi * (b - a)) / 2
            if beam:
                i = int(x)
                gas = case.beams_C[i // 2]
                pair = None if gas is None else gas[i % 2 : i % 2 + 2]
                fraction = x - i
                if case.windows_m is not None:
                    span = case.windows_m[i // 2]
                    if span is None or not span[0] <= x - 2 * (i // 2) <= span[1]:
                        pair = None
            else:
                pair = case.columns_C[round(x / 2)]
                fraction = y / 3
            if pair is None:
                values = np.full(nf, 20.0)
            else:
                left, right = (means[t, not beam or case.reverse][index] for t in pair)
                values = (1 - fraction) * left + fraction * right
            for m, v in enumerate(values):
                expected[e.element, j, m] = v
    if any(
        len(v) != (3 if 0 < i < len(case.loads_N) else 2)
        for i, v in enumerate(roof.values())
    ):
        raise ValueError("Incomplete roof connectivity")
    joints = np.array([np.sum(v, axis=0) for v in roof.values()])
    # End actions are internal resultants. Subtract the applied nodal loads.
    for key in ("R0", f"R{len(case.loads_N)}"):
        joints[list(roof).index(key), 1] += case.outer_gravity_N
    np.testing.assert_allclose(joints, 0, rtol=0, atol=1.0e-6)
    yz, tri = grid(int(np.sqrt(nf / 2)) if target is None else target)
    depth = yz[tri].mean(axis=1)[:, 1]
    np.testing.assert_allclose(
        [direction[p.element] * p.y_m for p in response.fibers],
        [depth[p.source_fiber_id] for p in response.fibers],
        rtol=0,
        atol=1.0e-14,
    )
    actual = []
    target = []
    thermal = []
    for p in response.fibers:
        target.append(expected.pop((p.element, p.station, p.source_fiber_id)))
        actual.append(p.temperature_C)
        thermal.append(p.strain_thermal)
    if expected or len(actual) != nf * 3 * sum(
        case.subdivisions(k) for k in case.geometry()[1]
    ):
        raise ValueError("Incomplete fiber roster")
    err = np.abs(np.subtract(actual, target))
    diff = np.abs(np.subtract(thermal, strain(np.asarray(target))))
    np.testing.assert_allclose(err, 0, rtol=0, atol=1.0e-11)
    np.testing.assert_allclose(diff, 0, rtol=0, atol=1.0e-15)
    balance = actions.balance()
    np.testing.assert_allclose(
        [balance.x_N, balance.y_N, balance.moment_Nm], 0, rtol=0, atol=1.0e-6
    )
    row = {
        "time_s": actions.time_s,
        "generation": actions.generation,
        "points": len(actual),
        "max_C": max(actual),
        "error_K": max(err),
        "error_strain": max(diff),
        "balance_N": max(abs(balance.x_N), abs(balance.y_N)),
        "balance_Nm": abs(balance.moment_Nm),
    }
    row["roof_N"] = np.max(np.abs(joints[:, :2]))
    row["roof_Nm"] = np.max(np.abs(joints[:, 2]))
    for k in coords:
        n = nodes[k]
        if k.startswith("B") and k[1:].isdigit():
            row.update(
                {
                    k + "_Y_N": n.support.y_N,
                    k + "_X_N": n.support.x_N,
                    k + "_M_Nm": n.support.moment_Nm,
                }
            )
        row.update({k + "_uy_mm": 1000 * n.uy_m, k + "_ux_mm": 1000 * n.ux_m})
    np.testing.assert_allclose(
        sum(row[f"B{i}_Y_N"] for i in range(len(case.loads_N) + 1)),
        sum(case.loads_N) + 2 * case.outer_gravity_N,
        rtol=0,
        atol=1e-6,
    )
    for i in (0, len(case.loads_N)):
        key = f"B{i}"
        if case.vertical_guides:
            np.testing.assert_allclose(row[key + "_Y_N"], 0, atol=1e-6)
        else:
            np.testing.assert_allclose(row[key + "_uy_mm"], 0, atol=1e-12)
    for i in range(len(case.loads_N)):
        points = [nodes[k] for k in (f"R{i}", f"M{i}", f"R{i + 1}")]
        row[f"M{i}_relative_mm"] = 1000 * chord_offset(
            *[(q.x_m, q.y_m) for q in points]
        )
    return row


def chord_offset(left, middle, right):
    """Signed normal distance from a midspan node to the current left-right chord.

    All points are current XY coordinates in m. Positive is above the chord.
    """
    a, b, c = np.asarray([left, middle, right], dtype=float)
    if a.shape != (2,) or not np.all(np.isfinite([a, b, c])) or c[0] <= a[0]:
        raise ValueError("Expected a finite left-to-right chord")
    v = c - a
    w = b - a
    return float((v[0] * w[1] - v[1] * w[0]) / np.hypot(*v))


def trace(case, *, times_s=TIMES, **options):
    tr, means = prepare(case, times_s=times_s, **options)
    session = tr.binding.analysis
    step = tr.advance_ambient(1.0, parent=session.committed, strict_balance=True)
    for i, t in enumerate(times_s):
        if i:
            path = advance_heating(tr, t, parent=step.state, strict_balance=True)
            if path.path.status != "TARGET_REACHED":
                raise RuntimeError((t, path.path.status, session.committed.generation))
            step = path.endpoints[-1]
        if step.state is not session.committed or step.state.time_s != t:
            raise ArithmeticError("Uncommitted frame result")
        yield audit(
            case,
            means,
            capture_steel_fibers(tr, step),
            i,
            target=options.get("target", 2),
        )
