"""Resolution checks using the actual accepted history and planar steel API."""

from hashlib import sha256

import numpy as np
from firedesign.model.projected_member import NodalSectionArchive
from firedesign.model.tri3_temperature import prepare_tri3_projection
from fireexchange import MemberFrame
from firethermalpy import RobinRadiation, ThermalMesh, ThermalSolver
from firethermalpy.materials import code_table, steel
from structdesignpy.materials.ambient import LinearElasticMaterial
from structdesignpy.sections.ambient_fiber import AmbientFiberSection
from structdesignpy.sections.fiber_geometry import FiberLayout3D

from examples.results.heated_cantilever import partition
from verification.thermal.h_profile import HGrid

E = 200e9


def grid(n, diagonal="symmetric"):
    """Return the explicit H grid or the original n by n rectangle."""
    if isinstance(n, HGrid):
        if diagonal != "symmetric":
            raise ValueError("H grid owns its mirrored diagonal pattern")
        return n.mesh[:2]
    if type(n) is not int or n < 2 or n % 2:
        raise ValueError("positive even subdivision count required")
    if diagonal not in ("symmetric", "opposite", "forward", "backward", "alternating"):
        raise ValueError("unknown diagonal pattern")
    if n == 2 and diagonal == "symmetric":
        return partition()
    axis = np.arange(-n // 2, n // 2 + 1) / (n // 2)
    nodes = np.array([(y, z) for z in 0.08 * axis for y in 0.05 * axis])
    cells = []
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            b, c, d = a + 1, a + n + 2, a + n + 1
            same = (i < n // 2) == (j < n // 2)
            forward = {
                "symmetric": not same,
                "opposite": same,
                "forward": True,
                "backward": False,
                "alternating": (i + j) % 2 == 0,
            }[diagonal]
            cells.extend(((a, b, c), (a, c, d)) if forward else ((a, b, d), (b, c, d)))
    return nodes, np.array(cells)


def model(n, *, diagonal="symmetric", gas=500.0):
    yz, cells = grid(n, diagonal)
    boundary = n.mesh[3] if isinstance(n, HGrid) else [[i, i + 1] for i in range(n)]
    mesh = ThermalMesh(yz, cells, [3] * len(cells), boundary)
    return ThermalSolver(
        mesh,
        {3: code_table(steel)},
        RobinRadiation(gas, gas, 25.0, 0.0),
        relative_conduction=True,
    )


def make_archive(folder, solver, history, station, key, hot):
    mesh = solver.mesh
    path = folder / (key + ".npz")
    values = history.temperatures_c
    with path.open("xb") as out:
        np.savez(
            out,
            nodes_m=mesh.node_loc_xy_m,
            triangles=mesh.tri_nodes,
            material_id=mesh.tri_material_id,
            time_s=history.times_s,
            temperature_C=values if hot else np.full_like(values, 20.0),
        )
    return NodalSectionArchive(
        key, station, path, sha256(path.read_bytes()).hexdigest()
    )


def section(n):
    nodes, tri = grid(n)
    count = len(tri)
    # Bind the independent target geometry with the same exact triangle
    # integrals as the projection. Floating-point vertex means can differ by one ULP.
    cells = prepare_tri3_projection(
        nodes_m=nodes,
        triangles=tri,
        material_id=[3] * count,
        frame=MemberFrame((0, 0, 0), np.eye(3), np.eye(2), (0, 0)),
        excluded_material_ids=(),
        target_vertices_yz_m=nodes[tri],
        target_fiber_id=np.arange(count),
        target_material_id=[3] * count,
    ).fibers
    order = np.arange(count - 1, -1, -1, dtype=np.int64)
    layout = FiberLayout3D(
        tuple(f"cell-{i}" for i in order),
        order,
        np.array([cells[i].centroid_yz_m for i in order]),
        np.array([cells[i].area_m2 for i in order]),
        np.zeros(count, dtype=np.int64),
    )
    return AmbientFiberSection(layout, (LinearElasticMaterial(E),)), nodes[tri]


def independent_means(history, thermal_n, fiber_n, *, reflect=False):
    """Independent polygon intersection and affine plane integration in SI units."""
    from shapely import Polygon, STRtree

    yz, tri = grid(thermal_n)
    points, cells = grid(fiber_n)
    if reflect:
        points = points * np.array([-1.0, 1.0])
    polys = [Polygon(v) for v in yz[tri]]
    tree = STRtree(polys)
    # Solve for temperature rise on each donor plane. The integral of a
    # plane over any polygon equals its area times the value at its centroid.
    basis = np.column_stack((np.ones(len(yz)), yz))[tri]
    planes = np.linalg.solve(basis, (history.temperatures_c.T[tri] - 20.0))
    out = []
    for vertices in points[cells]:
        target = Polygon(vertices)
        integrated = np.zeros(len(history.times_s))
        covered = 0.0
        for j in tree.query(target):
            part = target.intersection(polys[j])
            if part.area == 0:
                continue
            covered += part.area
            c = part.centroid
            integrated += part.area * (np.array([1.0, c.x, c.y]) @ planes[j])
        np.testing.assert_allclose(covered, target.area, rtol=1e-12, atol=0)
        out.append(20.0 + integrated / target.area)
    return np.array(out).T
