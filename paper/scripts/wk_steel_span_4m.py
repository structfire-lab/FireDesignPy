"""Simply supported Category A specimens with a nonstructural cover.

SI inputs. Cover weight enters through the measured total dead load.
The input temperature order is lower flange, web and upper flange.
"""

import itertools

import numpy as np
from firestructpy.assembly import NodalLoad
from firestructpy.domain import Dof, ElementDofSpec, Support
from firestructpy.domain.structural_domain import Domain
from firestructpy.materials.steel_batch import SteelHistoryMaterial
from firestructpy.sections.fiber2d import FiberLayout, FiberSection
from firestructpy.solve.fiber_nonlinear2d import FiberMember, NonlinearAnalysis
from structdesignpy.core.element_inputs import exact_real, real_array


def steel_section(dimensions_m, strengths_Pa):
    """Rectangular strips without root fillets. Web and flanges use separate yields."""
    h, b, w, t = real_array(dimensions_m, (4,))
    fy = real_array(strengths_Pa, (2,))
    if not (h > 2 * t > 0 and b > w > 0 and np.min(fy) > 0):
        raise ValueError("Invalid section")
    y = []
    area = []
    parts = []
    a = -h / 2
    for j, (width, depth, n) in enumerate([(b, t, 3), (w, h - 2 * t, 22), (b, t, 3)]):
        y.extend(a + (np.arange(n) + 0.5) * depth / n)
        area.extend([width * depth / n] * n)
        parts.extend([j] * n)
        a += depth
    layout = FiberLayout(
        tuple(f"layer-{j}" for j in range(len(y))),
        np.arange(len(y)),
        np.column_stack((y, np.zeros(len(y)))),
        np.array(area),
        np.array(parts),
    )
    mats = tuple(
        SteelHistoryMaterial(name, name, fy[j], 200.0e9)
        for name, j in [("lower", 0), ("web", 1), ("upper", 0)]
    )
    return FiberSection(layout, mats)


def span_loads(span_m, positions_m, loads_N, dead_N_m, *, subdivisions=1):
    """Lump dead load on the original grid before optional midpoint refinement."""
    if type(subdivisions) is not int or subdivisions not in (1, 2):
        raise ValueError("Expected one or two elements per original segment")
    length = exact_real(span_m, "span_m")
    q = exact_real(dead_N_m, "dead_N_m")
    pos = real_array(positions_m, (len(positions_m),))
    load = real_array(loads_N, pos.shape)
    if (
        len(pos) not in (2, 4)
        or length <= 0
        or q < 0
        or min(load) <= 0
        or not np.all(np.diff(pos) > 0)
        or pos[0] <= 0
        or pos[-1] >= length
    ):
        raise ValueError("Invalid span or loads")
    x = np.unique([0.0, *pos, length / 2, length])
    if len(x) != len(pos) + 3:
        raise ValueError("Expected off-center loads")
    force = np.zeros_like(x)
    force[np.searchsorted(x, pos)] = load
    force[:-1] += q * np.diff(x) / 2
    force[1:] += q * np.diff(x) / 2
    grid = np.unique([*x, 0.25, length - 0.25])
    expanded = np.zeros_like(grid)
    expanded[np.searchsorted(grid, x)] = force
    x, force = grid, expanded
    if subdivisions == 2:
        refined = np.empty(2 * len(x) - 1)
        refined[::2] = x
        refined[1::2] = x[:-1] + np.diff(x) / 2
        x = refined
        original = force
        force = np.zeros_like(x)
        force[::2] = original
    return x, force


def build_span(section, span_m, positions_m, loads_N, dead_N_m, *, subdivisions=1):
    """Use the same load mesh for both formulations."""
    x, force = span_loads(
        span_m, positions_m, loads_N, dead_N_m, subdivisions=subdivisions
    )
    length = float(span_m)
    nodes = tuple(f"N{i}" for i in range(len(x)))
    beams = tuple(f"B{i}" for i in range(len(x) - 1))
    xy = {k: (float(v), 0.0) for k, v in zip(nodes, x, strict=True)}
    group = ElementDofSpec(
        "beam",
        beams,
        tuple(itertools.pairwise(nodes)),
        (Dof.UX, Dof.UY, Dof.RZ),
    )
    fixed = (
        Support(nodes[0], Dof.UX),
        Support(nodes[0], Dof.UY),
        Support(nodes[-1], Dof.UY),
    )
    pattern = tuple(
        NodalLoad(node, Dof.UY, -f) for node, f in zip(nodes, force, strict=True) if f
    )
    domain = Domain(xy, (group,), fixed, pattern)
    analysis = NonlinearAnalysis(
        domain,
        {
            k: FiberMember(section, 3, corotational=True, axial_bubble=True)
            for k in beams
        },
    )
    indices = tuple(
        domain.dofs.index(nodes[i], Dof.UY)
        for i in (0, np.searchsorted(x, length / 2), -1)
    )
    return analysis, indices
