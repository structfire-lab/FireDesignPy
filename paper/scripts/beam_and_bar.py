"""SI reproduction drivers for prescribed temperatures. No external tables or solver results."""

import numpy as np
from firestructpy.materials.history import SteelHistoryPoint
from firestructpy.model import NodalLoad, Node, Restraint
from firestructpy.sections import Fiber, FiberSection
from firestructpy.sections.nonlinear import NonlinearFiberSection, PointFiber
from firestructpy.solve.nonlinear import NonlinearMember, NonlinearStructure
from firestructpy.thermoelastic import ThermalMember, ThermalModel, solve_thermal


def bar(length, width, height, strength, E, n, pairs, free):
    """Restrained and free bars. Supply top and bottom temperatures in degrees Celsius."""
    y = (np.arange(n) + 0.5 - n / 2) * (height / n)
    section = NonlinearFiberSection(
        [
            PointFiber(
                str(i), -float(v), width * height / n, SteelHistoryPoint(strength, E)
            )
            for i, v in enumerate(y)
        ]
    )
    constraints = [Restraint(i // 3, i % 3) for i in range(6) if not (free and i == 3)]
    model = NonlinearStructure(
        [Node(0.0, 0.0), Node(length, 0.0)],
        [NonlinearMember("S", 0, 1, section, order=2)],
        constraints,
    )
    for top, bottom in pairs:
        temps = {
            str(i): float((top + bottom) * 0.5 + z * (bottom - top) / height)
            for i, z in enumerate(y)
        }
        model.solve([0.0] * 6, {"S": {g.id: temps for g in model.stations[0][1]}})
        model.commit()
        state = model.committed
        N, M = state.elements[0].sections[0].force
        yield [top, bottom, state.displacement[3] * 1e3, N / 1e3, M / 1e3]


def beam(p, n, fixed):
    """Midpoint-constant temperature increments following Jiang and Usmani (2018), Figs. 7 and 9.

    Include p=0 as a constant-temperature-profile control. Compute from the
    specified temperature gradient without substituting the printed curvature.
    """
    if p not in (0, 1, 2) or n < 2 or n % 2:
        raise ValueError("Use p=0,1,2 and a positive even element count.")
    L, b, h, E, alpha, q = 6.0, 0.04, 0.08, 200e9, 12e-6, 1000.0
    dx = L / n
    nodes = tuple(Node(i * dx, 0.0) for i in range(n + 1))
    ys = np.array([-1.0, 1.0]) * h / np.sqrt(12.0)
    members = []
    loads = np.zeros((n + 1, 3))
    for i in range(n):
        x = (i + 0.5) * dx
        theta = (600.0 - 5000.0 * ys) * (2 * min(x, L - x) / L) ** p
        sec = FiberSection(
            tuple(
                Fiber(str(j), z, b * h / 2, E, alpha, 20.0 + theta[j], 20.0)
                for j, z in enumerate(ys)
            )
        )
        members.append(ThermalMember(i, i + 1, sec))
        loads[i : i + 2, 1] -= q * dx / 2
        loads[i : i + 2, 2] += np.array([-1.0, 1.0]) * q * dx**2 / 12
    supports = [Restraint(0, 0), Restraint(0, 1), Restraint(n, 1)]
    if fixed:
        supports.append(Restraint(n, 0))
    result = solve_thermal(
        ThermalModel(
            nodes,
            tuple(members),
            tuple(supports),
            tuple(NodalLoad(i, *f) for i, f in enumerate(loads)),
        )
    )
    return [
        result.displacement[n // 2, 1] * 1000,
        result.displacement[-1, 0] * 1000,
        result.reaction[-1, 0] / 1000,
    ]
