"""Numerical checks with prescribed steel temperatures and constant reference geometry."""

import numpy as np

from firestructpy.assembly import NodalLoad
from firestructpy.domain import Dof, Support
from firestructpy.domain.dof import ElementDofSpec
from firestructpy.domain.structural_domain import Domain
from firestructpy.materials.history import SteelHistoryPoint
from firestructpy.materials.steel import SteelEnvelope, thermal_strain
from firestructpy.materials.steel_batch import SteelHistoryMaterial
from firestructpy.sections.fiber2d import FiberLayout, FiberSection
from firestructpy.solve.fiber_nonlinear2d import FiberMember, NonlinearAnalysis

AREA = 0.01
E = 200e9
FY = 355e6
ALPHA = 12e-6


def blocked_bar():
    """Separate expansion, stiffness and constitutive effects at zero total strain."""
    steel = SteelHistoryPoint(FY, E)
    law = SteelEnvelope(FY, E)
    rows = []
    for temperature in range(20, 601, 10):
        free = thermal_strain(temperature)
        props = law.properties(temperature)
        steel.trial(0.0, temperature)
        state = steel.commit()
        rows.append(
            {
                "temperature_C": temperature,
                "constant_N": -AREA * E * ALPHA * (temperature - 20),
                "expansion_N": -AREA * E * free,
                "elastic_N": -AREA * props.E * free,
                "envelope_N": AREA * law.evaluate(-free, temperature).stress,
                "history_N": AREA * state.stress,
                "plastic": state.accumulated,
            }
        )
    return rows


def build(portal, corotational, load_N):
    """Beam halves meet at E. In the portal, columns run from base to roof."""
    dofs = (Dof.UX, Dof.UY, Dof.RZ)
    coords = {"B": (0, 3), "E": (2, 3), "C": (4, 3)}
    links = {"BE": ("B", "E"), "EC": ("E", "C")}
    if portal:
        coords.update(A=(0, 0), D=(4, 0))
        links.update(AB=("A", "B"), DC=("D", "C"))
    fixed = ("A", "D") if portal else ("B", "C")
    domain = Domain(
        coords,
        [ElementDofSpec("frame", tuple(links), tuple(links.values()), dofs)],
        [Support(node, d) for node in fixed for d in dofs],
        [NodalLoad("E", Dof.UY, -load_N)],
    )
    layout = FiberLayout(
        ("lower", "upper"),
        np.array([0, 1], dtype=np.int64),
        np.array([[-0.1, 0.0], [0.1, 0.0]]),
        np.full(2, AREA / 2),
        np.zeros(2, dtype=np.int64),
    )
    steel = SteelHistoryMaterial("steel", "S355", FY, E)
    section = FiberSection(layout, (steel,))
    return NonlinearAnalysis(
        domain, {name: FiberMember(section, 3, corotational) for name in links}
    )


def schedule(t, order, peak, unload=False):
    first, second = min(t / 30, 1.0), max(0.0, (t - 30) / 30)
    if order == "load":
        factor, heat = first, second
    elif order == "heat":
        heat, factor = first, second
    else:
        raise ValueError("expected load or heat first")
    # Optional load pulse reaches the same peak halfway through the load phase.
    if unload:
        factor = 2 * factor if factor <= 0.5 else 1.0 - 1.5 * (factor - 0.5)
    return factor, 20.0 + heat * (peak - 20.0)


def solve(
    *,
    portal=False,
    corotational=True,
    load_N=10000.0,
    peak=100.0,
    order="load",
    step_s=3,
    unload=False,
):
    if type(step_s) is not int or step_s not in (1, 3, 5, 15):
        raise ValueError("choose a step that samples every load knot")
    if not np.isfinite(load_N) or load_N < 0 or not 20 <= peak <= 1100:
        raise ValueError("expected a downward load and first heating from 20 C")
    model = build(portal, corotational, load_N)
    left, right = ("A", "D") if portal else ("B", "C")
    ix = model.domain.dofs.index
    rows = []
    for t in range(0, 61, step_s):
        factor, temp = schedule(t, order, peak, unload)
        temperatures = {
            k: np.full((3, 2), temp if k in ("BE", "EC") else 20.0)
            for k in model.committed.members
        }
        step = model.advance(
            factor, temperatures, dt_s=step_s if t else 0.0, strict_balance=corotational
        )
        state = step.state
        u = state.displacement_glb
        r = step.reaction_glb
        plastic = [
            a.blocks[0].field("strain_plastic_accumulated")
            for member in state.members.values()
            for a in member.committed
        ]
        rows.append(
            {
                "time_s": t,
                "generation": state.generation,
                "beam_C": temp,
                "load_N": factor * load_N,
                "mid_mm": u[ix("E", Dof.UY)] * 1000,
                "joint_mm": u[ix("B", Dof.UX)] * 1000,
                "left_N": r[ix(left, Dof.UX)],
                "right_N": r[ix(right, Dof.UX)],
                "left_vertical_N": r[ix(left, Dof.UY)],
                "right_vertical_N": r[ix(right, Dof.UY)],
                "left_Nm": r[ix(left, Dof.RZ)],
                "right_Nm": r[ix(right, Dof.RZ)],
                "max_plastic": float(np.max(plastic)),
                "plastic_count": int(np.count_nonzero(plastic)),
            }
        )
    return rows


def cases():
    """Use a fresh history for each independent calculation."""
    for order in ("load", "heat"):
        for label, force, peak, unload in [
            ("elastic", 10000.0, 100.0, False),
            ("ramp", 400000.0, 500.0, False),
            ("pulse", 400000.0, 500.0, True),
        ]:
            yield (
                label,
                order,
                solve(portal=True, load_N=force, peak=peak, order=order, unload=unload),
            )


if __name__ == "__main__":
    print("Blocked bar: temperature (C), axial force (kN)")
    for point in blocked_bar():
        if point["temperature_C"] in (20, 70, 160, 400, 500, 600):
            print(point["temperature_C"], round(point["history_N"] / 1000, 3))
    print("Fixed beam: corotational, midspan (mm)")
    for mode in (False, True):
        print(mode, round(solve(corotational=mode)[-1]["mid_mm"], 6))
    print(
        "Portal: path, first phase, midspan (mm), left horizontal reaction (kN), plastic points"
    )
    for label, order, path in cases():
        end = path[-1]
        print(
            label,
            order,
            round(end["mid_mm"], 6),
            round(end["left_N"] / 1000, 6),
            end["plastic_count"],
        )
