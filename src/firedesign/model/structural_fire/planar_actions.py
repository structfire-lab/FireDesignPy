"""Current planar support resultants and element end actions under nodal loads."""

from dataclasses import dataclass
from math import fsum, hypot, isfinite

import numpy as np

from firestructpy.domain import Dof
from firestructpy.solve.fiber_nonlinear2d import NonlinearStep

from ..structural_fire.planar_frame import PlanarTransfer


@dataclass(frozen=True, slots=True)
class PlaneForce:
    x_N: float
    y_N: float
    moment_Nm: float


@dataclass(frozen=True, slots=True)
class PlanarNode:
    node: str
    x_m: float
    y_m: float
    ux_m: float
    uy_m: float
    rotation_rad: float
    restrained: tuple[bool, bool, bool]
    load: PlaneForce
    support: PlaneForce
    free_residual: PlaneForce


@dataclass(frozen=True, slots=True)
class PlanarEndActions:
    element: str
    start: str
    end: str
    start_action: PlaneForce
    end_action: PlaneForce
    axial_N: float


@dataclass(frozen=True, slots=True)
class PlanarActions:
    generation: int
    time_s: float
    load_factor: float
    nodes: tuple[PlanarNode, ...]
    elements: tuple[PlanarEndActions, ...]

    def balance(self, origin_m: tuple[float, float] = (0.0, 0.0)) -> PlaneForce:
        """Sum applied loads and support reactions about a fixed point in the current plane."""
        x, y = origin_m
        if not isfinite(x) or not isfinite(y):
            raise ValueError("finite moment origin required")
        terms = [(n, force) for n in self.nodes for force in (n.load, n.support)]
        return PlaneForce(
            fsum(f.x_N for _, f in terms),
            fsum(f.y_N for _, f in terms),
            fsum(f.moment_Nm + (n.x_m - x) * f.y_N - (n.y_m - y) * f.x_N for n, f in terms),
        )


def capture_actions(transfer: PlanarTransfer, step: NonlinearStep) -> PlanarActions:
    """Read one current equilibrium. Axial tension is positive along the deformed chord."""
    analysis = transfer.binding.analysis
    with analysis._lock:
        state = step.state
        if state is not analysis.committed or state.generation < 1:
            raise ValueError("current planar equilibrium required")
        transfer.binding.verify_state(state)
        domain = analysis.domain
        dofs = domain.dofs
        assembled = step.assembled
        loads = state.load_factor * domain.reference_load_glb
        residual = assembled.internal_force_glb - loads
        if not (
            np.array_equal(assembled.external_force_glb, loads)
            and np.array_equal(step.reaction_glb, residual)
            and np.array_equal(domain.transformation.project(-residual), step.residual_reduced)
            and assembled.member_responses.keys() == state.members.keys()
        ):
            raise ValueError("inconsistent planar equilibrium data")
        fixed = set(dofs.fixed_dofs)
        nodes = {}
        for name, coordinates in domain.coordinates_glb_m.items():
            indices = [dofs.index(name, dof) for dof in (Dof.UX, Dof.UY, Dof.RZ)]
            mask = tuple(i in fixed for i in indices)
            ux, uy, angle = map(float, state.displacement_glb[indices])
            nodes[name] = PlanarNode(
                name,
                float(coordinates[0]) + ux,
                float(coordinates[1]) + uy,
                ux,
                uy,
                angle,
                mask,
                PlaneForce(*map(float, loads[indices])),
                PlaneForce(*(float(residual[i]) if i in fixed else 0.0 for i in indices)),
                PlaneForce(*(0.0 if i in fixed else float(residual[i]) for i in indices)),
            )

        elements = []
        scattered = []
        for group in domain.groups:
            vectors = []
            for key, (start, end) in zip(group.element_ids, group.connectivity, strict=True):
                response = assembled.member_responses[key]
                member = state.members[key]
                for station, saved in zip(response.station_results, member.committed, strict=True):
                    if station.trial_state is not saved:
                        raise ValueError("foreign planar station history")
                vectors.append(response.force_glb)
                a, b = nodes[start], nodes[end]
                dx, dy = b.x_m - a.x_m, b.y_m - a.y_m
                length = hypot(dx, dy)
                if not isfinite(length) or length == 0:
                    raise ValueError("degenerate current chord")
                first, last = (PlaneForce(*map(float, v)) for v in response.force_glb.reshape(2, 3))
                axial = (last.x_N * dx + last.y_N * dy) / length
                elements.append(PlanarEndActions(key, start, end, first, last, axial))
            scattered.append(group.scatter(np.stack(vectors)))
        recovered = [fsum(terms) for terms in zip(*scattered, strict=True)]
        if not np.array_equal(recovered, assembled.internal_force_glb):
            raise ValueError("inconsistent element actions")
        return PlanarActions(
            state.generation,
            state.time_s,
            state.load_factor,
            tuple(nodes.values()),
            tuple(elements),
        )
