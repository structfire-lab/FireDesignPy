"""Named M1 bindings to existing D1-3 connection elements (ambient only).

Origin: FireStructPy rigid_link3d, released_fiber3d and joint_spring3d contracts.
No new constitutive law, constraint elimination or release equilibrium algorithm.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from firestructpy.elements.connections.joint_spring3d import (
    BilinearSpringLaw,
    JointSpring3D,
)
from firestructpy.elements.connections.linear_spring3d import LinearSpring3D
from firestructpy.elements.connections.released_fiber3d import ReleasedFiberElement3D
from firestructpy.elements.rigid_link3d import FiniteRigidLink3D
from firestructpy.solve.spatial.fiber_corotational3d import FiberMember3D
from firestructpy.solve.spatial.rigid_link_reduction3d import RigidLinkBinding3D

_IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


@dataclass(frozen=True, slots=True)
class RigidLinkInput:
    master_key: str
    slave_key: str
    reference_offset_m: tuple[float, float, float]

    def __post_init__(self):
        link = FiniteRigidLink3D(self.reference_offset_m, _IDENTITY)
        object.__setattr__(self, 'reference_offset_m', link.reference_offset_m)


@dataclass(frozen=True, slots=True)
class EndReleaseInput:
    member_key: str
    force_scale_N: float
    length_scale_m: float
    end: str = 'j'
    axis: str = 'local_z'


@dataclass(frozen=True, slots=True)
class JointInput:
    i_node_key: str
    j_node_key: str
    spring: LinearSpring3D
    bilinear: BilinearSpringLaw | None = None


def _named(mapping, cls):
    if not isinstance(mapping, Mapping) or any(
        type(k) is not str or not k.strip() or type(v) is not cls for k, v in mapping.items()
    ):
        raise ValueError('explicit named connection mapping required')
    return tuple(sorted(mapping.items()))


@dataclass(frozen=True, slots=True)
class ConnectionPlan:
    links: tuple
    release: EndReleaseInput | None
    joints: tuple
    auxiliary_keys: frozenset


def prepare_connection_plan(model, supports, rigid_links, release, joints):
    """Validate named topology before permitting auxiliary physical nodes."""
    links = _named(rigid_links, RigidLinkInput)
    springs = _named(joints, JointInput)
    positions = {n.key: n.reference_position_m for n in model.nodes}
    if release is not None and (
        type(release) is not EndReleaseInput
        or type(release.member_key) is not str
        or release.member_key not in {m.key for m in model.members}
        or release.end != 'j'
        or release.axis != 'local_z'
    ):
        raise ValueError('only one physical member j-end local-z release supported')
    graph = {k: set() for k in positions}
    auxiliary = set()

    def edge(i, j):
        if type(i) is not str or type(j) is not str or i == j or i not in graph or j not in graph:
            raise ValueError('distinct known physical connection endpoints required')
        graph[i].add(j)
        graph[j].add(i)

    for m in model.members:
        edge(m.i_node_key, m.j_node_key)
    for _, item in links:
        edge(item.master_key, item.slave_key)
        auxiliary.update((item.master_key, item.slave_key))
    for _, item in springs:
        edge(item.i_node_key, item.j_node_key)
        auxiliary.update((item.i_node_key, item.j_node_key))
        if positions[item.i_node_key] != positions[item.j_node_key]:
            raise ValueError('joint endpoints must be exactly coincident')
    if not isinstance(supports, Mapping):
        raise ValueError('named supports required')
    reached = set(supports) & set(graph)
    stack = list(reached)
    while stack:
        for k in graph[stack.pop()] - reached:
            reached.add(k)
            stack.append(k)
    if reached != set(graph) or any(not edges for edges in graph.values()):
        raise ValueError('isolated or unsupported connected component')
    return ConnectionPlan(links, release, springs, frozenset(auxiliary))


def bind_connections(plan, model, reference, members, node_indices):
    """Return beam rows followed by joint rows, plus existing rigid bindings."""
    rows = list(members)
    if plan.release is not None:
        item = plan.release
        member_id = model.member_id(item.member_key)
        candidates = [
            i for i, origin in enumerate(reference.element_origins) if origin.member_id == member_id
        ]
        index = max(candidates, key=lambda i: reference.element_origins[i].s_end_m)
        beam = rows[index]
        rows[index] = FiberMember3D(
            beam.i,
            beam.j,
            ReleasedFiberElement3D(
                beam.element, item.force_scale_N, item.length_scale_m, 'scalar', True
            ),
        )
    bindings = tuple(
        RigidLinkBinding3D(
            node_indices[item.master_key],
            node_indices[item.slave_key],
            FiniteRigidLink3D(item.reference_offset_m, _IDENTITY),
        )
        for _, item in plan.links
    )
    for _, item in plan.joints:
        i, j = node_indices[item.i_node_key], node_indices[item.j_node_key]
        rows.append(
            FiberMember3D(i, j, JointSpring3D(reference.nodes_m[i], item.spring, item.bilinear))
        )
    return tuple(rows), bindings
