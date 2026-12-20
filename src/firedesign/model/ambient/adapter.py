"""Opt-in ambient model adapter candidate for M1 to ambient fiber assembly.

Origin: existing M1 reference adapter and D1 3D frame element design.
The adapter preserves M1 identities and supplies explicit ambient element inputs.
No new material law, thermal binding or solver.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from firestructpy.elements.fiber_corotational3d import AmbientFiberElement3D
from firestructpy.elements.frame3d_reference import DOFS, ElasticSection3D
from firestructpy.sections.fiber3d import FiberSection3D
from firestructpy.solve.spatial.fiber_corotational3d import (
    AmbientFiberAnalysis3D,
    FiberMember3D,
    FiberStep3D,
)

from .. import ModelGeometry
from ..ambient.connections import (
    ConnectionPlan,
    bind_connections,
    prepare_connection_plan,
)
from ..structural_fire.reference_adapter import (
    MemberInput,
    ReferenceAssemblyInput,
    _prepare_reference_assembly,
)


@dataclass(frozen=True, slots=True)
class AmbientSectionInput:
    """Explicit fiber section and independent positive torsional rigidity in N m²."""

    section: FiberSection3D
    rigidity_Nm2: float
    integration_points: int


@dataclass(frozen=True, slots=True)
class PhysicalNodeResult:
    """Global committed nodal quantities; no rotation-vector branch choice."""

    node_key: str
    node_id: str
    displacement_m: tuple[float, ...]
    rotation: tuple[tuple[float, ...], ...]
    reaction_N: tuple[float, ...]
    reaction_Nm: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class AmbientModelInput:
    """Ordered M1 provenance and independent ambient element owners."""

    model: ModelGeometry
    reference: ReferenceAssemblyInput
    members: tuple[FiberMember3D, ...]
    analysis: AmbientFiberAnalysis3D
    fixed_dofs: tuple[int, ...]
    _node_indices: Mapping[str, int] = field(repr=False, compare=False)
    connections: ConnectionPlan | None = None

    def node_index(self, key: str) -> int:
        """Resolve a physical node key to a zero-based engine row."""
        if type(key) is not str or key not in self._node_indices:
            raise ValueError(f"unknown physical node key {key!r}")
        return self._node_indices[key]

    def physical_results(self, step: FiberStep3D) -> tuple[PhysicalNodeResult, ...]:
        """Map the latest committed step only; never accept a foreign or stale state."""
        if (
            type(step) is not FiberStep3D
            or step.state is not self.analysis.committed
            or len(step.responses) != len(self.members)
            or any(
                response.trial_state is not history
                for response, history in zip(step.responses, step.state.histories, strict=True)
            )
        ):
            raise ValueError("latest committed step for this model required")
        reactions = self.analysis.support_reactions(step).reshape(-1, 6)
        rows = []
        for node in self.model.nodes:
            index = self.node_index(node.key)
            pose = step.state.poses[index]
            rows.append(
                PhysicalNodeResult(
                    node.key,
                    self.model.node_id(node.key),
                    tuple(map(float, pose.displacement_m)),
                    tuple(tuple(map(float, row)) for row in pose.rotation),
                    tuple(map(float, reactions[index, :3])),
                    tuple(map(float, reactions[index, 3:])),
                )
            )
        return tuple(rows)

    def dead_loads(self, forces_N: Mapping[str, tuple[float, float, float]]) -> NDArray[np.float64]:
        """Return shape (6*n_node,) global force/moment rows in N and N m.

        Node order is reference.node_ids. Rotational rows are zero.
        Only forces at named physical nodes are accepted.
        """
        if not isinstance(forces_N, Mapping):
            raise ValueError("named physical force mapping required")
        loads = np.zeros(6 * len(self.reference.node_ids), dtype=np.float64)
        for key, force_N in forces_N.items():
            index = self.node_index(key)
            try:
                components = tuple(force_N)
            except TypeError as exc:
                raise ValueError(f"node {key!r} requires three finite real forces") from exc
            if len(components) != 3 or any(
                isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                for value in components
            ):
                raise ValueError(f"node {key!r} requires three finite real force components")
            try:
                raw = np.asarray(components, dtype=np.float64)
            except (OverflowError, ValueError) as exc:
                raise ValueError(f"node {key!r} has unrepresentable forces") from exc
            if not np.isfinite(raw).all():
                raise ValueError(f"node {key!r} has nonfinite forces")
            loads[6 * index : 6 * index + 3] = raw
        if not np.isfinite(loads).all():
            raise ValueError("force components exceed float64 range")
        return loads


def prepare_ambient_model(
    model: ModelGeometry,
    assignments: Mapping[str, MemberInput],
    reference_sections: Mapping[str, ElasticSection3D],
    ambient_sections: Mapping[str, AmbientSectionInput],
    supports: Mapping[str, tuple[str, ...]],
    *,
    rigid_links=None,
    release=None,
    joints=None,
) -> AmbientModelInput:
    """Build a new ambient model from fresh M1 reference input.

    The used section keys must have explicit ambient inputs.
    Only named homogeneous supports and dead translational forces are supported.
    Optional connections use the explicitly limited existing D1-3 engine scope.
    """
    if type(model) is not ModelGeometry or not isinstance(assignments, Mapping):
        raise ValueError("ModelGeometry and explicit member mapping required")
    if any(type(value) is not MemberInput for value in assignments.values()):
        raise ValueError("explicit MemberInput required")
    if not isinstance(reference_sections, Mapping) or not isinstance(ambient_sections, Mapping):
        raise ValueError("explicit reference and ambient section mappings required")
    plan = None
    if rigid_links is not None or release is not None or joints is not None:
        plan = prepare_connection_plan(
            model,
            supports,
            {} if rigid_links is None else rigid_links,
            release,
            {} if joints is None else joints,
        )
    reference = _prepare_reference_assembly(
        model,
        assignments,
        reference_sections,
        frozenset() if plan is None else plan.auxiliary_keys,
    )
    used_sections = {origin.section_key for origin in reference.element_origins}
    if set(reference_sections) != used_sections or set(ambient_sections) != used_sections:
        raise ValueError("reference and ambient sections must exactly match used section keys")
    index_by_id = {node_id: index for index, node_id in enumerate(reference.node_ids)}
    node_indices = {node.key: index_by_id[model.node_id(node.key)] for node in model.nodes}
    if not isinstance(supports, Mapping) or not supports:
        raise ValueError("nonempty named supports required")
    fixed_dofs = []
    for key, axes in supports.items():
        if type(key) is not str or key not in node_indices:
            raise ValueError(f"unknown physical support node {key!r}")
        if (
            type(axes) is not tuple
            or not axes
            or any(type(axis) is not str or axis not in DOFS for axis in axes)
            or len(set(axes)) != len(axes)
        ):
            raise ValueError(f"invalid support DOFs for {key!r}")
        if sum(axis in axes for axis in DOFS[3:]) not in (0, 3):
            raise ValueError("partial finite-rotation fixity unsupported")
        index = node_indices[key]
        fixed_dofs.extend(6 * index + DOFS.index(axis) for axis in axes)
    fixed = tuple(sorted(fixed_dofs))
    members = []
    for member, frame, origin in zip(
        reference.members, reference.frames, reference.element_origins, strict=True
    ):
        ambient = ambient_sections[origin.section_key]
        if type(ambient) is not AmbientSectionInput:
            raise ValueError(f"section {origin.section_key!r} requires explicit ambient input")
        element = AmbientFiberElement3D(
            frame,
            ambient.section,
            ambient.rigidity_Nm2,
            ambient.integration_points,
        )
        members.append(FiberMember3D(member.i, member.j, element))
    result = tuple(members)
    bindings = ()
    if plan is not None:
        result, bindings = bind_connections(plan, model, reference, result, node_indices)
    analysis = AmbientFiberAnalysis3D(reference.nodes_m, result, fixed, rigid_links=bindings)
    return AmbientModelInput(
        model, reference, result, analysis, fixed, MappingProxyType(node_indices), plan
    )
