"""Frozen 2D topology and assembly of K0 fiber members."""

# Origin: existing FireStructPy K0 implementation (FS#5); relocation only.
# Original mechanical derivation and source records are unchanged.
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import fsum
from types import MappingProxyType

import numpy as np

from .._immutable import _immutable_array
from ..assembly import CSRMatrix, ElementGroup, NodalLoad, SparseSystem, assemble_csr
from ..assembly.assembler import assemble_nodal_loads
from ..core.numbers import validate_bool, validate_dt, validate_real
from ..elements.fiber_member2d import (
    FiberMemberResponse,
    evaluate_fiber_group,
    evaluate_fiber_member,
)
from ..sections.fiber2d import FiberSection, SectionState
from .constraints import AffineTie, Transformation
from .dof import Dof, DofManager, ElementDofSpec, Support


@dataclass(frozen=True, slots=True, eq=False)
class MemberInput:
    """One member's section and explicit per-station state and temperatures."""

    section: FiberSection
    committed: tuple[SectionState, ...]
    temperature_C: np.ndarray
    temperature_committed_C: np.ndarray
    corotational: bool = False
    axial_bubble: bool = False


@dataclass(frozen=True, slots=True, eq=False)
class Assembled:
    """Tangent and force balance at the explicitly supplied trial displacement."""

    tangent_glb: CSRMatrix | None
    internal_force_glb: np.ndarray
    external_force_glb: np.ndarray
    member_responses: Mapping[str, FiberMemberResponse]


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Domain:
    """A finalized set of straight 2D members, supports, ties and nodal loads."""

    coordinates_glb_m: Mapping[str, np.ndarray]
    groups: tuple[ElementGroup, ...]
    dofs: DofManager
    transformation: Transformation
    loads: tuple[NodalLoad, ...]
    reference_load_glb: np.ndarray
    _group_coordinates: Mapping[str, np.ndarray]

    def __init__(
        self,
        coordinates_glb_m: Mapping[str, tuple[float, float]],
        group_specs: Iterable[ElementDofSpec],
        supports: Iterable[Support] = (),
        loads: Iterable[NodalLoad] = (),
        *,
        ties: tuple[AffineTie, ...] = (),
    ) -> None:
        specs = tuple(group_specs)
        coordinates = {}
        for node_id, position in coordinates_glb_m.items():
            value = np.asarray(position)
            if (
                value.shape != (2,)
                or value.dtype.kind not in "fiu"
                or not np.isfinite(value.astype(np.float64)).all()
            ):
                raise ValueError("each node needs two finite planar coordinates in metres")
            coordinates[node_id] = _immutable_array(value, np.float64)
        dofs = DofManager(coordinates, specs, supports)
        groups = []
        for spec in sorted(specs, key=lambda spec: spec.group_id):
            if spec.node_dofs != (Dof.UX, Dof.UY, Dof.RZ) or len(spec.connectivity[0]) != 2:
                raise ValueError("fiber members require two nodes with UX, UY and RZ")
            groups.append(ElementGroup.from_spec(spec, dofs))

        nodal_loads = tuple(loads)
        reference_load = assemble_nodal_loads(dofs, nodal_loads)
        object.__setattr__(self, "coordinates_glb_m", MappingProxyType(coordinates))
        object.__setattr__(self, "groups", tuple(groups))
        object.__setattr__(self, "dofs", dofs)
        object.__setattr__(self, "transformation", Transformation(dofs, ties))
        object.__setattr__(self, "loads", nodal_loads)
        object.__setattr__(self, "reference_load_glb", _immutable_array(reference_load, np.float64))
        object.__setattr__(
            self,
            "_group_coordinates",
            MappingProxyType(
                {
                    group.group_id: _immutable_array(
                        [
                            [coordinates[node] for node in endpoints]
                            for endpoints in group.connectivity
                        ],
                        np.float64,
                    )
                    for group in groups
                }
            ),
        )

    def evaluate(
        self,
        members: Mapping[str, MemberInput],
        displacement_glb: np.ndarray,
        *,
        dt_s: float,
        load_factor: float = 1.0,
        has_tangent: bool = True,
    ) -> Assembled:
        """Evaluate and assemble one trial from explicit states without committing them."""
        dt_s = validate_dt(dt_s)
        load_factor = validate_real(load_factor, "load_factor")
        validate_bool(has_tangent, "has_tangent")
        external = load_factor * self.reference_load_glb
        if not np.isfinite(external).all():
            raise ArithmeticError("nonfinite factored global force")
        expected = {element_id for group in self.groups for element_id in group.element_ids}
        if set(members) != expected:
            raise ValueError("member inputs must cover exactly the domain element IDs")
        responses = {}
        tangents = {}
        scattered = []
        for group in self.groups:
            coordinates = self._group_coordinates[group.group_id]
            displacements = group.gather(displacement_glb)
            inputs = tuple(members[element_id] for element_id in group.element_ids)
            if any(type(member) is not MemberInput for member in inputs):
                raise ValueError("members must contain MemberInput records")
            section = inputs[0].section
            if (
                len(inputs) > 1
                and type(section) is FiberSection
                and section._supports_group_batch()
                and all(
                    member.section is section and member.axial_bubble is False for member in inputs
                )
            ):
                local = evaluate_fiber_group(
                    coordinates, displacements, inputs, dt_s=dt_s, has_tangent=has_tangent
                )
            else:
                local = tuple(
                    evaluate_fiber_member(
                        coords,
                        displacement,
                        member.section,
                        member.committed,
                        member.temperature_C,
                        member.temperature_committed_C,
                        dt_s=dt_s,
                        corotational=member.corotational,
                        axial_bubble=member.axial_bubble,
                        has_tangent=has_tangent,
                    )
                    for coords, displacement, member in zip(
                        coordinates, displacements, inputs, strict=True
                    )
                )
            responses.update(zip(group.element_ids, local, strict=True))
            scattered.append(group.scatter(np.stack([result.force_glb for result in local])))
            if has_tangent:
                tangents[group.group_id] = np.stack([result.tangent_glb for result in local])
        stiffness = assemble_csr(self.dofs, tangents).stiffness if has_tangent else None
        internal = [fsum(terms) for terms in zip(*scattered, strict=True)]
        return Assembled(
            stiffness,
            _immutable_array(internal, np.float64),
            _immutable_array(external, np.float64),
            MappingProxyType(responses),
        )

    def linear_system(self, members: Mapping[str, MemberInput], *, dt_s: float) -> SparseSystem:
        """Assemble the linear benchmark equation, with thermal forces on the RHS.

        Valid for response affine in displacement over the interval of interest.
        Check equilibrium by evaluating the section states at the returned solution.
        """
        if any(member.corotational for member in members.values()):
            raise ValueError("corotational members require nonlinear equilibrium")
        origin = self.evaluate(members, np.zeros(self.dofs.n_total), dt_s=dt_s)
        effective_load = origin.external_force_glb - origin.internal_force_glb
        return SparseSystem(origin.tangent_glb, effective_load)


__all__ = [
    "MemberInput",
    "Assembled",
    "Domain",
]
