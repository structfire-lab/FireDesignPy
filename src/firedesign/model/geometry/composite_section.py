"""Full interaction of offset planar fiber components on one member axis.

Each component uses its own positive y ordinate in the same direction as the
member.  The offset is positive along that direction. Layout and material
states are newly prepared, never migrated from a previously loaded section.
"""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from firestructpy.sections.fiber2d import FiberLayout, FiberSection


@dataclass(frozen=True, slots=True)
class BondedComponent:
    name: str
    section: FiberSection
    offset_m: float

    def __post_init__(self):
        if type(self.name) is not str or not self.name or self.name.strip() != self.name:
            raise ValueError("component name required")
        if type(self.section) is not FiberSection:
            raise TypeError("expected a planar fiber section")
        if type(self.offset_m) not in (float, int) or not isfinite(self.offset_m):
            raise ValueError("finite component offset required")

    def strain_map(self) -> np.ndarray:
        """Map axial strain and curvature to the component axis."""
        return np.array([[1.0, -self.offset_m], [0.0, 1.0]])


@dataclass(frozen=True, slots=True)
class ComponentForce:
    name: str
    axial_N: float
    local_moment_Nm: float
    member_moment_Nm: float


@dataclass(frozen=True, slots=True, init=False)
class FullyBondedSection:
    """Combine nonduplicated source fibers, retaining their physical IDs.

    The caller owns net areas, including any displaced concrete at bar locations.
    This contract has no slip degree of freedom and assumes coincident rotations.
    """

    components: tuple[BondedComponent, ...]
    section: FiberSection

    def __init__(self, components):
        parts = tuple(components)
        if len(parts) < 2 or any(type(c) is not BondedComponent for c in parts):
            raise ValueError("at least two bonded components required")
        if len({c.name for c in parts}) != len(parts):
            raise ValueError("duplicate component name")
        ids = []
        offsets = []
        blocks = []
        laws = []
        for c in parts:
            layout = c.section.layout
            ids.extend(layout.fiber_id)
            offsets.append(layout.centroid_loc_yz_m + [c.offset_m, 0.0])
            blocks.append(layout.material_index + len(laws))
            laws.extend(c.section.materials)
        sources = np.concatenate([c.section.layout.source_fiber_id for c in parts])
        if len(set(ids)) != len(ids) or np.unique(sources).size != sources.size:
            raise ValueError("duplicate physical fiber identity")
        merged = FiberLayout(
            tuple(ids),
            sources,
            np.concatenate(offsets),
            np.concatenate([c.section.layout.area_m2 for c in parts]),
            np.concatenate(blocks),
        )
        object.__setattr__(self, "components", parts)
        object.__setattr__(self, "section", FiberSection(merged, tuple(laws)))

    def component_forces(self, stress_Pa, *, source_fiber_id) -> tuple[ComponentForce, ...]:
        """Recover forces from one station in the merged fiber order."""
        layout = self.section.layout
        ids = np.asarray(source_fiber_id)
        if ids.dtype.kind not in "iu" or not np.array_equal(ids, layout.source_fiber_id):
            raise ValueError("source fiber order mismatch")
        stress = np.asarray(stress_Pa)
        if stress.dtype.kind != "f" or stress.shape != ids.shape or not np.isfinite(stress).all():
            raise ValueError("expected one finite stress per fiber")
        result = []
        start = 0
        for c in self.components:
            part = c.section.layout
            end = start + len(part.fiber_id)
            force = stress[start:end] * part.area_m2
            axial = float(force.sum())
            moment = -float(force @ part.centroid_loc_yz_m[:, 0])
            result.append(ComponentForce(c.name, axial, moment, moment - c.offset_m * axial))
            start = end
        return tuple(result)
