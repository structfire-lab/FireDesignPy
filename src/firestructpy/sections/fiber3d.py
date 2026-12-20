"""Isolated L2-1 research section; PROPOSED b=[1,z,-y], not a production element.

Reuse K0's immutable 1D material API. No committed owner is mutated by evaluation.
No import/export through the existing production section interface.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from structdesignpy.sections.fiber_geometry import FiberLayout3D as FiberLayout3D
from structdesignpy.sections.fiber_geometry import fiber_kinematics, fiber_resultants

from ..core.errors import NumericalFailure
from ..core.numbers import (
    reject,
    validate_array,
    validate_bool,
    validate_dt,
    validate_finite,
    validate_real,
    validate_temperature,
)
from ..materials.contracts import MaterialResult, MaterialState, validate_context_result
from .fiber2d import SectionMaterial


@dataclass(frozen=True, slots=True, eq=False)
class SectionState3D:
    section: "FiberSection3D"
    blocks: tuple[MaterialState, ...]


@dataclass(frozen=True, slots=True, eq=False)
class SectionResult3D:
    force_components: ClassVar[tuple[str, ...]] = ("N", "My", "Mz")
    force_units: ClassVar[tuple[str, ...]] = ("N", "Nm", "Nm")
    strain_components: ClassVar[tuple[str, ...]] = ("strain_axial", "curvature_y", "curvature_z")
    strain_units: ClassVar[tuple[str, ...]] = ("1", "1_m", "1_m")
    base_state: SectionState3D
    trial_state: SectionState3D
    material_response: tuple[MaterialResult, ...]
    _force: bytes
    _tangent: bytes | None
    _strain: bytes
    _stress: bytes

    @property
    def force_basic(self):
        return np.frombuffer(self._force, dtype=np.float64)

    @property
    def tangent_basic(self):
        return (
            None
            if self._tangent is None
            else np.frombuffer(self._tangent, dtype=np.float64).reshape(3, 3)
        )

    @property
    def strain_total(self):
        return np.frombuffer(self._strain, dtype=np.float64)

    @property
    def stress_Pa(self):
        return np.frombuffer(self._stress, dtype=np.float64)


@dataclass(frozen=True, slots=True, eq=False)
class FiberSection3D:
    layout: FiberLayout3D
    materials: tuple[SectionMaterial, ...]

    def __post_init__(self):
        if type(self.layout) is not FiberLayout3D or type(self.materials) is not tuple:
            reject("SCHEMA_MISMATCH", "layout", "FiberLayout3D and material tuple required")
        if not self.materials or not np.array_equal(
            np.unique(self.layout.material_index), np.arange(len(self.materials))
        ):
            reject("SCHEMA_MISMATCH", "material_index", "exact material table coverage required")

    def _partitions(self):
        return tuple(
            np.flatnonzero(self.layout.material_index == i) for i in range(len(self.materials))
        )

    def initialize_state(self):
        return SectionState3D(
            self,
            tuple(
                m.initialize_state(self.layout.source_fiber_id[idx])
                for m, idx in zip(self.materials, self._partitions(), strict=True)
            ),
        )

    def evaluate(
        self,
        strain_basic,
        temperature_C,
        committed_state,
        temperature_committed_C,
        *,
        dt_s,
        has_tangent=True,
    ):
        n = len(self.layout.fiber_id)
        e = validate_array(strain_basic, "float64", "strain_basic", 3)
        validate_finite(e, "strain_basic")
        t = validate_array(temperature_C, "float64", "temperature_C", n)
        old = validate_array(temperature_committed_C, "float64", "temperature_committed_C", n)
        validate_temperature(t)
        validate_temperature(old, "temperature_committed_C")
        validate_bool(has_tangent, "has_tangent")
        validate_dt(dt_s)
        if (
            type(committed_state) is not SectionState3D
            or committed_state.section is not self
            or type(committed_state.blocks) is not tuple
            or len(committed_state.blocks) != len(self.materials)
        ):
            reject("SCHEMA_MISMATCH", "committed_state", "complete state for this section required")
        partitions = self._partitions()
        b, total = fiber_kinematics(self.layout, e)
        contexts = []
        for m, idx, state in zip(self.materials, partitions, committed_state.blocks, strict=True):
            if (
                type(state) is not MaterialState
                or state.schema != m.schema
                or state.parameter_definition != m.parameter_definition
                or state.reference_temperature_C != m.reference_temperature_C
                or not np.array_equal(state.material_point_id, self.layout.source_fiber_id[idx])
            ):
                reject("SCHEMA_MISMATCH", "committed_state", "wrong material block or point order")
            contexts.append(
                m.prepare_evaluation(
                    total[idx], t[idx], state, old[idx], dt_s=dt_s, has_tangent=has_tangent
                )
            )
        stress = np.empty(n)
        tangent = np.empty(n) if has_tangent else None
        results = []
        for m, idx, ctx in zip(self.materials, partitions, contexts, strict=True):
            r = m.evaluate(ctx)
            validate_context_result(r, ctx)
            stress[idx] = r.stress_Pa
            if tangent is not None:
                tangent[idx] = r.tangent_Pa
            results.append(r)
        force, k = fiber_resultants(self.layout, b, stress, tangent)
        state = SectionState3D(self, tuple(r.trial_state for r in results))
        return SectionResult3D(
            committed_state,
            state,
            tuple(results),
            force.tobytes(),
            None if k is None else k.tobytes(),
            total.tobytes(),
            stress.tobytes(),
        )


@dataclass(frozen=True, slots=True)
class TorsionResult:
    torque_Nm: float
    tangent_Nm2: float


def constant_torsion(twist_rate_rad_m, rigidity_Nm2):
    """Unapproved constant GJ research assumption; no coupling or thermal update."""
    twist = validate_real(twist_rate_rad_m, "twist_rate_rad_m")
    gj = validate_real(rigidity_Nm2, "rigidity_Nm2")
    if gj <= 0:
        reject("SECTION_GEOMETRY", "rigidity_Nm2", "positive constant GJ required")
    torque = gj * twist
    if not np.isfinite(torque):
        raise NumericalFailure("NONFINITE_SECTION", "fiber3d", "nonfinite torque")
    return TorsionResult(torque, gj)
