"""K0-3 pure vectorized integration for one 2D fiber section station."""

# Origin: existing FireStructPy K0 implementation (FS#5); relocation only.
# Original mechanical derivation and source records are unchanged.
from dataclasses import dataclass
from typing import ClassVar, Protocol

import numpy as np
from numpy.typing import NDArray

from ..core.errors import NumericalFailure
from ..core.numbers import (
    reject,
    validate_array,
    validate_bool,
    validate_finite,
    validate_temperature,
)
from ..materials.contracts import (
    MaterialEvaluationContext,
    MaterialResult,
    MaterialState,
    ParameterDefinition,
    StateSchema,
    validate_context_result,
)
from ..materials.steel_batch import SteelHistoryMaterial


class SectionMaterial(Protocol):
    """Context-aware material used by a homogeneous fiber block."""

    schema: StateSchema
    parameter_definition: ParameterDefinition
    reference_temperature_C: float

    def initialize_state(self, material_point_id: NDArray[np.int64]) -> MaterialState: ...

    def prepare_evaluation(
        self,
        strain_total: NDArray[np.float64],
        temperature_C: NDArray[np.float64],
        committed_state: MaterialState,
        temperature_committed_C: NDArray[np.float64],
        *,
        dt_s: float,
        has_tangent: bool,
    ) -> MaterialEvaluationContext: ...

    def evaluate(self, context: MaterialEvaluationContext) -> MaterialResult: ...


@dataclass(frozen=True, slots=True, eq=False, init=False)
class FiberLayout:
    """Immutable section mesh with independent internal and source fiber identities."""

    fiber_id: tuple[str, ...]
    _source_ids: bytes
    _centroids: bytes
    _areas: bytes
    _material_indices: bytes

    def __init__(
        self,
        fiber_id: tuple[str, ...],
        source_fiber_id: NDArray[np.int64],
        centroid_loc_yz_m: NDArray[np.float64],
        area_m2: NDArray[np.float64],
        material_index: NDArray[np.int64],
    ) -> None:
        if (
            type(fiber_id) is not tuple
            or not fiber_id
            or any(type(f) is not str or not f or f.strip() != f for f in fiber_id)
            or len(set(fiber_id)) != len(fiber_id)
        ):
            reject("INVALID_ID", "fiber_id", "nonempty unique canonical fiber ID tuple required")
        size = len(fiber_id)
        source_ids = validate_array(source_fiber_id, "int64", "source_fiber_id", size)
        if (source_ids < 0).any() or np.unique(source_ids).size != size:
            reject("INVALID_ID", "source_fiber_id", "nonnegative unique source IDs required")
        if type(centroid_loc_yz_m) is not np.ndarray or centroid_loc_yz_m.dtype != np.dtype(
            "float64"
        ):
            reject("INVALID_DTYPE", "centroid_loc_yz_m", "native float64 ndarray required")
        if centroid_loc_yz_m.shape != (size, 2):
            reject("INVALID_SHAPE", "centroid_loc_yz_m", f"expected shape ({size}, 2)")
        validate_finite(centroid_loc_yz_m, "centroid_loc_yz_m")
        if np.all(centroid_loc_yz_m[:, 0] == centroid_loc_yz_m[0, 0]):
            reject("SECTION_GEOMETRY", "centroid_loc_yz_m", "distinct y ordinates required")
        areas = validate_array(area_m2, "float64", "area_m2", size)
        validate_finite(areas, "area_m2")
        if (areas <= 0).any():
            reject("SECTION_GEOMETRY", "area_m2", "strictly positive areas required")
        indices = validate_array(material_index, "int64", "material_index", size)
        if (indices < 0).any():
            reject("INVALID_ID", "material_index", "nonnegative material indices required")
        object.__setattr__(self, "fiber_id", fiber_id)
        object.__setattr__(self, "_source_ids", source_ids.tobytes())
        object.__setattr__(self, "_centroids", centroid_loc_yz_m.tobytes())
        object.__setattr__(self, "_areas", areas.tobytes())
        object.__setattr__(self, "_material_indices", indices.tobytes())

    @property
    def source_fiber_id(self) -> NDArray[np.int64]:
        return np.frombuffer(self._source_ids, dtype=np.int64)

    @property
    def centroid_loc_yz_m(self) -> NDArray[np.float64]:
        return np.frombuffer(self._centroids, dtype=np.float64).reshape(-1, 2)

    @property
    def area_m2(self) -> NDArray[np.float64]:
        return np.frombuffer(self._areas, dtype=np.float64)

    @property
    def material_index(self) -> NDArray[np.int64]:
        return np.frombuffer(self._material_indices, dtype=np.int64)


@dataclass(frozen=True, slots=True, eq=False)
class SectionState:
    """A complete snapshot of the section's heterogeneous material blocks."""

    section: "FiberSection"
    blocks: tuple[MaterialState, ...]


@dataclass(frozen=True, slots=True, eq=False)
class SectionResult:
    """Work-conjugate force and tangent, and point results in material table order."""

    force_components: ClassVar[tuple[str, str]] = ("N", "Mz")
    force_units: ClassVar[tuple[str, str]] = ("N", "Nm")
    strain_components: ClassVar[tuple[str, str]] = ("strain_axial", "curvature_z")
    strain_units: ClassVar[tuple[str, str]] = ("1", "1_m")
    base_state: SectionState
    trial_state: SectionState
    material_response: tuple[MaterialResult, ...]
    _force: bytes
    _tangent: bytes | None
    _fiber_strain: bytes
    _fiber_stress: bytes

    @property
    def force_basic(self) -> NDArray[np.float64]:
        return np.frombuffer(self._force, dtype=np.float64)

    @property
    def tangent_basic(self) -> NDArray[np.float64] | None:
        if self._tangent is None:
            return None
        return np.frombuffer(self._tangent, dtype=np.float64).reshape(2, 2)

    @property
    def strain_total(self) -> NDArray[np.float64]:
        """Fiber total strain in layout order."""
        return np.frombuffer(self._fiber_strain, dtype=np.float64)

    @property
    def stress_Pa(self) -> NDArray[np.float64]:
        """Fiber stress in layout order."""
        return np.frombuffer(self._fiber_stress, dtype=np.float64)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class FiberSection:
    """2D section with B = [1, -y] and immutable material block mapping."""

    layout: FiberLayout
    materials: tuple[SectionMaterial, ...]
    _kinematics: bytes
    _block_indices: tuple[bytes, ...]
    _block_point_ids: tuple[bytes, ...]

    def __init__(self, layout: FiberLayout, materials: tuple[SectionMaterial, ...]) -> None:
        if type(layout) is not FiberLayout or type(materials) is not tuple or not materials:
            reject("SCHEMA_MISMATCH", "layout", "FiberLayout and nonempty material tuple required")
        mapping = layout.material_index
        if not np.array_equal(np.unique(mapping), np.arange(len(materials), dtype=np.int64)):
            reject("SCHEMA_MISMATCH", "material_index", "exact coverage of material table required")
        kinematics = np.column_stack(
            (np.ones(len(layout.fiber_id)), -layout.centroid_loc_yz_m[:, 0]),
        )
        object.__setattr__(self, "layout", layout)
        object.__setattr__(self, "materials", materials)
        object.__setattr__(self, "_kinematics", kinematics.tobytes())
        indices = tuple(
            np.flatnonzero(mapping == i).astype(np.int64, copy=False) for i in range(len(materials))
        )
        object.__setattr__(self, "_block_indices", tuple(block.tobytes() for block in indices))
        ids = layout.source_fiber_id
        point_ids = tuple(ids[block].tobytes() for block in indices)
        object.__setattr__(self, "_block_point_ids", point_ids)

    def _indices(self) -> tuple[NDArray[np.int64], ...]:
        return tuple(np.frombuffer(indices, dtype=np.int64) for indices in self._block_indices)

    def _supports_group_batch(self) -> bool:
        return all(type(material) is SteelHistoryMaterial for material in self.materials)

    def initialize_state(self) -> SectionState:
        ids = self.layout.source_fiber_id
        partitions = self._indices()
        state = SectionState(
            self,
            tuple(
                material.initialize_state(ids[indices])
                for material, indices in zip(self.materials, partitions, strict=True)
            ),
        )
        self._validate_state(state)
        return state

    def _validate_state(self, state: SectionState) -> None:
        if (
            type(state) is not SectionState
            or state.section is not self
            or type(state.blocks) is not tuple
            or len(state.blocks) != len(self.materials)
        ):
            reject("SCHEMA_MISMATCH", "committed_state", "complete state for this section required")
        for material, block, ids in zip(
            self.materials, state.blocks, self._block_point_ids, strict=True
        ):
            if (
                type(block) is not MaterialState
                or block.schema != material.schema
                or block.parameter_definition != material.parameter_definition
                or block.reference_temperature_C != material.reference_temperature_C
                or block._point_bytes != ids
            ):
                reject("SCHEMA_MISMATCH", "committed_state", "wrong material block or point order")

    def evaluate(
        self,
        strain_basic: NDArray[np.float64],
        temperature_C: NDArray[np.float64],
        committed_state: SectionState,
        temperature_committed_C: NDArray[np.float64],
        *,
        dt_s: float,
        has_tangent: bool = True,
    ) -> SectionResult:
        """Evaluate without publishing a commit or subtracting thermal strain in the section."""
        size = len(self.layout.fiber_id)
        strain = validate_array(strain_basic, "float64", "strain_basic", 2)
        temperature = validate_array(temperature_C, "float64", "temperature_C", size)
        previous = validate_array(
            temperature_committed_C,
            "float64",
            "temperature_committed_C",
            size,
        )
        validate_finite(strain, "strain_basic")
        validate_temperature(temperature)
        validate_temperature(previous, "temperature_committed_C")
        validate_bool(has_tangent, "has_tangent")
        partitions = self._indices()
        self._validate_state(committed_state)
        b = np.frombuffer(self._kinematics, dtype=np.float64).reshape(size, 2)
        with np.errstate(over="ignore", invalid="ignore"):
            total = b @ strain
        if not np.isfinite(total).all():
            raise NumericalFailure("NONFINITE_SECTION", "fiber_section", "nonfinite fiber strain")
        contexts = tuple(
            material.prepare_evaluation(
                total[indices],
                temperature[indices],
                block,
                previous[indices],
                dt_s=dt_s,
                has_tangent=has_tangent,
            )
            for material, block, indices in zip(
                self.materials,
                committed_state.blocks,
                partitions,
                strict=True,
            )
        )
        results = []
        for material, context in zip(self.materials, contexts, strict=True):
            result = material.evaluate(context)
            validate_context_result(result, context)
            results.append(result)
        return self._integrate(total, committed_state, tuple(results), partitions, b, has_tangent)

    def evaluate_stations(
        self,
        strain_basic: NDArray[np.float64],
        temperature_C: NDArray[np.float64],
        committed: tuple[SectionState, ...],
        temperature_committed_C: NDArray[np.float64],
        *,
        dt_s: float,
        has_tangent: bool = True,
    ) -> tuple[SectionResult, ...]:
        """Evaluate one section at several stations, batching its steel history rows."""
        rows, size = len(committed), len(self.layout.fiber_id)
        for name, values, columns in (
            ("strain_basic", strain_basic, 2),
            ("temperature_C", temperature_C, size),
            ("temperature_committed_C", temperature_committed_C, size),
        ):
            if (
                type(values) is not np.ndarray
                or values.dtype != np.float64
                or values.shape != (rows, columns)
            ):
                reject("INVALID_SHAPE", name, f"expected float64 station rows ({rows}, {columns})")
        if not rows:
            reject("INVALID_SHAPE", "committed_state", "at least one station is required")
        batch_steel = any(type(material) is SteelHistoryMaterial for material in self.materials)
        if rows == 1 or not batch_steel:
            return tuple(
                self.evaluate(
                    strain, temperature, base, previous, dt_s=dt_s, has_tangent=has_tangent
                )
                for strain, temperature, base, previous in zip(
                    strain_basic,
                    temperature_C,
                    committed,
                    temperature_committed_C,
                    strict=True,
                )
            )

        validate_finite(strain_basic.ravel(), "strain_basic")
        validate_temperature(temperature_C.ravel())
        validate_temperature(temperature_committed_C.ravel(), "temperature_committed_C")
        validate_bool(has_tangent, "has_tangent")
        partitions = self._indices()
        for state in committed:
            self._validate_state(state)
        b = np.frombuffer(self._kinematics, dtype=np.float64).reshape(size, 2)
        with np.errstate(over="ignore", invalid="ignore"):
            total = np.stack([b @ strain for strain in strain_basic])
        if not np.isfinite(total).all():
            raise NumericalFailure("NONFINITE_SECTION", "fiber_section", "nonfinite fiber strain")

        by_material = []
        for i, (material, indices) in enumerate(zip(self.materials, partitions, strict=True)):
            strain, temperature = total[:, indices], temperature_C[:, indices]
            previous = temperature_committed_C[:, indices]
            bases = tuple(state.blocks[i] for state in committed)
            if type(material) is SteelHistoryMaterial:
                responses = material._evaluate_station_rows(
                    strain,
                    temperature,
                    previous,
                    bases,
                    dt_s=dt_s,
                    has_tangent=has_tangent,
                )
            else:
                results = []
                for s, t, p, base in zip(strain, temperature, previous, bases, strict=True):
                    context = material.prepare_evaluation(
                        s, t, base, p, dt_s=dt_s, has_tangent=has_tangent
                    )
                    result = material.evaluate(context)
                    validate_context_result(result, context)
                    results.append(result)
                responses = tuple(results)
            by_material.append(responses)
        return tuple(
            self._integrate(row, base, results, partitions, b, has_tangent)
            for row, base, results in zip(
                total, committed, zip(*by_material, strict=True), strict=True
            )
        )

    def verify_steel_response(
        self, saved: SectionState, result: SectionResult, temperature_C: NDArray[np.float64]
    ) -> None:
        """Check a captured station against its accepted blocks without evolving history."""
        self._validate_state(saved)
        self._validate_state(result.base_state)
        if result.trial_state is not saved or not all(
            isinstance(law, SteelHistoryMaterial) for law in self.materials
        ):
            raise ValueError("expected the accepted steel station")
        partitions = self._indices()
        size = len(self.layout.fiber_id)
        if temperature_C.shape != (size,) or result.strain_total.shape != (size,):
            raise ValueError("inconsistent steel fiber observation size")
        for ids, parent, block, response in zip(
            partitions,
            result.base_state.blocks,
            saved.blocks,
            result.material_response,
            strict=True,
        ):
            if (
                response.base_state is not parent
                or response.trial_state is not block
                or response.tangent_Pa is None
                or not np.array_equal(block.temperature_C, temperature_C[ids])
                or not np.array_equal(block.field("strain_total"), result.strain_total[ids])
                or not np.array_equal(block.field("stress_Pa"), response.stress_Pa)
            ):
                raise ValueError("inconsistent steel fiber observation or material history")
        # Use the same B = [1, -y] integration and ordering as the accepted calculation.
        b = np.frombuffer(self._kinematics, dtype=np.float64).reshape(size, 2)
        check = self._integrate(
            result.strain_total, result.base_state, result.material_response, partitions, b, True
        )
        if (
            result._fiber_stress != check._fiber_stress
            or result._force != check._force
            or result._tangent != check._tangent
        ):
            raise ValueError("inconsistent steel fiber observation or section result")

    def _integrate(self, total, committed_state, results, partitions, b, has_tangent):
        size = total.size
        stress = np.empty(size, dtype=np.float64)
        tangent = np.empty(size, dtype=np.float64) if has_tangent else None
        for indices, result in zip(partitions, results, strict=True):
            stress[indices] = result.stress_Pa
            if tangent is not None:
                tangent[indices] = result.tangent_Pa
        area = self.layout.area_m2
        with np.errstate(over="ignore", invalid="ignore"):
            force = b.T @ (area * stress)
            integrated = None if tangent is None else b.T @ ((area * tangent)[:, None] * b)
        if not np.isfinite(force).all() or (
            integrated is not None and not np.isfinite(integrated).all()
        ):
            raise NumericalFailure(
                "NONFINITE_SECTION",
                "fiber_section",
                "nonfinite integrated force or tangent",
            )
        return SectionResult(
            committed_state,
            SectionState(self, tuple(r.trial_state for r in results)),
            results,
            force.tobytes(),
            None if integrated is None else integrated.tobytes(),
            total.tobytes(),
            stress.tobytes(),
        )


__all__ = [
    "FiberLayout",
    "FiberSection",
    "SectionMaterial",
    "SectionResult",
    "SectionState",
]
