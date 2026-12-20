"""K0 material batches for the existing steel envelope and R06B steel history."""

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite, ulp
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from ..core.errors import ContractError, InputError, NumericalFailure
from ..core.numbers import reject, validate_array, validate_ids, validate_real
from .contracts import (
    InitializationRule,
    MaterialEvaluationContext,
    MaterialResult,
    MaterialState,
    ParameterDefinition,
    StateField,
    StateSchema,
    initialize_state,
    validate_context_result,
)
from .steel import SteelEnvelope, thermal_strain

_cached_thermal_strain = lru_cache(maxsize=512)(thermal_strain)


@lru_cache(maxsize=512)
# See steel.py for EN 1993-1-2:2005, Table 3.1 and Fig. 3.1.
# This helper caches point properties with the same temperature bounds.
def _temperature_properties(envelope: SteelEnvelope, temperature_C: float):
    return envelope.properties(temperature_C)


_BRANCH_CODES = (
    (0, "elastic"),
    (1, "transition"),
    (2, "plateau"),
    (3, "descending"),
    (4, "ultimate_endpoint"),
    (5, "zero_stiffness"),
)
_BRANCH_BY_NAME = {name: code for code, name in _BRANCH_CODES}
_ENVELOPE_SCHEMA = StateSchema(
    model_id="steel_envelope",
    model_version="1",
    schema_version="0.1",
    fields=(
        StateField("temperature_C", "float64", "C", InitializationRule.REFERENCE_TEMPERATURE),
        StateField("strain_total", "float64", "1", InitializationRule.ZERO),
        StateField("branch", "int32", "1", InitializationRule.EXPLICIT),
        StateField("stress_Pa", "float64", "Pa", InitializationRule.ZERO),
    ),
    branch_codes=_BRANCH_CODES,
)
_HISTORY_SCHEMA = StateSchema(
    model_id="steel_history",
    model_version="1",
    schema_version="0.1",
    fields=_ENVELOPE_SCHEMA.fields
    + (
        StateField("strain_thermal", "float64", "1", InitializationRule.ZERO),
        StateField("strain_plastic", "float64", "1", InitializationRule.ZERO),
        StateField("strain_plastic_accumulated", "float64", "1", InitializationRule.ZERO),
    ),
    branch_codes=((0, "elastic"), (1, "plastic")),
)


def _check_temperature_domain(
    temperature_C: NDArray[np.float64],
    name: str,
    point_ids: NDArray[np.int64],
    maximum_C: float,
    operation: str,
) -> None:
    invalid = ~(np.isfinite(temperature_C) & (20.0 <= temperature_C) & (temperature_C <= maximum_C))
    if invalid.any():
        raise InputError(
            "TEMPERATURE_DOMAIN",
            operation,
            f"requires absolute 20 to {maximum_C:g} Celsius",
            field=name,
            point_ids=tuple(map(int, point_ids[invalid])),
        )


@dataclass(frozen=True, slots=True, init=False)
class _SteelBatchMaterial:
    """Shared immutable steel parameters and evaluation boundaries."""

    material_id: str
    parameter_definition: ParameterDefinition
    _envelope: SteelEnvelope

    schema: ClassVar[StateSchema]
    _source_id: ClassVar[str]
    _maximum_temperature_C: ClassVar[float]
    reference_temperature_C = 20.0

    def __init__(
        self,
        material_id: str,
        parameter_set_id: str,
        yield_strength_ref_Pa: float,
        elastic_modulus_ref_Pa: float = 210.0e9,
    ) -> None:
        fy = validate_real(yield_strength_ref_Pa, "yield_strength_ref_Pa")
        modulus = validate_real(elastic_modulus_ref_Pa, "elastic_modulus_ref_Pa")
        if fy <= 0:
            reject("STEEL_DOMAIN", "yield_strength_ref_Pa", "positive yield strength required")
        if modulus <= 0:
            reject("STEEL_DOMAIN", "elastic_modulus_ref_Pa", "positive elastic modulus required")
        if type(material_id) is not str or not material_id or material_id.strip() != material_id:
            reject("SCHEMA_MISMATCH", "material_id", "nonempty canonical string required")
        definition = ParameterDefinition(
            parameter_set_id,
            self.schema.model_id,
            self.schema.model_version,
            self._source_id,
            (("yield_strength_ref_Pa", fy), ("elastic_modulus_ref_Pa", modulus)),
        )
        object.__setattr__(self, "material_id", material_id)
        object.__setattr__(self, "parameter_definition", definition)
        object.__setattr__(self, "_envelope", SteelEnvelope(fy, modulus))

    def initialize_state(self, material_point_id: NDArray[np.int64]) -> MaterialState:
        """Create a virgin, stress-free state at the reference temperature."""
        ids = validate_ids(material_point_id)
        return initialize_state(
            self.schema,
            self.parameter_definition.parameter_set_id,
            self.reference_temperature_C,
            ids,
            temperature_C=np.full(ids.size, self.reference_temperature_C, dtype=np.float64),
            initial_fields={"branch": np.zeros(ids.size, dtype=np.int32)},
            parameter_definition=self.parameter_definition,
        )

    def prepare_evaluation(
        self,
        strain_total: NDArray[np.float64],
        temperature_C: NDArray[np.float64],
        committed_state: MaterialState,
        temperature_committed_C: NDArray[np.float64],
        *,
        dt_s: float,
        has_tangent: bool = True,
    ) -> MaterialEvaluationContext:
        """Freeze the caller's inputs before the batch law runs."""
        return MaterialEvaluationContext(
            self.material_id,
            self.parameter_definition,
            committed_state,
            strain_total,
            temperature_C,
            temperature_committed_C,
            dt_s=dt_s,
            has_tangent=has_tangent,
        )

    def thermal_strain(self, temperature_C: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return free axial strain relative to 20 Celsius, in point order."""
        temperature = validate_array(temperature_C, "float64", "temperature_C")
        _check_temperature_domain(
            temperature,
            "temperature_C",
            np.arange(temperature.size),
            self._maximum_temperature_C,
            self.schema.model_id,
        )
        return np.fromiter(
            map(thermal_strain, temperature),
            dtype=np.float64,
            count=temperature.size,
        )

    def _validate_context(self, context: MaterialEvaluationContext) -> None:
        if (
            type(context) is not MaterialEvaluationContext
            or context.material_id != self.material_id
            or context.parameter_definition != self.parameter_definition
            or context.base_state.schema != self.schema
            or context.base_state.reference_temperature_C != self.reference_temperature_C
        ):
            reject("SCHEMA_MISMATCH", "evaluation_context", "wrong material, parameters or schema")
        ids = context.material_point_id
        for name, temperature in (
            ("temperature_C", context.temperature_C),
            ("temperature_committed_C", context.temperature_committed_C),
        ):
            _check_temperature_domain(
                temperature,
                name,
                ids,
                self._maximum_temperature_C,
                self.schema.model_id,
            )

    def _make_result(
        self,
        context: MaterialEvaluationContext,
        stress: NDArray[np.float64],
        tangent: NDArray[np.float64] | None,
        branch: NDArray[np.int32],
        **history: NDArray[np.float64],
    ) -> MaterialResult:
        ids = context.material_point_id
        total, temperature = context.strain_total, context.temperature_C
        trial = MaterialState(
            self.schema,
            self.parameter_definition.parameter_set_id,
            self.reference_temperature_C,
            ids,
            {
                "temperature_C": temperature,
                "strain_total": total,
                "branch": branch,
                "stress_Pa": stress,
                **history,
            },
            parameter_definition=self.parameter_definition,
        )
        return MaterialResult(
            context.base_state,
            stress,
            tangent,
            trial,
            np.ones(ids.size, dtype=np.int64),
            strain_total=total,
            temperature_C=temperature,
            has_tangent=context.has_tangent,
            evaluation_context=context,
        )


class SteelEnvelopeMaterial(_SteelBatchMaterial):
    """Pure total-strain adapter over the pinned scalar monotonic envelope."""

    __slots__ = ()
    schema = _ENVELOPE_SCHEMA
    _source_id = "firestructpy.materials.steel@50643f4b4644278408f360d979dcfe405eebf1ba"
    _maximum_temperature_C = 1200.0

    def evaluate(self, context: MaterialEvaluationContext) -> MaterialResult:
        """Evaluate the pinned scalar law without modifying the committed state."""
        self._validate_context(context)
        ids = context.material_point_id
        temperature = context.temperature_C
        total = context.strain_total
        expansion = np.fromiter(map(thermal_strain, temperature), dtype=np.float64, count=ids.size)
        mechanical = total - expansion
        outside = np.abs(mechanical) > 0.20
        if outside.any():
            raise InputError(
                "STEEL_DOMAIN",
                "steel_envelope",
                "mechanical strain outside [-0.20, 0.20]",
                field="strain_total",
                point_ids=tuple(map(int, ids[outside])),
            )
        stress = np.empty(ids.size, dtype=np.float64)
        branch = np.empty(ids.size, dtype=np.int32)
        tangent = np.empty(ids.size, dtype=np.float64) if context.has_tangent else None
        undefined_ids = []
        inputs = zip(mechanical, temperature, strict=True)
        for index, (value, point_temperature) in enumerate(inputs):
            try:
                result = self._envelope.evaluate(value, point_temperature)
            except ValueError as error:
                raise InputError(
                    "STEEL_DOMAIN",
                    "steel_envelope",
                    str(error),
                    point_ids=(int(ids[index]),),
                ) from error
            except ArithmeticError as error:
                raise NumericalFailure(
                    "NONFINITE_RESULT",
                    "steel_envelope",
                    str(error),
                    point_ids=(int(ids[index]),),
                ) from error
            stress[index] = result.stress
            branch[index] = _BRANCH_BY_NAME[result.branch]
            if tangent is not None:
                if result.tangent is None:
                    undefined_ids.append(int(ids[index]))
                else:
                    tangent[index] = result.tangent
        if undefined_ids:
            raise InputError(
                "TANGENT_UNAVAILABLE",
                "steel_envelope",
                "tangent undefined at ultimate strain",
                field="tangent_Pa",
                point_ids=tuple(undefined_ids),
            )
        return self._make_result(context, stress, tangent, branch)


class SteelHistoryMaterial(_SteelBatchMaterial):
    """R06B ascending-envelope isotropic hardening, with explicit point history.

    This research candidate permits isothermal cycling and nondecreasing
    temperature. Each evaluation starts from the supplied immutable base.
    """

    __slots__ = ()
    schema = _HISTORY_SCHEMA
    _source_id = "firestructpy.materials.history@cf04595e57ceb5b4363b5e854a061706a267ce75"
    _maximum_temperature_C = 1100.0

    def _evaluate_station_rows(
        self,
        strain,
        temperature,
        previous,
        bases: tuple[MaterialState, ...],
        *,
        dt_s: float,
        has_tangent: bool,
    ) -> tuple[MaterialResult, ...]:
        """Evaluate independent, section-validated rows through one material invocation."""
        ids = np.concatenate(tuple(base.material_point_id for base in bases))
        # Source fiber IDs repeat at each station. Ordinal IDs are local to this
        # invocation and are replaced with the original IDs at the boundary.
        ordinal_ids = np.arange(ids.size, dtype=np.int64)
        combined = MaterialState(
            self.schema,
            self.parameter_definition.parameter_set_id,
            self.reference_temperature_C,
            ordinal_ids,
            {
                field.name: np.concatenate(tuple(base.field(field.name) for base in bases))
                for field in self.schema.fields
            },
            parameter_definition=self.parameter_definition,
        )
        context = self.prepare_evaluation(
            strain.ravel(),
            temperature.ravel(),
            combined,
            previous.ravel(),
            dt_s=dt_s,
            has_tangent=has_tangent,
        )
        try:
            result = self.evaluate(context)
        except ContractError as exc:
            if not exc.point_ids:
                raise
            raise type(exc)(
                exc.code,
                exc.operation,
                exc.detail,
                field=exc.field,
                point_ids=tuple(int(ids[i]) for i in exc.point_ids),
            ) from exc
        validate_context_result(result, context)
        return result._split_station_rows(bases)

    def evaluate(self, context: MaterialEvaluationContext) -> MaterialResult:
        self._validate_context(context)
        ids = context.material_point_id
        temperature = context.temperature_C
        if (cooling := temperature < context.temperature_committed_C).any():
            raise InputError(
                "STEEL_DOMAIN",
                "steel_history",
                "cooling is outside the first-heating law",
                field="temperature_C",
                point_ids=tuple(map(int, ids[cooling])),
            )
        uniform = bool(np.all(temperature == temperature[0]))
        thermal = (
            np.full(ids.size, _cached_thermal_strain(float(temperature[0])))
            if uniform
            else np.fromiter(
                map(_cached_thermal_strain, temperature), dtype=np.float64, count=ids.size
            )
        )
        mechanical = context.strain_total - thermal
        base = context.base_state
        plastic_old = base.field("strain_plastic")
        accumulated_old = base.field("strain_plastic_accumulated")
        for name, invalid in (
            ("strain_total", np.abs(mechanical) > 0.15),
            (
                "strain_plastic_accumulated",
                (accumulated_old < np.abs(plastic_old)) | (accumulated_old > 0.15),
            ),
        ):
            if invalid.any():
                raise InputError(
                    "STEEL_DOMAIN",
                    "steel_history",
                    "strain or committed history outside domain",
                    field=name,
                    point_ids=tuple(map(int, ids[invalid])),
                )

        stress = np.empty(ids.size, dtype=np.float64)
        tangent = np.empty(ids.size, dtype=np.float64) if context.has_tangent else None
        branch = np.zeros(ids.size, dtype=np.int32)
        plastic = plastic_old.copy()
        accumulated = accumulated_old.copy()
        uniform_properties = None
        points = zip(mechanical, temperature, plastic_old, accumulated_old, strict=True)
        # Keep the frozen SteelHistoryPoint's order of floating-point operations.
        for index, (strain, temp, old_plastic, old_accumulated) in enumerate(points):
            try:
                properties = uniform_properties
                if properties is None:
                    properties = _temperature_properties(self._envelope, float(temp))
                    if uniform:
                        uniform_properties = properties
                modulus = properties.E
                predictor = modulus * (float(strain) - float(old_plastic))
                magnitude = abs(predictor)
                envelope_strain = min(float(old_accumulated) + magnitude / modulus, 0.02)
                limit = properties.ep
                if envelope_strain <= limit + 4 * ulp(limit) and magnitude <= modulus * min(
                    envelope_strain, limit
                ):
                    # Identical elastic inequality used by the scalar law. No
                    # plastic update is possible, including at exact equality.
                    stress[index] = predictor
                    if tangent is not None:
                        tangent[index] = modulus
                    continue
                response = self._envelope.evaluate(envelope_strain, temp)
            except ValueError as error:
                raise InputError(
                    "STEEL_DOMAIN",
                    "steel_history",
                    str(error),
                    point_ids=(int(ids[index]),),
                ) from error
            except ArithmeticError as error:
                raise NumericalFailure(
                    "NONFINITE_RESULT",
                    "steel_history",
                    str(error),
                    point_ids=(int(ids[index]),),
                ) from error
            updated_stress, stiffness = predictor, modulus
            if magnitude > response.stress:
                increment = (magnitude - response.stress) / modulus
                sign = -1.0 if predictor < 0.0 else 1.0
                updated_stress = sign * response.stress
                stiffness = response.tangent
                plastic[index] = old_plastic + sign * increment
                accumulated[index] = old_accumulated + increment
                branch[index] = 1
            if (
                stiffness is None
                or not isfinite(updated_stress)
                or not isfinite(stiffness)
                or not isfinite(plastic[index])
                or not isfinite(accumulated[index])
            ):
                raise NumericalFailure(
                    "NONFINITE_RESULT",
                    "steel_history",
                    "unresolved stress, tangent or history",
                    point_ids=(int(ids[index]),),
                )
            stress[index] = updated_stress
            if tangent is not None:
                tangent[index] = stiffness
        if (over_limit := accumulated > 0.15).any():
            raise InputError(
                "STEEL_DOMAIN",
                "steel_history",
                "accumulated plastic strain exceeds 0.15",
                field="strain_plastic_accumulated",
                point_ids=tuple(map(int, ids[over_limit])),
            )
        return self._make_result(
            context,
            stress,
            tangent,
            branch,
            strain_thermal=thermal,
            strain_plastic=plastic,
            strain_plastic_accumulated=accumulated,
        )


# Origin: existing FireStructPy K0 material implementation (FS#5, FS#6);
# source IDs and constitutive equations retained verbatim. Module relocation only;
# no new literature equation or independent mechanical derivation.
__all__ = ['SteelEnvelopeMaterial', 'SteelHistoryMaterial']
