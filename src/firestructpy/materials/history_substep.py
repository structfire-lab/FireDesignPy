"""K0 batch binding for the pinned R06C path refinement and macro tangent."""

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from ..core.errors import InputError, IntegrationError
from ..core.numbers import reject, validate_integer, validate_real
from .concrete_batch import ConcreteHistoryMaterial
from .contracts import (
    InitializationRule,
    MaterialEvaluationContext,
    MaterialResult,
    MaterialState,
    ParameterDefinition,
    StateField,
    StateSchema,
)
from .history import ConcreteHistoryPoint, ConcreteHistoryState, SteelHistoryPoint, SteelState
from .steel_batch import SteelHistoryMaterial
from .substep import AdaptivePoint
from .substep import IntegrationError as RefinementError

_SOURCE = "firestructpy.materials.substep@5a263a514ac420dfcb9db3c2be24eb87143feca2"
_COMMON_FIELDS = (
    ("temperature_C", "T"),
    ("strain_total", "total"),
    ("strain_thermal", "thermal"),
    ("stress_Pa", "stress"),
    ("local_tangent_Pa", "tangent"),
    ("strain_plastic", "plastic"),
)
_STEEL_FIELDS = _COMMON_FIELDS + (("strain_plastic_accumulated", "accumulated"),)
_CONCRETE_FIELDS = _COMMON_FIELDS + (
    ("temperature_max_C", "Tmax"),
    ("strain_creep", "creep"),
    ("delta_phi", "delta_phi"),
)


@dataclass(frozen=True, slots=True)
class RefinementDiagnostics:
    """Accepted fractions and macro derivative checks for one point."""

    material_point_id: int
    fractions: tuple[float, ...]
    refinement_error: float
    refinement_levels: int
    derivative_error: float | None


@dataclass(frozen=True, slots=True, init=False)
class AdaptiveHistoryMaterial:
    """Evaluate independent R06B points on linear strain and temperature paths.

    The cap is per grid. The result's substep count excludes rejected grids and
    derivative probes. All intermediate point commits are private to an evaluation.
    """

    material: SteelHistoryMaterial | ConcreteHistoryMaterial
    schema: StateSchema
    parameter_definition: ParameterDefinition
    tolerance: float
    max_temperature_step_K: float
    max_substeps: int

    def __init__(
        self,
        material: SteelHistoryMaterial | ConcreteHistoryMaterial,
        *,
        tolerance: float = 1e-4,
        max_temperature_step_K: float = 25.0,
        max_substeps: int = 16384,
    ) -> None:
        if type(material) not in (SteelHistoryMaterial, ConcreteHistoryMaterial):
            reject("SCHEMA_MISMATCH", "material", "R06B steel or concrete history required")
        tolerance = validate_real(tolerance, "tolerance")
        max_temperature_step_K = validate_real(max_temperature_step_K, "max_temperature_step_K")
        max_substeps = validate_integer(max_substeps, "max_substeps")
        if not 0.0 < tolerance < 1.0:
            reject("INVALID_REFINEMENT", "tolerance", "requires 0 < tolerance < 1")
        if max_temperature_step_K <= 0.0:
            reject("INVALID_REFINEMENT", "max_temperature_step_K", "positive increment required")
        if max_substeps < 2:
            reject("INVALID_REFINEMENT", "max_substeps", "at least two intervals required")
        direct = material.schema
        local_tangent = StateField(
            "local_tangent_Pa",
            "float64",
            "Pa",
            InitializationRule.EXPLICIT,
        )
        fields = tuple(local_tangent if f.name == "tangent_Pa" else f for f in direct.fields)
        if type(material) is SteelHistoryMaterial:
            fields += (local_tangent,)
        schema = replace(direct, model_id=direct.model_id + "_adaptive", fields=fields)
        parameters = material.parameter_definition
        definition = ParameterDefinition(
            parameters.parameter_set_id,
            schema.model_id,
            schema.model_version,
            _SOURCE + "|" + parameters.source_id,
            parameters.values
            + (
                ("tolerance", tolerance),
                ("max_temperature_step_K", max_temperature_step_K),
                ("max_substeps", max_substeps),
            ),
        )
        object.__setattr__(self, "material", material)
        object.__setattr__(self, "schema", schema)
        object.__setattr__(self, "parameter_definition", definition)
        object.__setattr__(self, "tolerance", tolerance)
        object.__setattr__(self, "max_temperature_step_K", max_temperature_step_K)
        object.__setattr__(self, "max_substeps", max_substeps)

    @property
    def material_id(self) -> str:
        return self.material.material_id

    @property
    def reference_temperature_C(self) -> float:
        return self.material.reference_temperature_C

    def _state(self, ids, fields) -> MaterialState:
        return MaterialState(
            self.schema,
            self.parameter_definition.parameter_set_id,
            self.reference_temperature_C,
            ids,
            fields,
            parameter_definition=self.parameter_definition,
        )

    def initialize_state(self, material_point_id: NDArray[np.int64]) -> MaterialState:
        direct = self.material.initialize_state(material_point_id)
        fields = direct.export_copy()
        if type(self.material) is SteelHistoryMaterial:
            local_tangent = np.full(direct.material_point_id.size, self.material._envelope.E20)
        else:
            local_tangent = fields.pop("tangent_Pa")
        fields["local_tangent_Pa"] = local_tangent
        return self._state(direct.material_point_id, fields)

    def thermal_strain(self, temperature_C: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.material.thermal_strain(temperature_C)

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

    def _validate_path(self, base, temperature, ids):
        steel = type(self.material) is SteelHistoryMaterial
        limit = 1100.0 if steel else 800.0
        outside = (
            (temperature < 20.0)
            | (temperature > limit)
            | (base["temperature_C"] < 20.0)
            | (base["temperature_C"] > limit)
        )
        if outside.any():
            raise InputError(
                "TEMPERATURE_DOMAIN",
                self.schema.model_id,
                f"requires 20 to {limit:g} Celsius",
                field="temperature_C",
                point_ids=tuple(map(int, ids[outside])),
            )
        if steel:
            if (cooling := temperature < base["temperature_C"]).any():
                raise InputError(
                    "STEEL_DOMAIN",
                    self.schema.model_id,
                    "cooling is outside the steel law",
                    field="temperature_C",
                    point_ids=tuple(map(int, ids[cooling])),
                )
            accumulated = base["strain_plastic_accumulated"]
            invalid = (accumulated < np.abs(base["strain_plastic"])) | (accumulated > 0.15)
            if invalid.any():
                raise InputError(
                    "STEEL_DOMAIN",
                    self.schema.model_id,
                    "invalid committed plastic history",
                    field="strain_plastic_accumulated",
                    point_ids=tuple(map(int, ids[invalid])),
                )
        else:
            self.material._validate_history(base, temperature, ids)

    def _restore_point(self, base, index, fields, branch):
        values = {attr: float(base[name][index]) for name, attr in fields}
        if type(self.material) is SteelHistoryMaterial:
            scalar = self.material._envelope
            point = SteelHistoryPoint(scalar.fy20, scalar.E20)
            state = SteelState(**values, branch=branch)
        else:
            point = ConcreteHistoryPoint(
                self.material._envelope.fc20,
                cooling=self.material._cooling,
            )
            state = ConcreteHistoryState(**values, branch=branch)
        # Restore only a new private point. The pinned scalar API has no state importer.
        point._committed = state
        return point

    def evaluate(self, context: MaterialEvaluationContext) -> MaterialResult:
        return self.evaluate_with_diagnostics(context)[0]

    def evaluate_with_diagnostics(
        self,
        context: MaterialEvaluationContext,
    ) -> tuple[MaterialResult, tuple[RefinementDiagnostics, ...]]:
        if (
            type(context) is not MaterialEvaluationContext
            or context.material_id != self.material_id
            or context.parameter_definition != self.parameter_definition
            or context.base_state.schema != self.schema
            or context.base_state.reference_temperature_C != self.reference_temperature_C
        ):
            reject("SCHEMA_MISMATCH", "evaluation_context", "wrong material or refinement settings")
        ids = context.material_point_id
        total, temperature = context.strain_total, context.temperature_C
        base = {f.name: context.base_state.field(f.name) for f in self.schema.fields}
        self._validate_path(base, temperature, ids)
        values = {f.name: np.empty(ids.size, dtype=f.dtype) for f in self.schema.fields}
        names = dict(self.schema.branch_codes)
        codes = {name: code for code, name in self.schema.branch_codes}
        fields = _STEEL_FIELDS if type(self.material) is SteelHistoryMaterial else _CONCRETE_FIELDS
        macro_tangent = np.empty(ids.size, dtype=np.float64) if context.has_tangent else None
        counts = np.empty(ids.size, dtype=np.int64)
        diagnostics = []
        for index, (strain, temp) in enumerate(zip(total, temperature, strict=True)):
            point = self._restore_point(base, index, fields, names[base["branch"][index]])
            path = AdaptivePoint(
                point,
                tol=self.tolerance,
                max_dT=self.max_temperature_step_K,
                max_steps=self.max_substeps,
            )
            point_id = int(ids[index])
            try:
                result = path.trial(strain, temp, tangent=context.has_tangent)
            except RefinementError as failure:
                code = (
                    "MACRO_TANGENT_UNAVAILABLE"
                    if "macro tangent" in str(failure)
                    else "LOCAL_INTEGRATION_EXHAUSTED"
                )
                raise IntegrationError(
                    code,
                    self.schema.model_id,
                    str(failure),
                    point_ids=(point_id,),
                ) from failure
            except (ArithmeticError, ValueError) as failure:
                raise IntegrationError(
                    "LOCAL_INTEGRATION_EXHAUSTED",
                    self.schema.model_id,
                    str(failure),
                    point_ids=(point_id,),
                ) from failure
            for name, attr in fields:
                values[name][index] = getattr(result.state, attr)
            values["branch"][index] = codes[result.state.branch]
            counts[index] = len(result.fractions)
            if macro_tangent is not None:
                macro_tangent[index] = result.tangent
            diagnostics.append(
                RefinementDiagnostics(
                    point_id,
                    result.fractions,
                    result.error,
                    result.levels,
                    result.derivative_error,
                )
            )
        output = MaterialResult(
            context.base_state,
            values["stress_Pa"],
            macro_tangent,
            self._state(ids, values),
            counts,
            strain_total=total,
            temperature_C=temperature,
            has_tangent=context.has_tangent,
            evaluation_context=context,
        )
        return output, tuple(diagnostics)


# Origin: existing FireStructPy K0 material implementation (FS#5, FS#6);
# source IDs and constitutive equations retained verbatim. Module relocation only;
# no new literature equation or independent mechanical derivation.
__all__ = ['RefinementDiagnostics', 'AdaptiveHistoryMaterial']
