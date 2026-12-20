"""Batch adapters for the existing R04 ETC envelopes and R06B concrete history."""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from ..core.errors import InputError, NumericalFailure
from ..core.numbers import reject, validate_array, validate_bool, validate_ids, validate_real
from .concrete import ConcreteEnvelope, thermal_strain_relative
from .contracts import (
    InitializationRule,
    MaterialEvaluationContext,
    MaterialResult,
    MaterialState,
    ParameterDefinition,
    StateField,
    StateSchema,
    initialize_state,
)
from .history import ConcreteHistoryPoint, ConcreteHistoryState

_CONCRETE_BLOB = "firestructpy.materials.concrete@e3d5c1264af248c3d2aa25cb4f95e77e24352255"
_HISTORY_BLOB = "firestructpy.materials.history@cf04595e57ceb5b4363b5e854a061706a267ce75"
_FIELDS = (
    StateField("temperature_C", "float64", "C", InitializationRule.REFERENCE_TEMPERATURE),
    StateField("strain_total", "float64", "1", InitializationRule.ZERO),
    StateField("branch", "int32", "1", InitializationRule.EXPLICIT),
    StateField("stress_Pa", "float64", "Pa", InitializationRule.ZERO),
    StateField("tangent_Pa", "float64", "Pa", InitializationRule.EXPLICIT),
    StateField("strain_thermal", "float64", "1", InitializationRule.ZERO),
)
_ENVELOPE_BRANCHES = ((0, "ascending"), (1, "no_tension"), (2, "peak"))
_ENVELOPES = {
    "ETC_EXACT": (StateSchema("concrete_etc_exact", "1", "0.1", _FIELDS, _ENVELOPE_BRANCHES), 20.0),
    "ETC_N2": (StateSchema("concrete_etc_n2", "1", "0.1", _FIELDS, _ENVELOPE_BRANCHES), 100.0),
}
_HISTORY_SCHEMA = StateSchema(
    "concrete_etc_history",
    "1",
    "0.1",
    _FIELDS
    + (
        StateField("temperature_max_C", "float64", "C", InitializationRule.REFERENCE_TEMPERATURE),
        StateField("strain_creep", "float64", "1", InitializationRule.ZERO),
        StateField("strain_plastic", "float64", "1", InitializationRule.ZERO),
        StateField("delta_phi", "float64", "1", InitializationRule.ZERO),
    ),
    ((0, "open"), (1, "elastic_cycle"), (2, "envelope")),
)


@dataclass(frozen=True, slots=True, init=False)
# For point laws see concrete.py (EC4 Fig. 3.2 and ETC Eqs. (11), (14))
# and history.py (ETC Eq. (8)). The batch wrapper owns indexing and history.
class _ConcreteBatch:
    material_id: str
    schema: StateSchema
    parameter_definition: ParameterDefinition
    reference_temperature_C: float
    _minimum_temperature_C: float
    _initial_tangent_Pa: float
    _envelope: ConcreteEnvelope
    _initial_branch: ClassVar[int] = 0

    def __init__(
        self,
        material_id: str,
        parameter_set_id: str,
        strength_Pa: float,
        reference_temperature_C: float,
        schema: StateSchema,
        mode: str,
        minimum_temperature_C: float,
        source_id: str,
        **parameters: float,
    ) -> None:
        strength = validate_real(strength_Pa, "compressive_strength_ref_Pa")
        reference = validate_real(reference_temperature_C, "reference_temperature_C")
        if strength <= 0.0:
            reject("CONCRETE_DOMAIN", "compressive_strength_ref_Pa", "positive strength required")
        if not minimum_temperature_C <= reference <= 800.0:
            reject(
                "TEMPERATURE_DOMAIN",
                "reference_temperature_C",
                f"requires absolute {minimum_temperature_C:g} to 800 Celsius",
            )
        if type(material_id) is not str or not material_id or material_id.strip() != material_id:
            reject("SCHEMA_MISMATCH", "material_id", "nonempty canonical string required")
        envelope = ConcreteEnvelope(strength, mode)
        try:
            initial_tangent = envelope.evaluate(0.0, reference).tangent
        except (ValueError, ArithmeticError) as error:
            raise InputError("CONCRETE_DOMAIN", schema.model_id, str(error)) from error
        if initial_tangent is None or not np.isfinite(initial_tangent) or initial_tangent <= 0:
            reject("CONCRETE_DOMAIN", "tangent_Pa", "invalid initial stiffness")
        definition = ParameterDefinition(
            parameter_set_id,
            schema.model_id,
            schema.model_version,
            source_id,
            (
                ("compressive_strength_ref_Pa", strength),
                ("reference_temperature_C", reference),
                *parameters.items(),
            ),
        )
        object.__setattr__(self, "material_id", material_id)
        object.__setattr__(self, "schema", schema)
        object.__setattr__(self, "parameter_definition", definition)
        object.__setattr__(self, "reference_temperature_C", reference)
        object.__setattr__(self, "_minimum_temperature_C", minimum_temperature_C)
        object.__setattr__(self, "_initial_tangent_Pa", initial_tangent)
        object.__setattr__(self, "_envelope", envelope)

    def initialize_state(self, material_point_id: NDArray[np.int64]) -> MaterialState:
        """Initialize a stress-free state at this material's explicit reference temperature."""
        ids = validate_ids(material_point_id)
        return initialize_state(
            self.schema,
            self.parameter_definition.parameter_set_id,
            self.reference_temperature_C,
            ids,
            temperature_C=np.full(ids.size, self.reference_temperature_C),
            initial_fields={
                "branch": np.full(ids.size, self._initial_branch, dtype=np.int32),
                "tangent_Pa": np.full(ids.size, self._initial_tangent_Pa),
            },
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

    def _check_temperature(self, values, name, ids):
        invalid = ~(
            np.isfinite(values) & (self._minimum_temperature_C <= values) & (values <= 800.0)
        )
        if invalid.any():
            raise InputError(
                "TEMPERATURE_DOMAIN",
                self.schema.model_id,
                f"requires absolute {self._minimum_temperature_C:g} to 800 Celsius",
                field=name,
                point_ids=tuple(map(int, ids[invalid])),
            )

    def thermal_strain(self, temperature_C: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the existing free strain relative to the fixed block reference."""
        values = validate_array(temperature_C, "float64", "temperature_C")
        self._check_temperature(values, "temperature_C", np.arange(values.size))
        return np.fromiter(
            (thermal_strain_relative(t, self.reference_temperature_C) for t in values),
            dtype=np.float64,
            count=values.size,
        )

    def _validate_history(self, base, temperature, ids):
        """Stateless envelopes have no history constraints."""

    def evaluate(self, context: MaterialEvaluationContext) -> MaterialResult:
        """Evaluate in point order; publish a result only after the entire batch succeeds."""
        if (
            type(context) is not MaterialEvaluationContext
            or context.material_id != self.material_id
            or context.parameter_definition != self.parameter_definition
            or context.base_state.schema != self.schema
            or context.base_state.reference_temperature_C != self.reference_temperature_C
        ):
            reject("SCHEMA_MISMATCH", "evaluation_context", "wrong material, parameters or schema")
        ids = context.material_point_id
        temperature, total = context.temperature_C, context.strain_total
        self._check_temperature(temperature, "temperature_C", ids)
        self._check_temperature(context.temperature_committed_C, "temperature_committed_C", ids)
        base = {field.name: context.base_state.field(field.name) for field in self.schema.fields}
        self._validate_history(base, temperature, ids)
        fields = {
            field.name: np.empty(ids.size, dtype=field.dtype)
            for field in self.schema.fields
            if field.name not in ("temperature_C", "strain_total")
        }
        codes = {label: code for code, label in self.schema.branch_codes}
        for i, (strain, temp) in enumerate(zip(total, temperature, strict=True)):
            try:
                label, point = self._trial(float(strain), float(temp), base, i)
            except ValueError as error:
                raise InputError(
                    "CONCRETE_DOMAIN",
                    self.schema.model_id,
                    str(error),
                    point_ids=(int(ids[i]),),
                ) from error
            except ArithmeticError as error:
                raise NumericalFailure(
                    "CONCRETE_UPDATE",
                    self.schema.model_id,
                    str(error),
                    point_ids=(int(ids[i]),),
                ) from error
            if not np.isfinite(tuple(point.values())).all():
                raise NumericalFailure(
                    "NONFINITE_RESULT",
                    self.schema.model_id,
                    "nonfinite point output",
                    point_ids=(int(ids[i]),),
                )
            fields["branch"][i] = codes[label]
            for name, value in point.items():
                fields[name][i] = value
        fields.update(temperature_C=temperature, strain_total=total)
        state = MaterialState(
            self.schema,
            self.parameter_definition.parameter_set_id,
            self.reference_temperature_C,
            ids,
            fields,
            parameter_definition=self.parameter_definition,
        )
        tangent = fields["tangent_Pa"] if context.has_tangent else None
        return MaterialResult(
            context.base_state,
            fields["stress_Pa"],
            tangent,
            state,
            np.ones(ids.size, dtype=np.int64),
            strain_total=total,
            temperature_C=temperature,
            has_tangent=context.has_tangent,
            evaluation_context=context,
        )


class ConcreteEtcEnvelopeMaterial(_ConcreteBatch):
    """Instantaneous ETC envelope. Thermal strain is subtracted once; creep is not advanced.

    For ETC_N2, choose a fixed reference temperature within 100–800 Celsius.
    The initial state describes that isothermal reference, not a prior heating path.
    """

    __slots__ = ()

    def __init__(
        self,
        material_id: str,
        parameter_set_id: str,
        compressive_strength_ref_Pa: float,
        *,
        mode: str = "ETC_EXACT",
        reference_temperature_C: float = 20.0,
    ) -> None:
        if type(mode) is not str or mode not in _ENVELOPES:
            reject("SCHEMA_MISMATCH", "mode", "use ETC_EXACT or ETC_N2")
        schema, minimum = _ENVELOPES[mode]
        super().__init__(
            material_id,
            parameter_set_id,
            compressive_strength_ref_Pa,
            reference_temperature_C,
            schema,
            mode,
            minimum,
            _CONCRETE_BLOB,
        )

    def _trial(self, strain, temperature, base, index):
        thermal = thermal_strain_relative(temperature, self.reference_temperature_C)
        point = self._envelope.evaluate(strain - thermal, temperature)
        if point.tangent is None:
            raise ArithmeticError("undefined tangent in the ETC ascending envelope")
        return point.branch, {
            "stress_Pa": point.stress,
            "tangent_Pa": point.tangent,
            "strain_thermal": thermal,
        }


class _ConcreteHistoryTrial(ConcreteHistoryPoint):
    """Disposable scalar receiver; only the pinned trial method updates this object."""

    def __init__(self, envelope, cooling, base):
        self.material = envelope
        self.cooling = cooling
        self._committed = base
        self._pending = None


@dataclass(frozen=True, slots=True, init=False)
class ConcreteHistoryMaterial(_ConcreteBatch):
    """Batch evaluation of the R06B end-stress ETC and compressive residual strain law."""

    _cooling: bool

    def __init__(
        self,
        material_id: str,
        parameter_set_id: str,
        compressive_strength_ref_Pa: float,
        *,
        cooling: bool = False,
    ) -> None:
        validate_bool(cooling, "cooling")
        _ConcreteBatch.__init__(
            self,
            material_id,
            parameter_set_id,
            compressive_strength_ref_Pa,
            20.0,
            _HISTORY_SCHEMA,
            "ETC_EXACT",
            20.0,
            _HISTORY_BLOB,
            cooling=float(cooling),
        )
        object.__setattr__(self, "_cooling", cooling)

    def _validate_history(self, base, temperature, ids):
        maximum = base["temperature_max_C"]
        invalid = (
            (maximum > 800.0)
            | (maximum < base["temperature_C"])
            | (base["strain_creep"] > 0.0)
            | (base["strain_plastic"] > 0.0)
            | (base["stress_Pa"] > 0.0)
            | (base["delta_phi"] < 0.0)
        )
        if invalid.any():
            raise InputError(
                "CONCRETE_DOMAIN",
                self.schema.model_id,
                "inconsistent committed history",
                field="committed_state",
                point_ids=tuple(map(int, ids[invalid])),
            )
        if not self._cooling and (temperature < maximum).any():
            raise InputError(
                "CONCRETE_DOMAIN",
                self.schema.model_id,
                "cooling requires the explicit option",
                field="temperature_C",
                point_ids=tuple(map(int, ids[temperature < maximum])),
            )

    def _trial(self, strain, temperature, base, index):
        state = ConcreteHistoryState(
            float(base["temperature_C"][index]),
            float(base["temperature_max_C"][index]),
            float(base["strain_total"][index]),
            float(base["strain_thermal"][index]),
            float(base["stress_Pa"][index]),
            float(base["tangent_Pa"][index]),
            float(base["strain_creep"][index]),
            float(base["strain_plastic"][index]),
            float(base["delta_phi"][index]),
            self.schema.branch_codes[base["branch"][index]][1],
        )
        point = _ConcreteHistoryTrial(self._envelope, self._cooling, state).trial(
            strain,
            temperature,
        )
        return point.branch, {
            "stress_Pa": point.stress,
            "tangent_Pa": point.tangent,
            "strain_thermal": point.thermal,
            "temperature_max_C": point.Tmax,
            "strain_creep": point.creep,
            "strain_plastic": point.plastic,
            "delta_phi": point.delta_phi,
        }


# Origin: existing FireStructPy K0 material implementation (FS#5, FS#6);
# source IDs and constitutive equations retained verbatim. Module relocation only;
# no new literature equation or independent mechanical derivation.
__all__ = ['ConcreteEtcEnvelopeMaterial', 'ConcreteHistoryMaterial']
