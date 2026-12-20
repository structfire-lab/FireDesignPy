"""K0-2A pure material value contracts.

All point arrays have shape (n_point_kind,), ordered by material_point_id.
Physical arrays use native float64 and stated SI units. Axial strain is total,
unitless and tensile positive. No global/local coordinate transformation here.
IDs and counts are int64, branch codes int32. No constitutive calculation.

Independent contract: imports only the standard library, NumPy and the other two
contracts (core.errors, core.numbers, materials.contracts); never a solver, element or
engine module. Origin: K0-2A contracts (FS#6). Moved in R12 (DEC-02) from
``firestructpy.k0.materials.base`` with the code unchanged; the old path is an import alias.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from ..core.errors import InputError, NumericalFailure
from ..core.numbers import (
    ABSOLUTE_ZERO_C,
    DTYPES,
    reject,
    validate_array,
    validate_bool,
    validate_dt,
    validate_finite,
    validate_ids,
    validate_integer,
    validate_real,
    validate_temperature,
)

POINT_SHAPE = ("n_point_kind",)
UNIT_PATTERN = re.compile(r"(rad|kg|Pa|m|s|N|J|W|K|C)([0-9]*)")
NAME_PATTERN = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*")


def _identifier(value: object, field: str) -> None:
    if type(value) is not str or not value.strip() or value.strip() != value:
        reject("SCHEMA_MISMATCH", field, "nonempty canonical string required")


def _valid_unit(unit: str) -> bool:
    parts = unit.split("_")
    if len(parts) > 2:
        return False
    for index, part in enumerate(parts):
        if index == 0 and part == "1":
            continue
        tokens = UNIT_PATTERN.findall(part)
        if (
            not tokens
            or "".join(symbol + power for symbol, power in tokens) != part
            or len({symbol for symbol, _ in tokens}) != len(tokens)
            or any(power and (power.startswith("0") or power == "1") for _, power in tokens)
        ):
            return False
    return True


class InitializationRule(Enum):
    """Declared field initialization, never a material law."""

    ZERO = "ZERO"
    REFERENCE_TEMPERATURE = "REFERENCE_TEMPERATURE"
    EXPLICIT = "EXPLICIT"


@dataclass(frozen=True, slots=True)
class StateField:
    """One scalar per point, with exact dtype, unit and initialization rule."""

    name: str
    dtype: str
    unit: str
    initialization_rule: InitializationRule
    shape: tuple[str, ...] = POINT_SHAPE

    def __post_init__(self) -> None:
        _identifier(self.name, "name")
        if type(self.unit) is not str or not _valid_unit(self.unit):
            reject("SCHEMA_MISMATCH", self.name, "invalid unit")
        stem = self.name if self.unit == "1" else self.name.removesuffix("_" + self.unit)
        if not NAME_PATTERN.fullmatch(stem) or (self.unit != "1" and stem == self.name):
            reject("SCHEMA_MISMATCH", self.name, "name/unit suffix mismatch")
        if self.unit == "1" and self.name.endswith("_1"):
            reject("SCHEMA_MISMATCH", self.name, "dimensionless names omit the unit suffix")
        words = set(stem.split("_"))
        if words & {"dt", "time"} and self.unit != "s":
            reject("SCHEMA_MISMATCH", self.name, "time quantities require seconds")
        if "temperature" in words:
            is_increment = {"delta", "difference", "increment"} & words
            if self.unit != ("K" if is_increment else "C"):
                reject("SCHEMA_MISMATCH", self.name, "temperature unit does not match the quantity")
        if type(self.dtype) is not str or self.dtype not in DTYPES:
            reject("INVALID_DTYPE", self.name, "unsupported state dtype")
        if self.dtype != "float64" and self.unit != "1":
            reject("SCHEMA_MISMATCH", self.name, "categorical/integer state must be unitless")
        if type(self.shape) is not tuple or self.shape != POINT_SHAPE:
            reject("INVALID_SHAPE", self.name, "scalar-per-point fields only")
        if type(self.initialization_rule) is not InitializationRule:
            reject("SCHEMA_MISMATCH", self.name, "initialization rule required")
        if self.initialization_rule is InitializationRule.REFERENCE_TEMPERATURE and (
            self.dtype,
            self.unit,
        ) != ("float64", "C"):
            reject("SCHEMA_MISMATCH", self.name, "reference temperature requires float64 C")


@dataclass(frozen=True, slots=True)
class StateSchema:
    """Ordered versioned descriptors and model-specific branch code map."""

    model_id: str
    model_version: str
    schema_version: str
    fields: tuple[StateField, ...]
    branch_codes: tuple[tuple[int, str], ...]

    def __post_init__(self) -> None:
        for name in ("model_id", "model_version", "schema_version"):
            _identifier(getattr(self, name), name)
        if self.schema_version != "0.1":
            reject("SCHEMA_MISMATCH", "schema_version", "supported version is 0.1")
        if type(self.fields) is not tuple or any(type(f) is not StateField for f in self.fields):
            reject("SCHEMA_MISMATCH", "fields", "immutable StateField tuple required")
        fields = {f.name: f for f in self.fields}
        if len(fields) != len(self.fields):
            reject("SCHEMA_MISMATCH", "fields", "duplicate field")
        required = {
            "temperature_C": ("float64", "C"),
            "strain_total": ("float64", "1"),
            "branch": ("int32", "1"),
        }
        for name, expected in required.items():
            if name not in fields or (fields[name].dtype, fields[name].unit) != expected:
                reject("SCHEMA_MISMATCH", name, f"required descriptor {expected}")
        if fields["branch"].initialization_rule is not InitializationRule.EXPLICIT:
            reject("SCHEMA_MISMATCH", "branch", "explicit branch initialization required")
        if type(self.branch_codes) is not tuple or not self.branch_codes:
            reject("SCHEMA_MISMATCH", "branch_codes", "nonempty tuple required")
        codes, labels, normalized = set(), set(), []
        for pair in self.branch_codes:
            if type(pair) is not tuple or len(pair) != 2:
                reject("SCHEMA_MISMATCH", "branch_codes", "(code, label) tuple required")
            code = validate_integer(pair[0], "branch_codes", 2**31 - 1)
            label = pair[1]
            _identifier(label, "branch_codes")
            if code in codes or label in labels:
                reject("SCHEMA_MISMATCH", "branch_codes", "duplicate code or label")
            codes.add(code)
            labels.add(label)
            normalized.append((code, label))
        object.__setattr__(self, "branch_codes", tuple(normalized))


@dataclass(frozen=True, slots=True)
class ParameterDefinition:
    """Exact material law and ordered scalar parameter values for one material block."""

    parameter_set_id: str
    model_id: str
    model_version: str
    source_id: str
    values: tuple[tuple[str, float], ...]

    def __post_init__(self) -> None:
        for name in ("parameter_set_id", "model_id", "model_version", "source_id"):
            _identifier(getattr(self, name), name)
        if type(self.values) is not tuple:
            reject("SCHEMA_MISMATCH", "values", "immutable parameter tuple required")
        normalized = []
        seen = set()
        for pair in self.values:
            if type(pair) is not tuple or len(pair) != 2:
                reject("SCHEMA_MISMATCH", "values", "(name, scalar value) tuple required")
            name, value = pair
            _identifier(name, "parameter name")
            if name in seen:
                reject("SCHEMA_MISMATCH", "values", "duplicate parameter name")
            seen.add(name)
            normalized.append((name, validate_real(value, name)))
        object.__setattr__(self, "values", tuple(normalized))


@dataclass(frozen=True, slots=True, eq=False, init=False)
class MaterialState:
    """Immutable byte-owned state. Every array access returns a fresh read-only view."""

    schema: StateSchema
    parameter_set_id: str
    reference_temperature_C: float
    parameter_definition: ParameterDefinition | None
    _point_bytes: bytes
    _field_bytes: tuple[bytes, ...]

    def __init__(
        self,
        schema: StateSchema,
        parameter_set_id: str,
        reference_temperature_C: float,
        material_point_id: NDArray[np.int64],
        fields: Mapping[str, NDArray],
        *,
        parameter_definition: ParameterDefinition | None = None,
    ) -> None:
        if type(schema) is not StateSchema:
            reject("SCHEMA_MISMATCH", "schema", "StateSchema required")
        _identifier(parameter_set_id, "parameter_set_id")
        if parameter_definition is not None and (
            type(parameter_definition) is not ParameterDefinition
            or parameter_definition.parameter_set_id != parameter_set_id
            or parameter_definition.model_id != schema.model_id
            or parameter_definition.model_version != schema.model_version
        ):
            reject("SCHEMA_MISMATCH", "parameter_definition", "state parameter identity mismatch")
        reference = validate_real(reference_temperature_C, "reference_temperature_C")
        if reference < ABSOLUTE_ZERO_C:
            reject("TEMPERATURE_DOMAIN", "reference_temperature_C", "below absolute zero")
        names = tuple(f.name for f in schema.fields)
        if not isinstance(fields, Mapping) or set(fields) != set(names):
            reject("SCHEMA_MISMATCH", "fields", "exact field set required")
        ids = validate_ids(material_point_id)
        arrays = tuple(
            validate_array(fields[f.name], f.dtype, f.name, ids.size) for f in schema.fields
        )
        lookup = dict(zip(names, arrays, strict=True))
        if not np.isin(lookup["branch"], [code for code, _ in schema.branch_codes]).all():
            reject("INVALID_BRANCH", "branch", "unknown branch code")
        for field, array in zip(schema.fields, arrays, strict=True):
            if field.unit == "C":
                validate_temperature(array, field.name)
            else:
                validate_finite(array, field.name)
        object.__setattr__(self, "schema", schema)
        object.__setattr__(self, "parameter_set_id", parameter_set_id)
        object.__setattr__(self, "reference_temperature_C", reference)
        object.__setattr__(self, "parameter_definition", parameter_definition)
        object.__setattr__(self, "_point_bytes", ids.tobytes())
        object.__setattr__(self, "_field_bytes", tuple(array.tobytes() for array in arrays))

    @property
    def material_point_id(self) -> NDArray[np.int64]:
        """Exact int64 identifiers in the block's canonical order."""
        return np.frombuffer(self._point_bytes, dtype=np.int64)

    def field(self, name: str) -> NDArray:
        """Fresh immutable-backed view of one declared field."""
        for descriptor, data in zip(self.schema.fields, self._field_bytes, strict=True):
            if descriptor.name == name:
                return np.frombuffer(data, dtype=descriptor.dtype)
        reject("SCHEMA_MISMATCH", name, "unknown field")

    @property
    def temperature_C(self) -> NDArray[np.float64]:
        """Committed or trial absolute Celsius in point order."""
        return self.field("temperature_C")

    def has_same_values(self, other: object) -> bool:
        """Exact numeric state equality; identity is separate from value equality."""
        return (
            type(other) is MaterialState
            and self.schema == other.schema
            and self.parameter_set_id == other.parameter_set_id
            and self.reference_temperature_C == other.reference_temperature_C
            and self.parameter_definition == other.parameter_definition
            and np.array_equal(self.material_point_id, other.material_point_id)
            and all(
                np.array_equal(self.field(f.name), other.field(f.name)) for f in self.schema.fields
            )
        )

    def export_copy(self) -> dict[str, NDArray]:
        """Independent writable copies, excluding the separately accessible point IDs."""
        return {f.name: self.field(f.name).copy() for f in self.schema.fields}


def initialize_state(
    schema: StateSchema,
    parameter_set_id: str,
    reference_temperature_C: float,
    material_point_id: NDArray[np.int64],
    *,
    temperature_C: NDArray[np.float64],
    initial_fields: Mapping[str, NDArray],
    parameter_definition: ParameterDefinition | None = None,
) -> MaterialState:
    """Construct a declared initial state without evaluating a physical material law."""
    if type(schema) is not StateSchema or not isinstance(initial_fields, Mapping):
        reject("SCHEMA_MISMATCH", "schema", "schema and initial mapping required")
    ids = validate_ids(material_point_id)
    reference = validate_real(reference_temperature_C, "reference_temperature_C")
    temperature = validate_array(temperature_C, "float64", "temperature_C", ids.size)
    validate_temperature(temperature)
    if reference < ABSOLUTE_ZERO_C:
        reject("TEMPERATURE_DOMAIN", "reference_temperature_C", "below absolute zero")
    fields = {"temperature_C": temperature}
    explicit = {
        f.name
        for f in schema.fields
        if f.name != "temperature_C" and f.initialization_rule is InitializationRule.EXPLICIT
    }
    if set(initial_fields) != explicit:
        reject("SCHEMA_MISMATCH", "initial_fields", "exact explicit fields required")
    for descriptor in schema.fields:
        name = descriptor.name
        rule = descriptor.initialization_rule
        if name == "temperature_C":
            if rule is InitializationRule.REFERENCE_TEMPERATURE and np.any(
                temperature != reference
            ):
                reject("SCHEMA_MISMATCH", name, "explicit preheated schema required")
            if rule is InitializationRule.ZERO and np.any(temperature != 0):
                reject("SCHEMA_MISMATCH", name, "ZERO initialization mismatch")
            continue
        if rule is InitializationRule.EXPLICIT:
            fields[name] = initial_fields[name]
        elif np.any(temperature != reference):
            reject("SCHEMA_MISMATCH", name, "preheated state requires explicit fields")
        else:
            fill = reference if rule is InitializationRule.REFERENCE_TEMPERATURE else 0
            fields[name] = np.full(ids.size, fill, dtype=descriptor.dtype)
    return MaterialState(
        schema,
        parameter_set_id,
        reference,
        ids,
        fields,
        parameter_definition=parameter_definition,
    )


def validate_evaluation(
    schema: StateSchema,
    parameter_set_id: str,
    reference_temperature_C: float,
    strain_total: NDArray[np.float64],
    temperature_C: NDArray[np.float64],
    committed_state: MaterialState,
    temperature_committed_C: NDArray[np.float64],
    *,
    dt_s: float,
    has_tangent: bool = True,
) -> float:
    """Validate identity, point-order arrays, and time/tangent request before evaluation."""
    _identifier(parameter_set_id, "parameter_set_id")
    reference = validate_real(reference_temperature_C, "reference_temperature_C")
    if (
        type(schema) is not StateSchema
        or type(committed_state) is not MaterialState
        or (
            schema != committed_state.schema
            or parameter_set_id != committed_state.parameter_set_id
            or reference != committed_state.reference_temperature_C
        )
    ):
        reject("SCHEMA_MISMATCH", "committed_state", "material identity mismatch")
    size = committed_state.material_point_id.size
    strain = validate_array(strain_total, "float64", "strain_total", size)
    temperature = validate_array(temperature_C, "float64", "temperature_C", size)
    previous = validate_array(temperature_committed_C, "float64", "temperature_committed_C", size)
    validate_finite(strain, "strain_total")
    validate_temperature(temperature)
    validate_temperature(previous, "temperature_committed_C")
    if not np.array_equal(previous, committed_state.temperature_C):
        reject("SCHEMA_MISMATCH", "temperature_committed_C", "committed temperature mismatch")
    increment = validate_dt(dt_s)
    validate_bool(has_tangent, "has_tangent")
    if increment == 0 and not np.array_equal(temperature, previous):
        reject("ZERO_DT_TEMPERATURE_CHANGE", "temperature_C", "zero dt requires exact isothermal")
    return increment


@dataclass(frozen=True, slots=True, eq=False, init=False)
class MaterialEvaluationContext:
    """Process-local material invocation with independent immutable input snapshots."""

    material_id: str
    parameter_definition: ParameterDefinition
    base_state: MaterialState
    dt_s: float
    has_tangent: bool
    invocation_token: object
    _strain_bytes: bytes
    _temperature_bytes: bytes

    def __init__(
        self,
        material_id: str,
        parameter_definition: ParameterDefinition,
        base_state: MaterialState,
        strain_total: NDArray[np.float64],
        temperature_C: NDArray[np.float64],
        temperature_committed_C: NDArray[np.float64],
        *,
        dt_s: float,
        has_tangent: bool = True,
    ) -> None:
        _identifier(material_id, "material_id")
        if (
            type(base_state) is not MaterialState
            or type(parameter_definition) is not ParameterDefinition
            or base_state.parameter_definition != parameter_definition
        ):
            reject("SCHEMA_MISMATCH", "parameter_definition", "pinned base parameters required")
        increment = validate_evaluation(
            base_state.schema,
            parameter_definition.parameter_set_id,
            base_state.reference_temperature_C,
            strain_total,
            temperature_C,
            base_state,
            temperature_committed_C,
            dt_s=dt_s,
            has_tangent=has_tangent,
        )
        object.__setattr__(self, "material_id", material_id)
        object.__setattr__(self, "parameter_definition", parameter_definition)
        object.__setattr__(self, "base_state", base_state)
        object.__setattr__(self, "dt_s", 0.0 if increment == 0.0 else increment)
        object.__setattr__(self, "has_tangent", has_tangent)
        object.__setattr__(self, "invocation_token", object())
        object.__setattr__(self, "_strain_bytes", strain_total.tobytes())
        object.__setattr__(self, "_temperature_bytes", temperature_C.tobytes())

    @property
    def material_point_id(self) -> NDArray[np.int64]:
        return self.base_state.material_point_id

    @property
    def strain_total(self) -> NDArray[np.float64]:
        return np.frombuffer(self._strain_bytes, dtype=np.float64)

    @property
    def temperature_C(self) -> NDArray[np.float64]:
        return np.frombuffer(self._temperature_bytes, dtype=np.float64)

    @property
    def temperature_committed_C(self) -> NDArray[np.float64]:
        return self.base_state.temperature_C


def _result_error(code: str, field: str, detail: str) -> None:
    raise NumericalFailure(code, "material_result", detail, field=field)


def _result_array(value: object, dtype: str, name: str, size: int) -> NDArray:
    try:
        array = validate_array(value, dtype, name, size)
        validate_finite(array, name)
    except InputError as error:
        code = "NONFINITE_RESULT" if error.code == "NONFINITE_INPUT" else "INVALID_RESULT"
        raise NumericalFailure(code, "material_result", error.detail, field=name) from error
    return array


@dataclass(frozen=True, slots=True, eq=False, init=False)
class MaterialResult:
    """Validated trial output with immutable stress, tangent and count buffers."""

    base_state: MaterialState
    trial_state: MaterialState
    evaluation_context: MaterialEvaluationContext | None
    _stress_bytes: bytes
    _tangent_bytes: bytes | None
    _substep_bytes: bytes

    def __init__(
        self,
        base_state: MaterialState,
        stress_Pa: NDArray[np.float64],
        tangent_Pa: NDArray[np.float64] | None,
        trial_state: MaterialState,
        substeps: NDArray[np.int64],
        *,
        strain_total: NDArray[np.float64],
        temperature_C: NDArray[np.float64],
        has_tangent: bool = True,
        evaluation_context: MaterialEvaluationContext | None = None,
    ) -> None:
        validate_bool(has_tangent, "has_tangent")
        if type(base_state) is not MaterialState or type(trial_state) is not MaterialState:
            _result_error("INVALID_RESULT", "trial_state", "MaterialState required")
        if (
            base_state.schema != trial_state.schema
            or base_state.parameter_set_id != trial_state.parameter_set_id
            or base_state.reference_temperature_C != trial_state.reference_temperature_C
            or base_state.parameter_definition != trial_state.parameter_definition
            or not np.array_equal(base_state.material_point_id, trial_state.material_point_id)
        ):
            _result_error("INVALID_RESULT", "trial_state", "state identity mismatch")
        # MaterialState owns each complete array as a nonempty bytes buffer.
        # Two such arrays can share storage only by referencing the same buffer.
        base_buffers = {id(data) for data in (base_state._point_bytes, *base_state._field_bytes)}
        trial_buffers = (trial_state._point_bytes, *trial_state._field_bytes)
        if any(id(data) in base_buffers for data in trial_buffers):
            _result_error("STATE_ALIAS", "trial_state", "committed/trial memory overlap")
        size = base_state.material_point_id.size
        strain = validate_array(strain_total, "float64", "strain_total", size)
        temperature = validate_array(temperature_C, "float64", "temperature_C", size)
        if evaluation_context is not None and (
            type(evaluation_context) is not MaterialEvaluationContext
            or evaluation_context.base_state is not base_state
            or evaluation_context.has_tangent != has_tangent
            or not np.array_equal(evaluation_context.strain_total, strain)
            or not np.array_equal(evaluation_context.temperature_C, temperature)
        ):
            _result_error("INVALID_RESULT", "evaluation_context", "context does not match result")
        for name, target in (("strain_total", strain), ("temperature_C", temperature)):
            if not np.array_equal(trial_state.field(name), target):
                _result_error("INVALID_RESULT", name, "trial does not match target")
        stress = _result_array(stress_Pa, "float64", "stress_Pa", size)
        if has_tangent and tangent_Pa is None:
            raise InputError(
                "TANGENT_UNAVAILABLE",
                "material_result",
                "undefined tangent",
                field="tangent_Pa",
                point_ids=tuple(map(int, base_state.material_point_id)),
            )
        if not has_tangent and tangent_Pa is not None:
            _result_error("INVALID_RESULT", "tangent_Pa", "stress-only must omit tangent")
        tangent = (
            None if tangent_Pa is None else _result_array(tangent_Pa, "float64", "tangent_Pa", size)
        )
        counts = _result_array(substeps, "int64", "substeps", size)
        if np.any(counts < 0):
            _result_error("INVALID_RESULT", "substeps", "negative count")
        names = {f.name for f in trial_state.schema.fields}
        for name, output in (("stress_Pa", stress), ("tangent_Pa", tangent)):
            if (
                output is not None
                and name in names
                and not np.array_equal(trial_state.field(name), output)
            ):
                _result_error("INVALID_RESULT", name, "output/state mismatch")
        no_op = counts == 0
        if no_op.any():
            if evaluation_context is not None:
                _result_error("INVALID_RESULT", "substeps", "context-bound no-op is not qualified")
            for name in names:
                if not np.array_equal(
                    base_state.field(name)[no_op], trial_state.field(name)[no_op]
                ):
                    _result_error("INVALID_RESULT", "substeps", "zero count changed state")
            for name, output in (("stress_Pa", stress), ("tangent_Pa", tangent)):
                if output is not None and (
                    name not in names
                    or not np.array_equal(base_state.field(name)[no_op], output[no_op])
                ):
                    _result_error("INVALID_RESULT", "substeps", "zero count output not proven")
        object.__setattr__(self, "base_state", base_state)
        object.__setattr__(self, "trial_state", trial_state)
        object.__setattr__(self, "evaluation_context", evaluation_context)
        object.__setattr__(self, "_stress_bytes", stress.tobytes())
        object.__setattr__(self, "_tangent_bytes", None if tangent is None else tangent.tobytes())
        object.__setattr__(self, "_substep_bytes", counts.tobytes())

    def _split_station_rows(self, bases: tuple[MaterialState, ...]) -> tuple["MaterialResult", ...]:
        """Project a checked contiguous station batch back to its exact local parents.

        The batching caller builds the parent and target by concatenating these
        same rows in order, with temporary ordinal IDs for the combined call.
        The projection only slices validated buffers and restores the local IDs.
        """
        context = self.evaluation_context
        if context is None:
            raise ValueError("station batch requires an invocation-bound result")
        combined = self.trial_state
        offset = 0
        output = []
        for base in bases:
            count = len(base._point_bytes) // 8
            stop = offset + count
            float_rows = slice(offset * 8, stop * 8)

            trial = object.__new__(MaterialState)
            for attribute in (
                "schema",
                "parameter_set_id",
                "reference_temperature_C",
                "parameter_definition",
            ):
                object.__setattr__(trial, attribute, getattr(combined, attribute))
            fields = []
            for descriptor, buffer in zip(
                combined.schema.fields, combined._field_bytes, strict=True
            ):
                width = np.dtype(descriptor.dtype).itemsize
                fields.append(buffer[offset * width : stop * width])
            object.__setattr__(trial, "_point_bytes", memoryview(base._point_bytes).tobytes())
            object.__setattr__(trial, "_field_bytes", tuple(fields))

            invocation = object.__new__(MaterialEvaluationContext)
            for attribute in ("material_id", "parameter_definition", "dt_s", "has_tangent"):
                object.__setattr__(invocation, attribute, getattr(context, attribute))
            object.__setattr__(invocation, "base_state", base)
            object.__setattr__(invocation, "invocation_token", object())
            for attribute in ("_strain_bytes", "_temperature_bytes"):
                object.__setattr__(invocation, attribute, getattr(context, attribute)[float_rows])

            result = object.__new__(MaterialResult)
            object.__setattr__(result, "base_state", base)
            object.__setattr__(result, "trial_state", trial)
            object.__setattr__(result, "evaluation_context", invocation)
            object.__setattr__(result, "_stress_bytes", self._stress_bytes[float_rows])
            tangent = None if self._tangent_bytes is None else self._tangent_bytes[float_rows]
            object.__setattr__(result, "_tangent_bytes", tangent)
            object.__setattr__(result, "_substep_bytes", self._substep_bytes[float_rows])
            output.append(result)
            offset = stop
        if offset != len(combined._point_bytes) // 8:
            raise ValueError("station rows do not cover the validated material batch")
        return tuple(output)

    @property
    def stress_Pa(self) -> NDArray[np.float64]:
        """Read-only stress in Pa, tensile positive, point order."""
        return np.frombuffer(self._stress_bytes, dtype=np.float64)

    @property
    def tangent_Pa(self) -> NDArray[np.float64] | None:
        """Algorithmic tangent in Pa or absent for stress-only requests."""
        return (
            None
            if self._tangent_bytes is None
            else np.frombuffer(self._tangent_bytes, dtype=np.float64)
        )

    @property
    def material_point_id(self) -> NDArray[np.int64]:
        """Canonical trial point identities in the original order."""
        return self.trial_state.material_point_id

    @property
    def branch(self) -> NDArray[np.int32]:
        """Canonical trial branch codes."""
        return self.trial_state.field("branch")

    @property
    def substeps(self) -> NDArray[np.int64]:
        """Accepted constitutive update interval count per point."""
        return np.frombuffer(self._substep_bytes, dtype=np.int64)


def validate_result(
    result: MaterialResult,
    committed_state: MaterialState,
    strain_total: NDArray[np.float64],
    temperature_C: NDArray[np.float64],
    *,
    has_tangent: bool,
) -> None:
    """Check a returned result against the caller's actual evaluation context."""
    validate_bool(has_tangent, "has_tangent")
    if type(result) is not MaterialResult or result.base_state is not committed_state:
        _result_error("INVALID_RESULT", "base_state", "wrong evaluation base")
    size = committed_state.material_point_id.size
    validate_array(strain_total, "float64", "strain_total", size)
    validate_array(temperature_C, "float64", "temperature_C", size)
    if (
        not np.array_equal(result.trial_state.field("strain_total"), strain_total)
        or not np.array_equal(result.trial_state.temperature_C, temperature_C)
        or (result.tangent_Pa is not None) != has_tangent
    ):
        _result_error("INVALID_RESULT", "trial_state", "wrong target or tangent request")


def validate_context_result(
    result: MaterialResult,
    expected_context: MaterialEvaluationContext,
) -> None:
    """Validate the result against the invocation held by the caller."""
    if (
        type(expected_context) is not MaterialEvaluationContext
        or type(result) is not MaterialResult
        or result.evaluation_context is not expected_context
    ):
        _result_error("INVALID_RESULT", "evaluation_context", "wrong material invocation")
    validate_result(
        result,
        expected_context.base_state,
        expected_context.strain_total,
        expected_context.temperature_C,
        has_tangent=expected_context.has_tangent,
    )


class UniaxialMaterial(Protocol):
    """Pure total-strain API. Only the future material law owns thermal subtraction."""

    material_id: str
    model_id: str
    model_version: str
    parameter_set_id: str
    schema: StateSchema
    reference_temperature_C: float

    def initialize_state(
        self,
        material_point_id: NDArray[np.int64],
        *,
        temperature_C: NDArray[np.float64],
        initial_fields: Mapping[str, NDArray],
    ) -> MaterialState: ...

    def evaluate(
        self,
        strain_total: NDArray[np.float64],
        temperature_C: NDArray[np.float64],
        committed_state: MaterialState,
        temperature_committed_C: NDArray[np.float64],
        *,
        dt_s: float,
        has_tangent: bool = True,
    ) -> MaterialResult: ...

    def thermal_strain(self, temperature_C: NDArray[np.float64]) -> NDArray[np.float64]: ...


__all__ = [
    "POINT_SHAPE",
    "UNIT_PATTERN",
    "NAME_PATTERN",
    "InitializationRule",
    "StateField",
    "StateSchema",
    "ParameterDefinition",
    "MaterialState",
    "initialize_state",
    "validate_evaluation",
    "MaterialEvaluationContext",
    "MaterialResult",
    "validate_result",
    "validate_context_result",
    "UniaxialMaterial",
]
