"""D2-A synthetic metadata contract. No material law or execution admission."""
from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from dataclasses import dataclass

CANONICAL_VERSION = "material-canonical/0.1"
SYNTHETIC_SCOPE = "SYNTHETIC_V1"


class ContractError(ValueError):
    """Invalid or ambiguous metadata."""


class ResolutionError(ContractError):
    """Metadata cannot be resolved within the synthetic scope."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def text(value: str) -> None:
    require(type(value) is str and bool(value.strip()), "nonempty text required")
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeError as error:
        raise ContractError("invalid Unicode text") from error


def integer(value: int) -> None:
    require(type(value) is int and -(2**63) <= value < 2**63, "signed int64 required")


def real(value: float) -> None:
    require(type(value) is float and math.isfinite(value), "finite binary64 float required")


def sha256(value: bytes) -> str:
    require(type(value) is bytes, "raw bytes required")
    return hashlib.sha256(value).hexdigest()


def check_sha(value: str) -> None:
    require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
            "lowercase SHA-256 required")


def identifier(value: str) -> None:
    require(type(value) is str and re.fullmatch(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*", value)
            is not None, "exact UPPER_SNAKE preset ID required")


def version(value: int) -> None:
    integer(value)
    require(value > 0, "positive preset version required")


def exact_tuple(value: tuple, item_type: type) -> None:
    require(type(value) is tuple and all(type(item) is item_type for item in value),
            f"tuple of exact {item_type.__name__} required")


@dataclass(frozen=True, slots=True)
class NumericArray:
    """Synthetic C-order typed buffer; shape is explicit, no physical axes or units."""

    dtype: str
    shape: tuple[int, ...]
    payload: bytes

    def __post_init__(self) -> None:
        require(type(self.dtype) is str and self.dtype in ("<f8", ">f8", "<i8", ">i8"),
                "explicit float64 or int64 endian dtype required")
        exact_tuple(self.shape, int)
        require(bool(self.shape) and all(0 < size < 2**63 for size in self.shape),
                "positive nonempty shape required")
        require(type(self.payload) in (bytes, bytearray), "bytes or bytearray required")
        raw = bytes(self.payload)
        require(len(raw) == 8 * math.prod(self.shape), "shape/payload mismatch")
        code = "d" if self.dtype.endswith("f8") else "q"
        values = []
        for (value,) in struct.iter_unpack(self.dtype[0] + code, raw):
            if code == "d":
                real(value)
                value = 0.0 if value == 0.0 else value
            values.append(struct.pack("<" + code, value))
        object.__setattr__(self, "payload", b"".join(values))
        object.__setattr__(self, "dtype", "<" + self.dtype[1:])


def canonical_node(value: object) -> list:
    """Exact tagged encoding avoids collisions between user maps and type tags."""
    if value is None:
        return ["null", None]
    if type(value) is bool:
        return ["bool", value]
    if type(value) is int:
        integer(value)
        return ["int64", value]
    if type(value) is float:
        real(value)
        return ["float64", struct.pack("<d", 0.0 if value == 0.0 else value).hex()]
    if type(value) is str:
        try:
            value.encode("utf-8", errors="strict")
        except UnicodeError as error:
            raise ContractError("invalid Unicode string") from error
        return ["string", value]
    if type(value) is NumericArray:
        return ["array", {"dtype": value.dtype, "shape": list(value.shape),
                          "sha256": sha256(value.payload)}]
    if type(value) in (tuple, list):
        return ["sequence", [canonical_node(item) for item in value]]
    if type(value) is dict:
        require(all(type(key) is str for key in value), "string map keys required")
        return ["map", [[canonical_node(key)[1], canonical_node(value[key])]
                        for key in sorted(value)]]
    raise ContractError(f"unsupported canonical type: {type(value).__name__}")


def canonical_bytes(value: object) -> bytes:
    """Versioned UTF-8 canonical encoding; not the source-file byte hash."""
    return json.dumps([CANONICAL_VERSION, canonical_node(value)], ensure_ascii=False,
                      sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def compute_material_digest(value: object) -> str:
    return sha256(canonical_bytes(value))


def parse_metadata_json(raw: bytes) -> object:
    """Parse raw UTF-8 JSON metadata with duplicate-key and numeric validation."""
    require(type(raw) is bytes, "JSON bytes required")

    def unique(pairs: list) -> dict:
        result = {}
        for key, value in pairs:
            require(key not in result, f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject(token: str) -> None:
        raise ContractError(f"nonfinite JSON token: {token}")

    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_constant=reject)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ContractError("invalid UTF-8 JSON") from error
    canonical_bytes(value)
    return value


@dataclass(frozen=True, slots=True)
class SourceRef:
    locator: str
    source_sha256: str
    is_fictional: bool
    verification_kind: str
    source_preset_id: str
    repository: str | None = None
    commit_sha: str | None = None
    path: str | None = None
    git_blob_sha: str | None = None
    document_edition: str | None = None
    clause: str | None = None
    doi: str | None = None

    def __post_init__(self) -> None:
        text(self.locator)
        text(self.source_preset_id)
        check_sha(self.source_sha256)
        for value in (self.repository, self.path, self.document_edition, self.clause, self.doi):
            if value is not None:
                text(value)
        for value in (self.commit_sha, self.git_blob_sha):
            if value is not None:
                require(type(value) is str and re.fullmatch(r"[0-9a-f]{40}", value) is not None,
                        "Git SHA must be lowercase 40-hex")
        pins = (self.repository, self.commit_sha, self.path, self.git_blob_sha)
        require(all(value is None for value in pins) or all(value is not None for value in pins),
                "incomplete Git source pin")
        require(type(self.is_fictional) is bool, "source fictional flag must be bool")
        require(self.is_fictional == self.locator.startswith("synthetic://"),
                "fictional source locator mismatch")
        require(type(self.verification_kind) is str and self.verification_kind in
                ("RECOMPUTED_BYTES", "REMOTE_BLOB", "REPORTED_PIN"), "unknown verification kind")

    def verify_bytes(self, raw: bytes) -> None:
        require(sha256(raw) == self.source_sha256, "source byte hash mismatch")

    def record(self) -> dict:
        return {name: getattr(self, name) for name in self.__slots__}


@dataclass(frozen=True, slots=True)
class Rights:
    rights_status: str
    rights_ref: str
    owner: str
    allowed_scope: tuple[str, ...]

    def __post_init__(self) -> None:
        require(type(self.rights_status) is str and self.rights_status in
                ("PENDING", "CONFIRMED", "RESTRICTED"), "unknown rights status")
        text(self.rights_ref)
        text(self.owner)
        exact_tuple(self.allowed_scope, str)
        for scope in self.allowed_scope:
            text(scope)
        require(len(set(self.allowed_scope)) == len(self.allowed_scope), "duplicate rights scope")

    def record(self) -> dict:
        return {"rights_status": self.rights_status, "rights_ref": self.rights_ref,
                "owner": self.owner, "allowed_scope": sorted(self.allowed_scope)}

    def check_synthetic(self, source: SourceRef, scope: str) -> None:
        if (not source.is_fictional or type(scope) is not str or scope != SYNTHETIC_SCOPE
                or self.rights_status == "PENDING" or scope not in self.allowed_scope):
            raise ResolutionError("source/rights outside fictional synthetic scope")
        if source.verification_kind != "RECOMPUTED_BYTES":
            raise ResolutionError("synthetic resolution requires recomputed source bytes")


def domain(value: tuple[float, float]) -> None:
    exact_tuple(value, float)
    require(len(value) == 2, "temperature range needs two endpoints")
    for endpoint in value:
        real(endpoint)
    require(-273.15 <= value[0] < value[1], "invalid temperature range in Celsius")


@dataclass(frozen=True, slots=True)
class Parameter:
    """Synthetic scalar parameter metadata only; unit is exact, no conversion."""

    name: str
    unit: str
    value_type: str
    value: float | int | str | None
    is_editable: bool = False

    def __post_init__(self) -> None:
        text(self.name)
        text(self.unit)
        require(type(self.is_editable) is bool, "editable flag must be bool")
        require(type(self.value_type) is str and self.value_type in
                ("float64", "int64", "string"), "unknown parameter type")
        if self.value is not None:
            self.check_value(self.value)

    def check_value(self, value: object) -> None:
        if self.value_type == "float64":
            real(value)
        elif self.value_type == "int64":
            integer(value)
        else:
            text(value)

    def record(self) -> dict:
        return {name: getattr(self, name) for name in self.__slots__}


@dataclass(frozen=True, slots=True)
class MaterialPreset:
    preset_id: str
    preset_version: int
    source: SourceRef
    rights: Rights
    authority_class: str
    source_authority_class: str
    temperature_range_C: tuple[float, float]
    law_domains_C: tuple[tuple[float, float], ...]
    parameters: tuple[Parameter, ...]
    gate_lock: str = "HOLD"
    source_registry_sha256: str | None = None

    def __post_init__(self) -> None:
        identifier(self.preset_id)
        if self.source_registry_sha256 is not None:
            check_sha(self.source_registry_sha256)
        version(self.preset_version)
        require(type(self.source) is SourceRef and type(self.rights) is Rights,
                "exact source and rights objects required")
        text(self.source_authority_class)
        require(type(self.authority_class) is str and self.authority_class in
                ("STANDARD_CODE", "LITERATURE_REFERENCE", "PROJECT_REFERENCE",
                 "SCREENING_REFERENCE", "USER_SUPPLIED", "UNRESOLVED"), "unknown authority")
        domain(self.temperature_range_C)
        exact_tuple(self.law_domains_C, tuple)
        for interval in self.law_domains_C:
            domain(interval)
        exact_tuple(self.parameters, Parameter)
        names = [parameter.name for parameter in self.parameters]
        require(len(set(names)) == len(names), "duplicate parameter name")
        require(type(self.gate_lock) is str and self.gate_lock in ("HOLD", "SYNTHETIC_ONLY"),
                "unknown gate state")
        if not self.source.is_fictional:
            require(self.gate_lock == "HOLD" and self.rights.rights_status != "CONFIRMED"
                    and not self.parameters, "real sources are metadata only; no rights grant")

    @property
    def preset_definition_sha256(self) -> str:
        return compute_material_digest({
            "preset_id": self.preset_id, "preset_version": self.preset_version,
            "source": self.source.record(), "rights": self.rights.record(),
            "source_registry_sha256": self.source_registry_sha256,
            "authority_class": self.authority_class,
            "source_authority_class": self.source_authority_class,
            "temperature_range_C": self.temperature_range_C,
            "law_domains_C": self.law_domains_C, "gate_lock": self.gate_lock,
            "parameters": [parameter.record() for parameter in self.parameters],
            "model_type": "METADATA_ONLY", "extrapolation_policy": "REJECT",
        })


@dataclass(frozen=True, slots=True)
class ParameterOverride:
    name: str
    unit: str
    previous_value: float | int | str | None
    new_value: float | int | str
    reason: str
    source: SourceRef
    rights: Rights
    source_bytes: bytes

    def __post_init__(self) -> None:
        for value in (self.name, self.unit, self.reason):
            text(value)
        require(type(self.source) is SourceRef and type(self.rights) is Rights,
                "override source and rights required")
        require(type(self.previous_value) in (float, int, str, type(None)) and
                type(self.new_value) in (float, int, str), "exact scalar override required")
        canonical_bytes(self.previous_value)
        canonical_bytes(self.new_value)
        require(self.source.is_fictional, "override source must be fictional")
        self.source.verify_bytes(self.source_bytes)

    def record(self) -> dict:
        return {"name": self.name, "unit": self.unit, "previous_value": self.previous_value,
                "new_value": self.new_value, "reason": self.reason,
                "source": self.source.record(), "rights": self.rights.record()}


@dataclass(frozen=True, slots=True)
class ResolvedMaterial:
    """Synthetic resolved metadata only, not a usable thermal material."""

    preset: MaterialPreset
    scope: str
    temperature_range_C: tuple[float, float]
    source_bytes: bytes
    overrides: tuple[ParameterOverride, ...] = ()

    def __post_init__(self) -> None:
        require(type(self.preset) is MaterialPreset, "exact preset required")
        self.preset.rights.check_synthetic(self.preset.source, self.scope)
        self.preset.source.verify_bytes(self.source_bytes)
        if self.preset.gate_lock != "SYNTHETIC_ONLY" or self.preset.authority_class == "UNRESOLVED":
            raise ResolutionError("preset is held or unresolved")
        domain(self.temperature_range_C)
        if not self.preset.law_domains_C or not self.preset.parameters:
            raise ResolutionError("incomplete synthetic definition")
        ranges = (self.preset.temperature_range_C, *self.preset.law_domains_C)
        if (self.temperature_range_C[0] < max(item[0] for item in ranges)
                or self.temperature_range_C[1] > min(item[1] for item in ranges)):
            raise ResolutionError("requested temperature range outside intersection")
        exact_tuple(self.overrides, ParameterOverride)
        parameters = {parameter.name: parameter for parameter in self.preset.parameters}
        seen = set()
        for override in self.overrides:
            parameter = parameters.get(override.name)
            if parameter is None or not parameter.is_editable or override.name in seen:
                raise ResolutionError("unknown, noneditable or duplicate override")
            seen.add(override.name)
            override.rights.check_synthetic(override.source, self.scope)
            require(override.unit == parameter.unit, "override unit mismatch")
            require(canonical_bytes(override.previous_value) == canonical_bytes(parameter.value),
                    "override prior value mismatch")
            parameter.check_value(override.new_value)
        if any(parameter.value is None and parameter.name not in seen
               for parameter in self.preset.parameters):
            raise ResolutionError("required parameter missing")

    @property
    def authority_class(self) -> str:
        return "USER_MODIFIED_PRESET" if self.overrides else self.preset.authority_class

    @property
    def resolved_material_sha256(self) -> str:
        return compute_material_digest({
            "preset_definition_sha256": self.preset.preset_definition_sha256,
            "scope": self.scope, "temperature_range_C": self.temperature_range_C,
            "authority_class": self.authority_class,
            "overrides": [item.record() for item in sorted(self.overrides, key=lambda x: x.name)],
        })

    def parameters(self) -> tuple[Parameter, ...]:
        changes = {item.name: item.new_value for item in self.overrides}
        return tuple(Parameter(item.name, item.unit, item.value_type,
                               changes.get(item.name, item.value), item.is_editable)
                     for item in self.preset.parameters)


@dataclass(frozen=True, slots=True)
class MaterialBinding:
    material_id: int
    preset_id: str
    preset_version: int
    resolved_material_sha256: str

    def __post_init__(self) -> None:
        integer(self.material_id)
        identifier(self.preset_id)
        version(self.preset_version)
        check_sha(self.resolved_material_sha256)


@dataclass(frozen=True, slots=True)
class MaterialRegistry:
    presets: tuple[MaterialPreset, ...]

    def __post_init__(self) -> None:
        exact_tuple(self.presets, MaterialPreset)
        keys = [(item.preset_id, item.preset_version) for item in self.presets]
        require(len(set(keys)) == len(keys), "duplicate preset identity")

    def lookup(self, preset_id: str, preset_version: int) -> MaterialPreset:
        identifier(preset_id)
        version(preset_version)
        for item in self.presets:
            if (item.preset_id, item.preset_version) == (preset_id, preset_version):
                return item
        raise ResolutionError("exact preset version not found")

    def resolve_material(self, preset_id: str, preset_version: int, *, scope: str,
                         temperature_range_C: tuple[float, float], source_bytes: bytes,
                         overrides: tuple[ParameterOverride, ...] = ()) -> ResolvedMaterial:
        return ResolvedMaterial(self.lookup(preset_id, preset_version), scope,
                                temperature_range_C, source_bytes, overrides)

    def bind_material_ids(self, material_ids: tuple[int, ...],
                          bindings: tuple[MaterialBinding, ...],
                          resolved: tuple[ResolvedMaterial, ...]) -> tuple[MaterialBinding, ...]:
        exact_tuple(material_ids, int)
        for material_id in material_ids:
            integer(material_id)
        exact_tuple(bindings, MaterialBinding)
        exact_tuple(resolved, ResolvedMaterial)
        by_id = {item.material_id: item for item in bindings}
        require(len(by_id) == len(bindings) and len(set(material_ids)) == len(material_ids)
                and set(by_id) == set(material_ids), "material ID coverage mismatch")
        by_digest = {item.resolved_material_sha256: item for item in resolved}
        require(len(by_digest) == len(resolved), "duplicate resolved digest")
        require(set(by_digest) == {item.resolved_material_sha256 for item in bindings},
                "resolved digest coverage mismatch")
        for binding in bindings:
            item = by_digest[binding.resolved_material_sha256]
            preset = self.lookup(binding.preset_id, binding.preset_version)
            require(item.preset == preset, "binding preset identity or definition mismatch")
        return tuple(by_id[material_id] for material_id in material_ids)
