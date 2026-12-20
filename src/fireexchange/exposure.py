"""FE-02 candidate: immutable ISO 834 producer descriptor, not a fire solver."""

from dataclasses import asdict, dataclass, fields
import json
import math
import re

from .canonical import ContractError, canonical_bytes, canonical_sha256, parse_json_object

EXPOSURE_SCHEMA = "fireexchange.exposure/0.1"
EXPOSURE_DOMAIN = "fireexchange.exposure/0.1"
# These are retained specification rules, not implemented event integration.
INTERIOR_POINT_SIDE = "right"
BACKWARD_EULER_EVENT_SIDE = "left"
OPEN_TERMINAL_POLICY = "verified_left_trace_integration_only"


@dataclass(frozen=True, slots=True, eq=False)
class FireExposure:
    """A closed, zero-origin ISO 834 analytic exposure in explicit SI units.

    Identity is producer-scoped; a registry must separately detect conflicting
    immutable revisions. The source hash is declared provenance, not a rights
    or raw-file verification receipt. No member assignment or receiving-side
    coefficient is owned by this object.
    """

    schema: str
    exposure_id: str
    revision: str
    kind: str
    time_unit: str
    temperature_unit: str
    convection_unit: str
    time_origin_s: float
    time_end_s: float
    terminal_policy: str
    convection_coefficient_W_m2K: float
    fire_emissivity: float
    radiation_mode: str
    source_reference: str
    standard_edition: str
    source_sha256: str

    def __post_init__(self):
        expected = {
            "schema": EXPOSURE_SCHEMA,
            "kind": "iso834_analytic",
            "time_unit": "s",
            "temperature_unit": "degC",
            "convection_unit": "W/(m2 K)",
            "terminal_policy": "closed",
            "radiation_mode": "fully_engulfed_gas_equal",
            "standard_edition": "EN 1991-1-2:2002",
        }
        for name, required in expected.items():
            value = getattr(self, name)
            if type(value) is not str or value != required:
                raise ContractError(f"unsupported {name}: {value!r}")
        for name in ("exposure_id", "revision", "source_reference"):
            value = getattr(self, name)
            if type(value) is not str or not value.strip() or "\x00" in value:
                raise ContractError(f"nonempty {name} required")
        if type(self.source_sha256) is not str or not re.fullmatch(
            r"[0-9a-f]{64}", self.source_sha256
        ):
            raise ContractError("lowercase source SHA-256 required")
        for name in (
            "time_origin_s", "time_end_s", "convection_coefficient_W_m2K", "fire_emissivity"
        ):
            value = getattr(self, name)
            if type(value) is not float or not math.isfinite(value):
                raise ContractError(f"{name} must be finite binary64 (no coercion)")
        if self.time_origin_s != 0.0 or self.time_end_s <= 0.0:
            raise ContractError("only finite closed [0, time_end_s] support is implemented")
        if self.convection_coefficient_W_m2K != 25.0 or self.fire_emissivity != 1.0:
            raise ContractError("only nominal ISO 834 producer coefficients are supported")
        # Validate exact text and typed payload, including surrogate rejection.
        self.canonical_bytes()

    def __eq__(self, other):
        """Exact record equality, including signed-zero bits."""
        if type(other) is not type(self):
            return NotImplemented
        return self.canonical_bytes() == other.canonical_bytes()

    def __hash__(self):
        """In-process hash only; use content_sha256 for persistent identity."""
        return hash(self.canonical_bytes())

    def to_mapping(self) -> dict:
        return asdict(self)

    @classmethod
    def from_mapping(cls, data: dict):
        if type(data) is not dict or any(type(key) is not str for key in data):
            raise ContractError("plain string-keyed mapping required")
        required = {field.name for field in fields(cls)}
        if set(data) != required:
            raise ContractError("missing or unknown exposure fields")
        return cls(**data)

    @classmethod
    def from_json(cls, data: bytes):
        return cls.from_mapping(parse_json_object(data))

    def to_json(self) -> bytes:
        """Transport JSON; distinct from the canonical identity bytes."""
        return json.dumps(
            self.to_mapping(), sort_keys=True, ensure_ascii=False,
            separators=(",", ":"), allow_nan=False
        ).encode("utf-8")

    def canonical_bytes(self) -> bytes:
        return canonical_bytes(EXPOSURE_DOMAIN, self.to_mapping())

    @property
    def content_sha256(self) -> str:
        """Digest of the entire immutable record, including ID and revision."""
        return canonical_sha256(EXPOSURE_DOMAIN, self.to_mapping())

    def validate_point_time(self, time_s: float) -> None:
        """Admit only points inside the explicit closed support; do not evaluate a curve."""
        if type(time_s) is not float or not math.isfinite(time_s):
            raise ContractError("point time must be finite binary64")
        if not self.time_origin_s <= time_s <= self.time_end_s:
            raise ContractError("point time outside closed support")
