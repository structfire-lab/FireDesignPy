"""Detached, independently pinned research packet roster; no execution authority."""

from dataclasses import dataclass
import re

from .canonical import ContractError, canonical_sha256, parse_json_object
from .research_packets import ResearchPacket

SCHEMA = "fireexchange.research-source-registry/0.1"


def _identity(value):
    if type(value) is not str or not value or value.strip() != value or "\0" in value:
        raise ContractError("explicit source identity required")


def _digest(value):
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ContractError("explicit SHA-256 required")


@dataclass(frozen=True, slots=True)
class SourceMatch:
    registry_sha256: str
    entry_id: str
    purpose: str
    packet_sha256: str
    producer_sha256: str
    status: str = "PINNED_RESEARCH_MATCH_NOT_EXECUTION_ADMISSION"


@dataclass(frozen=True, slots=True, init=False)
class SourceRegistry:
    """Load configured roster bytes with an independently expected canonical digest.

    Configuration must be supplied by the management owner, not the analysis request.
    No signature, source authenticity or accepted-state proof is implied.
    """

    _bytes: bytes
    _pin: str

    @classmethod
    def load(cls, data, *, trusted_registry_sha256):
        _digest(trusted_registry_sha256)
        value = parse_json_object(data)
        if (set(value) != {"schema", "entries"} or value["schema"] != SCHEMA
                or canonical_sha256(SCHEMA, value) != trusted_registry_sha256):
            raise ContractError("registry identity mismatch")
        entries = value["entries"]
        if type(entries) is not list or not entries:
            raise ContractError("nonempty source roster required")
        ids = set()
        for row in entries:
            if type(row) is not dict or set(row) != {
                "entry_id", "purpose", "packet_sha256", "producer_sha256", "producer_schema"
            }:
                raise ContractError("source roster fields mismatch")
            for key in ("entry_id", "purpose", "producer_schema"):
                _identity(row[key])
            for key in ("packet_sha256", "producer_sha256"):
                _digest(row[key])
            if row["entry_id"] in ids:
                raise ContractError("duplicate source entry")
            ids.add(row["entry_id"])
        result = object.__new__(cls)
        object.__setattr__(result, "_bytes", bytes(data))
        object.__setattr__(result, "_pin", trusted_registry_sha256)
        return result

    @property
    def sha256(self):
        """Configured canonical registry digest, not an authenticity certificate."""
        return self._pin

    def consume(self, packet_bytes, *, entry_id, purpose):
        """Rebuild a packet against the configured roster, not caller supplied hashes."""
        _identity(entry_id)
        _identity(purpose)
        rows = parse_json_object(self._bytes)["entries"]
        row = next((r for r in rows if r["entry_id"] == entry_id), None)
        if row is None or row["purpose"] != purpose:
            raise ContractError("unregistered source or purpose mismatch")
        packet = ResearchPacket.from_json(
            packet_bytes, expected_sha256=row["packet_sha256"],
            expected_producer_sha256=row["producer_sha256"],
        )
        if packet.mapping()["body"]["producer_schema"] != row["producer_schema"]:
            raise ContractError("registered schema mismatch")
        return packet, SourceMatch(self._pin, entry_id, purpose, row["packet_sha256"],
                                   row["producer_sha256"])
