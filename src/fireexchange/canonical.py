"""New domain-separated identity codec; independent of legacy member/material digests."""

import hashlib
import json
import math
import re
import struct

PROFILE = "fireexchange.canonical/0.1"


class ContractError(ValueError):
    """Invalid or unsupported contract data."""


def _tag(value):
    kind = type(value)
    if value is None:
        return ["null"]
    if kind is bool:
        return ["bool", value]
    if kind is int:
        if not -(2**63) <= value < 2**63:
            raise ContractError("integer outside signed int64")
        return ["i64", str(value)]
    if kind is float:
        if not math.isfinite(value):
            raise ContractError("non-finite binary64")
        return ["f64", struct.pack("<d", value).hex()]
    if kind is str:
        value.encode("utf-8", errors="strict")
        return ["str", value]
    if kind in (tuple, list):
        return ["seq", [_tag(item) for item in value]]
    if kind is dict:
        if any(type(key) is not str for key in value):
            raise ContractError("map keys must be strings")
        for key in value:
            key.encode("utf-8", errors="strict")
        return ["map", [[key, _tag(value[key])] for key in sorted(value)]]
    raise ContractError(f"unsupported canonical type: {kind.__name__}")


def canonical_bytes(domain: str, value: object) -> bytes:
    """Encode finite typed data, preserving sequence order and exact float bits."""
    if type(domain) is not str or not re.fullmatch(r"[a-z][a-z0-9._-]*/[0-9]+\.[0-9]+", domain):
        raise ContractError("explicit versioned ASCII digest domain required")
    try:
        payload = [PROFILE, domain, _tag(value)]
        return json.dumps(
            payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8", errors="strict")
    except (UnicodeError, RecursionError) as exc:
        raise ContractError("invalid UTF-8 or recursive data") from exc


def canonical_sha256(domain: str, value: object) -> str:
    """Return lowercase SHA-256 of the versioned canonical bytes."""
    return hashlib.sha256(canonical_bytes(domain, value)).hexdigest()


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ContractError(f"non-finite JSON constant: {value}")


def parse_json_object(data: bytes) -> dict:
    """Strict UTF-8 JSON ingress; no duplicate keys or non-finite values."""
    if type(data) is not bytes:
        raise ContractError("JSON ingress requires bytes")
    try:
        value = json.loads(
            data.decode("utf-8", errors="strict"),
            object_pairs_hook=_unique_pairs,
            parse_constant=_reject_constant,
        )
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ContractError(f"invalid JSON: {exc}") from exc
    if type(value) is not dict:
        raise ContractError("JSON object required")
    # Also rejects overflowed floats, invalid Unicode and out-of-range integers.
    canonical_bytes("fireexchange.json-ingress/0.1", value)
    return value
