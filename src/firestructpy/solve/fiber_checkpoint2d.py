"""Canonical committed-state checkpoint for an identically defined K0 model."""

# Origin: existing FireStructPy K0 implementation (FS#5); relocation only.
# Original mechanical derivation and source records are unchanged.

import json
from dataclasses import asdict, replace
from enum import Enum
from hashlib import sha256
from types import MappingProxyType

import numpy as np

from .._immutable import _immutable_array
from ..core.numbers import validate_integer, validate_real, validate_temperature
from ..domain.structural_domain import Domain
from ..materials.concrete_batch import ConcreteEtcEnvelopeMaterial, ConcreteHistoryMaterial
from ..materials.contracts import MaterialState
from ..materials.steel_batch import SteelEnvelopeMaterial, SteelHistoryMaterial
from ..sections.fiber2d import SectionState
from .fiber_nonlinear2d import NonlinearState

_FORMAT = "firestructpy.k0.checkpoint/1"

# Origin: existing v1 checkpoint codec and G-FS05 on-disk checkpoint contract.
# These names are serialized identifiers, not import instructions. Exact class keys
# prevent subclasses from accidentally inheriting an approved built-in identifier.
_V1_BUILTIN_IDENTITIES = MappingProxyType(
    {
        SteelEnvelopeMaterial: ("firestructpy.materials.k0_steel", "SteelEnvelopeMaterial"),
        SteelHistoryMaterial: ("firestructpy.materials.k0_steel", "SteelHistoryMaterial"),
        ConcreteEtcEnvelopeMaterial: (
            "firestructpy.materials.k0_concrete",
            "ConcreteEtcEnvelopeMaterial",
        ),
        ConcreteHistoryMaterial: ("firestructpy.materials.k0_concrete", "ConcreteHistoryMaterial"),
    }
)


def _law_identity_v1(law) -> tuple[str, str, str]:
    """Preserve v1 built-in names; keep the original rule for other material classes."""
    cls = type(law)
    identity = _V1_BUILTIN_IDENTITIES.get(cls)
    if identity is None:
        identity = (cls.__module__, cls.__qualname__)
        if identity in _V1_BUILTIN_IDENTITIES.values():
            raise ValueError("unregistered material uses a reserved v1 identity")
    return (*identity, law.material_id)


def _enum_value(value):
    if isinstance(value, Enum):
        return value.value
    raise TypeError("unsupported checkpoint schema metadata")


def _canonical(record: dict) -> bytes:
    return json.dumps(
        record, sort_keys=True, separators=(",", ":"), allow_nan=False, default=_enum_value
    ).encode("ascii")


def _hex(array: np.ndarray) -> str:
    return array.tobytes(order="C").hex()


def _array(encoded: str, template: np.ndarray) -> np.ndarray:
    if type(encoded) is not str or len(encoded) != template.nbytes * 2:
        raise ValueError("checkpoint array byte count does not match its model")
    buffer = bytes.fromhex(encoded)
    if len(buffer) != template.nbytes:
        raise ValueError("invalid checkpoint array encoding")
    return np.frombuffer(buffer, dtype=template.dtype).reshape(template.shape)


def _state_record(state: NonlinearState) -> dict:
    return {
        "generation": state.generation,
        "time_s": state.time_s,
        "load_factor": state.load_factor,
        "displacement": _hex(state.displacement_glb),
        "members": {
            name: {
                "temperature_C": _hex(member.temperature_C),
                "stations": [
                    [
                        [_hex(block.field(field.name)) for field in block.schema.fields]
                        for block in station.blocks
                    ]
                    for station in member.committed
                ],
            }
            for name, member in state.members.items()
        },
    }


def _model_digest(domain: Domain, initial: NonlinearState) -> str:
    transform = domain.transformation
    identity = {
        "byte_order": "little",
        "coordinates_glb_m": {
            node: _hex(value) for node, value in domain.coordinates_glb_m.items()
        },
        "groups": [
            (group.group_id, group.element_ids, group.connectivity, group.node_dofs)
            for group in domain.groups
        ],
        "load": _hex(domain.reference_load_glb),
        "constraints": [
            _hex(value)
            for value in (
                transform.matrix.data,
                transform.matrix.indices,
                transform.matrix.indptr,
                transform.offset,
            )
        ],
        "independent_dofs": transform.independent_dofs,
        "initial": _state_record(initial),
        "members": {},
    }
    for name, member in initial.members.items():
        layout = member.section.layout
        identity["members"][name] = {
            "corotational": member.corotational,
            "station_count": len(member.committed),
            "fiber_ids": layout.fiber_id,
            "layout": [
                _hex(value)
                for value in (
                    layout.source_fiber_id,
                    layout.centroid_loc_yz_m,
                    layout.area_m2,
                    layout.material_index,
                )
            ],
            "blocks": [
                {
                    "law": _law_identity_v1(law),
                    "point_ids": _hex(block.material_point_id),
                    "schema": asdict(block.schema),
                    "parameters": asdict(law.parameter_definition),
                }
                for law, block in zip(
                    member.section.materials, member.committed[0].blocks, strict=True
                )
            ],
        }
        if member.axial_bubble:
            identity["members"][name]["axial_interpolation"] = "quadratic-midpoint/1"
    return sha256(_canonical(identity)).hexdigest()


def encode_checkpoint(domain: Domain, initial: NonlinearState, state: NonlinearState) -> bytes:
    record = {
        "format": _FORMAT,
        "model_sha256": _model_digest(domain, initial),
        "state": _state_record(state),
    }
    return _canonical({"record": record, "sha256": sha256(_canonical(record)).hexdigest()})


def decode_checkpoint(domain: Domain, initial: NonlinearState, data: bytes) -> NonlinearState:
    if type(data) is not bytes:
        raise ValueError("checkpoint must be bytes")
    try:
        envelope = json.loads(data)
        record = envelope["record"]
        if _canonical(envelope) != data or set(envelope) != {"record", "sha256"}:
            raise ValueError("checkpoint must use canonical encoding")
        if sha256(_canonical(record)).hexdigest() != envelope["sha256"]:
            raise ValueError("checkpoint SHA-256 does not match its contents")
        if set(record) != {"format", "model_sha256", "state"} or record["format"] != _FORMAT:
            raise ValueError("unsupported checkpoint format")
        if record["model_sha256"] != _model_digest(domain, initial):
            raise ValueError("checkpoint belongs to a different model")
        return _decode_state(domain, initial, record["state"])
    except (KeyError, TypeError, UnicodeError) as exc:
        raise ValueError("malformed checkpoint record") from exc


def _decode_state(domain: Domain, initial: NonlinearState, source: dict) -> NonlinearState:
    if set(source) != {"displacement", "generation", "load_factor", "members", "time_s"}:
        raise ValueError("unexpected checkpoint state fields")
    generation = validate_integer(source["generation"], "generation")
    time_s = validate_real(source["time_s"], "time_s")
    factor = validate_real(source["load_factor"], "load_factor")
    displacement = _array(source["displacement"], initial.displacement_glb)
    if time_s < 0 or not np.isfinite(displacement).all():
        raise ValueError("invalid clock or displacement in checkpoint")
    if generation == 0:
        if source != _state_record(initial):
            raise ValueError("generation zero must equal the model's virgin state")
        return initial
    transform = domain.transformation
    coordinates = displacement[list(transform.independent_dofs)]
    if not np.array_equal(displacement, transform.expand(coordinates)):
        raise ValueError("checkpoint displacement violates the model constraints")
    records = source["members"]
    if set(records) != set(initial.members):
        raise ValueError("checkpoint must cover exactly the model's members")
    members = {}
    for name, member in initial.members.items():
        if set(records[name]) != {"stations", "temperature_C"}:
            raise ValueError("unexpected checkpoint member fields")
        stations = records[name]["stations"]
        current = _array(records[name]["temperature_C"], member.temperature_C)
        validate_temperature(current.ravel())
        restored_stations = []
        for row, base, temperature in zip(stations, member.committed, current, strict=True):
            blocks = []
            for index, (fields, block) in enumerate(zip(row, base.blocks, strict=True)):
                values = {
                    field.name: _array(encoded, block.field(field.name))
                    for field, encoded in zip(block.schema.fields, fields, strict=True)
                }
                restored = MaterialState(
                    block.schema,
                    block.parameter_set_id,
                    block.reference_temperature_C,
                    block.material_point_id,
                    values,
                    parameter_definition=block.parameter_definition,
                )
                material_points = member.section.layout.material_index == index
                if not np.array_equal(restored.temperature_C, temperature[material_points]):
                    raise ValueError("checkpoint block temperature contradicts station temperature")
                blocks.append(restored)
            restored_stations.append(SectionState(member.section, tuple(blocks)))
        members[name] = replace(
            member,
            committed=tuple(restored_stations),
            temperature_C=current,
            temperature_committed_C=current,
        )
    return NonlinearState(
        generation,
        time_s,
        factor,
        _immutable_array(displacement, np.float64),
        MappingProxyType(members),
    )


__all__ = [
    'encode_checkpoint',
    'decode_checkpoint',
]
