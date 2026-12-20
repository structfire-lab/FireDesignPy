"""Logical node identity and fixed reference topology."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from math import isfinite
from struct import pack
from types import MappingProxyType
from unicodedata import is_normalized

__all__ = ["Member", "ModelGeometry", "ReferenceNode"]


def _key_bytes(key: str) -> bytes:
    if not isinstance(key, str) or not key or "\0" in key:
        raise ValueError("scope and entity keys must be nonempty UTF-8 strings without NUL")
    try:
        encoded = key.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("scope and entity keys must be valid UTF-8") from exc
    if not is_normalized("NFC", key):
        raise ValueError("scope and entity keys must be in Unicode NFC")
    return encoded


def _logical_id(scope: str, kind: bytes, key: str) -> bytes:
    payload = b"\0".join((b"firedesign.model.id/0.1", kind, _key_bytes(scope), _key_bytes(key)))
    return sha256(payload).digest()


@dataclass(frozen=True, slots=True)
class ReferenceNode:
    """A named joint with a fixed Cartesian position in metres."""

    key: str
    reference_position_m: tuple[float, float, float]

    def __post_init__(self) -> None:
        _key_bytes(self.key)
        message = "reference position must be a finite binary64 triple in metres"
        try:
            coordinates = tuple(self.reference_position_m)
            if any(isinstance(value, (bool, str, bytes)) for value in coordinates):
                raise ValueError(message)
            position = tuple(float(value) for value in coordinates)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(message) from exc
        if len(position) != 3 or not all(map(isfinite, position)):
            raise ValueError(message)
        object.__setattr__(self, "reference_position_m", tuple(x if x else 0.0 for x in position))


@dataclass(frozen=True, slots=True)
class Member:
    """An ordered connection between two explicitly named joints."""

    key: str
    i_node_key: str
    j_node_key: str

    def __post_init__(self) -> None:
        _key_bytes(self.key)
        _key_bytes(self.i_node_key)
        _key_bytes(self.j_node_key)


@dataclass(frozen=True, slots=True)
class ModelGeometry:
    """An immutable model identified by a caller-supplied stable scope.

    Private read-only indexes are built once from the canonical sorted tuples.
    They are excluded from equality and hashing; public model identity and
    reference-node digest semantics therefore remain unchanged.
    """

    scope: str
    nodes: tuple[ReferenceNode, ...]
    members: tuple[Member, ...] = ()
    _node_by_key: Mapping[str, ReferenceNode] = field(
        init=False, repr=False, compare=False, hash=False
    )
    _member_by_key: Mapping[str, Member] = field(init=False, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        _key_bytes(self.scope)
        nodes = tuple(self.nodes)
        members = tuple(self.members)
        if not all(isinstance(node, ReferenceNode) for node in nodes):
            raise TypeError("nodes must contain ReferenceNode objects")
        if not all(isinstance(member, Member) for member in members):
            raise TypeError("members must contain Member objects")
        by_key = {node.key: node for node in nodes}
        if len(by_key) != len(nodes):
            raise ValueError("duplicate node key")
        if len({member.key for member in members}) != len(members):
            raise ValueError("duplicate member key")
        for member in members:
            try:
                start = by_key[member.i_node_key].reference_position_m
                end = by_key[member.j_node_key].reference_position_m
            except KeyError as exc:
                raise ValueError(
                    f"member {member.key!r} has unknown node key {exc.args[0]!r}"
                ) from exc
            if start == end:
                raise ValueError(f"member {member.key!r} has zero reference length")
        ordered_nodes = tuple(sorted(nodes, key=lambda node: node.key))
        ordered_members = tuple(sorted(members, key=lambda member: member.key))
        object.__setattr__(self, "nodes", ordered_nodes)
        object.__setattr__(self, "members", ordered_members)
        object.__setattr__(
            self,
            "_node_by_key",
            MappingProxyType({node.key: node for node in ordered_nodes}),
        )
        object.__setattr__(
            self,
            "_member_by_key",
            MappingProxyType({member.key: member for member in ordered_members}),
        )

    def node_id(self, key: str) -> str:
        """Return the scoped logical ID of an existing node using an O(1) index lookup."""
        if not isinstance(key, str) or key not in self._node_by_key:
            raise KeyError(key)
        return _logical_id(self.scope, b"node", key).hex()

    def member_id(self, key: str) -> str:
        """Return the scoped logical ID of an existing member using an O(1) index lookup."""
        if not isinstance(key, str) or key not in self._member_by_key:
            raise KeyError(key)
        return _logical_id(self.scope, b"member", key).hex()

    @property
    def reference_node_digest(self) -> str:
        """Hash the model scope, logical node IDs and fixed node positions."""
        digest = sha256(b"firedesign.reference-nodes.v1\0")
        digest.update(_key_bytes(self.scope) + b"\0")
        for node in self.nodes:
            digest.update(_logical_id(self.scope, b"node", node.key))
            digest.update(pack("<3d", *node.reference_position_m))
        return digest.hexdigest()
