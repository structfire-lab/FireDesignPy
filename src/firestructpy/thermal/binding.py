"""Bind pinned FireExchange member temperatures to the K0 Gauss stations."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

from .._immutable import _immutable_array
from ..core.numbers import validate_integer, validate_real
from ..elements.fiber_member2d import _stations
from ..solve.fiber_nonlinear2d import NonlinearAnalysis, NonlinearState
from ..solve.fiber_path2d import PathTarget

if TYPE_CHECKING:
    from fireexchange import MemberField, MemberFrame


@dataclass(frozen=True, slots=True)
class FieldRef:
    """Expected member data and source identity, independent of its temperature payload."""

    directory: Path
    manifest_sha256: str
    npz_sha256: str
    member_id: str
    section_id: str
    length_m: float
    frame: "MemberFrame"
    station_ids: tuple[str, ...]
    source_sha256: tuple[str, ...]
    mesh_sha256: str
    start_s_m: float
    end_s_m: float
    source_element_ids: tuple[int, ...]
    material_keys: tuple[tuple[int, str], ...]


@dataclass(frozen=True, slots=True)
class FieldReceipt:
    member_id: str
    section_id: str
    mode: str
    member_length_m: float
    manifest_sha256: str
    npz_sha256: str
    source_sha256: tuple[str, ...]
    mesh_sha256: str
    station_ids: tuple[str, ...]
    station_s_m: tuple[float, ...]
    evaluation_s_m: tuple[float, ...]
    time_grid_s: tuple[float, ...]
    source_fiber_id: tuple[str, ...]
    source_element_id: tuple[str, ...]
    source_array_index: tuple[int, ...]
    material_keys: tuple[tuple[str, str], ...]
    origin_m: tuple[float, ...]
    basis: tuple[tuple[float, ...], ...]
    source_bytes_verified: bool = False


def _read_field(reference: FieldRef) -> "MemberField":
    try:
        from fireexchange import MemberField
    except ImportError as exc:
        raise ImportError("K0 thermal binding requires the FireExchange member reader") from exc
    directory = Path(reference.directory)
    with TemporaryDirectory(prefix="k0_member_") as scratch:
        for name, expected in (
            ("manifest.json", reference.manifest_sha256),
            ("arrays.npz", reference.npz_sha256),
        ):
            content = (directory / name).read_bytes()
            if sha256(content).hexdigest() != expected:
                raise ValueError(f"FireExchange SHA-256 mismatch for {name}")
            (Path(scratch) / name).write_bytes(content)
        return MemberField.read(scratch)


def _verify_member(field, ref, start, end):
    length_m = validate_real(ref.length_m, "length_m")
    start_s_m = validate_real(ref.start_s_m, "start_s_m")
    end_s_m = validate_real(ref.end_s_m, "end_s_m")
    if (field.member_id, field.section_id) != (ref.member_id, ref.section_id):
        raise ValueError("FireExchange member or section ID mismatch")
    if abs(field.length_m - length_m) > 1e-12 or not 0 <= start_s_m < end_s_m <= field.length_m:
        raise ValueError("FireExchange member length or element range mismatch")
    if (field.station_ids, field.source_sha256, field.mesh_sha256) != (
        ref.station_ids,
        ref.source_sha256,
        ref.mesh_sha256,
    ):
        raise ValueError("FireExchange station or source identity mismatch")
    if type(field.frame) is not type(ref.frame) or field.frame.metadata() != ref.frame.metadata():
        raise ValueError("FireExchange member frame mismatch")
    if field.excluded_area_m2 != 0:
        raise ValueError("excluded area requires a separately supported structural model")
    frame = field.frame
    if not np.allclose(frame.basis[2], [0, 0, 1], rtol=0, atol=1e-12):
        raise ValueError("expected a planar frame with positive global Z")
    endpoints = frame.origin_m + np.array([[start_s_m], [end_s_m]]) * frame.basis[0]
    structural = np.column_stack(([start, end], [0.0, 0.0]))
    if not np.allclose(endpoints, structural, rtol=0, atol=1e-12):
        raise ValueError("structural connectivity or orientation differs from member frame")
    return start_s_m, end_s_m


def _fiber_indices(field, ref, section):
    layout = section.layout
    ids = tuple(map(int, layout.source_fiber_id))
    source = field.arrays
    lookup = {int(fiber_id): i for i, fiber_id in enumerate(source["fiber_id"])}
    if set(lookup) != set(ids):
        raise ValueError("structural and FireExchange fiber ID sets differ")
    indices = np.array([lookup[fiber_id] for fiber_id in ids], dtype=np.int64)
    source_ids = tuple(validate_integer(i, "source_element_id") for i in ref.source_element_ids)
    if source_ids != tuple(map(int, source["source_element_id"][indices])):
        raise ValueError("FireExchange source element IDs differ")
    keys = tuple((validate_integer(i, "material_id"), role) for i, role in ref.material_keys)
    if len(keys) != len(section.materials) or len(set(keys)) != len(keys):
        raise ValueError("one distinct source material key is required per structural material")
    expected = tuple(keys[i] for i in layout.material_index)
    actual = tuple(
        zip(source["material_id"][indices], source["material_role"][indices], strict=True)
    )
    if actual != expected:
        raise ValueError("FireExchange material IDs or roles differ")
    if not np.allclose(
        source["centroid_yz_m"][indices], layout.centroid_loc_yz_m, rtol=0, atol=1e-12
    ):
        raise ValueError("FireExchange local yz fiber centroids differ")
    if not np.allclose(source["area_m2"][indices], layout.area_m2, rtol=0, atol=1e-15):
        raise ValueError("FireExchange fiber areas differ")
    return ids, indices


class ThermalBinding:
    """Produce absolute Celsius in element, Gauss-station and layout-fiber order."""

    def __init__(self, analysis: NonlinearAnalysis, fields: Mapping[str, FieldRef]) -> None:
        self._analysis = analysis
        domain = analysis.domain
        members = analysis.committed.members
        if set(fields) != set(members):
            raise ValueError("expected a field reference for every structural element")
        loaded, receipts = {}, {}
        for group in domain.groups:
            for name, (first, second) in zip(group.element_ids, group.connectivity, strict=True):
                member = members[name]
                reference = fields[name]
                if type(reference) is not FieldRef:
                    raise ValueError("expected a FieldRef for each structural element")
                field = _read_field(reference)
                start, end = _verify_member(
                    field,
                    reference,
                    domain.coordinates_glb_m[first],
                    domain.coordinates_glb_m[second],
                )
                ids, indices = _fiber_indices(field, reference, member.section)
                positions = tuple(
                    float(start + (end - start) * ratio)
                    for ratio, _ in _stations(len(member.committed))
                )
                positions_grid = tuple(map(float, field.arrays["s_m"]))
                if field.mode == "stations" and not (
                    positions_grid[0] <= positions[0] <= positions[-1] <= positions_grid[-1]
                ):
                    raise ValueError("structural station outside the FireExchange station grid")
                loaded[name] = (field, positions, _immutable_array(indices, np.int64))
                arrays = field.arrays
                receipts[name] = FieldReceipt(
                    field.member_id,
                    field.section_id,
                    field.mode,
                    field.length_m,
                    reference.manifest_sha256,
                    reference.npz_sha256,
                    field.source_sha256,
                    field.mesh_sha256,
                    field.station_ids,
                    positions_grid,
                    positions,
                    tuple(map(float, arrays["time_s"])),
                    tuple(map(str, ids)),
                    tuple(map(str, arrays["source_element_id"][indices])),
                    tuple(map(int, indices)),
                    tuple((str(mid), str(role)) for mid, role in reference.material_keys),
                    tuple(map(float, field.frame.origin_m)),
                    tuple(tuple(map(float, row)) for row in field.frame.basis),
                )
        self._loaded = MappingProxyType(loaded)
        self._receipts = MappingProxyType(receipts)

    @property
    def analysis(self) -> NonlinearAnalysis:
        return self._analysis

    @property
    def receipts(self) -> Mapping[str, FieldReceipt]:
        return self._receipts

    def at(self, time_s: float) -> Mapping[str, np.ndarray]:
        """Sample FireExchange without spatial remapping across fiber IDs."""
        time_s = validate_real(time_s, "time_s")
        return MappingProxyType(
            {
                name: _immutable_array(
                    np.stack([field.at(s_m, time_s)[indices] for s_m in positions]), np.float64
                )
                for name, (field, positions, indices) in self._loaded.items()
            }
        )

    def verify_state(self, state: NonlinearState) -> None:
        """Verify the accepted absolute temperature against the bound fields."""
        for name, expected in self.at(state.time_s).items():
            if not np.allclose(state.members[name].temperature_C, expected, rtol=0, atol=1e-10):
                raise ValueError(f"accepted member temperature differs from bound field: {name!r}")

    def heating_targets(self, time_s: float) -> tuple[PathTarget, ...]:
        """Split a heating path at every source time knot before K0 interpolation."""
        state = self.analysis.committed
        time_s = validate_real(time_s, "time_s")
        if time_s <= state.time_s:
            raise ValueError("heating target must advance the committed time")
        self.verify_state(state)
        knots = {
            t
            for ref in self.receipts.values()
            for t in ref.time_grid_s
            if state.time_s < t < time_s
        }
        return tuple(
            PathTarget("heating", cursor, state.load_factor, self.at(cursor))
            for cursor in (*sorted(knots), time_s)
        )
