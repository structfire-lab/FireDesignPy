"""File archive for an FD86 projected thermal review."""

import io
import zlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, ZipInfo

import numpy as np

from fireexchange.accepted_journal import _json
from fireexchange.canonical import parse_json_object
from fireexchange.publication import publish_bytes

from ..thermal_transfer.member_temperature import SpanExposure, _ordered, _real
from ..structural_fire.preheat import _digest

SCHEMA = "firedesign.projected-thermal-review/0.1"
MAX_BYTES = 64 * 1024**2
MANIFEST = "manifest.json"
TEMPERATURES = "temperature.f64le"


def _cap(value):
    if type(value) is not int or value <= 0:
        raise ValueError("positive archive byte limit required")


@dataclass(frozen=True, slots=True)
class ThermalReviewParent:
    model_sha256: str
    roster_sha256: str
    packet_sha256: str
    generation: int


def _parent(values):
    if is_dataclass(values) and not isinstance(values, type):
        values = asdict(values)
    elif isinstance(values, Mapping):
        values = dict(values)
    _fields(values, "model_sha256 roster_sha256 packet_sha256 generation")
    value = ThermalReviewParent(**values)
    if type(value.generation) is not int or value.generation < 1:
        raise ValueError("accepted ambient association required")
    for digest in (value.model_sha256, value.roster_sha256, value.packet_sha256):
        _digest(digest)
    return value


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("nonempty archive identifier required")
    return value


def _fields(value, keys):
    if type(value) is not dict or value.keys() != set(keys.split()):
        raise ValueError("unexpected archive record fields")


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(map(_freeze, value))
    return value


def _hex(data):
    return sha256(data).hexdigest()


@dataclass(frozen=True, slots=True, eq=False)
class ArchivedThermalStation:
    member_key: str
    metadata: Mapping
    temperature_C: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class ThermalReviewArchive:
    sha256: str
    ambient_parent: ThermalReviewParent
    run_id: str
    reference_node_sha256: str
    times_s: tuple[float, ...]
    initial_temperature_C: float
    manifest: Mapping
    stations: tuple[ArchivedThermalStation, ...]

    def ends_at(self, node_id: str) -> tuple[ArchivedThermalStation, ...]:
        limits = tuple(
            row
            for row in self.stations
            if row.metadata["node_id"] == node_id and row.metadata["end"] is not None
        )
        if not limits:
            raise KeyError(node_id)
        return limits


def _build(review, max_bytes):
    from ..thermal_transfer.projected_subframe import ProjectedSubframePrecheck

    if type(review) is not ProjectedSubframePrecheck:
        raise TypeError("projected subframe precheck required")
    widths, numbers, block_by_bytes, members = [], bytearray(), {}, []
    for member in review.members:
        if member.ambient_parent != review.ambient_parent or member.times_s != review.times_s:
            raise ValueError("mixed member associations or clocks")
        if not member.projections:
            raise ValueError("member has no projected section")
        layouts = [
            [
                dict(
                    fiber_id=f.fiber_id,
                    material_id=f.material_id,
                    centroid_yz_m=f.centroid_yz_m,
                    area_m2=f.area_m2,
                    vertices_yz_m=f.vertices_yz_m,
                )
                for f in projection.fibers
            ]
            for projection in member.projections
        ]
        if any(layout != layouts[0] for layout in layouts[1:]):
            raise ValueError("projected fiber geometry differs between donor meshes")
        stations = []
        for row in member.stations:
            data = np.asarray(row.temperatures_C, dtype="<f8")
            width = len(row.source_fiber_ids)
            if data.shape != (len(review.times_s), width):
                raise ValueError("incorrect station temperature shape")
            raw = data.tobytes()
            if raw not in block_by_bytes:
                if len(numbers) + len(raw) > max_bytes:
                    raise ValueError("temperature data exceeds archive byte limit")
                block_by_bytes[raw] = len(widths)
                widths.append(width)
                numbers.extend(raw)
            stations.append(
                dict(
                    element_id=row.element_id,
                    station_id=row.station_id,
                    section_revision=row.section_revision,
                    station_m=row.station_m,
                    node_id=row.node_id,
                    end=row.end,
                    span_m=(row.span.start_m, row.span.end_m),
                    exposure=asdict(row.span.exposure),
                    donors=[asdict(d) for d in row.donors],
                    fiber_ids=row.fiber_ids,
                    source_fiber_ids=row.source_fiber_ids,
                    block=block_by_bytes[raw],
                )
            )
        members.append(
            dict(
                member_key=member.member_key,
                member_revision=member.member_revision,
                mesh_revision=member.mesh_revision,
                fibers=layouts[0],
                stations=stations,
                projections=[
                    dict(
                        mesh_sha256=p.mesh_sha256,
                        frame_sha256=p.frame_sha256,
                        excluded_material_ids=p.excluded_material_ids,
                        excluded_area_m2=p.excluded_area_m2,
                    )
                    for p in member.projections
                ],
            )
        )
    return dict(
        schema=SCHEMA,
        run_id=review.run_id,
        reference_node_sha256=review.reference_node_sha256,
        ambient_parent=asdict(_parent(review.ambient_parent)),
        time_s=review.times_s,
        initial_temperature_C=review.initial_temperature_C,
        widths=widths,
        temperature_sha256=_hex(numbers),
        members=members,
    ), bytes(numbers)


def _temperature_blocks(document, raw, times):
    if _hex(raw) != document["temperature_sha256"]:
        raise ValueError("temperature member SHA256 mismatch")
    widths = document["widths"]
    if not widths or any(type(w) is not int or w < 1 for w in widths):
        raise ValueError("invalid temperature block widths")
    if len(raw) != len(times) * sum(widths) * 8:
        raise ValueError("temperature block size mismatch")
    data = np.frombuffer(raw, dtype="<f8")
    if not np.isfinite(data).all():
        raise ValueError("invalid stored temperatures")
    blocks = []
    i = 0
    for width in widths:
        size = len(times) * width
        blocks.append(data[i : i + size].reshape(len(times), width))
        i += size
    return blocks


def _member_geometry(member):
    _fields(member, "member_key member_revision mesh_revision fibers stations projections")
    _digest(member["member_revision"])
    _digest(member["mesh_revision"])
    fibers, meshes = set(), set()
    for row in member["fibers"]:
        _fields(row, "fiber_id material_id centroid_yz_m area_m2 vertices_yz_m")
        fid = row["fiber_id"]
        if type(fid) is not int or fid < 0 or fid in fibers:
            raise ValueError("invalid archive fiber ID roster")
        if (
            type(row["material_id"]) is not int
            or row["material_id"] < 0
            or _real(row["area_m2"]) <= 0
        ):
            raise ValueError("invalid archive fiber material or area")
        points = [row["centroid_yz_m"], *row["vertices_yz_m"]]
        if len(points) != 4 or any(len(yz) != 2 for yz in points):
            raise ValueError("invalid archive fiber geometry")
        for yz in points:
            tuple(map(_real, yz))
        fibers.add(fid)
    for row in member["projections"]:
        _fields(row, "mesh_sha256 frame_sha256 excluded_material_ids excluded_area_m2")
        _digest(row["mesh_sha256"])
        _digest(row["frame_sha256"])
        if row["mesh_sha256"] in meshes or _real(row["excluded_area_m2"]) < 0:
            raise ValueError("invalid archive projection roster")
        if any(type(i) is not int or i < 0 for i in row["excluded_material_ids"]):
            raise ValueError("invalid excluded material IDs")
        meshes.add(row["mesh_sha256"])
    if not fibers or not meshes or not member["stations"]:
        raise ValueError("empty archive member")
    return fibers, meshes


def _station_block(row, fibers, meshes, blocks):
    _fields(
        row,
        "element_id station_id section_revision station_m node_id end span_m "
        "exposure donors fiber_ids source_fiber_ids block",
    )
    _digest(row["element_id"])
    _text(row["station_id"])
    _text(row["section_revision"])
    a, b = map(_real, row["span_m"])
    s = _real(row["station_m"])
    if not 0 <= a < b or not a <= s <= b:
        raise ValueError("station outside recorded span")
    end, node = row["end"], row["node_id"]
    if end not in (None, "i", "j") or (end is None) != (node is None):
        raise ValueError("invalid station limit")
    if node is not None:
        _digest(node)
    _fields(row["exposure"], "exposure_id compartment_id exposed")
    SpanExposure(**row["exposure"])
    weights = []
    for d in row["donors"]:
        _fields(d, "station_id station_m archive_sha256 mesh_sha256 weight")
        _text(d["station_id"])
        _digest(d["archive_sha256"])
        weight = _real(d["weight"])
        if _real(d["station_m"]) < 0 or d["mesh_sha256"] not in meshes or not 0 <= weight <= 1:
            raise ValueError("invalid archived donor")
        weights.append(weight)
    if len(weights) not in (1, 2) or sum(weights) != 1:
        raise ValueError("invalid archived donor weights")
    ids, source = row["fiber_ids"], row["source_fiber_ids"]
    if (
        len(ids) != len(fibers)
        or len(set(map(_text, ids))) != len(ids)
        or len(source) != len(fibers)
        or any(type(i) is not int for i in source)
        or set(source) != fibers
    ):
        raise ValueError("invalid station fiber order")
    index = row["block"]
    if type(index) is not int or not 0 <= index < len(blocks) or blocks[index].shape[1] != len(ids):
        raise ValueError("invalid station temperature block")
    return index


def _view(manifest, raw, pin, expected_parent):
    document = parse_json_object(manifest)
    _fields(
        document,
        "schema run_id reference_node_sha256 ambient_parent time_s "
        "initial_temperature_C widths temperature_sha256 members",
    )
    if document["schema"] != SCHEMA or _json(document) != manifest:
        raise ValueError("noncanonical or unsupported archive manifest")
    parent = _parent(document["ambient_parent"])
    if parent != expected_parent:
        raise ValueError("ambient parent association mismatch")
    _digest(document["reference_node_sha256"])
    run_id = _text(document["run_id"])
    times = _ordered(document["time_s"])
    initial = _real(document["initial_temperature_C"])
    if times[0] != 0 or initial < -273.15:
        raise ValueError("invalid archived ignition datum")
    blocks = _temperature_blocks(document, raw, times)
    rows, visited, stations, used = [], set(), set(), set()
    for member in document["members"]:
        fibers, meshes = _member_geometry(member)
        name = _text(member["member_key"])
        if name in visited:
            raise ValueError("duplicate archive member")
        visited.add(name)
        for row in member["stations"]:
            index = _station_block(row, fibers, meshes, blocks)
            key = (name, row["element_id"], row["station_id"])
            if key in stations:
                raise ValueError("duplicate archive station")
            stations.add(key)
            used.add(index)
            rows.append(ArchivedThermalStation(name, _freeze(row), blocks[index]))
    if not rows or used != set(range(len(blocks))):
        raise ValueError("empty archive or unused temperature block")
    return ThermalReviewArchive(
        pin,
        parent,
        run_id,
        document["reference_node_sha256"],
        times,
        initial,
        _freeze(document),
        tuple(rows),
    )


def write_thermal_review_archive(path, review, *, max_bytes=MAX_BYTES) -> str:
    """Publish an exclusive archive and return its SHA-256 for independent retention."""
    _cap(max_bytes)
    document, raw = _build(review, max_bytes)
    manifest = _json(document)
    if len(manifest) + len(raw) > max_bytes:
        raise ValueError("thermal review exceeds archive byte limit")
    output = io.BytesIO()
    with ZipFile(output, "w") as bundle:
        for name, content in ((MANIFEST, manifest), (TEMPERATURES, raw)):
            info = ZipInfo(name)
            bundle.writestr(info, content, compress_type=ZIP_DEFLATED, compresslevel=6)
    payload = output.getvalue()
    _view(manifest, raw, _hex(payload), _parent(review.ambient_parent))
    return publish_bytes(path, payload, max_bytes)


def read_thermal_review_archive(path, *, expected_sha256, expected_parent, max_bytes=MAX_BYTES):
    """Read an independently pinned review archive as detached, immutable values."""
    _cap(max_bytes)
    _digest(expected_sha256)
    parent = _parent(expected_parent)
    with Path(path).open("rb") as stream:
        payload = stream.read(max_bytes + 1)
    if len(payload) > max_bytes or _hex(payload) != expected_sha256:
        raise ValueError("thermal review archive SHA256 mismatch or size limit exceeded")
    try:
        with ZipFile(io.BytesIO(payload)) as bundle:
            entries = bundle.infolist()
            if (
                len(entries) != 2
                or {i.filename for i in entries} != {MANIFEST, TEMPERATURES}
                or any(i.compress_type not in (ZIP_DEFLATED, ZIP_STORED) for i in entries)
                or sum(i.file_size for i in entries) > max_bytes
            ):
                raise ValueError("invalid thermal review archive layout or size")
            manifest, raw = (bundle.read(name) for name in (MANIFEST, TEMPERATURES))
    except (BadZipFile, RuntimeError, NotImplementedError, zlib.error) as exc:
        raise ValueError("unable to read thermal review archive") from exc
    return _view(manifest, raw, expected_sha256, parent)
