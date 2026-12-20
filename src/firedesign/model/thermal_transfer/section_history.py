"""Publish a complete FireThermalPy section history for the nodal projection reader.

Optional source integration. The section session owns geometry, time and acceptance.
Exposure placement and the target fiber partition remain independent model inputs.
"""

import io
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from fireexchange import MemberFrame
from fireexchange.publication import publish_bytes

from ..results.section_archive import NodalSectionArchive, _read_source
from ..thermal_transfer.member_temperature import _ordered, _real
from ..thermal_transfer.tri3_temperature import _mesh, prepare_tri3_projection


@dataclass(frozen=True, slots=True)
class SectionStep:
    time_s: float
    residual_inf_W_m: float
    energy_relative: float
    heat_J_m: float
    storage_J_m: float
    storage_status: str


@dataclass(frozen=True, slots=True)
class SectionHistory:
    """The ignition field is at zero. Each following row has one accepted ledger entry."""

    archive: NodalSectionArchive
    mesh_sha256: str
    steps: tuple[SectionStep, ...]

    @property
    def times_s(self) -> tuple[float, ...]:
        return (0.0, *(step.time_s for step in self.steps))


def publish_section_history(
    path: Path,
    *,
    station_id: str,
    station_m: float,
    times_s,
    mesh,
    materials,
    external,
    surfaces,
    contacts=(),
    initial_C: float = 20.0,
) -> SectionHistory:
    """Run a fresh section from ignition. Publish once without replacing an archive.

    Requires FireThermalPy with cavity-geometry. Every requested interval is one
    thermal step. Other sampling or subdivision must happen before this request.
    """
    from firethermalpy.section.workflow import (
        accepted_frames,
        prepare_section,
        start_session,
    )

    times = _ordered(times_s)
    if len(times) < 2 or times[0] != 0:
        raise ValueError("expected ignition and at least one positive time")
    if not isinstance(station_id, str) or not station_id.strip() or _real(station_m) < 0:
        raise ValueError("invalid station identity or coordinate")
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    initial = _real(initial_C)
    review = prepare_section(
        mesh, materials, external=external, surfaces=surfaces, contacts=contacts, end_s=times[-1]
    )
    # Use the reviewed mesh even if the caller subsequently reuses its input arrays.
    source = review._mesh
    nodes, cells, tags, mesh_sha = _mesh(
        source.node_loc_xy_m, source.tri_nodes, source.tri_material_id
    )
    session = start_session(review, np.full(len(nodes), initial))
    fields = np.empty((len(times), len(nodes)))
    fields[0] = review.expand(session.temperature_C)
    steps = []
    frames = accepted_frames(session, np.diff(times))
    for row, (time, frame) in enumerate(zip(times[1:], frames, strict=True), 1):
        record = frame.record
        if session.time_s != time or record["time_s"] != time:
            raise ValueError("accepted clock differs from requested time")
        if frame.temperature_C.shape != (len(nodes),) or not np.isfinite(frame.temperature_C).all():
            raise ValueError("invalid accepted nodal field")
        fields[row] = frame.temperature_C
        steps.append(
            SectionStep(
                time,
                record["residual_inf_W_m"],
                record["energy_relative"],
                record["heat_J_m"],
                record["storage_J_m"],
                record["storage_status"],
            )
        )
    review._check_geometry()
    output = io.BytesIO()
    np.savez(
        output,
        nodes_m=nodes,
        triangles=cells,
        material_id=tags,
        time_s=times,
        temperature_C=fields,
    )
    payload = output.getvalue()
    archive = NodalSectionArchive(station_id, station_m, path, sha256(payload).hexdigest())
    history = SectionHistory(archive, mesh_sha, tuple(steps))
    publish_bytes(path, payload, len(payload))
    return history


@dataclass(frozen=True, slots=True)
class SectionMoments:
    """Compare TRI3 and point-fiber temperature rises about the retained area centroid.

    Components follow the supplied member frame's y and z, before planar rotation.
    These are area integrals of temperature times distance, without material weighting.
    """

    time_s: float
    source_mean_rise_C: float
    fiber_mean_rise_C: float
    source_first_yz_C_m3: tuple[float, float]
    fiber_first_yz_C_m3: tuple[float, float]


def review_section_moments(
    archive: NodalSectionArchive,
    *,
    frame: MemberFrame,
    target_vertices_yz_m,
    target_fiber_id,
    target_material_id,
    excluded_material_ids=(),
) -> tuple[SectionMoments, ...]:
    """Diagnose transfer resolution without advancing either solver or changing any sample."""
    raw = _read_source(archive.path, archive.archive_sha256)
    mesh = {key: raw[key] for key in ("nodes_m", "triangles", "material_id")}
    frame = MemberFrame(**frame.metadata())
    projection = prepare_tri3_projection(
        **mesh,
        frame=frame,
        excluded_material_ids=excluded_material_ids,
        target_vertices_yz_m=target_vertices_yz_m,
        target_fiber_id=target_fiber_id,
        target_material_id=target_material_id,
    )
    history = projection.project(**raw)
    if history.time_s[0] != 0:
        raise ValueError("expected ignition frame")
    retained = ~np.isin(raw["material_id"], projection.excluded_material_ids)
    ids = raw["triangles"][retained]
    coords = frame.section(raw["nodes_m"])[ids]
    u, v = (coords[:, 1:] - coords[:, :1]).transpose(1, 0, 2)
    areas = abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / 2
    total = areas.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("invalid retained section area")
    center = areas @ coords.mean(axis=1) / total
    offsets = coords - center
    # Integral of the product of two linear TRI3 fields has weights
    # A/6 on diagonal terms and A/12 elsewhere. Assemble once for all times.
    weights = np.zeros((len(raw["nodes_m"]), 3))
    np.add.at(weights[:, 0], ids, areas[:, None] / 3)
    np.add.at(
        weights[:, 1:],
        ids,
        (offsets + offsets.sum(axis=1, keepdims=True)) * areas[:, None, None] / 12,
    )
    nodes = raw["temperature_C"].astype(float)
    source = (nodes - nodes[0]) @ weights
    cells = projection.fibers
    area = np.array([cell.area_m2 for cell in cells])
    positions = np.array([cell.centroid_yz_m for cell in cells]) - center
    fiber = (history.temperature_C - history.temperature_C[0]) @ np.column_stack(
        [area, area[:, None] * positions]
    )
    source[:, 0] /= total
    fiber[:, 0] /= total
    if not np.isfinite(source).all() or not np.isfinite(fiber).all():
        raise ValueError("invalid section moments")
    return tuple(
        SectionMoments(
            time, float(s[0]), float(f[0]), (float(s[1]), float(s[2])), (float(f[1]), float(f[2]))
        )
        for time, s, f in zip(history.time_s, source, fiber, strict=True)
    )
