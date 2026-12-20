"""Review a declared thermal history against the current ambient subframe."""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

from fireexchange import MemberFrame

from ..ambient import Association
from ..ambient.mesh import AmbientMemberRun
from ..thermal_transfer.member_temperature import ThermalSpan, _ordered, _real
from ..thermal_transfer.subframe_temperature import (
    ElementSampling,
    MemberHeating,
    SubframeTemperatures,
    TemperatureSample,
    review_subframe_temperatures,
)


@dataclass(frozen=True, slots=True)
class MemberThermalInput:
    """Assign one archived temperature model to the actual member of a run."""

    member_key: str
    frame: MemberFrame
    spans: tuple[ThermalSpan, ...]
    archives: Mapping[str, Path]
    material_index_by_section: Mapping[str, Mapping[int, int]]


@dataclass(frozen=True, slots=True)
class CheckedStationTemperature:
    sample: TemperatureSample
    section_revision: str
    station_index: int
    fiber_ids: tuple[str, ...]
    source_fiber_ids: tuple[int, ...]
    material_indices: tuple[int, ...]
    temperatures_C: tuple[tuple[float, ...], ...]  # times, then structural fiber order


@dataclass(frozen=True, slots=True)
class SubframeThermalPrecheck:
    run_id: str
    ambient_parent: Association
    initial_temperature_C: float
    thermal: SubframeTemperatures
    stations: tuple[CheckedStationTemperature, ...]


def _sections(spans, material_index_by_section):
    expected = {span.section_id for span in spans}
    tables = {key: dict(mapping) for key, mapping in material_index_by_section.items()}
    if set(tables) != expected:
        raise ValueError("one material map per thermal section required")
    for mapping in tables.values():
        if not mapping or any(
            isinstance(v, bool) or not isinstance(v, Integral) or v < 0
            for pair in mapping.items()
            for v in pair
        ):
            raise ValueError("nonnegative integer material IDs and indices required")
    return tables


def _sampling(segment, interval):
    stations = tuple((row.station_id, row.s_m) for row in segment.stations)
    if stations[0][1] != interval.s_start_m:
        stations = (("i-limit", interval.s_start_m), *stations)
    if stations[-1][1] != interval.s_end_m:
        stations = (*stations, ("j-limit", interval.s_end_m))
    return ElementSampling(segment.element_id, segment.reference_axes, stations)


def _checked_station(sample, section_revision, binding, material_map):
    history = sample.history
    layout = history.layout
    ids = tuple(binding["source_fiber_id"])
    target_materials = tuple(binding["material_index"])
    temperatures = sample.ordered_temperatures_c(
        source_fiber_id=ids,
        centroid_loc_yz_m=binding["centroid_loc_yz_m"],
        area_m2=binding["area_m2"],
    )
    donor = dict(zip(layout.fiber_ids, layout.material_ids, strict=True))
    if set(donor.values()) != set(material_map):
        raise ValueError("thermal material IDs disagree with declared section map")
    if tuple(material_map[donor[i]] for i in ids) != target_materials:
        raise ValueError("thermal materials disagree with the accepted station roster")
    return CheckedStationTemperature(
        sample,
        section_revision,
        binding["station_index"],
        tuple(binding["fiber_id"]),
        ids,
        target_materials,
        temperatures,
    )


def precheck_subframe_temperatures(
    run: AmbientMemberRun,
    point,
    inputs,
    *,
    expected_parent: Association,
    times_s,
    initial_temperature_C,
) -> SubframeThermalPrecheck:
    """Read current station owners and check archive coverage and fiber alignment."""
    if type(run) is not AmbientMemberRun or type(expected_parent) is not Association:
        raise TypeError("ambient member run and pinned parent association required")
    times = _ordered(times_s)
    initial = _real(initial_temperature_C)
    if times[0] != 0 or initial < -273.15:
        raise ValueError("valid initial temperature and a requested ignition frame required")

    specs = {}
    for spec in inputs:
        if type(spec) is not MemberThermalInput or spec.member_key in specs:
            raise ValueError("one thermal input per member required")
        specs[spec.member_key] = spec
    if set(specs) != set(run.mesh.meshes):
        raise ValueError("thermal inputs must cover exactly the run members")

    session = run.session
    with session._lock:
        snapshot = run.capture(point)
        if snapshot.association != expected_parent:
            raise ValueError("ambient parent association mismatch")
        bindings = {}
        for member in snapshot.members:
            for segment in member.segments:
                for site in segment.stations:
                    binding = session.station(point, segment.element_id, site.index)
                    if (
                        binding["station_id"] != site.station_id
                        or binding["element_id"] != segment.element_id
                        or binding["generation"] != snapshot.association.generation
                    ):
                        raise ValueError("accepted station identity mismatch")
                    key = (segment.element_id, site.station_id)
                    bindings[key] = segment.section_revision, binding

    plans = []
    material_maps = {}
    for member in snapshot.members:
        key = member.key
        spec = specs[key]
        mesh = run.mesh.meshes[key]
        spans = tuple(spec.spans)
        frame = MemberFrame(**spec.frame.metadata())
        sampling = tuple(
            _sampling(segment, interval)
            for segment, interval in zip(member.segments, mesh.elements, strict=True)
        )
        plans.append(MemberHeating(key, mesh, frame, spans, dict(spec.archives), sampling))
        material_maps[key] = _sections(spans, spec.material_index_by_section)

    review = review_subframe_temperatures(run.mesh.logical, plans, times_s=times)
    checked = []
    for member in review.members:
        if any(
            (start.first_s, start.minimum_C, start.maximum_C) != (0, initial, initial)
            for start in member.field.archive_starts
        ):
            raise ValueError("archive ignition frame disagrees with declared ambient temperature")
        for sample in member.samples:
            history = sample.history
            owner = bindings.pop((history.element_id, sample.station_id), None)
            if owner is not None:
                checked.append(
                    _checked_station(
                        sample, *owner, material_maps[member.member_key][history.span.section_id]
                    )
                )
    if bindings:
        raise ValueError("thermal review omitted accepted stations")
    # Archive I/O can outlast the ambient step. Recheck before returning the view.
    if run.capture(point).association != snapshot.association:
        raise ValueError("ambient parent changed during thermal review")
    return SubframeThermalPrecheck(
        run.run_id, snapshot.association, initial, review, tuple(checked)
    )
