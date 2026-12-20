"""Read-only thermal fields at ordered reference stations of a straight-member frame."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isclose
from numbers import Integral
from pathlib import Path

from fireexchange import MemberFrame

from .. import ModelGeometry
from ..geometry.member_mesh import MemberMesh
from ..thermal_transfer.member_temperature import (
    MemberTemperatureReview,
    StationHistory,
    ThermalSpan,
    _ordered,
    _real,
    review_member_temperatures,
)


@dataclass(frozen=True, slots=True)
class ElementSampling:
    """Independent structural reference axes and ordered (ID, member distance) pairs."""

    element_id: str
    reference_axes: tuple
    stations: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class MemberHeating:
    """Inputs for one logical member. Section archive names are member-local."""

    member_key: str
    mesh: MemberMesh
    frame: MemberFrame
    spans: tuple[ThermalSpan, ...]
    archives: Mapping[str, Path]
    sampling: tuple[ElementSampling, ...]


@dataclass(frozen=True, slots=True)
class TemperatureSample:
    member_key: str
    station_id: str
    history: StationHistory
    node_id: str | None
    end: str | None

    def ordered_temperatures_c(
        self,
        *,
        source_fiber_id: Iterable[int],
        centroid_loc_yz_m: Iterable[Iterable[float]],
        area_m2: Iterable[float],
    ) -> tuple[tuple[float, ...], ...]:
        """Reorder matching cells only. The caller owns the target section and material map."""
        target = tuple(source_fiber_id)
        source = self.history.layout
        lookup = {key: i for i, key in enumerate(source.fiber_ids)}
        if (
            any(isinstance(key, bool) or not isinstance(key, Integral) for key in target)
            or len(target) != len(lookup)
            or set(target) != set(lookup)
        ):
            raise ValueError("expected a one-to-one source fiber roster")
        order = tuple(lookup[key] for key in target)
        for i, yz, area in zip(order, centroid_loc_yz_m, area_m2, strict=True):
            if tuple(map(_real, yz)) != source.centroid_yz_m[i] or _real(area) != source.area_m2[i]:
                raise ValueError("target fiber geometry disagrees with source")
        return tuple(tuple(row[i] for i in order) for row in self.history.temperature_C)


@dataclass(frozen=True, slots=True)
class HeatedMember:
    member_key: str
    field: MemberTemperatureReview
    samples: tuple[TemperatureSample, ...]
    origin_m: tuple
    basis: tuple
    xy_to_yz: tuple
    offset_yz_m: tuple

    def global_centroids_m(self, sample: TemperatureSample) -> tuple:
        """Project the archive's already placed local yz coordinates exactly once."""
        if not any(sample is item for item in self.samples):
            raise ValueError("sample does not belong to this member review")
        frame = MemberFrame(self.origin_m, self.basis, self.xy_to_yz, self.offset_yz_m)
        row = sample.history
        xyz = frame.global_points(row.station_m, row.layout.centroid_yz_m)
        return tuple(tuple(map(float, point)) for point in xyz)


@dataclass(frozen=True, slots=True)
class SubframeTemperatures:
    reference_node_digest: str
    times_s: tuple[float, ...]
    members: tuple[HeatedMember, ...]

    def ends_at(self, node_id: str) -> tuple[TemperatureSample, ...]:
        """Return every incident element limit, including both sides of a mesh cut."""
        limits = tuple(
            sample
            for member in self.members
            for sample in member.samples
            if sample.end is not None and sample.node_id == node_id
        )
        if not limits:
            raise KeyError(node_id)
        return limits


def _review(model, plan, times):
    frame = MemberFrame(**plan.frame.metadata())
    stations = {}
    labels = []
    for segment, element in zip(plan.sampling, plan.mesh.elements, strict=True):
        if segment.element_id != element.element_id:
            raise ValueError("expected sampling in mesh element order")
        axes = MemberFrame((0, 0, 0), segment.reference_axes, ((1, 0), (0, 1)), (0, 0))
        if not all(
            isclose(a, b, rel_tol=0, abs_tol=1e-12)
            for a, b in zip(axes.basis.flat, frame.basis.flat, strict=True)
        ):
            raise ValueError("section axes disagree with the reference element")
        points = tuple((key, _real(s)) for key, s in segment.stations)
        ids = tuple(key for key, _ in points)
        if any(type(k) is not str or not k.strip() for k in ids) or len(set(ids)) != len(ids):
            raise ValueError("distinct station IDs required within each element")
        if not points or points[0][1] != element.s_start_m or points[-1][1] != element.s_end_m:
            raise ValueError("both element end stations required")
        stations[element.element_id] = tuple(s for _, s in points)
        labels.append((ids[0], element.i_node_id, "i"))
        labels.extend((key, None, None) for key in ids[1:-1])
        labels.append((ids[-1], element.j_node_id, "j"))

    field = review_member_temperatures(
        model,
        plan.member_key,
        plan.mesh,
        frame=frame,
        spans=plan.spans,
        archives=dict(plan.archives),
        stations_by_element_m=stations,
        times_s=times,
    )
    samples = tuple(
        TemperatureSample(plan.member_key, key, history, node, end)
        for (key, node, end), history in zip(labels, field.histories, strict=True)
    )
    return HeatedMember(
        plan.member_key,
        field,
        samples,
        tuple(frame.origin_m),
        tuple(map(tuple, frame.basis)),
        tuple(map(tuple, frame.xy_to_yz)),
        tuple(frame.offset_yz_m),
    )


def review_subframe_temperatures(
    model: ModelGeometry, plans: Iterable[MemberHeating], *, times_s: Iterable[float]
) -> SubframeTemperatures:
    """Require one complete plan per member and exact stored times in every archive."""
    by_key = {}
    for plan in plans:
        if plan.member_key in by_key:
            raise ValueError("duplicate member heating plan")
        by_key[plan.member_key] = plan
    if not by_key or set(by_key) != {member.key for member in model.members}:
        raise ValueError("heating plans must cover exactly the model members")
    times = _ordered(times_s)
    members = tuple(_review(model, by_key[m.key], times) for m in model.members)
    return SubframeTemperatures(model.reference_node_digest, times, members)
