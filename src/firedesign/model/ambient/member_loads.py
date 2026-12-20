"""Reference-length dead loads discretized as translational nodal forces.

Origin: integral of linear translational shape functions on a straight interval.
Not a consistent beam load or a follower-load formulation.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from math import fsum, isfinite
from numbers import Real

import numpy as np

from firestructpy.elements.fiber_corotational3d import AmbientFiberElement3D
from firestructpy.elements.frame3d_reference import ReferenceFrame3D
from firestructpy.elements.connections.released_fiber3d import ReleasedFiberElement3D

from .. import ModelGeometry
from ..ambient.adapter import AmbientModelInput
from ..geometry.member_mesh import build_member_mesh
from ..structural_fire.reference_adapter import MemberInput


def _real(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f'{name} must be a finite real number')
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f'{name} must be representable') from exc
    if not isfinite(result):
        raise ValueError(f'{name} must be finite')
    return result


def _triple(values, name):
    try:
        seq = tuple(values)
    except TypeError as exc:
        raise ValueError(f'{name} requires three components') from exc
    if len(seq) != 3:
        raise ValueError(f'{name} requires three components')
    return tuple(_real(v, name) for v in seq)


def _direction(value):
    if type(value) is not str or value not in ('global', 'reference_local'):
        raise ValueError('global or reference_local dead load required')


def _key(value):
    if type(value) is not str or not value:
        raise ValueError('explicit physical member key required')


@dataclass(frozen=True, slots=True)
class MemberPointLoad:
    member_key: str
    station_m: float
    force_N: tuple[float, float, float]
    direction: str = 'global'

    def __post_init__(self):
        _key(self.member_key)
        _direction(self.direction)
        s = _real(self.station_m, 'station_m')
        if s < 0.0:
            raise ValueError('station_m must be nonnegative')
        object.__setattr__(self, 'station_m', s)
        object.__setattr__(self, 'force_N', _triple(self.force_N, 'force_N'))


@dataclass(frozen=True, slots=True)
class UniformMemberLoad:
    member_key: str
    force_N_m: tuple[float, float, float]
    direction: str = 'global'

    def __post_init__(self):
        _key(self.member_key)
        _direction(self.direction)
        object.__setattr__(self, 'force_N_m', _triple(self.force_N_m, 'force_N_m'))


@dataclass(frozen=True, slots=True)
class MemberSelfWeight:
    member_key: str
    density_kg_m3: float
    acceleration_m_s2: tuple[float, float, float]

    def __post_init__(self):
        _key(self.member_key)
        rho = _real(self.density_kg_m3, 'density_kg_m3')
        if rho <= 0.0:
            raise ValueError('positive explicit density required')
        object.__setattr__(self, 'density_kg_m3', rho)
        object.__setattr__(
            self, 'acceleration_m_s2', _triple(self.acceleration_m_s2, 'acceleration_m_s2')
        )


def _typed(items, cls):
    if type(items) is not tuple or any(type(item) is not cls for item in items):
        raise ValueError(f'tuple of explicit {cls.__name__} objects required')
    return items


def include_point_load_stations(model, assignments, point_loads):
    """Return fresh assignments before assembly; existing stations are retained."""
    if type(model) is not ModelGeometry or not isinstance(assignments, Mapping):
        raise ValueError('explicit geometry and member assignments required')
    if set(assignments) != {m.key for m in model.members} or any(
        type(v) is not MemberInput for v in assignments.values()
    ):
        raise ValueError('assignments must match physical members')
    extras = {key: set() for key in assignments}
    meshes = {
        key: build_member_mesh(model, key, value.interior_stations_m)
        for key, value in assignments.items()
    }
    for item in _typed(point_loads, MemberPointLoad):
        if item.member_key not in meshes:
            raise ValueError('unknown load member')
        length = meshes[item.member_key].length_m
        if item.station_m > length:
            raise ValueError('point station outside member')
        if 0.0 < item.station_m < length:
            extras[item.member_key].add(item.station_m)
    result = {
        key: replace(
            value, interior_stations_m=tuple(sorted(set(value.interior_stations_m) | extras[key]))
        )
        for key, value in assignments.items()
    }
    for key, value in result.items():
        build_member_mesh(model, key, value.interior_stations_m)
    return result


@dataclass(frozen=True, slots=True, eq=False)
class MemberLoadCase:
    """Immutable translational forces bound to one exact prepared model owner."""

    _owner: AmbientModelInput = field(repr=False)
    _forces: bytes = field(repr=False)

    def __post_init__(self):
        if (
            type(self._owner) is not AmbientModelInput
            or type(self._forces) is not bytes
            or len(self._forces) != 48 * len(self._owner.reference.node_ids)
        ):
            raise ValueError('invalid immutable load vector')
        values = np.frombuffer(self._forces, dtype=np.float64).reshape(-1, 6)
        if not np.isfinite(values).all() or np.any(values[:, 3:]):
            raise ValueError('finite translational dead forces required')

    def vector_for(self, data, factor=1.0):
        if data is not self._owner:
            raise ValueError('load case requires the original prepared model')
        with np.errstate(over='ignore', invalid='ignore'):
            result = np.frombuffer(self._forces, dtype=np.float64) * _real(factor, 'factor')
        if not np.isfinite(result).all():
            raise ValueError('scaled forces exceed float64 range')
        return result


def _global(components, direction, basis):
    v = np.asarray(components, dtype=np.float64)
    with np.errstate(over='ignore', invalid='ignore'):
        return v if direction == 'global' else basis.T @ v


def _area_m2(data, index):
    element = data.members[index].element
    if type(element) is ReleasedFiberElement3D:
        element = element.element
    if type(element) is not AmbientFiberElement3D:
        raise ValueError('unsupported member element')
    # The existing element owns independent sections of the same immutable layout.
    return fsum(element._stations[0].layout.area_m2)


def prepare_member_load_case(
    data, *, point_loads=(), uniform_loads=(), self_weights=(), nodal_forces_N=None
):
    """Compile full-member uniform loads and exact point loads on a fixed mesh.

    No nodal moments or continuous element load are introduced. Lengths and
    local directions are taken from the reference geometry, never the trial pose.
    """
    if type(data) is not AmbientModelInput:
        raise ValueError('prepared ambient model required')
    reference = data.reference
    rows = {m.key: [] for m in data.model.members}
    key_by_id = {data.model.member_id(key): key for key in rows}
    for index, (origin, member, frame) in enumerate(
        zip(reference.element_origins, reference.members, reference.frames, strict=True)
    ):
        rows[key_by_id[origin.member_id]].append((index, origin, member, frame))
    # A physical member has one reference direction, independent of mesh subdivision.
    bases = {}
    for key, intervals in rows.items():
        first, last = intervals[0][3], intervals[-1][3]
        bases[key] = ReferenceFrame3D.from_endpoints(first.origin_m, last.end_m, first.vecxz).basis
    nodal = data.dead_loads({} if nodal_forces_N is None else nodal_forces_N)
    terms = [[float(v)] for v in nodal]

    def member_rows(key):
        if key not in rows:
            raise ValueError(f'unknown load member {key!r}')
        return rows[key]

    def add(index, force):
        if not np.isfinite(force).all():
            raise ValueError('member force exceeds float64 range')
        for axis, value in enumerate(force):
            terms[6 * index + axis].append(float(value))

    for item in _typed(point_loads, MemberPointLoad):
        intervals = member_rows(item.member_key)
        stations = {origin.s_start_m: member.i for _, origin, member, _ in intervals}
        stations[intervals[-1][1].s_end_m] = intervals[-1][2].j
        if item.station_m not in stations:
            raise ValueError('point load requires an exact mesh station; prepare mesh first')
        add(stations[item.station_m], _global(item.force_N, item.direction, bases[item.member_key]))

    for item in _typed(uniform_loads, UniformMemberLoad):
        intervals = member_rows(item.member_key)
        force_N_m = _global(item.force_N_m, item.direction, bases[item.member_key])
        for _, origin, member, _ in intervals:
            with np.errstate(over='ignore', invalid='ignore'):
                force = force_N_m * ((origin.s_end_m - origin.s_start_m) / 2.0)
            add(member.i, force)
            add(member.j, force)

    weighted = set()
    for item in _typed(self_weights, MemberSelfWeight):
        if item.member_key in weighted:
            raise ValueError('duplicate member self weight')
        weighted.add(item.member_key)
        for index, origin, member, _ in member_rows(item.member_key):
            with np.errstate(over='ignore', invalid='ignore'):
                mass_kg = (
                    _area_m2(data, index)
                    * item.density_kg_m3
                    * ((origin.s_end_m - origin.s_start_m) / 2.0)
                )
                force = mass_kg * np.asarray(item.acceleration_m_s2)
            add(member.i, force)
            add(member.j, force)
    try:
        result = np.asarray([fsum(values) for values in terms], dtype=np.float64)
    except OverflowError as exc:
        raise ValueError('summed member forces exceed float64 range') from exc
    if not np.isfinite(result).all():
        raise ValueError('nonfinite summed forces')
    return MemberLoadCase(data, result.tobytes())
