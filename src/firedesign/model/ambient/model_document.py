"""Strict ambient model input document; compilation creates fresh engine state.

Origin: M1 section, connection, and dead-load contracts. No new mechanics.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, fields
from hashlib import sha256
from math import fsum, isfinite
from pathlib import Path
from types import MappingProxyType

import numpy as np

from firestructpy.elements.connections.joint_spring3d import BilinearSpringLaw
from firestructpy.elements.connections.linear_spring3d import LinearSpring3D
from firestructpy.materials.steel_batch import SteelHistoryMaterial

from .. import Member, ModelGeometry, ReferenceNode
from ..ambient.adapter import AmbientModelInput, PhysicalNodeResult, prepare_ambient_model
from ..ambient.connections import EndReleaseInput, JointInput, RigidLinkInput
from ..geometry.h_section import HSectionGeometry, HSectionQuadrature
from ..ambient.member_loads import (
    MemberLoadCase,
    MemberPointLoad,
    MemberSelfWeight,
    UniformMemberLoad,
    include_point_load_stations,
    prepare_member_load_case,
)
from ..results.ambient_results import (
    ConnectionResultSnapshot,
    MemberResultSnapshot,
    capture_connection_results,
    capture_member_results,
)
from ..geometry.section_library import SectionDefinition, prepare_section_catalog
from ..geometry.tube_section import CircularTubeGeometry, RectangularTubeGeometry, TubeQuadrature
from ..structural_fire.reference_adapter import MemberInput

SCHEMA = 'firedesign.m1.ambient/1'


def _object(value, names):
    names = tuple(names)
    if type(value) is not dict or set(value) != set(names):
        raise ValueError(f'expected object fields {sorted(names)}')
    return value


def _named(value):
    if type(value) is not dict:
        raise ValueError('named object required')
    for key in value:
        _string(key)
    return sorted(value.items())


def _string(value):
    if type(value) is not str or not value or value.strip() != value or '\0' in value:
        raise ValueError('nonempty canonical string required')
    return value


def _number(value, *, positive=False):
    if type(value) not in (float, int):
        raise ValueError('JSON number required')
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError('number outside binary64 range') from exc
    if not isfinite(result) or (positive and result <= 0):
        raise ValueError('finite number in permitted range required')
    return result


def _array(value):
    if type(value) is not list:
        raise ValueError('JSON array required')
    return value


def _vector(value):
    if len(_array(value)) != 3:
        raise ValueError('three components required')
    return tuple(_number(x) for x in value)


def _lookup(mapping, key):
    if _string(key) not in mapping:
        raise ValueError(f'unknown reference: {key}')
    return mapping[key]


def _numbers_for(cls, value, *, integer=False):
    names = tuple(f.name for f in fields(cls))
    _object(value, names)
    if integer:
        if any(type(v) is not int for v in value.values()):
            raise ValueError('integer quadrature fields required')
        return cls(**value)
    return cls(**{k: _number(v) for k, v in value.items()})


def _unique_pairs(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError(f'duplicate JSON key: {k}')
        result[k] = v
    return result


def _reject_constant(value):
    raise ValueError(f'nonfinite JSON token: {value}')


@dataclass(frozen=True, slots=True)
class MaterialDefinition:
    parameter_set_id: str
    elastic_modulus_ref_Pa: float
    yield_strength_ref_Pa: float
    density_kg_m3: float
    source: str

    def __post_init__(self):
        _string(self.parameter_set_id)
        _string(self.source)
        for name in ('elastic_modulus_ref_Pa', 'yield_strength_ref_Pa', 'density_kg_m3'):
            object.__setattr__(self, name, _number(getattr(self, name), positive=True))

    def engine_material(self, key):
        return SteelHistoryMaterial(
            _string(key),
            self.parameter_set_id,
            self.yield_strength_ref_Pa,
            self.elastic_modulus_ref_Pa,
        )


@dataclass(frozen=True, slots=True)
class LoadStage:
    time_s: float
    factors: tuple[tuple[str, float], ...]
    force_scale_N: float
    length_scale_m: float


@dataclass(frozen=True, slots=True)
class StageSnapshot:
    stage: LoadStage
    scaled_residual: float
    physical: tuple[PhysicalNodeResult, ...]
    members: MemberResultSnapshot
    connections: ConnectionResultSnapshot


@dataclass(frozen=True, slots=True)
class CompiledModel:
    document_sha256: str
    materials: Mapping[str, MaterialDefinition]
    data: AmbientModelInput
    cases: Mapping[str, MemberLoadCase]
    stages: tuple[LoadStage, ...]

    def stage_vector(self, stage):
        if not any(stage is item for item in self.stages):
            raise ValueError('stage must belong to this compiled document')
        vectors = [self.cases[k].vector_for(self.data, factor) for k, factor in stage.factors]
        size = 6 * len(self.data.reference.node_ids)
        try:
            result = np.array([fsum(float(v[i]) for v in vectors) for i in range(size)])
        except OverflowError as exc:
            raise ValueError('combined load exceeds binary64 range') from exc
        if not np.isfinite(result).all():
            raise ValueError('nonfinite combined load')
        return result

    def run(self):
        """Yield each successful stage snapshot; engine failure stops iteration."""
        parent = self.data.analysis.committed
        if parent.generation != 0:
            raise ValueError("run requires a fresh compiled model")
        for stage in self.stages:
            if self.data.analysis.committed is not parent:
                raise ValueError("committed state changed outside stage sequence")
            step = self.data.analysis.advance(
                stage.time_s,
                self.stage_vector(stage),
                force_scale_N=stage.force_scale_N,
                length_scale_m=stage.length_scale_m,
            )
            parent = step.state
            yield StageSnapshot(
                stage,
                step.iterations[-1].scaled_residual,
                self.data.physical_results(step),
                capture_member_results(self.data, step),
                capture_connection_results(self.data, step),
            )


@dataclass(frozen=True, slots=True)
class ModelDocument:
    """Immutable canonical JSON bytes; compile validates all model references."""

    canonical_json: bytes

    def __post_init__(self):
        if type(self.canonical_json) is not bytes:
            raise ValueError('immutable UTF-8 bytes required')
        value = json.loads(
            self.canonical_json.decode('utf-8'),
            object_pairs_hook=_unique_pairs,
            parse_constant=_reject_constant,
        )
        if _canonical(value) != self.canonical_json:
            raise ValueError('use parse_model_document for canonical input')

    @property
    def sha256(self):
        return sha256(self.canonical_json).hexdigest()

    def compile(self):
        return _compile(json.loads(self.canonical_json), self.sha256)

    def write(self, path):
        """Write canonical bytes to a new file; never overwrite existing input."""
        with Path(path).open("xb") as stream:
            stream.write(self.canonical_json)


def _canonical(value):
    return (
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':')
        )
        + '\n'
    ).encode('utf-8')


def parse_model_document(text):
    """Parse UTF-8 JSON, rejecting duplicates and non-finite tokens before compilation."""
    if type(text) is bytes:
        text = text.decode('utf-8')
    if type(text) is not str:
        raise ValueError('JSON text or UTF-8 bytes required')
    value = json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    return ModelDocument(_canonical(value))


def read_model_document(path):
    """Read an input file; semantic validation occurs during compile()."""
    return parse_model_document(Path(path).read_bytes())


def _compile(value, digest):
    _object(
        value,
        (
            'schema',
            'units',
            'scope',
            'nodes',
            'members',
            'materials',
            'sections',
            'supports',
            'connections',
            'load_cases',
            'stages',
        ),
    )
    if value['schema'] != SCHEMA or value['units'] != 'SI':
        raise ValueError('unsupported schema or units')
    materials = {
        k: MaterialDefinition(**_object(v, (f.name for f in fields(MaterialDefinition))))
        for k, v in _named(value['materials'])
    }
    # The same parameter set identifier cannot silently refer to different parameters.
    sets = {}
    for mat in materials.values():
        pair = (mat.elastic_modulus_ref_Pa, mat.yield_strength_ref_Pa)
        if sets.setdefault(mat.parameter_set_id, pair) != pair:
            raise ValueError('conflicting material parameter set ID')
    steel = {k: v.engine_material(k) for k, v in materials.items()}
    definitions, section_material = {}, {}
    shape_types = {
        'H': (HSectionGeometry, HSectionQuadrature),
        'RHS': (RectangularTubeGeometry, TubeQuadrature),
        'CHS': (CircularTubeGeometry, TubeQuadrature),
    }
    for k, v in _named(value['sections']):
        _object(
            v,
            (
                'shape',
                'geometry',
                'quadrature',
                'material',
                'shear_modulus_Pa',
                'torsion_constant_m4',
                'integration_points',
            ),
        )
        geom, quad = _lookup(shape_types, v['shape'])
        material = _lookup(steel, v['material'])
        definitions[k] = SectionDefinition(
            _numbers_for(geom, v['geometry']),
            _numbers_for(quad, v['quadrature'], integer=True),
            material,
            _number(v['shear_modulus_Pa'], positive=True),
            _number(v['torsion_constant_m4'], positive=True),
            v['integration_points'],
        )
        section_material[k] = v['material']
    if set(steel) != set(section_material.values()):
        raise ValueError('materials must be used by declared sections')
    catalog = prepare_section_catalog(definitions)
    nodes = tuple(ReferenceNode(k, _vector(v)) for k, v in _named(value['nodes']))
    members, assignments = [], {}
    for k, v in _named(value['members']):
        _object(v, ('i', 'j', 'section', 'vecxz', 'interior_stations_m'))
        members.append(Member(k, _string(v['i']), _string(v['j'])))
        _lookup(definitions, v['section'])
        assignments[k] = MemberInput(
            v['section'],
            _vector(v['vecxz']),
            tuple(_number(x) for x in _array(v['interior_stations_m'])),
        )
    model = ModelGeometry(_string(value['scope']), nodes, tuple(members))
    supports = {k: tuple(_string(x) for x in _array(v)) for k, v in _named(value['supports'])}
    c = _object(value['connections'], ('rigid_links', 'release', 'joints'))
    links = {}
    for k, v in _named(c['rigid_links']):
        _object(v, ('master_key', 'slave_key', 'reference_offset_m'))
        links[k] = RigidLinkInput(
            _string(v['master_key']), _string(v['slave_key']), _vector(v['reference_offset_m'])
        )
    release = None
    if c['release'] is not None:
        v = _object(c['release'], ('member_key', 'force_scale_N', 'length_scale_m', 'end', 'axis'))
        release = EndReleaseInput(
            _string(v['member_key']),
            _number(v['force_scale_N'], positive=True),
            _number(v['length_scale_m'], positive=True),
            _string(v['end']),
            _string(v['axis']),
        )
    joints = {}
    for k, v in _named(c['joints']):
        _object(v, ('i_node_key', 'j_node_key', 'axis', 'stiffness', 'mode', 'active', 'bilinear'))
        spring = LinearSpring3D(
            _vector(v['axis']), _number(v['stiffness']), _string(v['mode']), v['active']
        )
        law = None if v['bilinear'] is None else _numbers_for(BilinearSpringLaw, v['bilinear'])
        joints[k] = JointInput(_string(v['i_node_key']), _string(v['j_node_key']), spring, law)
    specs, all_points = {}, []
    for k, v in _named(value['load_cases']):
        _object(v, ('nodal_forces_N', 'point_loads', 'uniform_loads', 'self_weights'))
        points, uniform, weights = [], [], []
        for p in _array(v['point_loads']):
            _object(p, ('member_key', 'station_m', 'force_N', 'direction'))
            points.append(
                MemberPointLoad(
                    _string(p['member_key']),
                    _number(p['station_m']),
                    _vector(p['force_N']),
                    _string(p['direction']),
                )
            )
        for p in _array(v['uniform_loads']):
            _object(p, ('member_key', 'force_N_m', 'direction'))
            uniform.append(
                UniformMemberLoad(
                    _string(p['member_key']), _vector(p['force_N_m']), _string(p['direction'])
                )
            )
        for p in _array(v['self_weights']):
            _object(p, ('member_key', 'acceleration_m_s2'))
            member = _lookup(assignments, p['member_key'])
            density = materials[section_material[member.section_key]].density_kg_m3
            weights.append(
                MemberSelfWeight(p['member_key'], density, _vector(p['acceleration_m_s2']))
            )
        specs[k] = dict(
            point_loads=tuple(points),
            uniform_loads=tuple(uniform),
            self_weights=tuple(weights),
            nodal_forces_N={n: _vector(f) for n, f in _named(v['nodal_forces_N'])},
        )
        all_points.extend(points)
    assignments = include_point_load_stations(model, assignments, tuple(all_points))
    data = prepare_ambient_model(
        model,
        assignments,
        catalog.reference,
        catalog.ambient,
        supports,
        rigid_links=links,
        release=release,
        joints=joints,
    )
    cases = {k: prepare_member_load_case(data, **v) for k, v in specs.items()}
    stages = []
    previous = 0.0
    for v in _array(value['stages']):
        _object(v, ('time_s', 'factors', 'force_scale_N', 'length_scale_m'))
        t = _number(v['time_s'], positive=True)
        if t <= previous:
            raise ValueError('strictly increasing positive stage times required')
        previous = t
        factors = []
        for k, f in _named(v['factors']):
            _lookup(cases, k)
            factors.append((k, _number(f)))
        stages.append(
            LoadStage(
                t,
                tuple(factors),
                _number(v['force_scale_N'], positive=True),
                _number(v['length_scale_m'], positive=True),
            )
        )
    if not stages:
        raise ValueError('at least one stage required')
    result = CompiledModel(
        digest, MappingProxyType(materials), data, MappingProxyType(cases), tuple(stages)
    )
    for stage in stages:
        result.stage_vector(stage)
    return result
