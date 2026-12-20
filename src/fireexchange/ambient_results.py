"""Detached ambient research results; no material restart or execution authority."""

from dataclasses import dataclass
import json
import math
import re

from .canonical import ContractError, canonical_sha256, parse_json_object

EQUILIBRIUM = 'fireexchange.ambient-equilibrium/0.1'
ENERGY = 'fireexchange.ambient-energy/0.1'
SPATIAL_EQUILIBRIUM = 'fireexchange.spatial-equilibrium/0.1'
SPATIAL_RIGID_EQUILIBRIUM = 'fireexchange.spatial-rigid-equilibrium/0.1'
STATUS = 'RESEARCH_RESULT_NOT_EXECUTION_ADMISSION'


def _require(condition, message):
    if not condition:
        raise ContractError(message)


def _fields(obj, names):
    _require(type(obj) is dict and set(obj) == set(names.split()), 'result fields mismatch')


def _text(value):
    _require(type(value) is str and bool(value) and value.strip() == value
             and '\0' not in value, 'explicit result identity required')


def _sha(value):
    _require(type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None,
             'explicit result SHA-256 required')


def _number(value):
    _require(type(value) in (int, float) and math.isfinite(value), 'finite real required')


def _vector(values, n):
    _require(type(values) is list and len(values) == n, 'result vector shape mismatch')
    for value in values:
        _number(value)


def _indices(values, n):
    _require(type(values) is list and all(type(i) is int and 0 <= i < n for i in values)
             and len(values) == len(set(values)), 'invalid coordinate indices')


def _coordinate(row):
    _fields(row, 'node_id dof rate_owner owner_kind field_identity units conjugate')
    _text(row['node_id'])
    dof = row['dof']
    if dof == 'W':
        _text(row['rate_owner'])
        _text(row['field_identity'])
        _require(row['owner_kind'] in ('TWIST_RATE', 'INDEPENDENT_ALPHA'), 'invalid W owner')
        expected = ('bimoment' if row['owner_kind'] == 'TWIST_RATE' else 'alpha_end_action')
        units = ['1/m', 'N m^2']
    else:
        _require(dof in ('UX', 'UY', 'UZ', 'RX', 'RY', 'RZ'), 'invalid mechanical DOF')
        _require(all(row[k] is None for k in ('rate_owner', 'owner_kind', 'field_identity')),
                 'mechanical coordinate cannot own W')
        expected, units = (('force', ['m', 'N']) if dof.startswith('U') else
                           ('moment', ['rad', 'N m']))
    _require(row['units'] == units and row['conjugate'] == expected, 'coordinate unit mismatch')


def _source(rows):
    _require(type(rows) is list and bool(rows), 'source byte roster required')
    names = set()
    for row in rows:
        _fields(row, 'name sha256')
        _text(row['name'])
        _sha(row['sha256'])
        _require(row['name'] not in names, 'duplicate source name')
        names.add(row['name'])


def _common(body):
    _text(body['run_id'])
    _text(body['chart_id'])
    _require(type(body['generation']) is int and body['generation'] > 0,
             'positive accepted generation required')
    _number(body['factor'])
    _require(body['status'] == STATUS and body['high_temperature'] == 'LOCKED',
             'research-only result required')
    _source(body['source_revisions'])


def _equilibrium(body):
    _fields(body, 'schema status high_temperature run_id chart_id generation parent_chart_id '
            'factor source_revisions coordinates free_indices nodes warping members '
            'nodal_applied raw_net reduced_net direct_support_reactions constraint_edges '
            'reduced_work_scales energy_scale_J residual_metric normalized_residual evaluations')
    _common(body)
    if body['generation'] == 1:
        _require(body['parent_chart_id'] is None and body['factor'] == 0.,
                 'initial fixed-load result required')
    else:
        _text(body['parent_chart_id'])
    coords = body['coordinates']
    _require(type(coords) is list and bool(coords), 'coordinate roster required')
    identities = set()
    for c in coords:
        _coordinate(c)
        key = (c['node_id'], c['dof'], c['rate_owner'], c['owner_kind'], c['field_identity'])
        _require(key not in identities, 'duplicate coordinate')
        identities.add(key)
    n = len(coords)
    _indices(body['free_indices'], n)
    m = len(body['free_indices'])
    _require(m > 0, 'nonempty reduced coordinates required')
    for key in ('nodal_applied', 'raw_net'):
        _vector(body[key], n)
    for key in ('reduced_net', 'reduced_work_scales'):
        _vector(body[key], m)
    _number(body['energy_scale_J'])
    _require(body['energy_scale_J'] > 0 and min(body['reduced_work_scales']) > 0,
             'positive work scales required')
    _number(body['normalized_residual'])
    _require(body['residual_metric'] == 'CHART_SCALED_INFINITY'
             and 0 <= body['normalized_residual'] <= 1e-10
             and type(body['evaluations']) is int and body['evaluations'] > 0,
             'invalid residual or evaluation count')
    for key in ('nodes', 'warping', 'members', 'constraint_edges', 'direct_support_reactions'):
        _require(type(body[key]) is list, 'result roster must be a list')
    node_ids = set()
    for row in body['nodes']:
        _fields(row, 'node_id reference_position_m displacement_m rotation_rows')
        _text(row['node_id'])
        _require(row['node_id'] not in node_ids, 'duplicate node')
        node_ids.add(row['node_id'])
        _vector(row['reference_position_m'], 3)
        _vector(row['displacement_m'], 3)
        _require(type(row['rotation_rows']) is list and len(row['rotation_rows']) == 3,
                 'rotation shape mismatch')
        for r in row['rotation_rows']:
            _vector(r, 3)
    _require(node_ids == {c['node_id'] for c in coords}, 'node roster mismatch')
    warp_indices = []
    for row in body['warping']:
        _fields(row, 'index value_per_m')
        warp_indices.append(row['index'])
        _number(row['value_per_m'])
    _indices(warp_indices, n)
    _require(set(warp_indices) == {i for i, c in enumerate(coords) if c['dof'] == 'W'},
             'W value roster mismatch')
    member_ids = set()
    for row in body['members']:
        _fields(row, 'element_id section_revision nodes indices basis actions station_ids')
        _text(row['element_id'])
        _text(row['section_revision'])
        _require(row['element_id'] not in member_ids, 'duplicate member')
        member_ids.add(row['element_id'])
        _require(type(row['nodes']) is list and len(row['nodes']) == 2
                 and len(set(row['nodes'])) == 2 and set(row['nodes']) <= node_ids,
                 'member nodes mismatch')
        _indices(row['indices'], n)
        _require(len(row['indices']) in (12, 14) and row['basis'] in ('INTERNAL', 'NET'),
                 'member basis or shape mismatch')
        stride = len(row['indices']) // 2
        dofs = ['UX', 'UY', 'UZ', 'RX', 'RY', 'RZ'] + (['W'] if stride == 7 else [])
        for j, node in enumerate(row['nodes']):
            local = [coords[i] for i in row['indices'][j*stride:(j+1)*stride]]
            _require([c['dof'] for c in local] == dofs
                     and all(c['node_id'] == node for c in local), 'member coordinate mismatch')
        _vector(row['actions'], len(row['indices']))
        _require(type(row['station_ids']) is list and bool(row['station_ids']),
                 'station roster required')
        for sid in row['station_ids']:
            _text(sid)
        _require(len(set(row['station_ids'])) == len(row['station_ids']), 'duplicate station')
    _require(bool(member_ids), 'member roster required')
    # Mirror the ordered scatter of the producer. This is transport consistency,
    # not an independent constitutive calculation or support authority.
    raw = [-float(x) for x in body['nodal_applied']]
    for member in body['members']:
        for i, value in zip(member['indices'], member['actions'], strict=True):
            raw[i] += value
    _require(raw == body['raw_net'], 'member NET scatter mismatch')
    norm = max(abs(x*s/body['energy_scale_J'])
               for x, s in zip(body['reduced_net'], body['reduced_work_scales'], strict=True))
    _require(norm == body['normalized_residual'], 'reported equilibrium norm mismatch')
    linked = set()
    for row in body['constraint_edges']:
        _fields(row, 'master slave')
        _require(row['master'] in node_ids and row['slave'] in node_ids
                 and row['master'] != row['slave'], 'constraint node mismatch')
        linked.update((row['master'], row['slave']))
    support_indices = []
    for row in body['direct_support_reactions']:
        _fields(row, 'index value')
        i = row['index']
        _indices([i], n)
        _number(row['value'])
        _require(i not in body['free_indices'] and coords[i]['dof'] != 'W'
                 and coords[i]['node_id'] not in linked and row['value'] == body['raw_net'][i],
                 'direct support reaction mismatch')
        support_indices.append(i)
    _indices(support_indices, n)


def _energy(body):
    _fields(body, 'schema status high_temperature run_id chart_id generation factor '
            'source_revisions equilibrium_sha256 free_coordinates internal_energy_J '
            'external_work_J potential_J second_variation work_scaled_second_variation '
            'raw_work_scales eigen_admission derivative_kind')
    _common(body)
    _sha(body['equilibrium_sha256'])
    _require(body['eigen_admission'] == 'HOLD'
             and body['derivative_kind'] == 'CONSERVATIVE_CHART_SECOND_VARIATION',
             'energy admission or derivative kind mismatch')
    _require(type(body['raw_work_scales']) is list and bool(body['raw_work_scales']),
             'raw work scales required')
    _vector(body['raw_work_scales'], len(body['raw_work_scales']))
    _require(min(body['raw_work_scales']) > 0, 'positive raw work scales required')
    for key in ('internal_energy_J', 'external_work_J', 'potential_J'):
        _number(body[key])
    _require(body['potential_J'] == body['internal_energy_J'] - body['external_work_J'],
             'energy identity mismatch')
    _require(type(body['free_coordinates']) is list, 'energy coordinate roster required')
    m = len(body['free_coordinates'])
    _require(m > 0, 'nonempty energy coordinate roster required')
    for row in body['free_coordinates']:
        _coordinate(row)
    for key in ('second_variation', 'work_scaled_second_variation'):
        matrix = body[key]
        _require(type(matrix) is list and len(matrix) == m, 'energy matrix shape mismatch')
        for row in matrix:
            _vector(row, m)
        _require(all(matrix[i][j] == matrix[j][i] for i in range(m) for j in range(i)),
                 'energy matrix exact symmetry required')


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


@dataclass(frozen=True, slots=True, init=False)
class AmbientResultPacket:
    """Canonical detached result. An independent digest is not a state capability."""

    _bytes: bytes
    sha256: str

    @classmethod
    def from_body(cls, body):
        # Round-trip normalizes tuples, and ingress rejects duplicate keys/nonfinite values.
        value = parse_json_object(_json(body))
        schema = value.get('schema')
        if schema == EQUILIBRIUM:
            _equilibrium(value)
        elif schema == ENERGY:
            _energy(value)
        elif schema in (SPATIAL_EQUILIBRIUM, SPATIAL_RIGID_EQUILIBRIUM):
            from .spatial_results import validate_spatial_equilibrium

            validate_spatial_equilibrium(value)
        else:
            raise ContractError('unsupported ambient result schema')
        pin = canonical_sha256(schema, value)
        return cls._make(_json({'body': value, 'sha256': pin}), pin)

    @classmethod
    def _make(cls, data, pin):
        packet = object.__new__(cls)
        object.__setattr__(packet, '_bytes', data)
        object.__setattr__(packet, 'sha256', pin)
        return packet

    @classmethod
    def from_json(cls, data, *, expected_sha256):
        _sha(expected_sha256)
        envelope = parse_json_object(data)
        _fields(envelope, 'body sha256')
        body = envelope['body']
        _require(type(body) is dict and body.get('schema') in (
                     EQUILIBRIUM, ENERGY, SPATIAL_EQUILIBRIUM, SPATIAL_RIGID_EQUILIBRIUM),
                 'unsupported ambient result schema')
        _require(canonical_sha256(body['schema'], body) == envelope['sha256'] == expected_sha256,
                 'ambient result digest mismatch')
        packet = cls.from_body(body)
        _require(data == packet._bytes, 'noncanonical ambient result envelope')
        return packet

    def to_json(self):
        return self._bytes

    def body(self):
        return parse_json_object(self._bytes)['body']


def match_energy(equilibrium, energy):
    """Check detached packet binding; not independent physical energy verification."""
    _require(type(equilibrium) is AmbientResultPacket and type(energy) is AmbientResultPacket,
             'exact ambient packets required')
    eq = AmbientResultPacket.from_json(equilibrium.to_json(), expected_sha256=equilibrium.sha256)
    en = AmbientResultPacket.from_json(energy.to_json(), expected_sha256=energy.sha256)
    a, b = eq.body(), en.body()
    _require(a['schema'] == EQUILIBRIUM and b['schema'] == ENERGY
             and b['equilibrium_sha256'] == eq.sha256
             and all(a[k] == b[k] for k in ('run_id', 'chart_id', 'generation', 'factor'))
             and [a['coordinates'][i] for i in a['free_indices']] == b['free_coordinates']
             and len(a['coordinates']) == len(b['raw_work_scales']),
             'energy/equilibrium binding mismatch')

    scales = a['reduced_work_scales']
    for i, row in enumerate(b['second_variation']):
        for j, value in enumerate(row):
            expected = value*((scales[i]*scales[j])/a['energy_scale_J'])
            _require(expected == b['work_scaled_second_variation'][i][j],
                     'energy work scaling mismatch')
