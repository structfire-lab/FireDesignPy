"""Research-only surface support transport, distinct from exposure/0.1.

The source archive, producer envelope, receiver roster and normalized payload
are independently pinned. No heat boundary law or geometry authentication.
"""
from fractions import Fraction
from hashlib import sha256
import json
import math
import re

from .canonical import ContractError, canonical_sha256, parse_json_object

SCHEMA = 'fireexchange.surface-support/0.1'
ZONE = 'research.fireaction-zone-face-support/0.1'
FLUX = 'research.fireaction-area-flux/0.1'
ROSTER = 'fireexchange.surface-support-roster/0.1'


def _require(condition, message):
    if not condition:
        raise ContractError(message)


def _real(value):
    return type(value) in (int, float) and math.isfinite(value)


def _digest(value):
    return type(value) is str and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def _rational(value):
    _require(type(value) is str and re.fullmatch(r'-?\d+/[1-9]\d*', value) is not None,
             'explicit rational required')
    return Fraction(value)


def read_support(producer_bytes, source_bytes, roster_bytes, *, expected_producer_sha256,
                 expected_source_sha256, trusted_roster_sha256):
    """Return a detached normalized envelope with exact sample and support semantics."""
    _require(all(_digest(p) for p in (expected_producer_sha256, expected_source_sha256,
                                      trusted_roster_sha256)), 'external pins required')
    _require(type(source_bytes) is bytes and sha256(source_bytes).hexdigest()
             == expected_source_sha256, 'source archive mismatch')
    env = parse_json_object(producer_bytes)
    _require(type(env.get('payload')) is dict, 'producer envelope required')
    p = env['payload']
    kind = p.get('schema')
    if kind == ZONE:
        key = 'candidate_sha256'
        digest = sha256(json.dumps(p, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()
    elif kind == FLUX:
        key = 'sha256'
        digest = canonical_sha256(FLUX, p)
    else:
        raise ContractError('unsupported surface producer schema')
    _require(set(env) == {'payload', key} and digest == env[key] == expected_producer_sha256,
             'producer digest mismatch')
    _require(p.get('scope') == 'SYNTHETIC_ONLY' and p.get('thermal_admission') == 'NOT_ALLOWED',
             'synthetic support only')
    _require(type(p.get('source')) is dict and p['source'].get('artifact_sha256')
             == expected_source_sha256, 'producer/source mismatch')
    roster = parse_json_object(roster_bytes)
    _require(set(roster) == {'schema', 'geometry_sha256', 'plan_sha256', 'receivers', 'times_s'}
             and roster['schema'] == ROSTER
             and canonical_sha256(ROSTER, roster) == trusted_roster_sha256,
             'trusted surface roster mismatch')
    for label in ('geometry_sha256', 'plan_sha256'):
        _require(_digest(roster[label]) and roster[label] == p.get(label), 'geometry/plan mismatch')
    times = roster['times_s']
    _require(type(times) is list and bool(times) and all(_real(t) and t >= 0 for t in times)
             and all(a < b for a,b in zip(times,times[1:])), 'ordered time roster required')
    areas = {}
    _require(type(roster['receivers']) is list and bool(roster['receivers']), 'receiver roster')
    for r in roster['receivers']:
        _require(type(r) is dict and set(r) == {'receiver_id', 'area_m2'}
                 and type(r['receiver_id']) is str and bool(r['receiver_id'].strip())
                 and r['receiver_id'] not in areas and _real(r['area_m2']) and r['area_m2'] > 0,
                 'invalid receiver roster')
        areas[r['receiver_id']] = r['area_m2']
    order = ([(r,t) for r in areas for t in times] if kind == ZONE
             else [(r,t) for t in times for r in areas])
    rows = p.get('rows')
    _require(type(rows) is list and len(rows) == len(order), 'complete sample roster required')
    _require(p.get('quantity') == p['source'].get('quantity'), 'source quantity mismatch')
    for row, (rid, t) in zip(rows, order, strict=True):
        _require(type(row) is dict and row.get('receiver_id') == rid
                 and _real(row.get('time_s')) and row['time_s'] == t, 'sample order mismatch')
        a = areas[rid]
        if kind == ZONE:
            _require(p.get('archive_sha256') == expected_source_sha256
                     and p['quantity'] == 'gas_temperature' and p.get('unit') == 'K'
                     and p.get('interpolation') == 'exact_samples_only', 'zone quantity/clock')
            supports = row.get('supports')
            _require(type(supports) is list and bool(supports), 'zone supports required')
            labels, fractions = [], []
            for support in supports:
                _require(type(support) is dict and set(support) == {
                    'layer', 'fraction_exact', 'area_fraction', 'area_m2',
                    'gas_temperature_K', 'vertices_m_exact'}, 'support fields')
                f = _rational(support['fraction_exact'])
                _require(0 < f <= 1 and support['area_fraction'] == float(f)
                         and _real(support['area_m2']) and support['area_m2'] == a*float(f)
                         and _real(support['gas_temperature_K'])
                         and support['gas_temperature_K'] >= 0, 'support area/temperature')
                vertices = support['vertices_m_exact']
                _require(type(vertices) is list and len(vertices) >= 3, 'support vertices')
                for vertex in vertices:
                    _require(type(vertex) is list and len(vertex) == 3, 'vertex coordinates')
                    for v in vertex:
                        _rational(v)
                labels.append(support['layer'])
                fractions.append(f)
            _require(sum(fractions) == 1, 'support area closure')
            _require((row.get('mode') == '1ZM' and labels == ['single'])
                     or (row.get('mode') == '2ZM' and labels in
                         (['upper'], ['lower'], ['upper', 'lower'])), 'layer roster')
        else:
            quantity = p.get('quantity')
            _require(quantity in ('net_wall_heat_flux', 'incident_radiative_flux')
                     and p.get('unit') == 'W' and p.get('sign') == 'positive_into_receiver',
                     'flux quantity/unit/sign')
            wall = p.get('wall_state')
            _require((type(wall) is str and bool(wall.strip())) if quantity == 'net_wall_heat_flux'
                     else wall is None, 'flux wall reference')
            _require(row.get('area_m2') == a and _real(row.get('heat_rate_W'))
                     and _real(row.get('mean_flux_W_m2'))
                     and math.isclose(row['heat_rate_W'], a*row['mean_flux_W_m2'],
                                      rel_tol=4*math.ulp(1.), abs_tol=0.), 'flux area closure')
            _require(quantity == 'net_wall_heat_flux' or row['heat_rate_W'] >= 0,
                     'negative incident flux')
    payload = dict(schema=SCHEMA, source_sha256=expected_source_sha256,
                   producer_sha256=expected_producer_sha256, roster_sha256=trusted_roster_sha256,
                   producer=p, status='PINNED_SYNTHETIC_SUPPORT_NOT_THERMAL_ADMISSION')
    return dict(payload=payload, sha256=canonical_sha256(SCHEMA, payload))
