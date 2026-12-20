"""Independent mechanical force-transfer consumer for a mixed equilibrium packet.

No engine imports. A detached result is not a physical constraint authority.
W-coordinate reactions are intentionally not recovered by this contract.
"""
from dataclasses import dataclass
import json
import math

from .ambient_results import (
    EQUILIBRIUM, STATUS, AmbientResultPacket, _fields, _indices, _number,
    _require, _sha, _vector,
)
from .canonical import canonical_sha256, parse_json_object
from .rigid_results import _dot_matches

SCHEMA = 'fireexchange.mixed-mechanical-reactions/0.1'
DOFS = ('UX', 'UY', 'UZ', 'RX', 'RY', 'RZ')


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _rotation(rows):
    _require(type(rows) is list and len(rows) == 3, 'rotation shape mismatch')
    for row in rows:
        _vector(row, 3)
    for i in range(3):
        for j in range(3):
            dot = math.fsum(a*b for a, b in zip(rows[i], rows[j], strict=True))
            _require(abs(dot - float(i == j)) <= 1e-10, 'invalid rotation orthogonality')
    det = math.fsum(rows[0][i]*(rows[1][(i+1)%3]*rows[2][(i+2)%3]
                               - rows[1][(i+2)%3]*rows[2][(i+1)%3]) for i in range(3))
    _require(abs(det-1.) <= 1e-10, 'invalid proper rotation')


def _validate(eq, body):
    _fields(body, 'schema status high_temperature run_id chart_id generation factor rigid_links '
            'retained_mechanical_indices retained_mechanical_net support_reactions '
            'warping_recovery')
    _require(eq['schema'] == EQUILIBRIUM and body['schema'] == SCHEMA
             and body['status'] == STATUS and body['high_temperature'] == 'LOCKED'
             and body['warping_recovery'] == 'RAW_ONLY_NO_INDIVIDUAL_W_REACTIONS'
             and type(body['generation']) is int
             and all(body[k] == eq[k] for k in ('run_id', 'chart_id', 'generation', 'factor')),
             'mixed reaction identity mismatch')
    _number(body['factor'])
    nodes = {r['node_id']: r for r in eq['nodes']}
    coords, raw = eq['coordinates'], eq['raw_net']
    idx = {(r['node_id'], r['dof']): i for i, r in enumerate(coords) if r['dof'] != 'W'}
    _require(set(idx) == {(n, d) for n in nodes for d in DOFS}, 'mechanical roster mismatch')
    for node in nodes.values():
        _rotation(node['rotation_rows'])
    links = body['rigid_links']
    _require(type(links) is list and bool(links), 'mixed link roster required')
    slaves, masters, eliminated = set(), set(), set()
    # Terms are retained individually to bound cancellation independently of the producer.
    terms = {i: [raw[i]] for i in idx.values()}
    topology = []
    for link in links:
        _fields(link, 'master slave reference_offset_m relative_rotation_rows current_offset_m '
                'slave_constraint_action master_constraint_action')
        m, s = link['master'], link['slave']
        _require(type(m) is str and type(s) is str and m in nodes and s in nodes
                 and m != s and s not in slaves, 'invalid mixed rigid endpoints')
        topology.append(dict(master=m, slave=s))
        masters.add(m)
        slaves.add(s)
        a, b = nodes[m], nodes[s]
        p0, p = link['reference_offset_m'], link['current_offset_m']
        rel = link['relative_rotation_rows']
        _vector(p0, 3)
        _vector(p, 3)
        _rotation(rel)
        _require([x+y for x,y in zip(a['reference_position_m'], p0, strict=True)]
                 == b['reference_position_m'], 'mixed rigid reference geometry mismatch')
        _require(all(_dot_matches(v, [x*y for x,y in zip(row, p0, strict=True)])
                     for v,row in zip(p, a['rotation_rows'], strict=True)),
                 'mixed rigid current arm mismatch')
        _require(all(_dot_matches(b['rotation_rows'][i][j],
                                  [a['rotation_rows'][i][k]*rel[k][j] for k in range(3)])
                     for i in range(3) for j in range(3)), 'mixed rigid rotation mismatch')
        _require(b['displacement_m'] == [u+(v-w) for u,v,w in
                                        zip(a['displacement_m'], p, p0, strict=True)],
                 'mixed rigid displacement mismatch')
        mi, si = [idx[m,d] for d in DOFS], [idx[s,d] for d in DOFS]
        eliminated.update(si)
        sa, ma = link['slave_constraint_action'], link['master_constraint_action']
        _vector(sa, 6)
        _vector(ma, 6)
        _require(sa == [raw[i] for i in si], 'mixed slave action mismatch')
        x,y,z = p
        fx,fy,fz,mx,my,mz = sa
        transferred = [[fx], [fy], [fz], [mx, y*fz, -z*fy],
                       [my, z*fx, -x*fz], [mz, x*fy, -y*fx]]
        for j, values in enumerate(transferred):
            _require(_dot_matches(ma[j], [-v for v in values]), 'mixed master action mismatch')
            terms[mi[j]].extend(values)
    _require(topology == eq['constraint_edges'] and not masters & slaves,
             'mixed link topology mismatch')
    retained = sorted(set(idx.values())-eliminated)
    _indices(body['retained_mechanical_indices'], len(coords))
    _require(body['retained_mechanical_indices'] == retained, 'mixed retained roster mismatch')
    free = eq['free_indices']
    _require(not eliminated & set(free), 'slave mechanical coordinate cannot be free')
    net = body['retained_mechanical_net']
    _vector(net, len(retained))
    _require(all(_dot_matches(v, terms[i]) for i,v in zip(retained, net, strict=True)),
             'mixed retained force mismatch')
    by_index = dict(zip(retained, net, strict=True))
    for j,i in enumerate(free):
        if coords[i]['dof'] != 'W':
            _require(eq['reduced_net'][j] == by_index[i], 'mixed reduced mechanical mismatch')
    supports = body['support_reactions']
    _require(type(supports) is list, 'mixed support roster required')
    for row in supports:
        _fields(row, 'index value')
        _indices([row['index']], len(coords))
        _number(row['value'])
    _require(supports == [dict(index=i, value=by_index[i]) for i in retained if i not in free],
             'mixed support reaction mismatch')
    _require(all(row in supports for row in eq['direct_support_reactions']),
             'direct support mismatch')


@dataclass(frozen=True, slots=True, init=False)
class MixedReactionPacket:
    """Separate reaction sidecar, exactly bound to one detached equilibrium digest."""
    _bytes: bytes
    sha256: str

    @classmethod
    def from_body(cls, equilibrium, body):
        _require(type(equilibrium) is AmbientResultPacket, 'exact equilibrium packet required')
        eq = AmbientResultPacket.from_json(
            equilibrium.to_json(), expected_sha256=equilibrium.sha256)
        body = parse_json_object(_json(body))
        _validate(eq.body(), body)
        payload = dict(equilibrium_sha256=eq.sha256, body=body)
        pin = canonical_sha256(SCHEMA, payload)
        obj = object.__new__(cls)
        object.__setattr__(obj, '_bytes', _json(dict(payload, sha256=pin)))
        object.__setattr__(obj, 'sha256', pin)
        return obj

    @classmethod
    def from_json(cls, equilibrium, data, *, expected_sha256):
        _sha(expected_sha256)
        envelope = parse_json_object(data)
        _fields(envelope, 'equilibrium_sha256 body sha256')
        packet = cls.from_body(equilibrium, envelope['body'])
        _require(packet.sha256 == envelope['sha256'] == expected_sha256
                 and packet.to_json() == data, 'mixed reaction digest or equilibrium mismatch')
        return packet

    def to_json(self):
        return self._bytes

    def body(self):
        return parse_json_object(self._bytes)['body']
