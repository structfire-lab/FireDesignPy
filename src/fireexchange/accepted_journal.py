"""Independent reader for a completed common ambient accepted-result journal.

No solver imports, state restore, execution authority or source authentication.
The terminal pin must be obtained independently of the directory being verified.
"""
from hashlib import sha256
import json
import os
from pathlib import Path

from .ambient_results import (
    EQUILIBRIUM, SPATIAL_EQUILIBRIUM, SPATIAL_RIGID_EQUILIBRIUM,
    AmbientResultPacket, _fields, _require, _sha, _text, match_energy,
)
from .canonical import parse_json_object

SCHEMA = 'fireexchange.accepted-ambient-journal/0.1'
RESULT_SCHEMAS = (EQUILIBRIUM, SPATIAL_EQUILIBRIUM, SPATIAL_RIGID_EQUILIBRIUM)


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _read(path, cap):
    with path.open('rb') as stream:
        data = stream.read(cap + 1)
    _require(len(data) <= cap and data.endswith(b'\n'), 'partial or over-budget journal record')
    value = parse_json_object(data)
    _require(_json(value) + b'\n' == data, 'noncanonical journal record')
    return value, sha256(data).hexdigest()


def packet_from_envelope(value):
    _fields(value, 'body sha256')
    return AmbientResultPacket.from_json(_json(value), expected_sha256=value['sha256'])


def result_roster(body):
    """Static exported metadata, not a complete model/constitutive identity."""
    common = (body['schema'], body['coordinates'], body['free_indices'],
              [(r['node_id'], r['reference_position_m']) for r in body['nodes']],
              [(r['element_id'], r['section_revision'], r['nodes'], r['indices'],
                r['basis'], r['station_ids']) for r in body['members']],
              body['source_revisions'], body['reduced_work_scales'], body['residual_metric'])
    if body['schema'] == EQUILIBRIUM:
        return common + (body['constraint_edges'], body['energy_scale_J'])
    extra = (body['fixed_nodal'], body['reference_nodal'], body['force_scale_N'],
             body['length_scale_m'])
    if body['schema'] == SPATIAL_RIGID_EQUILIBRIUM:
        extra += (body['retained_indices'], [(r['master'], r['slave'], r['reference_offset_m'])
                                           for r in body['rigid_links']])
    return common + extra


def check_sample(eq, energy, header, index, previous, roster):
    body = eq.body()
    _require(body['schema'] == header['result_schema'] and body['run_id'] == header['run_id']
             and body['generation'] == index + 1, 'journal schema/run/generation mismatch')
    if body['schema'] == EQUILIBRIUM:
        _require(body['parent_chart_id'] == previous and body['chart_id'] != previous,
                 'journal chart lineage mismatch')
        identity = body['chart_id']
    else:
        _require(body['parent_generation'] == previous, 'journal generation lineage mismatch')
        identity = body['generation']
    current = result_roster(body)
    _require(roster is None or current == roster, 'journal exported roster changed')
    if energy is not None:
        match_energy(eq, energy)
    return identity, current


def verify_prefix(directory, terminal, cap, *, completed):
    """Bounded per-record audit; caller must exclude concurrent directory mutation."""
    _require(type(cap) is int and cap > 0, 'positive journal record budget required')
    directory = Path(directory)
    header, tip = _read(directory / 'header.json', cap)
    _fields(header, 'schema run_id result_schema')
    _fields(terminal, 'schema run_id result_schema count tip_sha256 status')
    _text(header['run_id'])
    _sha(terminal['tip_sha256'])
    _require(header['schema'] == terminal['schema'] == SCHEMA
             and header['result_schema'] in RESULT_SCHEMAS
             and all(header[k] == terminal[k] for k in ('run_id', 'result_schema'))
             and terminal['status'] == 'COMPLETE_RECORDED_ACCEPTED_PREFIX'
             and type(terminal['count']) is int and terminal['count'] > 0,
             'journal terminal mismatch')
    count = terminal['count']
    seen = 0
    with os.scandir(directory) as entries:
        for entry in entries:
            _require(entry.is_file(follow_symlinks=False), 'nonregular journal entry')
            seen += 1
    _require(seen == count + 1 + int(completed), 'journal record count mismatch')
    previous, roster, energy_count = None, None, 0
    for i in range(count):
        row, new_tip = _read(directory / f'sample-{i:012d}.json', cap)
        _fields(row, 'index previous_sha256 equilibrium energy')
        _require(type(row['index']) is int and row['index'] == i
                 and row['previous_sha256'] == tip, 'journal chain mismatch')
        eq = packet_from_envelope(row['equilibrium'])
        energy = None if row['energy'] is None else packet_from_envelope(row['energy'])
        previous, roster = check_sample(eq, energy, header, i, previous, roster)
        energy_count += int(energy is not None)
        tip = new_tip
    _require(tip == terminal['tip_sha256'], 'journal terminal chain mismatch')
    return energy_count


def verify_accepted_journal(directory, *, expected_terminal_sha256, max_record_bytes=16*1024**2):
    """Verify the complete recorded prefix, not the physical solution or restart state."""
    _sha(expected_terminal_sha256)
    _require(type(max_record_bytes) is int and max_record_bytes > 0, 'invalid record budget')
    terminal, pin = _read(Path(directory) / 'terminal.json', max_record_bytes)
    _require(pin == expected_terminal_sha256, 'journal terminal pin mismatch')
    energies = verify_prefix(directory, terminal, max_record_bytes, completed=True)
    return dict(count=terminal['count'], energy_count=energies,
                result_schema=terminal['result_schema'], terminal_sha256=pin,
                status='VERIFIED_RECORDED_PREFIX_NOT_SOLVER_RESTART')
