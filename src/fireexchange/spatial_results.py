"""Engine-neutral reader for detached six-DOF spatial equilibrium results.

The reader checks transport consistency, not constitutive truth or admission.
The spatial Newton L2 metric is distinct from the specialized chart metric.
"""

import math

from .ambient_results import (
    SPATIAL_RIGID_EQUILIBRIUM, STATUS, _fields, _indices, _number, _require, _sha, _source, _text, _vector,
)


_DOFS = ('UX', 'UY', 'UZ', 'RX', 'RY', 'RZ')


def validate_spatial_equilibrium(body):
    """Validate the distinct spatial schema; no solver imports or state restoration."""
    rigid = body['schema'] == SPATIAL_RIGID_EQUILIBRIUM
    reaction_fields = ('retained_indices retained_net rigid_links support_reactions' if rigid
                       else 'direct_support_reactions')
    _fields(body, 'schema status high_temperature run_id generation parent_generation factor '
            'source_revisions coordinates free_indices nodes members fixed_nodal reference_nodal '
            'nodal_applied raw_net reduced_net reduced_work_scales '
            'work_scale_J force_scale_N length_scale_m residual_metric normalized_residual '
            'residual_history acceptance_history tangent_sha256 ' + reaction_fields)
    _require(body['status'] == STATUS and body['high_temperature'] == 'LOCKED',
             'research-only spatial result required')
    _text(body['run_id'])
    _number(body['factor'])
    g = body['generation']
    _require(type(g) is int and g > 0, 'positive accepted generation required')
    _require((g == 1 and body['parent_generation'] is None and body['factor'] == 0.)
             or (g > 1 and type(body['parent_generation']) is int
                 and body['parent_generation'] == g-1), 'spatial parent generation mismatch')
    _source(body['source_revisions'])
    _sha(body['tangent_sha256'])
    nodes = body['nodes']
    _require(type(nodes) is list and bool(nodes), 'node roster required')
    names = []
    for node in nodes:
        _fields(node, 'node_id reference_position_m displacement_m rotation_rows')
        _text(node['node_id'])
        names.append(node['node_id'])
        _vector(node['reference_position_m'], 3)
        _vector(node['displacement_m'], 3)
        rows = node['rotation_rows']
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
    _require(names == sorted(set(names)), 'canonical node roster required')
    coords = [dict(node_id=node, dof=dof, units=['m', 'N'] if dof.startswith('U')
                   else ['rad', 'N m']) for node in names for dof in _DOFS]
    _require(body['coordinates'] == coords, 'spatial coordinate roster mismatch')
    n = len(coords)
    free = body['free_indices']
    _indices(free, n)
    _require(bool(free) and free == sorted(free), 'canonical free coordinates required')
    fixed = sorted(set(range(n))-set(free))
    for key in ('fixed_nodal', 'reference_nodal', 'nodal_applied', 'raw_net'):
        _vector(body[key], n)
    applied = [a+body['factor']*b for a, b in zip(body['fixed_nodal'],
                                                body['reference_nodal'], strict=True)]
    _require(applied == body['nodal_applied'], 'fixed-plus-proportional nodal load mismatch')
    _require(all(applied[i] == 0. for i, row in enumerate(coords)
                 if row['dof'].startswith('R')), 'finite nodal couples unsupported')
    _require(all(body[key][i] == 0. for key in ('fixed_nodal', 'reference_nodal')
                 for i, row in enumerate(coords) if row['dof'].startswith('R')),
             'finite nodal couples unsupported')
    members = body['members']
    _require(type(members) is list and bool(members), 'member roster required')
    ids = set()
    touched = set()
    scatter = [[] for _ in range(n)]
    starts = {name: 6*i for i, name in enumerate(names)}
    for member in members:
        _fields(member, 'element_id nodes section_revision indices basis actions station_ids')
        _text(member['element_id'])
        _require(member['element_id'] not in ids, 'duplicate member')
        ids.add(member['element_id'])
        _require(member['basis'] in ('NET', 'INTERNAL'), 'invalid member basis')
        revision = member['section_revision']
        if revision is not None:
            _text(revision)
        _require(member['basis'] != 'NET' or revision is not None, 'NET section revision required')
        ends = member['nodes']
        _require(type(ends) is list and len(ends) == 2 and ends[0] != ends[1]
                 and all(type(v) is str and v in starts for v in ends), 'invalid member nodes')
        touched.update(ends)
        expected = [starts[v]+i for v in ends for i in range(6)]
        _indices(member['indices'], n)
        _require(member['indices'] == expected, 'member coordinate mismatch')
        _vector(member['actions'], 12)
        for index, value in zip(expected, member['actions'], strict=True):
            scatter[index].append(value)
        stations = member['station_ids']
        _require(type(stations) is list and bool(stations), 'station roster required')
        for station in stations:
            _text(station)
        _require(len(set(stations)) == len(stations), 'duplicate station')
    _require(touched == set(names), 'unused node in result')
    # All supported members have the same six-DOF assembly group. Mirror its fsum,
    # then subtract nodal forces once; NET member loads are already subtracted.
    raw = [math.fsum(values)-load for values, load in zip(scatter, applied, strict=True)]
    _require(raw == body['raw_net'], 'spatial member NET scatter mismatch')
    _vector(body['reduced_net'], len(free))
    if rigid:
        from .rigid_results import validate_rigid_reactions

        reduced, fixed, support_values = validate_rigid_reactions(body, raw, starts)
        supports = body['support_reactions']
    else:
        reduced = [raw[i] for i in free]
        support_values = [raw[i] for i in fixed]
        supports = body['direct_support_reactions']
    _require(reduced == body['reduced_net'], 'spatial reduced residual mismatch')
    _require(type(supports) is list and len(supports) == len(fixed), 'support roster mismatch')
    for row, i, value in zip(supports, fixed, support_values, strict=True):
        _fields(row, 'index value')
        _indices([row['index']], n)
        _number(row['value'])
        _require(row['index'] == i and row['value'] == value, 'support reaction mismatch')
    for key in ('force_scale_N', 'length_scale_m', 'work_scale_J'):
        _number(body[key])
        _require(body[key] > 0., 'positive work scale required')
    coordinate_scales = [body['length_scale_m'] if row['dof'].startswith('U') else 1.
                         for row in coords]
    work = body['force_scale_N']*body['length_scale_m']
    _require(math.isfinite(work) and work > 0., 'invalid declared work scale')
    actual_work = math.hypot(*(a*b for a, b in zip(applied, coordinate_scales, strict=True)))
    if actual_work:
        work = min(work, actual_work)
    scales = [coordinate_scales[i] for i in free]
    _vector(body['reduced_work_scales'], len(free))
    _require(work == body['work_scale_J'] and scales == body['reduced_work_scales'],
             'spatial work scaling mismatch')
    norm = math.hypot(*(r*(s/work) for r, s in zip(reduced, scales, strict=True)))
    _number(body['normalized_residual'])
    # Transport comparison only: different BLAS reductions can round the L2 norm
    # differently. Both independently computed norms must satisfy the unchanged gate.
    reported = body['normalized_residual']
    _require(body['residual_metric'] == 'SPATIAL_WORK_SCALED_L2'
             and 0 <= norm <= 1e-9 and 0 <= reported <= 1e-9
             and math.isclose(norm, reported, rel_tol=64*math.ulp(1.), abs_tol=0.),
             'spatial equilibrium norm mismatch')
    history, criteria = body['residual_history'], body['acceptance_history']
    _require(type(history) is list and 1 <= len(history) <= 31, 'residual history required')
    _vector(history, len(history))
    _require(min(history) >= 0 and history[-1] == reported
             and type(criteria) is list and len(criteria) == len(history)-1
             and all(c == 'material_residual' for c in criteria), 'spatial history mismatch')
