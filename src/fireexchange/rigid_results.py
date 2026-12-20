"""Independent one-level rigid-link transport checks; no structural engine imports."""

import math

from .ambient_results import _fields, _indices, _require, _vector


def _dot_matches(actual, terms):
    # Transport roundoff only; never a modification to the Newton gate.
    expected = math.fsum(terms)
    bound = 64 * math.ulp(1.) * math.fsum(abs(t) for t in terms)
    return abs(actual - expected) <= bound


def _skew_negative(p):
    x, y, z = p
    return ((0., z, -y), (-z, 0., x), (y, -x, 0.))


def validate_rigid_reactions(body, raw, starts):
    """Rebuild the projection from geometry; verify the two endpoint actions.

    Sparse transpose multiplication accumulates in full-coordinate order.
    Reproduce that order explicitly rather than trusting a supplied Jacobian.
    """
    n = len(raw)
    links = body['rigid_links']
    _require(type(links) is list and bool(links), 'rigid link roster required')
    nodes = {row['node_id']: row for row in body['nodes']}
    slaves, masters, eliminated = set(), set(), set()
    rows = {i: [(i, 1.)] for i in range(n)}
    for link in links:
        _fields(link, 'master slave reference_offset_m current_offset_m '
                'slave_constraint_action master_constraint_action')
        m, s = link['master'], link['slave']
        _require(type(m) is str and type(s) is str and m in starts and s in starts
                 and m != s and s not in slaves, 'invalid rigid link endpoints')
        masters.add(m)
        slaves.add(s)
        a, b = nodes[m], nodes[s]
        p0, p = link['reference_offset_m'], link['current_offset_m']
        _vector(p0, 3)
        _vector(p, 3)
        _require([x+y for x, y in zip(a['reference_position_m'], p0, strict=True)]
                 == b['reference_position_m'], 'rigid reference geometry mismatch')
        _require(all(_dot_matches(v, [x*y for x, y in zip(row, p0, strict=True)])
                     for v, row in zip(p, a['rotation_rows'], strict=True)),
                 'rigid current arm mismatch')
        _require(b['rotation_rows'] == a['rotation_rows'] and
                 b['displacement_m'] == [u+(v-w) for u, v, w in
                                        zip(a['displacement_m'], p, p0, strict=True)],
                 'rigid slave pose mismatch')
        sm, ss = starts[m], starts[s]
        slave_action = link['slave_constraint_action']
        master_action = link['master_constraint_action']
        _vector(slave_action, 6)
        _vector(master_action, 6)
        _require(slave_action == raw[ss:ss+6], 'rigid slave action mismatch')
        block = _skew_negative(p)
        for i in range(6):
            rows[ss+i] = [(sm+i, 1.)]
            if i < 3:
                rows[ss+i].extend((sm+j+3, v) for j, v in enumerate(block[i]) if v)
            eliminated.add(ss+i)
        for j in range(6):
            terms = [-slave_action[i]*v for i in range(6)
                     for k, v in rows[ss+i] if k == sm+j]
            _require(_dot_matches(master_action[j], terms), 'rigid master action mismatch')
    _require(not masters & slaves, 'chained or cyclic rigid links unsupported')
    retained = sorted(set(range(n))-eliminated)
    _indices(body['retained_indices'], n)
    _require(body['retained_indices'] == retained, 'rigid retained roster mismatch')
    free = body['free_indices']
    _require(set(free) <= set(retained), 'slave cannot be a free coordinate')
    fixed = sorted(set(retained)-set(free))
    # Existing solver requires zero supports and fully fixed/free rotations.
    for node, start in starts.items():
        if node not in slaves:
            _require(sum(start+i in fixed for i in (3, 4, 5)) in (0, 3),
                     'partial finite rotation support unsupported')
            _require(all(nodes[node]['displacement_m'][i] == 0. for i in range(3)
                         if start+i in fixed), 'nonzero prescribed translation unsupported')
            if start+3 in fixed:
                _require(nodes[node]['rotation_rows'] == [[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],
                         'nonzero prescribed rotation unsupported')
    projected = [0.] * n
    for i in range(n):
        for j, v in rows[i]:
            projected[j] += v*raw[i]
    _vector(body['retained_net'], len(retained))
    _require(body['retained_net'] == [projected[i] for i in retained],
             'rigid retained residual mismatch')
    return [projected[i] for i in free], fixed, [projected[i] for i in fixed]
