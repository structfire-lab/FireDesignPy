"""Small-model ambient result publication; independent read-only presentation.

Origin: M1 snapshots and committed poses. MFAP Post review principles are documented
in AMBIENT_RESULT_REVIEW_SCOPE.md; no MFAP code or solver is embedded in the viewer.
"""

import csv
import json
import platform
import re
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from ..ambient.model_document import ModelDocument
from ..results._ambient_review_html import render_review_html

SCHEMA = 'firedesign.m1.ambient-result-review/1'
FILES = (
    'model.json',
    'results.json',
    'nodes.csv',
    'stations.csv',
    'fibers.csv',
    'stages.csv',
    'review.html',
)


def _json(value):
    return (
        json.dumps(
            value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':')
        )
        + '\n'
    ).encode('utf-8')


def collect_result_review(document: ModelDocument, *, source_commit: str):
    """Run a fresh document and copy exact successful stage samples.

    source_commit is a caller declaration, not a verified execution attestation.
    No initial or intermediate Newton/continuation frames are invented.
    """
    if type(document) is not ModelDocument or not isinstance(source_commit, str):
        raise ValueError('model document and declared source commit required')
    if not re.fullmatch(r'[0-9a-f]{40}', source_commit):
        raise ValueError('full lowercase Git commit required')
    compiled = document.compile()
    data, ref = compiled.data, compiled.data.reference
    physical = {data.model.node_id(n.key): n.key for n in data.model.nodes}
    nodes = [
        {
            'node_id': nid,
            'node_key': physical.get(nid),
            'reference_position_m': list(map(float, xyz)),
            'fixed_dofs': [d for d in range(6) if 6 * i + d in data.fixed_dofs],
        }
        for i, (nid, xyz) in enumerate(zip(ref.node_ids, ref.nodes_m, strict=True))
    ]
    members = {data.model.member_id(m.key): m.key for m in data.model.members}
    elements = [
        {
            'element_id': o.element_id,
            'member_id': o.member_id,
            'member_key': members[o.member_id],
            'mesh_revision': o.mesh_revision,
            'section_key': o.section_key,
            'i_node_id': ref.node_ids[m.i],
            'j_node_id': ref.node_ids[m.j],
            's_start_m': o.s_start_m,
            's_end_m': o.s_end_m,
        }
        for o, m in zip(ref.element_origins, ref.members, strict=True)
    ]
    frames = []
    for row in compiled.run():
        state = data.analysis.committed
        if state.generation != row.members.generation or state.time_s != row.stage.time_s:
            raise ValueError('committed stage mismatch')
        positions = [list(map(float, pose.displacement_m)) for pose in state.poses]
        if len(positions) != len(nodes):
            raise ValueError('mesh node count mismatch')
        if any(
            tuple(pose.reference_position_m) != tuple(node['reference_position_m'])
            for pose, node in zip(state.poses, nodes, strict=True)
        ):
            raise ValueError('mesh node coordinate mismatch')
        frame = asdict(row)
        frame['generation'] = state.generation
        frame['displacement_m'] = positions
        frame['rotation_rows'] = [pose.rotation_rows for pose in state.poses]
        frame['applied_force_N'] = compiled.stage_vector(row.stage).reshape(-1, 6)[:, :3].tolist()
        frames.append(frame)
    if len(frames) != len(compiled.stages) or not frames:
        raise ValueError('complete stage sequence required')
    import numpy
    import scipy

    return {
        'schema': SCHEMA,
        'units': 'SI',
        'document_sha256': document.sha256,
        'source_commit_declared': source_commit,
        'runtime': {
            'python': platform.python_version(),
            'numpy': numpy.__version__,
            'scipy': scipy.__version__,
            'platform': platform.platform(),
        },
        'authority': {
            'production': False,
            'physical_validation': 'HOLD',
            'thermal_binding': 'UNBOUND',
            'execution_authorization': 'NONE',
        },
        'representation': 'NODE_TRANSLATION_PREVIEW',
        'load_representation': 'TRANSLATIONAL_NODAL_DISCRETIZATION',
        'section_force_convention': 'N,My,Mz; basis 1,z,-y',
        'end_force_convention': 'GLOBAL_N_Nm_WRENCH_NOT_LOCAL_MEMBER_FORCE',
        'scope': data.model.scope,
        'nodes': nodes,
        'elements': elements,
        'connections': json.loads(document.canonical_json)['connections'],
        'frames': frames,
    }


def _write_csv(path, fields, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def _safe_cell(value):
    # IDs are user strings; avoid spreadsheet formula injection without altering JSON IDs.
    if isinstance(value, str) and value.lstrip().startswith(('=', '+', '-', '@')):
        return "'" + value
    return value


def publish_result_review(document: ModelDocument, output, *, source_commit: str):
    """New directory only; completion manifest written last, never on solver failure."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    result = collect_result_review(document, source_commit=source_commit)
    raw = _json(result)  # finite JSON check before publication
    html = render_review_html(raw.decode('utf-8'))
    output.mkdir(parents=True, exist_ok=False)
    document.write(output / 'model.json')
    (output / 'results.json').write_bytes(raw)
    (output / 'review.html').write_text(html, encoding='utf-8')
    stages, nodes, stations, fibers = [], [], [], []
    for frame in result['frames']:
        prefix = (frame['generation'], frame['stage']['time_s'])
        stages.append((*prefix, frame['scaled_residual']))
        reactions = {n['node_id']: n for n in frame['physical']}
        for node, displacement, applied in zip(
            result['nodes'], frame['displacement_m'], frame['applied_force_N'], strict=True
        ):
            reaction = reactions.get(node['node_id'])
            reaction_values = (
                (None,) * 6
                if reaction is None
                else (*reaction['reaction_N'], *reaction['reaction_Nm'])
            )
            nodes.append(
                (
                    *prefix,
                    _safe_cell(node['node_id']),
                    _safe_cell(node['node_key']),
                    *node['reference_position_m'],
                    *displacement,
                    *applied,
                    *reaction_values,
                )
            )
        for member in frame['members']['members']:
            for element in member['elements']:
                key = (*prefix, _safe_cell(member['member_key']), _safe_cell(element['element_id']))
                for station in element['stations']:
                    idx = (*key, station['station_index'], station['s_m'])
                    stations.append(
                        (
                            *idx,
                            station['axial_force_N'],
                            station['moment_y_Nm'],
                            station['moment_z_Nm'],
                        )
                    )
                    for fiber in station['fibers']:
                        fibers.append(
                            (
                                *idx,
                                _safe_cell(fiber['fiber_id']),
                                *fiber['centroid_loc_yz_m'],
                                fiber['area_m2'],
                                fiber['stress_Pa'],
                                fiber['strain_total'],
                                fiber['strain_plastic'],
                                fiber['strain_plastic_accumulated'],
                                fiber['temperature_C'],
                            )
                        )
    base = ('generation', 'time_s')
    station_fields = (*base, 'member_key', 'element_id', 'station_index', 's_m')
    _write_csv(output / 'stages.csv', (*base, 'scaled_residual'), stages)
    _write_csv(
        output / 'nodes.csv',
        (
            *base,
            'node_id',
            'node_key',
            'x_m',
            'y_m',
            'z_m',
            'ux_m',
            'uy_m',
            'uz_m',
            'fx_N',
            'fy_N',
            'fz_N',
            'rx_N',
            'ry_N',
            'rz_N',
            'rmx_Nm',
            'rmy_Nm',
            'rmz_Nm',
        ),
        nodes,
    )
    _write_csv(output / 'stations.csv', (*station_fields, 'N_N', 'My_Nm', 'Mz_Nm'), stations)
    _write_csv(
        output / 'fibers.csv',
        (
            *station_fields,
            'fiber_id',
            'y_m',
            'z_m',
            'area_m2',
            'stress_Pa',
            'strain_total',
            'strain_plastic',
            'strain_plastic_accumulated',
            'temperature_C',
        ),
        fibers,
    )
    hashes = {name: sha256((output / name).read_bytes()).hexdigest() for name in FILES}
    (output / 'manifest.json').write_bytes(
        _json({'schema': SCHEMA, 'complete': True, 'sha256': hashes})
    )
    return result


def verify_result_review(output):
    """Verify exact published file set, bytes and input identity; not physical validation."""
    output = Path(output)
    manifest = json.loads((output / 'manifest.json').read_bytes())
    if (
        manifest.get('schema') != SCHEMA
        or manifest.get('complete') is not True
        or set(manifest.get('sha256', {})) != set(FILES)
        or {p.name for p in output.iterdir()} != {*FILES, 'manifest.json'}
    ):
        raise ValueError('incomplete or foreign review package')
    for name in FILES:
        if sha256((output / name).read_bytes()).hexdigest() != manifest['sha256'][name]:
            raise ValueError(f'review file hash mismatch: {name}')
    result = json.loads((output / 'results.json').read_bytes())
    if (
        result.get('schema') != SCHEMA
        or result.get('document_sha256') != manifest['sha256']['model.json']
    ):
        raise ValueError('review input identity mismatch')
    return result
