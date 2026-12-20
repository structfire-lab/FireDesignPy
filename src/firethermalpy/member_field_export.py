"""IV-003 DESIGN_ONLY export of an already stored nodal field. No solver calls."""
import argparse
import json
from pathlib import Path
import numpy as np
from fireexchange import MemberField as SharedMemberField, MemberFrame, digest
from .member_exchange import MemberField
from .section import ThermalMesh


def export_iv003_member(*, project_path, expected_project_sha256, source_path,
                        expected_source_sha256, output_directory, member_id, section_id):
    payload = Path(project_path).read_bytes()
    project_sha = digest(payload)
    if project_sha != expected_project_sha256:
        raise ValueError('project draft SHA256 mismatch')
    draft = json.loads(payload)
    if (draft.get('schema'), draft.get('case_id'), draft.get('execution_status')) != (
            'firedesign.project-draft/0.1', 'IV003-CONVECTION-U01-R01', 'DESIGN_ONLY'):
        raise ValueError('unsupported IV-003 draft')
    th, ex = draft['thermal'], draft['exchange']
    if ex['schema'] != 'fireexchange.member/0.1' or ex['mode'] != 'uniform':
        raise ValueError('unsupported IV-003 exchange contract')
    mesh = ThermalMesh(th['nodes_m'], th['triangles'], th['material_ids'], th['boundary_edges'])
    frame = MemberFrame(**{k: ex[k] for k in ('origin_m', 'basis', 'xy_to_yz', 'offset_yz_m')})
    member = MemberField.from_saved_fields(
        member_id=member_id, section_id=section_id, length_m=draft['structure']['length_m'],
        frame=frame, mode='uniform', role_by_material={int(i): ex['material_role'] for i in mesh.tri_material_id},
        stations=[(ex['station_id'], ex['station_s_m'], mesh, th['times_s'],
                   source_path, expected_source_sha256)])
    a = member.arrays
    if (list(a['temperature_C'].shape) != ex['expect_shape'] or
            not np.array_equal(a['fiber_id'], ex['fiber_ids']) or
            not np.array_equal(a['source_element_id'], ex['source_element_ids'])):
        raise ValueError('IV-003 fiber layout mismatch')
    # A saved field is not proof of a thermal solve. Do not compare numerical
    # solver acceptance targets here or claim physical qualification.
    member.write(output_directory)
    p = Path(output_directory)
    reread = SharedMemberField.read(p)
    if reread.metadata() != member.metadata() or any(
            not np.array_equal(a[k], reread.arrays[k]) for k in a):
        raise ValueError('member roundtrip mismatch')
    return dict(status='EXPORT_ONLY', case_id=draft['case_id'], project_sha256=project_sha,
                source_sha256=list(reread.source_sha256), mesh_sha256=reread.mesh_sha256,
                manifest_sha256=digest((p/'manifest.json').read_bytes()),
                npz_sha256=digest((p/'arrays.npz').read_bytes()),
                shape=list(a['temperature_C'].shape), station_ids=list(reread.station_ids),
                thermal_solver_calls=0, structural_solver_calls=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('project-path', 'expected-project-sha256', 'source-path',
                'expected-source-sha256', 'output-directory', 'member-id', 'section-id'):
        parser.add_argument('--'+key, required=True)
    print(json.dumps(export_iv003_member(**vars(parser.parse_args())), indent=2))


if __name__ == '__main__':
    main()
