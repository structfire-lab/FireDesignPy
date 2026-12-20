"""Global point screen for released members from a virgin ambient committed state.

Checks the initial released rotation b, not all future local trials. No material calls.
Origin: FD81 research screen EV04 (global variant; renamed in D1-3 cleanup).

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import math

import numpy as np

from ...materials.contracts import MaterialState
from ...materials.steel_batch import SteelHistoryMaterial
from ...sections.fiber3d import SectionState3D
from firestructpy.solve.releases.local_release import LocalReleaseFailure
from ..ambient_strain_precheck import BUFFER, LIMIT, VirginAmbientPrecheck, classify_strains
from ..fiber_corotational3d import (
    AmbientFiberElement3D,
    FiberElementState,
    basic_interpolation,
    basic_kinematics,
)
from ..frame3d_reference import NodePose3D
from ..connections.released_fiber3d import ReleasedFiberElement3D, ReleasedFiberState3D


def validate_ambient(e, old):
    if (
        type(old) is not FiberElementState
        or old.element is not e
        or len(old.stations) != len(e.rule)
    ):
        raise LocalReleaseFailure('INTEGRITY', 'global parent element lineage')
    for s, p in zip(e._stations, old.stations, strict=True):
        if type(p) is not SectionState3D or p.section is not s or len(p.blocks) != len(s.materials):
            raise LocalReleaseFailure('INTEGRITY', 'global parent station lineage')
        for m, idx, state in zip(s.materials, s._partitions(), p.blocks, strict=True):
            if (
                type(m) is not SteelHistoryMaterial
                or type(state) is not MaterialState
                or state.schema != m.schema
                or state.parameter_definition != m.parameter_definition
                or state.reference_temperature_C != 20.0
                or not np.array_equal(state.material_point_id, s.layout.source_fiber_id[idx])
            ):
                raise LocalReleaseFailure('INTEGRITY', 'global parent material lineage')
            for field in state.schema.fields:
                if not np.all(
                    state.field(field.name) == (20.0 if field.name == 'temperature_C' else 0.0)
                ):
                    raise LocalReleaseFailure('INTEGRITY', 'global nonvirgin history')


def screen(f, poses, parent, time):
    if (
        parent is not f.committed
        or parent.generation != 0
        or parent.time_s != 0.0
        or time != 1.0
        or len(poses) != len(parent.poses)
        or len(f.members) != len(parent.histories)
    ):
        raise LocalReleaseFailure('INTEGRITY', 'unsupported global precheck scope')
    members = []
    for i, (m, old) in enumerate(zip(f.members, parent.histories, strict=True)):
        e = m.element
        a, b = poses[m.i], poses[m.j]
        if (
            type(a) is not NodePose3D
            or type(b) is not NodePose3D
            or a.reference_position_m != e.frame.origin_m
            or b.reference_position_m != e.frame.end_m
        ):
            raise LocalReleaseFailure('INTEGRITY', 'global precheck poses')
        if type(e) is ReleasedFiberElement3D:
            if type(old) is not ReleasedFiberState3D:
                raise LocalReleaseFailure('INTEGRITY', 'global release parent type')
            data = VirginAmbientPrecheck(e, a, b, old, time)(old.b_rad)
            stations = [
                dict(station=s['station'], point_ids=s['point_ids'], strain=s['strain'])
                for s in data['stations']
            ]
        elif type(e) is AmbientFiberElement3D:
            validate_ambient(e, old)
            d, _, _ = basic_kinematics(e.frame, a, b)
            stations = []
            for j, ((xi, _), s) in enumerate(zip(e.rule, e._stations, strict=True)):
                B, _ = basic_interpolation(e.frame.length_m, xi)
                y, z = s.layout.centroid_loc_yz_m.T
                v = np.column_stack((np.ones(len(y)), z, -y)) @ (B @ d)
                stations.append(
                    dict(station=j, point_ids=s.layout.source_fiber_id.tolist(), strain=v.tolist())
                )
        else:
            raise LocalReleaseFailure('INTEGRITY', 'unsupported element type')
        values = [v for s in stations for v in s['strain']]
        members.append(
            dict(
                member=i,
                initial_b_rad=old.b_rad if type(e) is ReleasedFiberElement3D else None,
                status=classify_strains(values),
                stations=stations,
                max_abs_strain=max(map(abs, values)),
            )
        )
    values = [v for m in members for s in m['stations'] for v in s['strain']]
    return dict(
        status=classify_strains(values),
        limit=LIMIT,
        buffer=BUFFER,
        max_abs_strain=max(map(abs, values)),
        members=members,
    )


def verify_initial(record, member, payload):
    expected = record['members'][member]['stations']
    if len(expected) != len(payload.section_results):
        raise LocalReleaseFailure('INTEGRITY', 'global precheck station count')
    for s, p in zip(expected, payload.section_results, strict=True):
        if not np.array_equal(s['strain'], p.strain_total):
            raise LocalReleaseFailure('INTEGRITY', 'global precheck strain mismatch')
        ids = [int(i) for block in p.material_response for i in block.material_point_id]
        if ids != s['point_ids']:
            raise LocalReleaseFailure('INTEGRITY', 'global precheck point mismatch')
