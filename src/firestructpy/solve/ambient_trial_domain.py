"""Point screening for ambient steel prescribed-displacement trials.
Not a bound over the hidden rotation or a proof of root existence.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from firestructpy.elements.connections.joint_spring3d import JointSpring3D
from firestructpy.elements.connections.released_fiber3d import (
    ReleasedFiberElement3D,
    ReleasedFiberState3D,
)
from firestructpy.solve.releases.local_release import LocalReleaseFailure
from firestructpy.solve.releases.release_domain import committed_history_admissible

from ..elements.ambient_strain_precheck import BUFFER, LIMIT, classify_strains
from ..elements.fiber_corotational3d import (
    AmbientFiberElement3D,
    FiberElementState,
    basic_interpolation,
    basic_kinematics,
)
from ..elements.frame3d_reference import NodePose3D
from ..materials.contracts import MaterialState
from ..materials.steel_batch import SteelHistoryMaterial
from ..sections.fiber3d import SectionState3D


def validate_history(e, old):
    if (
        type(e) is not AmbientFiberElement3D
        or type(old) is not FiberElementState
        or old.element is not e
        or len(old.stations) != len(e.rule)
    ):
        raise LocalReleaseFailure('INTEGRITY', 'path element lineage')
    for sec, st in zip(e._stations, old.stations, strict=True):
        if (
            type(st) is not SectionState3D
            or st.section is not sec
            or len(st.blocks) != len(sec.materials)
        ):
            raise LocalReleaseFailure('INTEGRITY', 'path station lineage')
        for mat, idx, block in zip(sec.materials, sec._partitions(), st.blocks, strict=True):
            if (
                type(mat) is not SteelHistoryMaterial
                or type(block) is not MaterialState
                or block.schema != mat.schema
                or block.parameter_definition != mat.parameter_definition
                or block.parameter_set_id != mat.parameter_definition.parameter_set_id
                or block.reference_temperature_C != 20.0
                or not np.array_equal(block.material_point_id, sec.layout.source_fiber_id[idx])
            ):
                raise LocalReleaseFailure('INTEGRITY', 'path material lineage')
            if (
                any(not np.isfinite(block.field(f.name)).all() for f in block.schema.fields)
                or not np.all(block.field('temperature_C') == 20.0)
                or not np.all(block.field('strain_thermal') == 0.0)
                or np.any(np.abs(block.field('strain_total')) > LIMIT)
                or not np.isin(block.field('branch'), [0, 1]).all()
                or not committed_history_admissible(
                    block.field('strain_plastic'), block.field('strain_plastic_accumulated')
                )
            ):
                raise LocalReleaseFailure('INTEGRITY', 'invalid committed ambient history')


def screen(members, poses, histories, dt):
    if not math.isfinite(dt) or dt <= 0.0:
        raise LocalReleaseFailure('INTEGRITY', 'path dt')
    records = []
    for i, (m, old) in enumerate(zip(members, histories, strict=True)):
        e = m.element
        a, b = poses[m.i], poses[m.j]
        b0 = None
        if (
            type(a) is not NodePose3D
            or type(b) is not NodePose3D
            or a.reference_position_m != e.frame.origin_m
            or b.reference_position_m != e.frame.end_m
        ):
            raise LocalReleaseFailure('INTEGRITY', 'path pose lineage')
        if type(e) is JointSpring3D:
            e.validate_state(old)
            e.kinematics(a, b)
            continue
        if type(e) is ReleasedFiberElement3D:
            if (
                e.local_solver != 'scalar'
                or type(old) is not ReleasedFiberState3D
                or old.owner is not e
                or not math.isfinite(old.b_rad)
            ):
                raise LocalReleaseFailure('INTEGRITY', 'path release parent')
            b0 = old.b_rad
            e = e.element
            old = old.fiber
            rot = b.rotation @ Rotation.from_rotvec(b0 * e.frame.basis[2]).as_matrix()
            b = NodePose3D(b.reference_position_m, tuple(map(tuple, rot)), b.displacement_m)
        validate_history(e, old)
        d, _, _ = basic_kinematics(e.frame, a, b)
        stations = []
        for j, ((xi, _), sec) in enumerate(zip(e.rule, e._stations, strict=True)):
            B, _ = basic_interpolation(e.frame.length_m, xi)
            y, z = sec.layout.centroid_loc_yz_m.T
            v = np.column_stack((np.ones(len(y)), z, -y)) @ (B @ d)
            stations.append(
                dict(station=j, point_ids=sec.layout.source_fiber_id.tolist(), strain=v.tolist())
            )
        values = [x for st in stations for x in st['strain']]
        records.append(
            dict(
                member=i,
                b0=b0,
                status=classify_strains(values),
                max_abs_strain=max(map(abs, values)),
                stations=stations,
            )
        )
    values = [x for m in records for st in m['stations'] for x in st['strain']]
    return dict(
        status=classify_strains(values) if values else 'ELIGIBLE',
        max_abs_strain=max(map(abs, values), default=0.0),
        members=records,
        limit=LIMIT,
        buffer=BUFFER,
    )
