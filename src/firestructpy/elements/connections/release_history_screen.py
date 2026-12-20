"""Point screen for released members with an isothermal S355 committed history.

No material state update or element evaluation; reuses the frozen envelope arithmetic.
No interval or continuous-path certificate. An invalid base state is a hard failure.
Origin: FD81 research screen EV04B (renamed in D1-3 cleanup).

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


def fail(detail):
    raise LocalReleaseFailure('INTEGRITY', detail)


def validate(e, old):
    if (
        type(old) is not FiberElementState
        or old.element is not e
        or len(old.stations) != len(e.rule)
    ):
        fail('history element lineage')
    for s, p in zip(e._stations, old.stations, strict=True):
        if type(p) is not SectionState3D or p.section is not s or len(p.blocks) != len(s.materials):
            fail('history station lineage')
        for m, idx, state in zip(s.materials, s._partitions(), p.blocks, strict=True):
            if (
                type(m) is not SteelHistoryMaterial
                or type(state) is not MaterialState
                or state.schema is not m.schema
                or state.parameter_definition is not m.parameter_definition
                or state.reference_temperature_C != 20.0
                or not np.array_equal(state.material_point_id, s.layout.source_fiber_id[idx])
            ):
                fail('history material lineage')
            if m._envelope.fy20 != 355e6 or m._envelope.E20 != 210e9:
                fail('unregistered steel')
            if any(not np.isfinite(state.field(f.name)).all() for f in state.schema.fields):
                fail('nonfinite committed history')
            if not np.all(state.field('temperature_C') == 20.0) or not np.all(
                state.field('strain_thermal') == 0.0
            ):
                fail('nonambient history')
            p0 = state.field('strain_plastic')
            a0 = state.field('strain_plastic_accumulated')
            if (
                np.any(a0 < np.abs(p0))
                or np.any(a0 > LIMIT)
                or np.any(np.abs(state.field('strain_total')) > LIMIT)
                or not np.isin(state.field('branch'), [0, 1]).all()
            ):
                fail('invalid committed history')


def prospective(m, strain, old_p, old_a):
    """Frozen SteelHistoryMaterial predictor/envelope/increment order, 20 C only."""
    prop = m._envelope.properties(20.0)
    E = prop.E
    pred = E * (float(strain) - float(old_p))
    mag = abs(pred)
    es = min(float(old_a) + mag / E, 0.02)
    ep = prop.ep
    if es <= ep + 4 * math.ulp(ep) and mag <= E * min(es, ep):
        return float(old_a)
    stress = m._envelope.evaluate(es, 20.0).stress
    return float(old_a) + (mag - stress) / E if mag > stress else float(old_a)


def station_check(section, old, strain):
    accum = np.zeros(len(strain))
    blocks = []
    for j, (m, idx, state) in enumerate(
        zip(section.materials, section._partitions(), old.blocks, strict=True)
    ):
        vals = [
            prospective(m, v, p, a)
            for v, p, a in zip(
                np.asarray(strain)[idx],
                state.field('strain_plastic'),
                state.field('strain_plastic_accumulated'),
                strict=True,
            )
        ]
        accum[idx] = vals
        blocks.append(
            dict(
                material=j,
                point_ids=state.material_point_id.tolist(),
                history={f.name: state.field(f.name).tolist() for f in state.schema.fields},
                predicted_accumulated=vals,
            )
        )
    if not np.isfinite(accum).all():
        fail('nonfinite predicted accumulation')
    return accum.tolist(), blocks


def classify(values, accum):
    return classify_strains([*values, *accum])


class HistoryAmbientPrecheck(VirginAmbientPrecheck):
    def __init__(self, release, pose_i, pose_j, parent, dt_s):
        self.release = release
        self.elem = release.element
        self.i = pose_i
        self.j = pose_j
        self.parent = parent
        if (
            type(parent) is not ReleasedFiberState3D
            or parent.owner is not release
            or not math.isfinite(parent.b_rad)
            or dt_s != 1.0
        ):
            fail('history release scope')
        self.validate_parent()

    def validate_parent(self):
        validate(self.elem, self.parent.fiber)

    def __call__(self, b):
        q = super().__call__(b)
        accum = []
        values = []
        for s, section, old in zip(
            q['stations'], self.elem._stations, self.parent.fiber.stations, strict=True
        ):
            a, blocks = station_check(section, old, s['strain'])
            s.update(predicted_accumulated=a, blocks=blocks)
            accum += a
            values += s['strain']
        q.update(status=classify(values, accum), max_predicted_accumulated=max(accum))
        return q

    def verify_payload(self, record, payload):
        super().verify_payload(record, payload)
        for s, out in zip(record['stations'], payload.section_results, strict=True):
            for b, m in zip(s['blocks'], out.material_response, strict=True):
                if not np.array_equal(
                    b['predicted_accumulated'], m.trial_state.field('strain_plastic_accumulated')
                ):
                    fail('prospective history mismatch')


def screen(f, poses, parent, time):
    if (
        parent is not f.committed
        or parent.generation not in (1, 2, 3)
        or parent.time_s != float(parent.generation)
        or time != parent.time_s + 1.0
        or len(poses) != len(parent.poses)
        or len(f.members) != len(parent.histories)
    ):
        fail('unsupported continuation scope')
    members = []
    values = []
    accum = []
    for i, (m, old) in enumerate(zip(f.members, parent.histories, strict=True)):
        e = m.element
        a, b = poses[m.i], poses[m.j]
        if (
            type(a) is not NodePose3D
            or type(b) is not NodePose3D
            or a.reference_position_m != e.frame.origin_m
            or b.reference_position_m != e.frame.end_m
        ):
            fail('history poses')
        if type(e) is ReleasedFiberElement3D:
            q = HistoryAmbientPrecheck(e, a, b, old, time - parent.time_s)(old.b_rad)
            stations = q['stations']
        elif type(e) is AmbientFiberElement3D:
            validate(e, old)
            d, _, _ = basic_kinematics(e.frame, a, b)
            stations = []
            for j, ((xi, _), s, p) in enumerate(
                zip(e.rule, e._stations, old.stations, strict=True)
            ):
                B, _ = basic_interpolation(e.frame.length_m, xi)
                y, z = s.layout.centroid_loc_yz_m.T
                v = (np.column_stack((np.ones(len(y)), z, -y)) @ (B @ d)).tolist()
                acc, blocks = station_check(s, p, v)
                stations.append(
                    dict(
                        station=j,
                        point_ids=s.layout.source_fiber_id.tolist(),
                        strain=v,
                        predicted_accumulated=acc,
                        blocks=blocks,
                    )
                )
        else:
            fail('unsupported element')
        v = [x for s in stations for x in s['strain']]
        ac = [x for s in stations for x in s['predicted_accumulated']]
        values += v
        accum += ac
        members.append(
            dict(
                member=i,
                initial_b_rad=old.b_rad if type(e) is ReleasedFiberElement3D else None,
                status=classify(v, ac),
                stations=stations,
                max_abs_strain=max(map(abs, v)),
                max_predicted_accumulated=max(ac),
            )
        )
    return dict(
        status=classify(values, accum),
        limit=LIMIT,
        buffer=BUFFER,
        max_abs_strain=max(map(abs, values)),
        max_predicted_accumulated=max(accum),
        members=members,
    )


def verify_initial(record, member, payload):
    from ..connections.release_virgin_screen import verify_initial as verify_strains

    verify_strains(record, member, payload)
    for s, out in zip(record['members'][member]['stations'], payload.section_results, strict=True):
        for b, m in zip(s['blocks'], out.material_response, strict=True):
            if not np.array_equal(
                b['predicted_accumulated'], m.trial_state.field('strain_plastic_accumulated')
            ):
                fail('global prospective accumulation mismatch')
