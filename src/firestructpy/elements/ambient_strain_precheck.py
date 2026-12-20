"""Point screen of trial fibre strains for virgin steel at 20 C; not interval bounds.

Rejects only points that are definitely outside, with a preregistered absolute strain buffer.
No calls to element, section or material evaluate/prepare_evaluation.
Origin: FD81 research screen EV03 (renamed in D1-3 cleanup).

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from ..materials.contracts import MaterialState
from ..materials.steel import thermal_strain
from ..materials.steel_batch import SteelHistoryMaterial
from ..sections.fiber3d import SectionState3D
from firestructpy.solve.releases.local_release import LocalReleaseFailure
from .fiber_corotational3d import FiberElementState, basic_interpolation, basic_kinematics
from .frame3d_reference import NodePose3D

LIMIT = 0.15
BUFFER = 1e-10  # engineering separation only; no claim of certified rounding error


def classify_strains(values):
    a = np.asarray(values, dtype=float)
    if not a.size or not np.isfinite(a).all():
        raise LocalReleaseFailure('INTEGRITY', 'nonfinite or empty strain precheck')
    gap = LIMIT - np.abs(a)
    # Any point in the numerical boundary band is uncertain, even if another is outside.
    if np.any(np.abs(gap) <= BUFFER):
        return 'UNCERTAIN'
    if np.any(gap < -BUFFER):
        return 'PRECHECK_OUTSIDE_DOMAIN'
    return 'ELIGIBLE'


class VirginAmbientPrecheck:
    def __init__(self, release, pose_i, pose_j, parent, dt_s):
        self.release = release
        self.elem = release.element
        self.i = pose_i
        self.j = pose_j
        self.parent = parent
        if (
            parent.owner is not release
            or type(parent.fiber) is not FiberElementState
            or parent.fiber.element is not self.elem
            or parent.b_rad != 0.0
            or not math.isfinite(dt_s)
            or dt_s <= 0.0
        ):
            raise LocalReleaseFailure('INTEGRITY', 'unsupported precheck parent')
        if thermal_strain(20.0) != 0.0:
            raise LocalReleaseFailure('INTEGRITY', 'nonzero reference expansion')
        self.validate_parent()

    def validate_parent(self):
        if type(self.parent.fiber.stations) is not tuple or len(self.parent.fiber.stations) != len(
            self.elem.rule
        ):
            raise LocalReleaseFailure('INTEGRITY', 'precheck station coverage')
        for section, old in zip(self.elem._stations, self.parent.fiber.stations, strict=True):
            if (
                type(old) is not SectionState3D
                or old.section is not section
                or type(old.blocks) is not tuple
                or len(old.blocks) != len(section.materials)
            ):
                raise LocalReleaseFailure('INTEGRITY', 'precheck station owner')
            for m, idx, state in zip(
                section.materials, section._partitions(), old.blocks, strict=True
            ):
                if (
                    type(m) is not SteelHistoryMaterial
                    or type(state) is not MaterialState
                    or state.schema != m.schema
                    or state.parameter_definition != m.parameter_definition
                    or state.reference_temperature_C != 20.0
                    or not np.array_equal(
                        state.material_point_id, section.layout.source_fiber_id[idx]
                    )
                ):
                    raise LocalReleaseFailure('INTEGRITY', 'precheck material owner/schema/points')
                for field in state.schema.fields:
                    expected = 20.0 if field.name == 'temperature_C' else 0.0
                    if not np.all(state.field(field.name) == expected):
                        raise LocalReleaseFailure('INTEGRITY', 'nonvirgin history not supported')

    def __call__(self, b):
        self.validate_parent()
        if not math.isfinite(b):
            raise LocalReleaseFailure('NONFINITE', 'precheck coordinate')
        try:
            rotation = (
                self.j.rotation @ Rotation.from_rotvec(b * self.elem.frame.basis[2]).as_matrix()
            )
            end = NodePose3D(
                self.j.reference_position_m, tuple(map(tuple, rotation)), self.j.displacement_m
            )
            d, _, _ = basic_kinematics(self.elem.frame, self.i, end)
            stations = []
            for i, ((xi, _), section, old) in enumerate(
                zip(self.elem.rule, self.elem._stations, self.parent.fiber.stations, strict=True)
            ):
                B, _ = basic_interpolation(self.elem.frame.length_m, xi)
                y, z = section.layout.centroid_loc_yz_m.T
                strain = np.column_stack((np.ones(len(y)), z, -y)) @ (B @ d)
                if not np.isfinite(strain).all():
                    raise LocalReleaseFailure('NONFINITE', 'precheck strain')
                blocks = []
                for j, (idx, state) in enumerate(
                    zip(section._partitions(), old.blocks, strict=True)
                ):
                    blocks.append(
                        dict(
                            material=j,
                            point_ids=state.material_point_id.tolist(),
                            history={
                                f.name: state.field(f.name).tolist() for f in state.schema.fields
                            },
                        )
                    )
                stations.append(
                    dict(
                        station=i,
                        xi=xi,
                        point_ids=section.layout.source_fiber_id.tolist(),
                        strain=strain.tolist(),
                        thermal=[0.0] * len(strain),
                        mechanical=strain.tolist(),
                        margin=(LIMIT - np.abs(strain)).tolist(),
                        blocks=blocks,
                    )
                )
        except LocalReleaseFailure:
            raise
        except (ValueError, ArithmeticError) as exc:
            raise LocalReleaseFailure('INTEGRITY', 'precheck kinematics rejected') from exc
        values = [x for s in stations for x in s['mechanical']]
        return dict(
            status=classify_strains(values),
            limit=LIMIT,
            buffer=BUFFER,
            stations=stations,
            max_abs_strain=max(map(abs, values)),
        )

    def verify_payload(self, record, payload):
        if (
            payload is None
            or payload.base_state is not self.parent.fiber
            or len(payload.section_results) != len(record['stations'])
        ):
            raise LocalReleaseFailure('INTEGRITY', 'precheck payload lineage')
        for s, out in zip(record['stations'], payload.section_results, strict=True):
            if not np.array_equal(s['strain'], out.strain_total):
                raise LocalReleaseFailure('INTEGRITY', 'precheck strain mismatch')
            for b, m in zip(s['blocks'], out.material_response, strict=True):
                if (
                    not np.array_equal(b['point_ids'], m.material_point_id)
                    or not np.all(m.trial_state.field('strain_thermal') == 0.0)
                    or np.any(m.trial_state.field('strain_plastic_accumulated') > LIMIT)
                ):
                    raise LocalReleaseFailure('INTEGRITY', 'precheck material payload mismatch')
