"""Committed-state fingerprints and final released-response lineage checks.

Origin: existing FireStructPy FD#77 ambient Newton and D1-3 release implementation,
relocated from solve/fiber_corotational3d.py at ecc61d7. Fingerprint encoding and
lineage predicates are unchanged software contracts, not a new mechanical law.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import math
import struct
from hashlib import sha256

import numpy as np
from scipy.spatial.transform import Rotation

from firestructpy.elements.connections.joint_spring3d import JointSpringState
from firestructpy.elements.connections.released_fiber3d import (
    ReleasedFiberResponse3D,
    ReleasedFiberState3D,
)
from firestructpy.elements.connections.released_fiber3d import (
    _validate_response as _validate_release_inner,
)

from ...elements.fiber_corotational3d import FiberLineageError


def _state_fingerprint(state):
    digest = sha256(struct.pack("<qd", state.generation, state.time_s))
    digest.update(np.asarray(state.loads_N_Nm, dtype="<f8").tobytes())
    for pose in state.poses:
        digest.update(
            np.asarray((*pose.reference_position_m, *pose.displacement_m), dtype="<f8").tobytes()
        )
        digest.update(pose.rotation.astype("<f8", copy=False).tobytes())
    for element in state.histories:
        if type(element) is JointSpringState:
            digest.update(
                b"joint-spring\x00"
                + struct.pack(
                    "<qdddi",
                    element.generation,
                    element.plastic,
                    element.accumulated,
                    element.deformation,
                    element.branch,
                )
            )
            continue
        if type(element) is ReleasedFiberState3D:
            digest.update(b"released-z\x00" + struct.pack("<d", element.b_rad))
            element = element.fiber
        for station in element.stations:
            for block in station.blocks:
                for values in (
                    block.material_point_id,
                    block.temperature_C,
                    *(block.field(field.name) for field in block.schema.fields),
                ):
                    digest.update(
                        values.astype(values.dtype.newbyteorder("<"), copy=False).tobytes()
                    )
    return digest.hexdigest()


def _release_publication(member, old, new, out, poses):
    el = member.element
    if (
        type(old) is not ReleasedFiberState3D
        or type(new) is not ReleasedFiberState3D
        or type(out) is not ReleasedFiberResponse3D
        or old.owner is not el
        or new.owner is not el
        or out.base_state is not old
        or out.trial_state is not new
        or out.poses != poses
        or not math.isfinite(new.b_rad)
        or old.fiber.element is not el.element
        or new.fiber.element is not el.element
        or not all(type(buf) is bytes for buf in (out._force, out._spatial, out._chart))
    ):
        raise FiberLineageError('invalid final released element lineage')
    inner = out.element_response
    if inner.trial_state is not new.fiber or inner.base_state is not old.fiber:
        raise FiberLineageError('invalid final released material lineage')
    pi, pj = poses
    expected = pj.rotation @ Rotation.from_rotvec(new.b_rad * el.frame.basis[2]).as_matrix()
    end = inner.poses[1]
    if (
        inner.poses[0] is not pi
        or end.reference_position_m != pj.reference_position_m
        or end.displacement_m != pj.displacement_m
        or not np.array_equal(end.rotation, expected)
    ):
        raise FiberLineageError('invalid physical release pose at publication')
    _validate_release_inner(el.element, old.fiber, inner, inner.poses)
