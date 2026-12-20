"""Pure final and private-path publication checks for the ambient 3D driver.

Origin: existing FireStructPy FD#77 and D1-3 publication checks at b6f6f40.
Predicates, order and failure messages are retained; no new mechanical derivation.
The caller owns the lock, state assignment and failure classification.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import math

import numpy as np

from firestructpy.elements.connections.joint_spring3d import JointSpring3D
from firestructpy.elements.connections.released_fiber3d import ReleasedFiberElement3D

from ...elements.fiber_corotational3d import (
    FiberElementResponse,
    FiberElementState,
    FiberLineageError,
)
from ...elements.frame3d_reference import NodePose3D
from ...materials.contracts import MaterialResult, MaterialState
from ...sections.fiber3d import SectionResult3D, SectionState3D
from ..releases.local_release import LocalReleaseFailure


def validate_link_publication(
    step,
    members,
    free_dofs,
    link_reduction,
    has_springs,
    *,
    expand_links,
    support_reactions,
    release_balance,
    equilibrium_rtol,
):
    if link_reduction is None:
        if not has_springs:
            return
        error = float(
            np.linalg.norm(
                (np.asarray(step.residual_N_Nm) * np.asarray(step.scale.row))[list(free_dofs)]
            )
        )
    elif expand_links(step.state.poses) != step.state.poses:
        raise FiberLineageError("invalid derived slave pose")
    reduction = link_reduction
    if reduction is not None:
        rr = reduction.pullback_residual(
            tuple(step.state.poses[i] for i in reduction.retained_nodes),
            np.asarray(step.residual_N_Nm),
        )
        free = np.asarray(reduction.free_reduced_dofs, dtype=np.int64)
        retained = np.asarray(reduction.retained_dofs, dtype=np.int64)
        error = float(np.linalg.norm((rr * np.asarray(step.scale.row)[retained])[free]))
    hidden, _ = release_balance(
        members,
        step.responses,
        np.asarray(free_dofs, dtype=np.int64),
        step.scale.row,
        step.scale.work_J,
    )
    if not math.isfinite(error) or math.hypot(error, hidden) > equilibrium_rtol:
        raise LocalReleaseFailure("GLOBAL_TOLERANCE_HOLD", "linked publication equilibrium")
    total = (np.asarray(step.state.loads_N_Nm) + support_reactions(step)).reshape(-1, 6)
    xyz = np.array([p.position_m for p in step.state.poses])
    errors = (
        np.linalg.norm(total[:, :3].sum(axis=0)) / step.scale.force_N,
        np.linalg.norm((np.cross(xyz - xyz[0], total[:, :3]) + total[:, 3:]).sum(axis=0))
        / step.scale.work_J,
    )
    if not all(math.isfinite(e) and e <= equilibrium_rtol for e in errors):
        raise LocalReleaseFailure("GLOBAL_RESULTANT_HOLD", "linked support balance")


def validate_step_lineage(parent, step, members, *, release_publication):
    candidate = step.state
    if (
        step.parent is not parent
        or candidate.generation != parent.generation + 1
        or len(candidate.poses) != len(parent.poses)
        or len(candidate.histories) != len(members)
        or len(step.responses) != len(members)
    ):
        raise ValueError("incomplete or stale committed state")
    for m, old, new, out in zip(
        members, parent.histories, candidate.histories, step.responses, strict=True
    ):
        if type(m.element) is JointSpring3D:
            m.element.validate_publication(
                old, new, out, (candidate.poses[m.i], candidate.poses[m.j])
            )
            continue
        if type(m.element) is ReleasedFiberElement3D:
            release_publication(m, old, new, out, (candidate.poses[m.i], candidate.poses[m.j]))
            continue
        if (
            out.base_state is not old
            or out.trial_state is not new
            or new.element is not m.element
            or out.poses != (candidate.poses[m.i], candidate.poses[m.j])
            or len(new.stations) != len(old.stations)
            or len(out.section_results) != len(old.stations)
        ):
            raise ValueError("invalid final element lineage")
        if any(
            r.base_state is not b or r.trial_state is not t
            for r, b, t in zip(out.section_results, old.stations, new.stations, strict=True)
        ):
            raise ValueError("invalid final station lineage")


def validate_path_endpoint(
    parent, step, time, f, free_dofs, link_reduction, *, state_type, step_type, prescribed=None
):
    state = step.state
    if (
        type(state) is not state_type
        or type(step) is not step_type
        or state.time_s != time
        or state.loads_N_Nm != tuple(f)
        or any(
            type(payload) is not tuple
            for payload in (
                state.poses,
                state.histories,
                state.loads_N_Nm,
                step.responses,
                step.residual_N_Nm,
                step.iterations,
                step.trials,
            )
        )
    ):
        raise FiberLineageError("invalid private step payload or endpoint")
    free = set(free_dofs)
    prescribed = {} if prescribed is None else prescribed
    retained_nodes = None if link_reduction is None else set(link_reduction.retained_nodes)
    for i, (old, new) in enumerate(zip(parent.poses, state.poses, strict=True)):
        if retained_nodes is not None and i not in retained_nodes:
            continue
        if (
            type(new) is not NodePose3D
            or new.reference_position_m != old.reference_position_m
            or any(
                6 * i + j not in free and prescribed.get(6 * i + j, x) != y
                for j, (x, y) in enumerate(zip(old.displacement_m, new.displacement_m, strict=True))
            )
            or (6 * i + 3 not in free and old.rotation_rows != new.rotation_rows)
        ):
            raise FiberLineageError("invalid private step pose or fixed support")


def validate_path_payload(parent, step, members, *, member_type):
    state = step.state
    for member, old, new, response in zip(
        members, parent.histories, state.histories, step.responses, strict=True
    ):
        if type(member.element) is JointSpring3D:
            continue  # complete independent rate-independent response replay above
        if type(member.element) is ReleasedFiberElement3D:
            # _validate_step already validated both retained and inner lineage.
            # Reuse the original detailed path-payload checks on the inner states.
            member = member_type(member.i, member.j, member.element.element)
            old, new, response = old.fiber, new.fiber, response.element_response
        if (
            type(new) is not FiberElementState
            or type(response) is not FiberElementResponse
            or type(new.stations) is not tuple
            or type(response.section_results) is not tuple
            or old.element is not member.element
            or not all(
                type(buf) is bytes for buf in (response._force, response._spatial, response._chart)
            )
        ):
            raise FiberLineageError("invalid private element payload")
        for owner, before, after, station in zip(
            member.element._stations,
            old.stations,
            new.stations,
            response.section_results,
            strict=True,
        ):
            if (
                type(after) is not SectionState3D
                or type(station) is not SectionResult3D
                or before.section is not owner
                or after.section is not owner
                or type(after.blocks) is not tuple
                or type(station.material_response) is not tuple
                or len(after.blocks) != len(before.blocks)
            ):
                raise FiberLineageError("invalid private station payload or owner")
            for original, block, material in zip(
                before.blocks, after.blocks, station.material_response, strict=True
            ):
                if (
                    type(block) is not MaterialState
                    or type(material) is not MaterialResult
                    or material.base_state is not original
                    or material.trial_state is not block
                ):
                    raise FiberLineageError("invalid private material payload")


def validate_path_replay(
    public, final, leaves, attempts, time, target, *, validate_path_step, current_committed
):
    parent = public
    successful = (attempt for attempt in attempts if attempt.failure is None)
    for leaf, attempt in zip(leaves, successful, strict=True):
        if not parent.time_s < attempt.target_time_s:
            raise FiberLineageError("private path time is not strictly increasing")
        validate_path_step(parent, leaf, attempt.target_time_s, attempt.target_loads_N_Nm)
        parent = leaf.state
    if (
        current_committed() is not public
        or final is not parent
        or final.time_s != time
        or final.loads_N_Nm != tuple(target)
    ):
        raise FiberLineageError("incomplete or stale path endpoint")
