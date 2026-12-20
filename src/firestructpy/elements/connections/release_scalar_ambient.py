"""Ambient one-end release data for the scalar released-rotation solver.

The reference stiffness is elastic, prismatic, about the local z axis; no
material return mapping is performed. All parent checks read state arrays.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import math

import numpy as np

from firestructpy.solve.releases.local_release import LocalReleaseFailure
from firestructpy.solve.releases.release_domain import committed_history_admissible
from firestructpy.solve.releases.release_equilibrium import solve_scalar_release

from ..._release_trace import payload_record
from ...materials.contracts import MaterialState
from ...materials.steel_batch import SteelHistoryMaterial
from ...sections.fiber3d import SectionState3D


def _parent_snapshot(released, parent):
    element = released.element
    fiber = parent.fiber
    if (
        parent.owner is not released
        or fiber.element is not element
        or len(fiber.stations) != len(element._stations)
    ):
        raise LocalReleaseFailure('INTEGRITY', 'scalar solver incomplete release parent')
    records = []
    for section, state in zip(element._stations, fiber.stations, strict=True):
        if (
            type(state) is not SectionState3D
            or state.section is not section
            or len(state.blocks) != len(section.materials)
        ):
            raise LocalReleaseFailure('INTEGRITY', 'scalar solver station owner or block count')
        for material, ids, block in zip(
            section.materials, section._partitions(), state.blocks, strict=True
        ):
            if type(material) is not SteelHistoryMaterial:
                raise LocalReleaseFailure(
                    'INTEGRITY', 'scalar solver requires SteelHistoryMaterial'
                )
            if (
                type(block) is not MaterialState
                or block.schema != material.schema
                or block.parameter_definition != material.parameter_definition
                or block.parameter_set_id != material.parameter_definition.parameter_set_id
                or block.reference_temperature_C != material.reference_temperature_C
                or not np.array_equal(block.material_point_id, section.layout.source_fiber_id[ids])
                or not np.all(block.temperature_C == 20.0)
                or not committed_history_admissible(
                    block.field('strain_plastic'), block.field('strain_plastic_accumulated')
                )
            ):
                raise LocalReleaseFailure(
                    'INTEGRITY', 'scalar solver invalid ambient committed history'
                )
            records.append(
                (
                    id(state),
                    id(block),
                    block.schema,
                    block.parameter_definition,
                    block.material_point_id.tobytes(),
                    tuple(block.field(field.name).tobytes() for field in block.schema.fields),
                )
            )
    return id(parent), id(fiber), float(parent.b_rad).hex(), tuple(records)


def elastic_release_reference(released):
    """4 sum(E_i A_i y_i^2)/L divided by reference work; positive scalar."""
    element = released.element
    section = element._stations[0]
    if any(type(material) is not SteelHistoryMaterial for material in section.materials):
        raise LocalReleaseFailure('INTEGRITY', 'scalar solver requires SteelHistoryMaterial')
    layout = section.layout
    moduli = np.array([material._envelope.properties(20.0).E for material in section.materials])
    rigidity = float(
        np.sum(moduli[layout.material_index] * layout.area_m2 * layout.centroid_loc_yz_m[:, 0] ** 2)
    )
    work = released.force_scale_N * released.length_scale_m
    return 4.0 * rigidity / (element.frame.length_m * work)


def _branch_signature(response):
    return tuple(
        tuple(map(int, block.field('branch')))
        for station in response.trial_state.stations
        for block in station.blocks
    )


def equilibrate_ambient_release(released, parent, evaluate):
    """Use the existing element kinematics/evaluation closure with the scalar solver opt-in."""
    _parent_snapshot(released, parent)  # independently check full committed history first
    k_ref = elastic_release_reference(released)
    if not math.isfinite(k_ref):
        raise LocalReleaseFailure('INTEGRITY', 'scalar solver nonfinite elastic reference')
    return solve_scalar_release(
        evaluate,
        parent.b_rad,
        k_ref=k_ref,
        parent_snapshot=lambda: _parent_snapshot(released, parent),
        history_admissible=True,
        branch_signature=_branch_signature,
        payload_snapshot=payload_record,
        refine_root=released.refine_root,
    )
