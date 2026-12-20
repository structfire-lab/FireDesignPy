"""Accepted loaded-element cuts at original material stations; diagnostic only.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss

from ..bowing.cut_diagnostics import _real, cut_wrench, fiber_resultants
from ..bowing.distributed_work import distributed_bowing_cut_wrench
from ..bowing.fiber_bowing_corotational3d import FiberBowingCorotational3D
from ..bowing.loaded_equilibrium import LoadedBowingResponse
from ..bowing.section_reconstruction import reconstruct_bowing_field
from ..mixed.fiber_bowing3d import _immutable


@dataclass(frozen=True, slots=True, eq=False)
class LoadedBowingCuts:
    xi: np.ndarray
    positions_m: np.ndarray
    basis_rows: np.ndarray
    external_global_N_Nm: np.ndarray
    external_local_N_Nm: np.ndarray
    fiber_N_Nm: np.ndarray
    fiber_gap_N_Nm: np.ndarray
    independent_global_N_Nm: np.ndarray
    strain_error: float
    closure_m: float
    director_tangent_angle_rad: np.ndarray


def loaded_bowing_cuts(element, response, distributed_loads_N_m):
    """Use net j-end traction plus right-segment distributed load.

    Only original section stations carry stress. The j-end traction is the
    member boundary force, not the full nodal load of a connected structure.
    The second integration uses the independently reconstructed compatible field.
    """
    if (
        type(element) is not FiberBowingCorotational3D
        or type(response) is not LoadedBowingResponse
        or response.trial_state.owner is not element._history
    ):
        raise ValueError('matching loaded bowing element and response required')
    q = _real(distributed_loads_N_m)
    if q.shape != (2, 3):
        raise ValueError('two distributed force vectors required')
    state = response.trial_state
    local = element._history.element
    x = state.internal_coordinates
    kw = dict(bubbles=local.bubbles, stations=len(local.rule))

    def reconstruct(xi=None):
        return reconstruct_bowing_field(
            element.frame, *response.poses, state.basic_deformation, x, xi=xi, **kw
        )

    field = reconstruct()
    end = np.array([response.poses[1].position_m])
    traction = response.net_nodal_force_N_Nm[6:].reshape(1, 6)
    L = element.frame.length_m
    t, w = leggauss(16)
    external, independent, fiber, strain_error = [], [], [], 0.0
    for j, (xi, result) in enumerate(
        zip(field.xi, response.assembly.material.section_results, strict=True)
    ):
        c = field.positions_m[j]
        nodal = cut_wrench(end, traction, c)
        distributed = distributed_bowing_cut_wrench(
            element.frame, *response.poses, x, start_N_m=q[0], end_N_m=q[1], xi=xi, **kw
        )
        external.append(nodal + distributed)
        points = xi + (1 - xi) * (t + 1) / 2
        weights = L * (1 - xi) * w / 2
        positions = reconstruct(points).positions_m
        density = (1 - points[:, None]) * q[0] + points[:, None] * q[1]
        independent.append(
            nodal + np.r_[weights @ density, weights @ np.cross(positions - c, density)]
        )
        layout = result.trial_state.section.layout
        yz = layout.centroid_loc_yz_m
        fiber.append(fiber_resultants(yz, layout.area_m2, result.stress_Pa))
        strain = field.strains[j] @ np.column_stack((np.ones(len(yz)), yz[:, 1], -yz[:, 0])).T
        strain_error = max(strain_error, float(np.max(abs(strain - result.strain_total))))
    external, independent, fiber = map(np.array, (external, independent, fiber))
    axes = field.basis_rows
    local_wrench = np.concatenate(
        (
            np.einsum('nij,nj->ni', axes, external[:, :3]),
            np.einsum('nij,nj->ni', axes, external[:, 3:]),
        ),
        axis=1,
    )
    gap = fiber - local_wrench[:, [0, 4, 5]]
    return LoadedBowingCuts(
        field.xi,
        field.positions_m,
        axes,
        *map(_immutable, (external, local_wrench, fiber, gap, independent)),
        strain_error,
        field.closure_m,
        field.director_tangent_angle_rad,
    )
