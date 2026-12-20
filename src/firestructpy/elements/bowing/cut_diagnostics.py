"""Ambient free-body and discrete fiber support diagnostics, not a solver or limit state.

Independent statics and bounded linear optimization; see BOWING_CUT_DIAGNOSTICS_SCOPE.md.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import numpy as np


def _real(value):
    raw = np.asarray(value)
    if raw.dtype.kind not in 'iuf':
        raise ValueError('finite real numerical input required')
    with np.errstate(over='ignore', invalid='ignore'):
        result = raw.astype(float, copy=True)
    if not np.isfinite(result).all():
        raise ValueError('finite real numerical input required')
    return result


def _layout(yz_m, area_m2):
    yz, area = _real(yz_m), _real(area_m2)
    if area.ndim != 1 or area.size == 0 or yz.shape != (area.size, 2) or np.any(area <= 0):
        raise ValueError('positive areas and matching yz coordinates required')
    return yz, area


def cut_wrench(positions_m, wrenches_N_Nm, cut_position_m, basis_rows=None):
    """Right free-body external demand at a specified point, optionally in a proper basis."""
    x, w, c = map(_real, (positions_m, wrenches_N_Nm, cut_position_m))
    if x.ndim != 2 or x.shape[1] != 3 or w.shape != (len(x), 6) or c.shape != (3,):
        raise ValueError('matching positions, wrenches and cut point required')
    basis = np.eye(3) if basis_rows is None else _real(basis_rows)
    if (
        basis.shape != (3, 3)
        or not np.allclose(basis @ basis.T, np.eye(3), atol=1e-10, rtol=0.0)
        or abs(np.linalg.det(basis) - 1.0) > 1e-10
    ):
        raise ValueError('proper orthogonal basis required')
    return _real(
        np.r_[basis @ w[:, :3].sum(0), basis @ (w[:, 3:] + np.cross(x - c, w[:, :3])).sum(0)]
    )


def fiber_resultants(yz_m, area_m2, stress_Pa):
    """Integrate [N, My, Mz] with the [1,z,-y] fiber convention."""
    yz, area = _layout(yz_m, area_m2)
    stress = _real(stress_Pa)
    if stress.shape != area.shape:
        raise ValueError('matching stress vector required')
    force = area * stress
    return _real([force.sum(), yz[:, 1] @ force, -yz[:, 0] @ force])


def directional_plastic_support(yz_m, area_m2, yield_Pa, axial_N, direction_yz):
    """Exact discrete support along a unit bending direction at a prescribed axial force.

    A support inequality is necessary, not sufficient for general biaxial membership.
    At nonzero axial force on an asymmetric section the signed support may be negative.
    """
    yz, area = _layout(yz_m, area_m2)
    fy, axial, v = map(_real, (yield_Pa, axial_N, direction_yz))
    if fy.ndim == 0:
        fy = np.full(area.shape, float(fy))
    if (
        fy.shape != area.shape
        or np.any(fy <= 0)
        or axial.ndim != 0
        or v.shape != (2,)
        or abs(np.linalg.norm(v) - 1.0) > 1e-10
    ):
        raise ValueError('positive strengths, scalar axial force and unit direction required')
    bound = _real(area * fy)
    total = float(_real(bound.sum()))
    if total <= 0 or abs(float(axial)) > total + 1e-14 * total:
        raise ValueError('axial demand outside discrete yield bounds')
    remaining = float(np.clip(axial + total, 0.0, 2 * total))
    lever = _real(v[0] * yz[:, 1] - v[1] * yz[:, 0])
    force = -bound.copy()
    for index in np.argsort(-lever, kind='stable'):
        increment = min(2 * bound[index], remaining)
        force[index] += increment
        remaining -= increment
    return float(_real(lever @ force))
