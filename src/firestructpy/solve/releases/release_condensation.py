"""Elastic reference stiffness, static condensation, error amplification and FD check.

Used by the scalar released-rotation solver. The reference stiffness uses elastic moduli E(theta)
only and never calls a material return mapping.
Origin: FD81 R4-E C01-B (contract R4-E R04 + R04a); renamed in D1-3 cleanup.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..releases.release_scalar_solver import EPS
from ..releases.release_scalar_solver import PARAMS as SCALAR_PARAMS


@dataclass(frozen=True)
class CondenseParams:
    eps_k: float = SCALAR_PARAMS.eps_k
    gamma_max: float = 2.0**20
    c_in: float = 2.0**6
    c_z: float = 2.0**6
    c_fd: float = 2.0**6
    fd_certify_factor: float = 2.0**10
    h_fd: float = 2.0**-18
    tol_fd: float = 2.0**-16
    tau: float = SCALAR_PARAMS.tau
    k_ref_floor: float = SCALAR_PARAMS.k_ref_floor


PARAMS = CondenseParams()


@dataclass(frozen=True)
class CondenseResult:
    verdict: str
    Kc: object = None
    gamma_amp: float | None = None
    e_rel_est: float | None = None
    terms_norm: float | None = None
    kc_norm: float | None = None


@dataclass(frozen=True)
class FDResult:
    status: str
    reason: str | None = None
    K_fd: float | None = None
    n_fd: float | None = None


def nondimensional_stiffness(k_phys, force_N, length_m, dq=1.0):
    """k_tilde = k_phys * dq**2 / WORK with WORK = FORCE * LENGTH (R04a §3-2)."""
    return float(k_phys) * dq * dq / (float(force_N) * float(length_m))


def check_k_ref(k_ref_nondimensional, params=None):
    p = params or PARAMS
    ok = (
        isinstance(k_ref_nondimensional, (int, float))
        and math.isfinite(k_ref_nondimensional)
        and k_ref_nondimensional > p.k_ref_floor
    )
    return "OK" if ok else "K_REF_INVALID"


def reference_stiffness_fiber_beam(areas_m2, y_m, temperatures_C, length_m, envelope):
    """Released end-rotation stiffness of a prismatic fibre beam, far end fixed,
    elastic moduli only.

    Euler-Bernoulli cubic interpolation, 3-point Gauss-Legendre along the length. Fibre stresses
    are taken as zero (no initial-stress term) and no return mapping is evaluated (R04a §3).
    """
    areas = np.array(areas_m2, dtype=float, copy=True)
    y = np.array(y_m, dtype=float, copy=True)
    temps = np.array(temperatures_C, dtype=float, copy=True)
    moduli = np.array([envelope.properties(float(t)).E for t in temps])
    section = float(np.sum(moduli * areas * y * y))
    length = float(length_m)
    g = math.sqrt(0.6) / 2.0
    xg = length * np.array([0.5 - g, 0.5, 0.5 + g])
    wg = length * np.array([5.0, 8.0, 5.0]) / 18.0
    shape = -4.0 / length + 6.0 * xg / (length * length)
    return float(np.sum(wg * shape * shape)) * section


def _norm(a):
    a = np.atleast_2d(np.asarray(a, dtype=float))
    return float(np.linalg.norm(a, 2))


def condense(K, k_ref, params=None):
    """Static condensation of the last (released) DOF with amplification bookkeeping (R04a §3)."""
    p = params or PARAMS
    # C01-R01 (N03): the reference stiffness is validated first, as in the scalar solver.
    if check_k_ref(k_ref, p) != "OK":
        return CondenseResult("K_REF_INVALID")
    K = np.array(K, dtype=float, copy=True)
    if K.ndim != 2 or K.shape[0] != K.shape[1] or K.shape[0] < 2:
        return CondenseResult("CONTRACT_VIOLATION")
    if not np.isfinite(K).all():
        return CondenseResult("CONDENSATION_NONFINITE")
    krr, krb, kbr, kbb = K[:-1, :-1], K[:-1, -1:], K[-1:, :-1], float(K[-1, -1])
    if abs(kbb) <= p.eps_k * k_ref:
        return CondenseResult("SINGULAR_RELEASED_BLOCK_HOLD")
    nrr, nrb, nbr = _norm(krr), _norm(krb), _norm(kbr)
    with np.errstate(over="ignore", invalid="ignore"):
        coupling = (nrb / abs(kbb)) * nbr
        terms = nrr + coupling
        kc = krr - krb @ (kbr / kbb)
    if not (math.isfinite(terms) and np.isfinite(kc).all()):
        return CondenseResult("CONDENSATION_NONFINITE")
    nc = _norm(kc)
    if nc <= p.c_z * EPS * terms:
        return CondenseResult("CONDENSED_TANGENT_CANCELLATION_HOLD", terms_norm=terms, kc_norm=nc)
    gamma = coupling / nc
    e_rel = p.c_in * EPS * (1.0 + gamma)
    if not gamma <= p.gamma_max:
        return CondenseResult(
            "CONDENSED_TANGENT_ILL_CONDITIONED_HOLD", None, gamma, e_rel, terms, nc
        )
    return CondenseResult("PUBLISHED", kc, gamma, e_rel, terms, nc)


def fd_check(local_residual, q0, Kc, k_ref, K, params=None):
    """Central-difference check of a scalar condensed tangent with resolution limits (R04a §3-5).

    local_residual(q) -> (R_q, branch_signature, scalar Result of the local release solve).
    """
    p = params or PARAMS
    if check_k_ref(k_ref, p) != "OK":
        return FDResult("FD_NOT_CERTIFIABLE", "K_REF_INVALID")
    K = np.asarray(K, dtype=float)
    kc_arr = np.atleast_2d(np.asarray(Kc, dtype=float)) if Kc is not None else None
    if (
        K.ndim != 2
        or K.shape[0] != K.shape[1]
        or K.shape[0] < 2
        or not np.isfinite(K).all()
        or kc_arr is None
        or kc_arr.shape != (K.shape[0] - 1, K.shape[0] - 1)
        or not np.isfinite(kc_arr).all()
        or not math.isfinite(float(q0))
        or float(K[-1, -1]) == 0.0
    ):
        return FDResult("FD_NOT_CERTIFIABLE", "INPUT_INVALID")
    krr, krb, kbr, kbb = K[:-1, :-1], K[:-1, -1:], K[-1:, :-1], float(K[-1, -1])
    h = p.h_fd * max(1.0, abs(float(q0)))
    if not _norm(kbr) * h > p.fd_certify_factor * p.tau:
        return FDResult("FD_NOT_CERTIFIABLE", "LOCAL_TOLERANCE")
    plus = local_residual(float(q0) + h)
    minus = local_residual(float(q0) - h)
    if plus[2].verdict != "ROOT_FOUND" or minus[2].verdict != "ROOT_FOUND":
        return FDResult("FD_NOT_CERTIFIABLE", "LOCAL_SOLVE")
    if plus[1] != minus[1]:
        return FDResult("FD_NOT_CERTIFIABLE", "BRANCH")
    terms = _norm(krr) + (_norm(krb) / abs(kbb)) * _norm(kbr)
    r_local = max(abs(plus[2].r), abs(minus[2].r))
    n_fd = p.c_fd * EPS * terms + _norm(krb) * (r_local / abs(kbb)) / h
    kc = float(np.atleast_2d(Kc)[0, 0])
    k_fd = (plus[0] - minus[0]) / (2.0 * h)
    if not abs(kc) >= p.fd_certify_factor * n_fd:
        return FDResult("FD_NOT_CERTIFIABLE", "RESOLUTION", k_fd, n_fd)
    agree = abs(kc - k_fd) <= p.tol_fd * max(abs(kc), k_ref) + 2.0 * n_fd
    return FDResult("FD_AGREE" if agree else "FD_DISAGREE", None, k_fd, n_fd)
