"""Scalar released-rotation solver: bracketed root search with trust region and safe arithmetic.

Selected with ReleasedFiberElement3D(local_solver="scalar"). It does not import local_release,
the release trace or the A09 fixture. All residuals and tangents are nondimensional
(moment / WORK).
Origin: FD81 R4-E C01-A with C01-R01/R02/R03 revisions (contract R4-E R04 + R04a + R04b);
renamed in D1-3 cleanup.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

EPS = 2.0**-52
MIN_NORMAL = 2.2250738585072014e-308
TAU = 1e-10  # equal to the existing local-release tolerance; restated, not imported


class PointDomainRejected(Exception):
    """The only recoverable evaluation failure (R04b §2.2): a new trial point outside the physical
    admissible domain, classified by the element adapter. Every other exception is fatal."""

    def __init__(self, code, detail=""):
        self.code = str(code)
        self.detail = str(detail)
        super().__init__(f"{self.code}: {self.detail}")


@dataclass(frozen=True)
class Params:
    tau: float = TAU
    eps_k: float = 64.0 * EPS
    delta_b_max: float = math.pi / 4
    delta_w: float = 2.0**-10
    delta_min: float = 2.0**-20
    eta0: float = 1e-4
    eta1: float = 0.25
    eta2: float = 0.75
    gamma_s: float = 0.25
    gamma_e: float = 2.0
    tr_budget: int = 40
    c_p: float = 64.0
    c_a: float = 64.0
    c_lm: float = 2.0**10
    k_ref_floor: float = 2.0**-40
    stage2_j: tuple = tuple(range(12, 1, -1))
    stage3_points: int = 513
    w_abs: float = 2.0**-60
    bisection_max: int = 96
    n_d: int = 8
    contract_ratio: float = 1.0 / 16.0
    noncontract_ratio: float = 0.5
    j_min: float = max(16.0 * TAU, 2.0**-30)
    d_root: float = 2.0**-20
    N_total: int = 800


PARAMS = Params()


@dataclass(frozen=True)
class ScalarEval:
    """r, k nondimensional. e_r: uncertified noise estimate (used for reduction floors and the
    noise-limited root test). e_r_cert: certified absolute error bound on r (C01-R01, N04).
    branch: state signature (diagnostic only). discontinuity_evidence: independent evidence
    token; a confirmed discontinuity needs the same non-None token at both bracket ends (N01)."""

    r: float
    k: float
    branch: object = None
    e_r: float | None = None
    e_r_cert: float | None = None
    discontinuity_evidence: object = None


@dataclass(frozen=True)
class Certificate:
    L: float
    e: float


@dataclass(frozen=True)
class BracketMemory:
    key: tuple
    b_lo: float
    r_lo: float
    b_hi: float
    r_hi: float


@dataclass(frozen=True)
class Step:
    b: float
    r: float
    k: float
    decision: str
    s: float = 0.0
    t: float = 0.0
    pred: float = 0.0
    ared: float | None = None
    rho: float | None = None
    accepted: bool = False
    trial_evaluated: bool = False
    b_trial: float | None = None
    r_trial: float | None = None
    delta_after: float | None = None
    trial_rejected: bool = False

    def numeric_values(self):
        return [
            v
            for v in (
                self.b,
                self.r,
                self.k,
                self.s,
                self.t,
                self.pred,
                self.ared,
                self.rho,
                self.b_trial,
                self.r_trial,
                self.delta_after,
            )
            if isinstance(v, float)
        ]


@dataclass(frozen=True)
class Result:
    verdict: str
    subreason: str | None = None
    b: float | None = None
    r: float | None = None
    k: float | None = None
    evaluations: int = 0
    evaluated_b: tuple = ()
    history: tuple = ()
    diagnostics: tuple = ()
    roots: tuple = ()
    window_search_called: bool = False
    rho_computed: bool = False
    outcomes: tuple = field(default=())
    rejected: tuple = ()
    fatal: tuple = ()
    uniqueness: str = "NOT_CERTIFIED"
    attempts: int = 0
    fingerprint_errors: tuple = ()

    def digest_payload(self):
        def h(v):
            return v.hex() if isinstance(v, float) else v

        payload = {
            "verdict": self.verdict,
            "subreason": self.subreason,
            "b": h(self.b),
            "r": h(self.r),
            "k": h(self.k),
            "evaluations": self.evaluations,
            "evaluated_b": [h(b) for b in self.evaluated_b],
            "diagnostics": list(self.diagnostics),
            "roots": [h(b) for b in self.roots],
            "outcomes": [[o[0], h(o[1])] for o in self.outcomes],
        }
        # R04b: keys are added only when present, so results without rejections keep the R01 form.
        if self.rejected:
            payload["rejected"] = [[h(b), c] for b, c in self.rejected]
        if self.fatal:
            payload["fatal"] = list(self.fatal)
        if self.fingerprint_errors:
            payload["attempts"] = self.attempts
            payload["fingerprint_errors"] = list(self.fingerprint_errors)
        return payload


class _BudgetExhausted(Exception):
    pass


class _Nonfinite(Exception):
    pass


class _ContractViolation(Exception):
    pass


class _Rejected(Exception):
    def __init__(self, b, code):
        self.b = b
        self.code = code
        super().__init__(code)


class _Fatal(Exception):
    def __init__(self, exc):
        self.exc = exc
        super().__init__(f"{type(exc).__name__}: {exc}")


class _StateChanged(Exception):
    pass


class _Budget:
    """Actual evaluator calls and attempts are distinct; rejected coordinates persist per solve."""

    def __init__(self, evaluate, limit, fingerprint=None):
        self.evaluate = evaluate
        self.limit = limit
        self.count = 0
        self.attempts = 0
        self.points = []
        self.fingerprint = fingerprint
        self.rejected = []
        self.accepted = {}
        self.fatal = []
        self.fingerprint_errors = []
        self.brackets = {}  # outcome index -> original interval, for terminal revalidation
        self.window_called = False

    def _fp_error(self, exc, phase, b, status, evaluation_error=None):
        self.fingerprint_errors.append(
            {
                "phase": phase,
                "b": b,
                "attempt": self.attempts,
                "evaluation_status": status,
                "error_type": type(exc).__name__,
                "error": str(exc)[:200],
                "evaluation_error": evaluation_error,
            }
        )
        self.fatal.append((type(exc).__name__, f"FINGERPRINT_{phase.upper()}: {exc}"[:200]))
        raise _Fatal(exc) from None

    def __call__(self, b, *, memory_r=None):
        if self.count >= self.limit:
            raise _BudgetExhausted
        b = float(b)
        self.attempts += 1
        try:
            before = self.fingerprint() if self.fingerprint is not None else None
        except Exception as exc:
            self._fp_error(exc, "before", b, "not_called")
        self.count += 1
        self.points.append(b)
        error = None
        e = None
        try:
            e = self.evaluate(b)
            status = "accepted"
        except PointDomainRejected as exc:
            error, status = exc, "rejected"
        except Exception as exc:
            error, status = exc, "fatal"
        if self.fingerprint is not None:
            detail = (
                None
                if error is None
                else {"type": type(error).__name__, "message": str(error)[:200]}
            )
            try:
                after = self.fingerprint()
            except Exception as exc:
                self._fp_error(exc, "after", b, status, detail)
            try:
                changed = bool(after != before)
            except Exception as exc:
                self._fp_error(exc, "compare", b, status, detail)
            if changed:
                raise _StateChanged
        if status == "rejected":
            self.rejected.append((b, error.code))
            if b in self.accepted and memory_r is None:
                raise _ContractViolation("REPEATED_POINT_ACCEPTED_REJECTED")
            raise _Rejected(b, error.code) from None
        if status == "fatal":
            self.fatal.append((type(error).__name__, str(error)[:200]))
            raise _Fatal(error) from None
        if type(e) is not ScalarEval:
            raise _ContractViolation("evaluate must return ScalarEval")
        if not (math.isfinite(e.r) and math.isfinite(e.k)) or any(
            v is not None and not (math.isfinite(v) and v >= 0.0) for v in (e.e_r, e.e_r_cert)
        ):
            raise _Nonfinite
        if memory_r is not None and float(e.r).hex() != float(memory_r).hex():
            return e  # caller reports stored-memory mismatch before repeated-point check
        if any(x == b for x, _ in self.rejected):
            raise _ContractViolation("REPEATED_POINT_REJECTED_ACCEPTED")
        if b in self.accepted:
            old = self.accepted[b]
            if (float(old.r).hex(), float(old.k).hex()) != (float(e.r).hex(), float(e.k).hex()):
                raise _ContractViolation("REPEATED_POINT_VALUE_MISMATCH")
        self.accepted[b] = e
        return e


def _e_r(e):
    default = 4.0 * EPS + 4.0 * EPS * abs(e.r)
    return max(v for v in (e.e_r, e.e_r_cert, default) if v is not None)


def root_status(e, params=None):
    """None if |r| > TAU; otherwise ROOT, ROOT_NOT_CERTIFIED_HOLD or ROOT_WITHIN_NOISE_HOLD (N04).
    TAU itself is unchanged; a certified bound must satisfy |r| + e_r_cert <= TAU."""
    p = params or PARAMS
    if not abs(e.r) <= p.tau:
        return None
    if e.e_r_cert is not None and not abs(e.r) + e.e_r_cert <= p.tau:
        return "ROOT_NOT_CERTIFIED_HOLD"
    if e.e_r is not None and e.e_r > p.tau:
        return "ROOT_WITHIN_NOISE_HOLD"
    return "ROOT"


def tr_step(r, k, delta, room_pos, room_neg, k_ref, params=None):
    """One trust-region model step on the intersection of |s|<=delta and the window (R04a §2)."""
    p = params or PARAMS
    if abs(k) <= p.eps_k * k_ref:
        return dict(
            decision="SINGULAR", s=0.0, t=0.0, pred=0.0, window_limited=False, delta_eff=0.0
        )
    d = 1.0 if (r > 0) != (k > 0) else -1.0
    room = room_pos if d > 0 else room_neg
    window_limited = room < delta
    delta_eff = min(delta, room)
    if window_limited and delta_eff < p.delta_min:
        return dict(
            decision="WINDOW_STOP", s=0.0, t=0.0, pred=0.0, window_limited=True, delta_eff=delta_eff
        )
    if abs(r) >= abs(k) * delta_eff:
        s = d * delta_eff
        t = (abs(k) * delta_eff) / abs(r)
        decision = "CLIP"
    else:
        s = -r / k
        t = 1.0
        decision = "NEWTON"
    if s == 0.0 or abs(s) < MIN_NORMAL:
        decision = "STEP_UNDERFLOW"
    pred = t * (1.0 - 0.5 * t)
    return dict(
        decision=decision, s=s, t=t, pred=pred, window_limited=window_limited, delta_eff=delta_eff
    )


def ared_terms(r, r_new, e_r, params=None):
    """Scaled actual reduction and its noise floor without forming r**2 (R04a §2)."""
    p = params or PARAMS
    ar, an = abs(r), abs(r_new)
    if an < ar:
        u = an / ar
        return dict(
            kind="DECREASE",
            ared=0.5 * (1.0 - u) * (1.0 + u),
            floor=0.5 * p.c_a * EPS + e_r / ar,
            resolution=0.5 * (1.0 - u) * (1.0 + u) <= 0.5 * p.c_a * EPS + e_r / ar,
        )
    u = ar / an
    mag = 0.5 * (1.0 - u) * (1.0 + u)
    floor = 0.5 * p.c_a * EPS * u * u + u * (e_r / an)
    return dict(kind="INCREASE", ared=-mag, floor=floor, resolution=mag <= floor)


def clip_step(r, k, delta_eff):
    """Exact minimiser of 0.5*(r+k*s)**2 over |s|<=delta_eff (k != 0)."""
    d = 1.0 if (r > 0) != (k > 0) else -1.0
    if abs(r) >= abs(k) * delta_eff:
        return d * delta_eff
    return -r / k


def lm_step(r, k, delta_eff):
    """Levenberg-Marquardt step with mu from the secular equation (documentation and tests only)."""
    mu = max(0.0, abs(k * r) / delta_eff - k * k)
    return -k * r / (k * k + mu)


def classify_bisection(J, r_lo, r_hi, br_lo, br_hi, params=None, ev_lo=None, ev_hi=None):
    """Resolution limit versus discontinuity after bisection stops (R04a §1, C01-R01 N01).

    A branch-signature change is diagnostic only. The confirmed verdict needs the same non-None
    independent evidence token at both ends; otherwise a non-contracting jump stays SUSPECT."""
    p = params or PARAMS
    if len(J) < p.n_d + 1:
        return "RESOLUTION_LIMIT_HOLD"
    last, ref = J[-1], J[-1 - p.n_d]
    if last <= ref * p.contract_ratio:
        return "RESOLUTION_LIMIT_HOLD"
    if last > ref * p.noncontract_ratio and min(abs(r_lo), abs(r_hi)) > p.j_min:
        if ev_lo is not None and ev_lo == ev_hi:
            return "BRACKET_ACROSS_DISCONTINUITY_HOLD"
        return "DISCONTINUITY_SUSPECT_HOLD"
    return "RESOLUTION_LIMIT_HOLD"


def certify_no_root_report(samples, certificate, window=None, params=None):
    """(certified, reason). Checks certificate validity, samples, coverage, sign change and the
    consistency of L and e with the observed variation before the cell test (C01-R01, N05)."""
    if certificate is None:
        return False, "NO_CERTIFICATE"
    L, e = certificate.L, certificate.e
    if not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in (L, e)):
        return False, "INVALID_CERTIFICATE"
    pts = list(samples)
    if (
        len(pts) < 2
        or not all(math.isfinite(b) and math.isfinite(r) for b, r in pts)
        or not all(b0 < b1 for (b0, _), (b1, _) in zip(pts, pts[1:], strict=False))
    ):
        return False, "INVALID_SAMPLES"
    if window is not None and not (pts[0][0] == window[0] and pts[-1][0] == window[1]):
        return False, "INCOMPLETE_COVERAGE"
    if any(r == 0.0 for _, r in pts) or len({r > 0 for _, r in pts}) > 1:
        return False, "SIGN_CHANGE"
    for (b0, r0), (b1, r1) in zip(pts, pts[1:], strict=False):
        slack = 4.0 * EPS * (abs(r0) + abs(r1))
        if abs(r1 - r0) > L * (b1 - b0) + 2.0 * e + slack:
            return False, "CERTIFICATE_INCONSISTENT"
    for (b0, r0), (b1, r1) in zip(pts, pts[1:], strict=False):
        if not min(abs(r0) - e, abs(r1) - e) > L * (b1 - b0) / 2:
            return False, "NOT_CERTIFIED"
    return True, "CERTIFIED"


def certify_no_root(samples, certificate, params=None):
    """Boolean form of certify_no_root_report (no coverage check)."""
    return certify_no_root_report(samples, certificate, None, params)[0]


def _window_bounds(b0, p):
    half = math.pi - p.delta_w
    return b0 - half, b0 + half


def _root_verdict(e, k_ref, p):
    status = root_status(e, p)
    if status not in (None, "ROOT"):
        return status
    return "ROOT_FOUND_ILL_CONDITIONED_HOLD" if abs(e.k) <= p.eps_k * k_ref else "ROOT_FOUND"


def _bisect(budget, a, c, p, diag=None):
    (lo_b, lo_e), (hi_b, hi_e) = sorted((a, c), key=lambda x: x[0])
    if _inside_rejected(budget, lo_b, hi_b):
        if diag is not None and "SIGN_CHANGE_ACROSS_DOMAIN_GAP" not in diag:
            diag.append("SIGN_CHANGE_ACROSS_DOMAIN_GAP")
        return ("BRACKET_DOMAIN_GAP_HOLD", lo_b, lo_e)
    J = [0.5 * abs(lo_e.r) + 0.5 * abs(hi_e.r)]
    for _ in range(p.bisection_max):
        if hi_b - lo_b <= p.w_abs:
            break
        m = lo_b + (hi_b - lo_b) / 2
        if not lo_b < m < hi_b:
            break
        try:
            em = budget(m)
        except _Rejected:
            # R04b §4.1: a rejected midpoint leaves the bracket unresolved; no value is imputed.
            if diag is not None and "BISECTION_MIDPOINT_REJECTED" not in diag:
                diag.append("BISECTION_MIDPOINT_REJECTED")
            return ("BRACKET_DOMAIN_GAP_HOLD", lo_b, lo_e)
        status = root_status(em, p)
        if status == "ROOT":
            return ("ROOT", m, em)
        if status is not None:
            return (status, m, em)
        if (em.r < 0) == (lo_e.r < 0):
            lo_b, lo_e = m, em
        else:
            hi_b, hi_e = m, em
        J.append(0.5 * abs(lo_e.r) + 0.5 * abs(hi_e.r))
    if (
        diag is not None
        and lo_e.branch is not None
        and hi_e.branch is not None
        and (lo_e.branch != hi_e.branch)
        and "BRANCH_SIGNATURE_CHANGED" not in diag
    ):
        diag.append("BRANCH_SIGNATURE_CHANGED")
    kind = classify_bisection(
        J,
        lo_e.r,
        hi_e.r,
        lo_e.branch,
        hi_e.branch,
        p,
        lo_e.discontinuity_evidence,
        hi_e.discontinuity_evidence,
    )
    return (kind, lo_b, lo_e)


def _sign_pairs(points, p):
    """Adjacent sign changes; points are (b, ScalarEval or None) and None is a rejected point.

    R04b §4.2: pairs are formed only between neighbours in the full ordered sample list, so a
    rejected point between two accepted points is a barrier and never bridged."""
    out = []
    for (b1, e1), (b2, e2) in zip(points, points[1:], strict=False):
        if e1 is None or e2 is None:
            continue
        if abs(e1.r) > p.tau and abs(e2.r) > p.tau and (e1.r < 0) != (e2.r < 0):
            out.append(((b1, e1), (b2, e2)))
    return out


def _gap_crossings(points, p):
    """Sign changes between accepted points that are separated only by rejected points."""
    acc = [(b, e) for b, e in points if e is not None]
    n = 0
    for (b1, e1), (b2, e2) in zip(acc, acc[1:], strict=False):
        if (
            abs(e1.r) > p.tau
            and abs(e2.r) > p.tau
            and (e1.r < 0) != (e2.r < 0)
            and any(e is None and b1 < b < b2 for b, e in points)
        ):
            n += 1
    return n


def _sample(budget, b, samples):
    try:
        samples[b] = budget(b)
    except _Rejected:
        samples[b] = None


def _inside_rejected(budget, lo, hi):
    return any(lo <= b <= hi for b, _ in budget.rejected)


def _barrier_points(points, budget):
    """Keep the stage's accepted sample range; inject only globally known barriers."""
    samples = dict(points)
    if samples:
        lo, hi = min(samples), max(samples)
        for b, _ in budget.rejected:
            if lo <= b <= hi:
                samples[b] = None
    return sorted(samples.items())


def _revalidate_outcomes(budget, outcomes, diag):
    for i, (lo, hi) in budget.brackets.items():
        if (
            i < len(outcomes)
            and outcomes[i][0] != "BRACKET_DOMAIN_GAP_HOLD"
            and _inside_rejected(budget, lo, hi)
        ):
            old = outcomes[i]
            outcomes[i] = ("BRACKET_DOMAIN_GAP_HOLD", *old[1:])
            if old[0] == "ROOT" and "ROOT_CANDIDATE_IN_GAP_BRACKET" not in diag:
                diag.append("ROOT_CANDIDATE_IN_GAP_BRACKET")


def _window(
    budget,
    center,
    e_center,
    b0,
    k_ref,
    key,
    memory,
    certificate,
    p,
    diag,
    history,
    sub,
    rho_any,
    outcomes,
):
    budget.window_called = True
    lo, hi = _window_bounds(b0, p)
    intervals = []
    memory_bracket = None
    if memory is not None:
        # C01-R01 (N02): every static check runs before any state evaluation.
        values = (memory.b_lo, memory.r_lo, memory.b_hi, memory.r_hi)
        if tuple(memory.key) != tuple(key):
            idx = next(
                (i for i, (a, b) in enumerate(zip(memory.key, key, strict=False)) if a != b),
                min(len(memory.key), len(key)),
            )
            diag.append(f"BRACKET_KEY_MISMATCH:K{idx + 1}")
        elif not all(isinstance(v, float) and math.isfinite(v) for v in values):
            diag.append("BRACKET_MEMORY_NONFINITE")
        elif not memory.b_lo < memory.b_hi:
            diag.append("BRACKET_MEMORY_ORDER")
        elif not (lo <= memory.b_lo and memory.b_hi <= hi):
            diag.append("BRACKET_MEMORY_OUTSIDE_WINDOW")
        elif not (
            (memory.r_lo < 0) != (memory.r_hi < 0)
            and min(abs(memory.r_lo), abs(memory.r_hi)) > p.tau
        ):
            diag.append("BRACKET_MEMORY_NO_SIGN_CHANGE")
        else:
            # R04b §4.1: endpoints are re-evaluated one at a time; a rejection means the same
            # state no longer reproduces the record.
            try:
                ea = budget(memory.b_lo, memory_r=memory.r_lo)
                eb = budget(memory.b_hi, memory_r=memory.r_hi)
            except _Rejected:
                diag.append("BRACKET_STATE_MISMATCH")
                return _result(
                    "BRACKET_STATE_MISMATCH_HOLD",
                    sub,
                    None,
                    None,
                    budget,
                    history,
                    diag,
                    (),
                    True,
                    rho_any,
                    outcomes,
                )
            if ea.r.hex() != float(memory.r_lo).hex() or eb.r.hex() != float(memory.r_hi).hex():
                diag.append("BRACKET_STATE_MISMATCH")
                return _result(
                    "BRACKET_STATE_MISMATCH_HOLD",
                    sub,
                    None,
                    None,
                    budget,
                    history,
                    diag,
                    (),
                    True,
                    rho_any,
                    outcomes,
                )
            diag.append("BRACKET_MEMORY_USED")
            memory_bracket = (memory.b_lo, memory.b_hi)
            if _inside_rejected(budget, memory.b_lo, memory.b_hi):
                outcomes.append(("BRACKET_DOMAIN_GAP_HOLD", memory.b_lo))
            else:
                diag.append("MEMORY_REFINED_FIRST")
                kind, b, e = _bisect(budget, (memory.b_lo, ea), (memory.b_hi, eb), p, diag)
                outcomes.append((kind, b, e))
            budget.brackets[len(outcomes) - 1] = memory_bracket
            intervals.append(memory_bracket)
    samples = {center: e_center}
    for j in p.stage2_j:
        for sign in (1.0, -1.0):
            b = center + sign * math.ldexp(math.pi, -j)
            if lo <= b <= hi and b not in samples:
                _sample(budget, b, samples)
    points = _barrier_points(samples.items(), budget)
    zeros = [(b, e) for b, e in points if e is not None and root_status(e, p) is not None]
    pairs = _sign_pairs(points, p)
    crossings = _gap_crossings(points, p)
    grid = None
    if not intervals and not pairs and not zeros:
        n = p.stage3_points
        grid = []
        for i in range(n):
            b = hi if i == n - 1 else min(hi, max(lo, lo + i * ((hi - lo) / (n - 1))))
            try:
                grid.append((b, budget(b)))
            except _Rejected:
                grid.append((b, None))
        grid_points = _barrier_points(grid, budget)
        zeros = [(b, e) for b, e in grid_points if e is not None and root_status(e, p) is not None]
        pairs = _sign_pairs(grid_points, p)
        crossings += _gap_crossings(grid_points, p)
        diag.append("STAGE3_SCANNED")
    if crossings:
        diag.append("SIGN_CHANGE_ACROSS_DOMAIN_GAP")
    for b, e in zeros:
        status = root_status(e, p)
        outcomes.append(("ROOT" if status == "ROOT" else status, b, e))
    for a, c in pairs:
        interval = tuple(sorted((a[0], c[0])))
        outcomes.append(_bisect(budget, a, c, p, diag))
        budget.brackets[len(outcomes) - 1] = interval
    _revalidate_outcomes(budget, outcomes, diag)
    if budget.rejected and "DOMAIN_REJECTED" not in diag:
        diag.append("DOMAIN_REJECTED")
    if not outcomes:
        if (
            grid is not None
            and not budget.rejected
            and certify_no_root_report([(b, e.r) for b, e in grid], certificate, (lo, hi), p)[0]
        ):
            return _result(
                "NO_EQUILIBRIUM_CERTIFIED",
                sub,
                None,
                None,
                budget,
                history,
                diag,
                (),
                True,
                rho_any,
                outcomes,
            )
        if budget.rejected and certificate is not None:
            diag.append("NO_ROOT_CERTIFICATION_BLOCKED_BY_DOMAIN_GAP")
        return _result(
            "ROOT_NOT_FOUND_IN_WINDOW",
            sub,
            None,
            None,
            budget,
            history,
            diag,
            (),
            True,
            rho_any,
            outcomes,
        )
    roots = []
    for o in sorted((o for o in outcomes if o[0] == "ROOT"), key=lambda o: o[1]):
        if not roots or o[1] - roots[-1][0] > p.d_root:
            roots.append((o[1], o[2]))
    others = [o for o in outcomes if o[0] != "ROOT"]
    root_bs = tuple(b for b, _ in roots)
    if len(roots) >= 2 or (roots and others) or len(others) >= 2:
        return _result(
            "MULTIPLE_ROOTS_HOLD",
            sub,
            None,
            None,
            budget,
            history,
            diag,
            root_bs,
            True,
            rho_any,
            outcomes,
        )
    if roots:
        b, e = roots[0]
        return _result(
            _root_verdict(e, k_ref, p),
            sub,
            b,
            e,
            budget,
            history,
            diag,
            root_bs,
            True,
            rho_any,
            outcomes,
        )
    kind = others[0][0]
    return _result(kind, sub, None, None, budget, history, diag, (), True, rho_any, outcomes)


def _result(verdict, sub, b, e, budget, history, diag, roots, called, rho_any, outcomes=()):
    return Result(
        verdict=verdict,
        subreason=sub,
        b=b,
        r=None if e is None else e.r,
        k=None if e is None else e.k,
        evaluations=budget.count,
        evaluated_b=tuple(budget.points),
        history=tuple(history),
        diagnostics=tuple(diag),
        roots=tuple(roots),
        window_search_called=called,
        rho_computed=rho_any,
        outcomes=tuple((o[0], o[1]) for o in outcomes),
        rejected=tuple(budget.rejected),
        fatal=tuple(budget.fatal),
        attempts=budget.attempts,
        fingerprint_errors=tuple(budget.fingerprint_errors),
    )


def _terminal(exc, sub, budget, history, diag, called, rho_any, outcomes):
    """Map an internal terminal exception to a verdict, keeping history and partial outcomes."""
    _revalidate_outcomes(budget, outcomes, diag)
    if budget.fingerprint_errors:
        called = called or budget.window_called
    if isinstance(exc, _BudgetExhausted):
        return _result(
            "BUDGET_EXHAUSTED_HOLD",
            sub,
            None,
            None,
            budget,
            history,
            diag,
            (),
            called,
            rho_any,
            outcomes,
        )
    if isinstance(exc, _Nonfinite):
        return _result(
            "NONFINITE_INPUT", sub, None, None, budget, history, diag, (), called, rho_any, outcomes
        )
    if isinstance(exc, _StateChanged):
        diag.append("STATE_CHANGED")
        return _result(
            "STATE_CHANGED_FATAL",
            sub,
            None,
            None,
            budget,
            history,
            diag,
            (),
            called,
            rho_any,
            outcomes,
        )
    if isinstance(exc, _Fatal):
        diag.append(f"FATAL:{type(exc.exc).__name__}")
        return _result(
            "FATAL_EVALUATION",
            sub,
            None,
            None,
            budget,
            history,
            diag,
            (),
            called,
            rho_any,
            outcomes,
        )
    diag.append(str(exc))
    return _result(
        "CONTRACT_VIOLATION", sub, None, None, budget, history, diag, (), called, rho_any, outcomes
    )


_TERMINAL = (_BudgetExhausted, _Nonfinite, _StateChanged, _Fatal, _ContractViolation)


def window_search(
    evaluate,
    center,
    e_center,
    b0,
    *,
    k_ref,
    key,
    memory=None,
    certificate=None,
    params=None,
    subreason=None,
    state_fingerprint=None,
):
    """Window search on its own (stage 1 memory, stage 2 bounded-search points, stage 3 grid)."""
    p = params or PARAMS
    budget = _Budget(evaluate, p.N_total, state_fingerprint)
    diag, outcomes = [], []
    if not (isinstance(k_ref, (int, float)) and math.isfinite(k_ref) and k_ref > p.k_ref_floor):
        return _result("K_REF_INVALID", subreason, None, None, budget, [], diag, (), True, False)
    try:
        center, b0 = float(center), float(b0)
        if not (math.isfinite(center) and math.isfinite(b0)):
            raise _Nonfinite
        lo, hi = _window_bounds(b0, p)
        if not lo <= center <= hi:
            raise _ContractViolation("EXTERNAL_CENTER_OUTSIDE_WINDOW")
        if type(e_center) is not ScalarEval:
            raise _ContractViolation("center must be ScalarEval")
        if not (math.isfinite(e_center.r) and math.isfinite(e_center.k)) or any(
            v is not None and not (math.isfinite(v) and v >= 0.0)
            for v in (e_center.e_r, e_center.e_r_cert)
        ):
            raise _Nonfinite
        budget.accepted[center] = e_center  # caller's observed point; no new evaluation/count
        return _window(
            budget,
            center,
            e_center,
            b0,
            k_ref,
            tuple(key),
            memory,
            certificate,
            p,
            diag,
            [],
            subreason,
            False,
            outcomes,
        )
    except _TERMINAL as exc:
        return _terminal(exc, subreason, budget, [], diag, True, False, outcomes)


def solve(evaluate, b0, *, k_ref, key, certificate=None, params=None, state_fingerprint=None):
    """Trust-region released-rotation solve with window-search hand-over (R04 + R04a + R04b)."""
    p = params or PARAMS
    b0 = float(b0)
    budget = _Budget(evaluate, p.N_total, state_fingerprint)
    diag, history, outcomes = [], [], []
    if not (isinstance(k_ref, (int, float)) and math.isfinite(k_ref) and k_ref > p.k_ref_floor):
        return _result("K_REF_INVALID", None, None, None, budget, history, diag, (), False, False)
    lo, hi = _window_bounds(b0, p)
    rho_any = False
    sub = None
    try:
        b = b0
        try:
            e = budget(b)
        except _Rejected:
            return _result(
                "INITIAL_POINT_DOMAIN_REJECTED_HOLD",
                None,
                None,
                None,
                budget,
                history,
                diag,
                (),
                False,
                False,
            )
        memory = None
        delta = None
        for _ in range(p.tr_budget):
            if root_status(e, p) is not None:
                return _result(
                    _root_verdict(e, k_ref, p),
                    None,
                    b,
                    e,
                    budget,
                    history,
                    diag,
                    (b,),
                    False,
                    rho_any,
                )
            r, k = e.r, e.k
            if delta is None and abs(k) > p.eps_k * k_ref:
                delta = p.delta_b_max if abs(r) >= abs(k) * p.delta_b_max else abs(r) / abs(k)
            step = tr_step(
                r, k, delta if delta is not None else p.delta_b_max, hi - b, b - lo, k_ref, p
            )
            dec = step["decision"]
            if dec == "SINGULAR":
                history.append(Step(b, r, k, dec))
                sub = "SINGULAR_TANGENT"
                break
            if dec == "WINDOW_STOP":
                history.append(Step(b, r, k, dec))
                sub = "ROOT_OUTSIDE_WINDOW_SUSPECT"
                break
            if dec == "STEP_UNDERFLOW":
                history.append(Step(b, r, k, dec, s=step["s"], t=step["t"], pred=step["pred"]))
                diag.append("STEP_UNDERFLOW")
                sub = "STEP_UNDERFLOW"
                break
            if step["pred"] <= 0.5 * p.c_p * EPS:
                history.append(Step(b, r, k, dec, s=step["s"], t=step["t"], pred=step["pred"]))
                diag.append("PRED_BELOW_RESOLUTION")
                sub = "PRED_BELOW_RESOLUTION"
                break
            if dec == "CLIP" and step["window_limited"]:
                bt = hi if step["s"] > 0 else lo
            else:
                bt = b + step["s"]
            if not lo <= bt <= hi:
                raise _ContractViolation("trial outside window")
            count_before = budget.count
            try:
                et = budget(bt)
            except _Rejected:
                # R04b §3: keep b, r, k and state; no ared, no rho; shrink on the actual step.
                delta = p.gamma_s * abs(bt - b)
                history.append(
                    Step(
                        b,
                        r,
                        k,
                        dec,
                        step["s"],
                        step["t"],
                        step["pred"],
                        None,
                        None,
                        False,
                        True,
                        bt,
                        None,
                        delta,
                        True,
                    )
                )
                if delta < p.delta_min:
                    sub = "DOMAIN_TRUST_REGION_COLLAPSE"
                    break
                continue
            except _Fatal:
                history.append(
                    Step(
                        b,
                        r,
                        k,
                        "FATAL_TRIAL",
                        step["s"],
                        step["t"],
                        step["pred"],
                        None,
                        None,
                        False,
                        budget.count > count_before,
                        bt,
                        None,
                        delta,
                    )
                )
                raise
            if e.r != 0.0 and et.r != 0.0 and (e.r < 0) != (et.r < 0):
                (bl, rl), (bh, rh) = sorted(((b, e.r), (bt, et.r)))
                if not _inside_rejected(budget, bl, bh):
                    memory = BracketMemory(tuple(key), bl, rl, bh, rh)
                    diag.append("BRACKET_RECORDED")
                elif "SIGN_CHANGE_ACROSS_DOMAIN_GAP" not in diag:
                    diag.append("SIGN_CHANGE_ACROSS_DOMAIN_GAP")
            a = ared_terms(r, et.r, max(_e_r(e), _e_r(et)), p)
            if a["resolution"]:
                history.append(
                    Step(
                        b,
                        r,
                        k,
                        dec,
                        step["s"],
                        step["t"],
                        step["pred"],
                        a["ared"],
                        None,
                        False,
                        True,
                        bt,
                        et.r,
                    )
                )
                return _result(
                    "RESOLUTION_HOLD", None, b, e, budget, history, diag, (), False, rho_any
                )
            if a["kind"] == "INCREASE":
                rho = None
                accepted = False
            else:
                rho = a["ared"] / step["pred"]
                rho_any = True
                accepted = rho >= p.eta0
            s_used = bt - b
            shrunk = False
            if rho is None or rho < p.eta1:
                delta = p.gamma_s * abs(s_used)
                shrunk = True
            elif rho > p.eta2 and dec == "CLIP":
                delta = min(p.gamma_e * delta, p.delta_b_max)
            history.append(
                Step(
                    b,
                    r,
                    k,
                    dec,
                    step["s"],
                    step["t"],
                    step["pred"],
                    a["ared"],
                    rho,
                    accepted,
                    True,
                    bt,
                    et.r,
                    delta,
                )
            )
            if accepted:
                b, e = bt, et
            # R04a §4: collapse is checked only after a shrink, and never before the root test
            # of a newly accepted point (the loop head performs that test first).
            if shrunk and delta < p.delta_min and not (accepted and root_status(e, p) is not None):
                sub = "TRUST_REGION_COLLAPSE"
                break
        else:
            if root_status(e, p) is not None:
                return _result(
                    _root_verdict(e, k_ref, p),
                    None,
                    b,
                    e,
                    budget,
                    history,
                    diag,
                    (b,),
                    False,
                    rho_any,
                )
            sub = "TR_BUDGET_EXHAUSTED"
        return _window(
            budget,
            b,
            e,
            b0,
            k_ref,
            tuple(key),
            memory,
            certificate,
            p,
            diag,
            history,
            sub,
            rho_any,
            outcomes,
        )
    except _TERMINAL as exc:
        # R01 parity: terminal results from solve() report window_search_called=False.
        return _terminal(exc, sub, budget, history, diag, False, rho_any, outcomes)
