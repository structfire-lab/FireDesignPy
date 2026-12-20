"""R04 C02 local release: evaluated binary64 block guard; no physical root certification.
All arguments to equilibrate_local are work-conjugate dimensionless coordinates/blocks.
No global retry or public state mutation. Multi-coordinate support is algebra-only R2.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import math
import sys
from dataclasses import dataclass

import numpy as np

from ..._release_trace import emit, local_scope, observed_evaluation

TAU = 1e-10
LIMIT = 20
CUTS = 16
ARMIJO = 1e-4


class LocalReleaseFailure(ValueError):
    def __init__(self, reason, detail='', trace=()):
        self.reason = 'LOCAL_RELEASE_' + reason
        self.detail = detail
        self.retryable = False
        self.trace = tuple(trace)
        super().__init__(f'{self.reason}: {detail}')


def _fail(reason, detail=''):
    raise LocalReleaseFailure(reason, detail)


def _finite(value):
    value = float(value)
    if not math.isfinite(value):
        _fail('NONFINITE', 'actual arithmetic')
    return value


def _bound_unavailable():
    _fail('ILL_CONDITIONED', 'SCALAR_BOUND_UNAVAILABLE')


def binary64_environment():
    """Require observable nearest-even, normal/subnormal binary64 behavior.

    Runtime probes supplement sys.float_info; not a claim about arbitrary BLAS.
    All scalar guard arithmetic uses explicit Python float operations only.
    """
    f = sys.float_info
    tiny = math.nextafter(0.0, 1.0)
    one = float(1)
    half_ulp = math.ldexp(one, -53)
    odd = math.nextafter(one, 2.0)
    even_next = math.nextafter(odd, 2.0)
    env = dict(
        radix=f.radix,
        mant_dig=f.mant_dig,
        max_exp=f.max_exp,
        min_exp=f.min_exp,
        rounds=f.rounds,
        tiny=tiny,
        nearest_even=(
            one + half_ulp == one
            and odd + half_ulp == even_next
            and -one - half_ulp == -one
            and -odd - half_ulp == -even_next
        ),
        gradual=(
            tiny == 2.0**-1074
            and tiny * 2.0 != 0.0
            and sys.float_info.min / 2.0 != 0.0
            and tiny + tiny == 2.0 * tiny
        ),
    )
    if (
        (env['radix'], env['mant_dig'], env['max_exp'], env['min_exp'], env['rounds'])
        != (2, 53, 1024, -1021, 1)
        or not env['nearest_even']
        or not env['gradual']
    ):
        _bound_unavailable()
    return env


def interval(op, left, right):
    if op == '/' and right[0] <= 0.0 <= right[1]:
        _bound_unavailable()
    try:
        vals = []
        for a in left:
            for b in right:
                vals.append(
                    a + b if op == '+' else a - b if op == '-' else a * b if op == '*' else a / b
                )
        if not all(math.isfinite(x) for x in vals):
            _bound_unavailable()
        result = math.nextafter(min(vals), -math.inf), math.nextafter(max(vals), math.inf)
    except (OverflowError, ZeroDivisionError):
        _bound_unavailable()
    if not all(math.isfinite(x) for x in result):
        _bound_unavailable()
    return result


def singleton(x):
    x = _finite(x)
    return x, x


def abs_upper(bounds):
    return max(abs(bounds[0]), abs(bounds[1]))


def envelope(v):
    return _finite(TAU * (1.0 + abs(v)))


def _scalar_divide(rhs, a):
    return rhs / a


def scalar_solve(a, rhs):
    """Return actual scalar solve, exact-evaluated-system enclosure, diagnostics."""
    a, rhs = _finite(a), _finite(rhs)
    if a == 0.0:
        _fail('SINGULAR', 'zero scalar block')
    binary64_environment()
    x = _finite(_scalar_divide(rhs, a))
    defect = _finite(rhs - _finite(a * x))
    ix = interval('/', singleton(rhs), singleton(a))
    idefect = interval('-', singleton(rhs), interval('*', singleton(a), singleton(x)))
    ux = abs_upper(interval('-', singleton(x), ix))
    # Forward defect amplification is report-only (I_d itself is mandatory).
    try:
        defect_forward = abs_upper(interval('/', singleton(abs_upper(idefect)), singleton(abs(a))))
    except LocalReleaseFailure as exc:
        if exc.detail != 'SCALAR_BOUND_UNAVAILABLE':
            raise
        defect_forward = None
    denom = abs(a) * abs(x) + abs(rhs)
    eta = (
        abs(defect) / denom
        if math.isfinite(denom) and denom > 0.0
        else (0.0 if rhs == 0.0 and x == 0.0 and denom == 0.0 else None)
    )
    if eta is not None and not math.isfinite(eta):
        eta = None
    info = dict(
        a=a,
        rhs=rhs,
        x=x,
        interval=ix,
        defect=defect,
        defect_interval=idefect,
        defect_forward=defect_forward,
        defect_forward_status='OK' if defect_forward is not None else 'DIAGNOSTIC_UNAVAILABLE',
        backward_error=eta,
        backward_status='OK' if eta is not None else 'DIAGNOSTIC_UNAVAILABLE',
        error_upper=ux,
        tolerance=envelope(x),
    )
    if ux > info['tolerance']:
        raise LocalReleaseFailure('ILL_CONDITIONED', 'SCALAR_SOLVE_RESOLUTION', (info,))
    return x, ix, info


@dataclass(frozen=True, slots=True)
class LocalEvaluation:
    residual: object
    tangent: object
    payload: object = None


@dataclass(frozen=True, slots=True)
class LocalSolution:
    b: tuple
    residual: tuple
    tangent: tuple
    payload: object
    iterations: tuple


def _snapshot(evaluation, nb):
    if type(evaluation) is not LocalEvaluation:
        _fail('INTEGRITY', 'invalid evaluation type')
    r = np.array(evaluation.residual, dtype=np.float64, copy=True)
    k = np.array(evaluation.tangent, dtype=np.float64, copy=True)
    if r.ndim != 1 or len(r) <= nb or k.shape != (len(r), len(r)):
        _fail('INTEGRITY', 'invalid block shape')
    if not np.isfinite(r).all() or not np.isfinite(k).all():
        _fail('NONFINITE', 'evaluation')
    return r, k, evaluation.payload


def _multi_rank(a):
    try:
        s = np.linalg.svd(a, compute_uv=False)
    except np.linalg.LinAlgError as exc:
        raise LocalReleaseFailure('ILL_CONDITIONED', 'SVD failed') from exc
    if not np.isfinite(s).all():
        _fail('NONFINITE', 'singular values')
    if s[-1] == 0.0:
        _fail('SINGULAR', 'rank deficient')
    if s[-1] / s[0] <= 1e-12:
        _fail('ILL_CONDITIONED', 'relative singular value')
    return tuple(float(x) for x in s)


def _multi_solve(a, rhs):
    try:
        x = np.linalg.solve(a, rhs)
    except np.linalg.LinAlgError as exc:
        raise LocalReleaseFailure('ILL_CONDITIONED', 'linear solve failed') from exc
    if not np.isfinite(x).all():
        _fail('NONFINITE', 'linear solve')
    return x


def _schur(a, b, c, d):
    if len(a) != 1:
        x = _multi_solve(a, b)
        result = d - c @ x
        if not np.isfinite(result).all():
            _fail('NONFINITE', 'Schur')
        defect = b - a @ x
        if not np.isfinite(defect).all():
            _fail('NONFINITE', 'multi solve defect')
        return result, dict(solve=x.tolist(), defect=defect.tolist())
    x, ix, records = [], [], []
    for rhs in b[0]:
        value, bounds, record = scalar_solve(a[0, 0], rhs)
        x.append(value)
        ix.append(bounds)
        records.append(record)
    result = np.empty_like(d)
    schur = []
    for i in range(len(c)):
        for j in range(len(x)):
            cij, dij = float(c[i, 0]), float(d[i, j])
            actual = _finite(dij - _finite(cij * x[j]))
            ik = interval('-', singleton(dij), interval('*', singleton(cij), ix[j]))
            uk = abs_upper(interval('-', singleton(actual), ik))
            info = dict(
                i=i, j=j, value=actual, interval=ik, error_upper=uk, tolerance=envelope(actual)
            )
            if uk > info['tolerance']:
                raise LocalReleaseFailure('ILL_CONDITIONED', 'SCALAR_SCHUR_RESOLUTION', (info,))
            result[i, j] = actual
            schur.append(info)
    return result, dict(solve=records, schur=schur)


def equilibrate_local(
    evaluate, b_parent, *, rotation_trials=False, scalar_fallback=False, domain_precheck=None
):
    with local_scope(b_parent):
        return _equilibrate_local(
            evaluate,
            b_parent,
            rotation_trials=rotation_trials,
            scalar_fallback=scalar_fallback,
            domain_precheck=domain_precheck,
        )


def _equilibrate_local(
    evaluate, b_parent, *, rotation_trials=False, scalar_fallback=False, domain_precheck=None
):
    """Evaluate from fixed parent, solve b, return private condensed trial only.

    evaluate(b_tuple) must enforce its own element/parent lineage. Last nb rows
    are internal b. No re-use of material trial as the next base. Invalid trial
    is fail-closed, not an external subdivision request.
    rotation_trials is for a single finite-rotation release in radians.
    """
    b = np.array(b_parent, dtype=float, copy=True)
    if b.ndim != 1 or b.size not in (1, 2):
        _fail('INTEGRITY', 'registered scalar or R2 algebra block required')
    if rotation_trials and b.size != 1:
        _fail('INTEGRITY', 'rotation trial guard requires a single release')
    if not np.isfinite(b).all():
        _fail('NONFINITE', 'parent coordinate')
    if type(scalar_fallback) is not bool or (scalar_fallback and not rotation_trials):
        _fail("INTEGRITY", "fallback requires explicit scalar rotation opt-in")
    if domain_precheck is not None and (not scalar_fallback or not callable(domain_precheck)):
        _fail("INTEGRITY", "domain precheck requires scalar fallback")
    nb = len(b)
    trace = []
    try:
        for index in range(LIMIT + 1):
            current_check = domain_precheck(float(b[0])) if domain_precheck is not None else None
            if current_check is not None:
                emit(
                    'R05_DOMAIN_CHECK',
                    phase='CURRENT',
                    iteration=index,
                    cut=None,
                    b=float(b[0]),
                    record=current_check,
                )
                if current_check['status'] != 'ELIGIBLE':
                    _fail('DOMAIN_HOLD', 'current precheck not eligible')
            r, k, payload = observed_evaluation(_snapshot, evaluate, tuple(b), nb, index, None)
            if current_check is not None:
                domain_precheck.verify_payload(current_check, payload)
                emit(
                    'R05_PAYLOAD_VERIFIED',
                    phase='CURRENT',
                    iteration=index,
                    cut=None,
                    b=float(b[0]),
                )
            rb = r[-nb:]
            a = k[-nb:, -nb:]
            rho = _finite(math.hypot(*rb))
            record = dict(index=index, b=tuple(b), residual=r.tolist(), tangent=k.tolist(), rho=rho)
            trace.append(record)
            if nb == 1:
                if a[0, 0] == 0.0:
                    _fail('SINGULAR', 'zero scalar block')
                dx, ix, info = scalar_solve(a[0, 0], -float(rb[0]))
                direction = np.array([dx])
                record.update(
                    newton=info,
                    environment=binary64_environment(),
                    singular_values=[abs(float(a[0, 0]))],
                )
            else:
                record['singular_values'] = _multi_rank(a)
                direction = _multi_solve(a, -rb)
                defect = -rb - a @ direction
                if not np.isfinite(defect).all():
                    _fail('NONFINITE', 'multi Newton defect')
                record['newton_defect'] = defect.tolist()
            emit("NEWTON_DIRECTION", iteration=index, direction=direction, rho=rho)
            if rho <= TAU:
                if nb == 1:
                    q = abs_upper(ix)
                    record.update(q=q, q_limit=envelope(float(b[0])))
                    if q > record['q_limit']:
                        _fail('ILL_CONDITIONED', 'SCALAR_RESOLUTION')
                tangent, info = _schur(a, k[-nb:, :-nb], k[:-nb, -nb:], k[:-nb, :-nb])
                record['condensation'] = info
                emit('CONDENSATION_END', iteration=index, tangent=tangent, residual=r[:-nb])
                return LocalSolution(
                    tuple(b), tuple(r[:-nb]), tuple(map(tuple, tangent)), payload, tuple(trace)
                )
            if index == LIMIT:
                _fail('ITERATION_LIMIT')
            psi = _finite(0.5 * float(rb @ rb))
            slope = _finite(float(rb @ (a @ direction)))
            record['slope'] = slope
            record['psi'] = psi
            record['trials'] = []
            if slope >= 0.0:
                _fail('ARMIJO', 'non-descent')
            for cut in range(CUTS):
                alpha = 2.0**-cut
                trial = b + alpha * direction
                if not np.isfinite(trial).all():
                    _fail('NONFINITE', 'trial coordinate')
                trial_record = dict(alpha=alpha, b=tuple(trial))
                if rotation_trials:
                    # A09-R4-ADM-01/02: use the actual increment, never cumulative b.
                    delta = _finite(float(trial[0]) - float(b[0]))
                    trial_record['rotation_increment_rad'] = delta
                    if abs(delta) >= math.pi:
                        trial_record.update(accepted=False, reason='TRIAL_ROTATION_RANGE')
                        record['trials'].append(trial_record)
                        emit(
                            'TRIAL_RANGE_REJECT',
                            iteration=index,
                            cut=cut,
                            trial=trial,
                            delta=delta,
                            alpha=alpha,
                        )
                        continue
                check = domain_precheck(float(trial[0])) if domain_precheck is not None else None
                if check is not None:
                    emit(
                        'R05_DOMAIN_CHECK',
                        phase='TRIAL',
                        iteration=index,
                        cut=cut,
                        b=float(trial[0]),
                        record=check,
                    )
                    if check['status'] == 'PRECHECK_OUTSIDE_DOMAIN':
                        trial_record.update(accepted=False, reason='PRECHECK_OUTSIDE_DOMAIN')
                        record['trials'].append(trial_record)
                        continue
                    if check['status'] != 'ELIGIBLE':
                        _fail('DOMAIN_HOLD', 'trial precheck uncertain')
                rt, _, trial_payload = observed_evaluation(
                    _snapshot, evaluate, tuple(trial), nb, index, cut
                )
                if check is not None:
                    domain_precheck.verify_payload(check, trial_payload)
                    emit(
                        'R05_PAYLOAD_VERIFIED',
                        phase='TRIAL',
                        iteration=index,
                        cut=cut,
                        b=float(trial[0]),
                    )
                pt = _finite(0.5 * float(rt[-nb:] @ rt[-nb:]))
                bound = _finite(psi + ARMIJO * alpha * slope)
                accepted = bound < psi and pt < psi and pt <= bound
                trial_record.update(residual=rt.tolist(), psi=pt, bound=bound, accepted=accepted)
                record['trials'].append(trial_record)
                emit(
                    'TRIAL_ACCEPT' if accepted else 'TRIAL_REJECT',
                    iteration=index,
                    cut=cut,
                    trial=trial,
                    alpha=alpha,
                    psi=pt,
                    bound=bound,
                )
                if accepted:
                    b = trial
                    break
            else:
                if scalar_fallback:
                    from ..releases.release_scalar_search import search

                    return search(
                        evaluate,
                        float(b[0]),
                        r,
                        k,
                        trace,
                        index,
                        precheck=domain_precheck,
                        center_payload=payload,
                    )
                _fail('ARMIJO', 'candidate budget exhausted')
    except LocalReleaseFailure as exc:
        raise LocalReleaseFailure(
            exc.reason.removeprefix('LOCAL_RELEASE_'), exc.detail, (*trace, *exc.trace)
        ) from exc
    raise AssertionError('unreachable local control')
