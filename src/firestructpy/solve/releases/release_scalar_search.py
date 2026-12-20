"""Bounded scalar search for the released rotation after Armijo exhaustion; opt-in only.

Observational: it gives no root certificate.
Origin: FD81 research search EV03 R01 (renamed in D1-3 cleanup).

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import math

import numpy as np

from ..._release_trace import emit, observed_evaluation
from ..releases.local_release import (
    TAU,
    LocalSolution,
    _fail,
    _finite,
    _schur,
    _snapshot,
    abs_upper,
    envelope,
    scalar_solve,
)

SEARCH_J = tuple(range(12, 1, -1))
BISECTION_LIMIT = 48


def search(evaluate, center, r0, k0, trace, index, *, precheck=None, center_payload=None):
    """Called only after existing Armijo candidate exhaustion. No hard-error recovery."""
    report = dict(center=center, probes=[], bisections=[], status='STARTED')
    trace[-1]['fallback'] = report
    emit('FALLBACK_BEGIN', iteration=index, center=center)

    def classify(b, phase, ordinal):
        if precheck is None:
            return None
        record = precheck(b)
        emit('DOMAIN_PRECHECK', phase=phase, ordinal=ordinal, b=b, record=record)
        report.setdefault('prechecks', []).append(dict(phase=phase, ordinal=ordinal, b=b, **record))
        if record['status'] not in ('ELIGIBLE', 'PRECHECK_OUTSIDE_DOMAIN'):
            _fail('FALLBACK_DOMAIN_HOLD', 'uncertain precheck')
        return record

    def point(b, phase, ordinal):
        b = _finite(b)
        if abs(b - center) >= math.pi or b == center and phase == 'SCAN':
            _fail('FALLBACK_RANGE', 'rotation increment or resolution')
        check = classify(b, phase, ordinal)
        if check is not None and check['status'] == 'PRECHECK_OUTSIDE_DOMAIN':
            if phase == 'SCAN':
                return (b, None, None, None, None)
            _fail('FALLBACK_DOMAIN_HOLD', 'non-scan precheck outside')
        r, k, p = observed_evaluation(
            _snapshot, evaluate, (b,), 1, index, ordinal, event_prefix='FALLBACK_' + phase
        )
        if r.shape != r0.shape or k.shape != k0.shape:
            _fail('INTEGRITY', 'fallback block shape changed')
        if check is not None:
            precheck.verify_payload(check, p)
        return (b, float(r[-1]), r, k, p)

    # Center was evaluated by existing Newton. Full scan before selecting.
    if precheck is not None:
        check = classify(center, 'CENTER', 0)
        if check['status'] != 'ELIGIBLE':
            _fail('FALLBACK_DOMAIN_HOLD', 'center outside')
        precheck.verify_payload(check, center_payload)
    samples = [(center, float(r0[-1]), r0, k0, center_payload)]
    for j in SEARCH_J:
        for sign in (1, -1):
            b = center + sign * math.ldexp(math.pi, -j)
            report['probes'].append(dict(j=j, sign=sign, b=b, status='REQUESTED'))
            row = point(b, 'SCAN', len(report['probes']) - 1)
            if row[1] is None:
                report['probes'][-1].update(status='PRECHECK_OUTSIDE_DOMAIN')
            else:
                report['probes'][-1].update(status='EVALUATED', r=row[1], k=float(row[3][-1, -1]))
            samples.append(row)
    samples.sort(key=lambda x: x[0])
    if len({x[0] for x in samples}) != len(samples):
        _fail('FALLBACK_RANGE', 'duplicate scan coordinates')
    candidates = [(x, x) for x in samples if x[1] == 0.0]
    candidates += [
        (a, b)
        for a, b in zip(samples, samples[1:], strict=False)
        if a[1] is not None
        and b[1] is not None
        and a[1] != 0.0
        and b[1] != 0.0
        and (a[1] < 0) != (b[1] < 0)
    ]
    report['brackets'] = [(a[0], b[0]) for a, b in candidates]
    emit('FALLBACK_CANDIDATES', brackets=report['brackets'])
    if len(candidates) != 1:
        _fail(
            'FALLBACK_NO_BRACKET' if not candidates else 'FALLBACK_MULTIPLE', 'observed candidates'
        )
    lo, hi = candidates[0]
    chosen = None
    if lo[0] == hi[0]:
        chosen = lo
    else:
        for i in range(BISECTION_LIMIT):
            b = lo[0] + (hi[0] - lo[0]) / 2
            if not lo[0] < b < hi[0]:
                _fail('FALLBACK_RESOLUTION', 'midpoint cannot shrink bracket')
            report['bisections'].append(dict(b=b, lo=lo[0], hi=hi[0], status='REQUESTED'))
            mid = point(b, 'BISECT', i)
            report['bisections'][-1].update(status='EVALUATED', r=mid[1], k=float(mid[3][-1, -1]))
            if abs(mid[1]) <= TAU:
                chosen = mid
                break
            if (mid[1] < 0) == (lo[1] < 0):
                lo = mid
            else:
                hi = mid
        if chosen is None:
            _fail('FALLBACK_LIMIT', 'bisection budget exhausted')
    b, r_b, r, k, p = point(chosen[0], 'FINAL', 0)
    if not np.array_equal(r, chosen[2]) or not np.array_equal(k, chosen[3]):
        _fail('INTEGRITY', 'fallback final re-evaluation mismatch')
    if precheck is not None:
        from ..._release_trace import payload_record

        if payload_record(p) != payload_record(chosen[4]):
            _fail('INTEGRITY', 'fallback final payload mismatch')
    if abs(r_b) > TAU:
        _fail('FALLBACK_RESIDUAL', 'final residual')
    a = k[-1:, -1:]
    dx, ix, info = scalar_solve(a[0, 0], -r_b)
    q = abs_upper(ix)
    if q > envelope(b):
        _fail('ILL_CONDITIONED', 'SCALAR_RESOLUTION')
    tangent, cond = _schur(a, k[-1:, :-1], k[:-1, -1:], k[:-1, :-1])
    report.update(
        status='PRIVATE_ROOT',
        root=b,
        residual=r_b,
        q=q,
        q_limit=envelope(b),
        newton=info,
        condensation=cond,
    )
    emit('FALLBACK_ROOT', b=b, residual=r_b, tangent=float(a[0, 0]), q=q, q_limit=envelope(b))
    emit('CONDENSATION_END', iteration=index, tangent=tangent, residual=r[:-1])
    return LocalSolution((b,), tuple(r[:-1]), tuple(map(tuple, tangent)), p, tuple(trace))
