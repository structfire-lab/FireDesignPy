"""Bridge from the scalar released-rotation solver to a private local trial.

Coordinates, residuals and tangents are work-conjugate and nondimensional. This
adapter does not own or commit element state. The final repeat counts against
N_total; no physical root-uniqueness or collapse claim is made.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import math
from dataclasses import asdict

import numpy as np

from ..releases.local_release import LocalEvaluation, LocalReleaseFailure, LocalSolution
from ..releases.release_condensation import check_k_ref, condense
from ..releases.release_domain import RECOVERABLE, classify_exception
from ..releases.release_scalar_solver import PARAMS, PointDomainRejected, ScalarEval, root_status, solve


def solve_scalar_release(
    evaluate,
    b_parent,
    *,
    k_ref,
    parent_snapshot,
    history_admissible,
    branch_signature,
    payload_snapshot,
    refine_root=False,
):
    """Solve one release (13 input DOFs, 12 output DOFs), with a fixed parent.

    evaluate((b,)) -> LocalEvaluation; the element validates response lineage.
    parent_snapshot returns an equality-comparable immutable snapshot. The
    caller supplies an independently checked complete material history. Only
    the exact structured steel-domain exception is recoverable. A root gets
    a fresh full evaluation; it must match the selected evaluation before
    the condensed private trial is returned. No trial is returned on HOLD.
    """
    if type(refine_root) is not bool:
        raise LocalReleaseFailure("INTEGRITY", "refine_root must be boolean")
    if (
        isinstance(b_parent, (bool, np.bool_))
        or not math.isfinite(b_parent)
        or isinstance(k_ref, (bool, np.bool_))
        or check_k_ref(k_ref) != 'OK'
        or history_admissible is not True
    ):
        raise LocalReleaseFailure(
            'INTEGRITY', 'invalid scalar solver parent/history/reference stiffness'
        )
    baseline = parent_snapshot()
    calls = 0
    candidates = {}

    def assert_parent():
        if parent_snapshot() != baseline:
            raise LocalReleaseFailure('INTEGRITY', 'scalar solver committed parent changed')

    def snapshot(b):
        nonlocal calls
        assert_parent()
        if calls >= PARAMS.N_total:
            raise LocalReleaseFailure('SCALAR_BUDGET_EXHAUSTED_HOLD', 'final repeat needs budget')
        calls += 1
        try:
            out = evaluate((float(b),))
        except Exception as exc:
            assert_parent()
            verdict, detail = classify_exception(
                exc,
                parent_ok=True,
                committed_history_ok=history_admissible,
            )
            if verdict == RECOVERABLE:
                raise PointDomainRejected(detail) from exc
            # Do not let a callback-raised PointDomainRejected bypass classification.
            raise LocalReleaseFailure(
                'INTEGRITY', f'scalar solver evaluation: {detail}: {exc}'
            ) from exc
        if type(out) is not LocalEvaluation:
            raise LocalReleaseFailure('INTEGRITY', 'scalar solver LocalEvaluation required')
        r = np.array(out.residual, dtype=np.float64, copy=True)
        k = np.array(out.tangent, dtype=np.float64, copy=True)
        if r.shape != (13,) or k.shape != (13, 13):
            raise LocalReleaseFailure(
                'INTEGRITY', 'scalar solver requires 12 retained plus 1 released DOF'
            )
        if not np.isfinite(r).all() or not np.isfinite(k).all():
            raise LocalReleaseFailure('NONFINITE', 'scalar solver evaluation')
        e = ScalarEval(float(r[-1]), float(k[-1, -1]), branch_signature(out.payload))
        return r, k, out.payload, e

    def signature(r, k, payload):
        return r.tobytes(), k.tobytes(), payload_snapshot(payload)

    def scalar_evaluate(b):
        r, k, payload, e = snapshot(b)
        if root_status(e) == 'ROOT':
            key = float(b).hex()
            sig = signature(r, k, payload)
            if key in candidates and candidates[key] != sig:
                raise LocalReleaseFailure(
                    'INTEGRITY', 'scalar solver selected point changed on repeat'
                )
            candidates[key] = sig
        return e

    result = solve(
        scalar_evaluate,
        float(b_parent),
        k_ref=float(k_ref),
        key=('ambient_j_end_local_z',),
        state_fingerprint=parent_snapshot,
    )
    record = {
        'algorithm': 'release_scalar_solver',
        'solver_verdict': result.verdict,
        'uniqueness': result.uniqueness,
        'solver_evaluations': result.evaluations,
        'actual_calls': calls,
        'search': result.digest_payload(),
        'history': tuple(asdict(step) for step in result.history),
        'k_ref': float(k_ref),
        'final_repeat': False,
    }

    def fail(reason, detail):
        record['actual_calls'] = calls
        raise LocalReleaseFailure('SCALAR_' + reason, detail, (record,))

    if result.verdict != 'ROOT_FOUND':
        fail(result.verdict, result.subreason or 'no publishable local equilibrium')
    if calls != result.evaluations or result.b is None:
        fail('INTEGRITY', 'solver evaluation accounting or root missing')
    selected = candidates.get(float(result.b).hex())
    if selected is None:
        fail('INTEGRITY', 'root has no evaluated snapshot')
    if calls >= PARAMS.N_total:
        fail('BUDGET_EXHAUSTED_HOLD', 'no budget for final full evaluation')
    try:
        r, k, payload, e = snapshot(result.b)
        assert_parent()
        if (
            signature(r, k, payload) != selected
            or e.r.hex() != float(result.r).hex()
            or e.k.hex() != float(result.k).hex()
        ):
            fail('FINAL_REPEAT_MISMATCH', 'full selected snapshot changed')
        if root_status(e) != 'ROOT':
            fail('FINAL_RESIDUAL_HOLD', 'final released residual exceeds tolerance')
    except PointDomainRejected as exc:
        fail('FINAL_REPEAT_REJECTED', str(exc))
    except LocalReleaseFailure as exc:
        if exc.trace:
            raise
        fail('FINAL_EVALUATION_FATAL', str(exc))
    except Exception as exc:
        fail('FINAL_EVALUATION_FATAL', str(exc))
    final_b = float(result.b)
    if refine_root:
        polish = []
        record['refinement'] = polish
        record['refinement_target'] = 1e-12
        initial_b = final_b
        lo = float(b_parent) - (math.pi - PARAMS.delta_w)
        hi = float(b_parent) + (math.pi - PARAMS.delta_w)
        for _ in range(4):
            if abs(e.r) <= 1e-12:
                break
            if calls >= PARAMS.N_total - 1 or abs(e.k) <= PARAMS.eps_k * k_ref:
                fail('REFINEMENT_HOLD', 'budget or singular local tangent')
            next_b = final_b - e.r / e.k
            if (
                not math.isfinite(next_b)
                or not lo <= next_b <= hi
                or next_b == final_b
                or abs(next_b - final_b) > PARAMS.d_root
                or abs(next_b - initial_b) > PARAMS.d_root
                or any(
                    min(next_b, final_b) <= point <= max(next_b, final_b)
                    for point, _ in result.rejected
                )
            ):
                fail(
                    'REFINEMENT_HOLD', 'outside selected-root neighborhood or known rejected point'
                )
            try:
                rn, kn, pn, en = snapshot(next_b)
            except PointDomainRejected as exc:
                fail('REFINEMENT_HOLD', str(exc))
            except Exception as exc:
                fail('REFINEMENT_FATAL', str(exc))
            if en.branch != e.branch or en.k * e.k <= 0.0 or abs(en.r) >= abs(e.r):
                fail('REFINEMENT_HOLD', 'branch, tangent sign or residual decrease')
            polish.append(dict(b=next_b, r=en.r, k=en.k))
            final_b, r, k, payload, e = next_b, rn, kn, pn, en
        if abs(e.r) > 1e-12:
            fail('REFINEMENT_HOLD', 'strict local target not reached')
        if polish:
            sig = signature(r, k, payload)
            try:
                r, k, payload, e = snapshot(final_b)
                assert_parent()
            except Exception as exc:
                fail('REFINEMENT_FINAL_HOLD', str(exc))
            if signature(r, k, payload) != sig or abs(e.r) > 1e-12:
                fail('REFINEMENT_FINAL_HOLD', 'refined root repeat mismatch')
    record.update(
        actual_calls=calls, final_repeat=True, released_residual=e.r, released_tangent=e.k
    )
    try:
        reduced = condense(k, float(k_ref))
        assert_parent()
    except Exception as exc:
        fail('CONDENSATION_FATAL', str(exc))
    record.update(
        condensation=reduced.verdict, gamma_amp=reduced.gamma_amp, e_rel_est=reduced.e_rel_est
    )
    if reduced.verdict != 'PUBLISHED':
        fail(reduced.verdict, 'condensation did not yield a publishable trial')
    # Diagnostic only: do not substitute the linearized Schur residual for
    # the actual retained wrench.  Its size measures local solve sensitivity.
    correction = k[:-1, -1] * (e.r / e.k)
    if not np.isfinite(correction).all():
        fail('CONDENSATION_NONFINITE', 'residual correction')
    record['retained_residual_correction'] = tuple(map(float, correction))
    return LocalSolution(
        (final_b,), tuple(r[:-1]), tuple(map(tuple, reduced.Kc)), payload, (record,)
    )
