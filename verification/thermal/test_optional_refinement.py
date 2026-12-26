"""Single-correction safeguards and immutable parent checks, synthetic SI inputs."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu

from firedesign.model.structural_fire.planar_heating import advance_heating
from firestructpy.solve.fiber_path2d import StepPolicy
from firestructpy.solve.sparse_equilibrium import (
    CSRMatrix,
    MechanismError,
    solve_reduced,
)
from verification.thermal.frame_case import FrameCase
from verification.thermal.frame_transfer import prepare


def block(data):
    a = csr_matrix(data, dtype=float)
    return CSRMatrix(a.data, a.indices, a.indptr, a.shape)


@pytest.mark.parametrize("invalid", [0, 1, None, "true", np.bool_(True)])
def test_explicit(invalid):
    with pytest.raises((TypeError, ValueError)):
        StepPolicy(refine_once=invalid)
    with pytest.raises(ValueError):
        solve_reduced(block(np.eye(2)), np.ones(2), refine_once=invalid)


@pytest.mark.parametrize(
    "array",
    [[[0, 0], [0, 1]], [[1, 0], [1, 0]], [[1, 2], [2, 4]], [[1, 1], [1, 1 + 1e-15]]],
)
def test_mechanism(array):
    for enabled in (False, True):
        with pytest.raises(MechanismError):
            solve_reduced(block(array), np.ones(2), refine_once=enabled)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_bad_vector(value):
    with pytest.raises(ValueError):
        solve_reduced(block(np.eye(2)), np.array([value, 1.0]), refine_once=True)


@pytest.mark.parametrize("fault", ["recover", "second", "nonfinite", "first"])
def test_finite_only(monkeypatch, fault):
    calls = []

    class Disturbed:
        def __init__(self, a):
            self.lu = splu(a)
            self.U = self.lu.U

        def solve(self, rhs):
            x = self.lu.solve(rhs)
            calls.append(1)
            if len(calls) == 1:
                x[0] = np.inf if fault == "first" else x[0] + 0.01
            elif fault != "recover":
                x[0] = np.inf if fault == "nonfinite" else x[0] + 0.1
            return x

    monkeypatch.setattr("scipy.sparse.linalg.splu", Disturbed)
    a = block([[2.0, 1.0], [3.0, 4.0]])
    with np.errstate(invalid="ignore"):
        with pytest.raises(ArithmeticError):
            solve_reduced(a, np.array([4.0, 11.0]))
        assert len(calls) == 1
        calls.clear()
        if fault == "recover":
            y = solve_reduced(a, np.array([4.0, 11.0]), refine_once=True)
            np.testing.assert_allclose(y, [1.0, 2.0], rtol=1e-14)
        else:
            with pytest.raises(ArithmeticError):
                solve_reduced(a, np.array([4.0, 11.0]), refine_once=True)
        assert len(calls) == (1 if fault == "first" else 2)


def test_same_parent_and_request_scope():
    case = FrameCase(
        (10000.0,),
        ((500.0,) * 3,),
        (None, None),
        windows_m=((0.0, 2.0),),
        column_parts=2,
    )
    tr, _ = prepare(case, donor=2)
    session = tr.binding.analysis
    parent = tr.advance_ambient(
        1.0, parent=session.committed, strict_balance=True
    ).state
    before = session.snapshot()
    other = session.fork()
    request = advance_heating(
        tr,
        30.0,
        parent=parent,
        strict_balance=True,
        trials_per_target=1,
        refine_once=True,
    )
    assert request.path.status != "TARGET_REACHED" and request.path.state is parent
    assert (
        not request.endpoints
        and session.committed is parent
        and session.snapshot() == before
    )
    ok = advance_heating(tr, 30.0, parent=parent, strict_balance=True, refine_once=True)
    assert ok.path.status == "TARGET_REACHED" and session.committed is ok.path.state
    assert other.committed is parent and other.snapshot() == before
    with pytest.raises(ValueError):
        advance_heating(tr, 60.0, parent=parent, refine_once=True)
    assert StepPolicy().refine_once is False
