"""Binding of direct solver settings, actual film values and accepted results."""

from dataclasses import replace

import numpy as np
import pytest

from firethermalpy import RobinRadiation, ThermalMesh, ThermalSolver
from firethermalpy.materials import code_table, steel
from firethermalpy.section.history import solve_history, verify_history


def model(policy="steel_polynomial", relative=True, gas=40.0):
    mesh = ThermalMesh([[0.0, 0.0], [0.01, 0.0], [0.004, 0.01]], [[0, 1, 2]], [2], [[0, 1]])
    table = code_table(steel, ambient_lower_C=0, ambient_extension=policy)
    return ThermalSolver(
        mesh, {2: table}, RobinRadiation(gas, 0.0, 20.0, 0.0), relative_conduction=relative
    )


def solve(s):
    return solve_history(s, 5.0, [0.0, 1.0, 2.0], 0.5)


def test_same_output_and_accepted_only():
    s = model()
    h = solve(s)
    ref, steps = s.solve(5.0, [0.0, 1.0, 2.0], 0.5)
    np.testing.assert_array_equal(h.temperatures_c, ref)
    assert len(h.steps) == len(steps) == 4
    assert h.materials[0].steel_options == (0.25, 0.0, "steel_polynomial")
    assert h.relative_conduction and h.digest == solve(model()).digest
    verify_history(s, h, expected_digest=h.digest)
    with pytest.raises(ValueError):
        h.temperatures_c.setflags(write=True)
    for bad in (
        replace(h, _frames=bytes(len(h._frames))),
        replace(h, steps=h.steps[:-1]),
        replace(h, times_s=(0.0, 1.0, 3.0)),
    ):
        with pytest.raises(ValueError, match="digest"):
            verify_history(s, bad, expected_digest=h.digest)


@pytest.mark.parametrize(
    "change", ["policy", "assembly", "hidden_time", "mesh", "table", "bounds", "mask"]
)
def test_different_input(change):
    h = solve(model())
    s = model()
    if change == "policy":
        s = model("hold")
    if change == "assembly":
        s = model(relative=False)
    if change == "hidden_time":
        s = model(gas=lambda t: 41.0 if t == 0.5 else 40.0)
    if change == "mesh":
        s.mesh.tri_area_m2[0] *= 1.01
    if change == "table":
        s.materials[2].conductivity[0] += 0.1
    if change == "bounds":
        s.limit_low_C = 1.0
    if change == "mask":
        s.material_rows[0][0][0] = False
    with pytest.raises(ValueError):
        verify_history(s, h, expected_digest=h.digest)


def test_rejection_preserves_prior_ledger():
    s = model()
    h = solve(s)
    original = h.digest
    calls = []

    def drift(t):
        calls.append(t)
        return 40.0 + len(calls)

    with pytest.raises(ValueError, match="boundary"):
        solve(model(gas=drift))
    with pytest.raises(ValueError):
        solve_history(s, -1.0, [0.0, 0.5], 0.5)
    verify_history(s, h, expected_digest=original)
