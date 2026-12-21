"""The point roster is independent of material-block order and loading history."""

from dataclasses import replace

import numpy as np
import pytest
from firestructpy.materials.steel_batch import SteelHistoryMaterial
from firestructpy.sections.fiber2d import FiberLayout, FiberSection


def test_interleaved_steel_station():
    layout = FiberLayout(
        ("a", "b", "c", "d"),
        np.array([13, 7, 12, 15], np.int64),
        np.array([[-0.06, 0.0], [-0.03, 0.0], [0.03, 0.0], [0.06, 0.0]]),
        np.full(4, 0.002),
        np.array([0, 1, 0, 1], np.int64),
    )
    section = FiberSection(
        layout,
        (
            SteelHistoryMaterial("a", "A", 355e6, 200e9),
            SteelHistoryMaterial("b", "B", 275e6, 200e9),
        ),
    )
    parent = section.initialize_state()
    cold = np.full(4, 20.0)
    T = np.array([220.0, 160.0, 110.0, 70.0])
    result = section.evaluate(np.array([-0.002, 0.003]), T, parent, cold, dt_s=20.0)
    sibling = section.evaluate(np.array([-0.002, 0.003]), T, parent, cold, dt_s=20.0)
    section.verify_steel_response(result.trial_state, result, T)
    for wrong in (
        sibling,
        replace(result, material_response=result.material_response[::-1]),
        replace(result, material_response=sibling.material_response),
        replace(result, material_response=result.material_response[:1]),
    ):
        with pytest.raises(ValueError):
            section.verify_steel_response(result.trial_state, wrong, T)
    with pytest.raises(ValueError):
        section.verify_steel_response(result.trial_state, result, T[::-1])
    section.verify_steel_response(result.trial_state, result, T)
