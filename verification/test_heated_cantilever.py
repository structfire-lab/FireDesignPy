"""Installed API checks for a manufactured, singly heated steel section."""

import itertools
from dataclasses import replace

import numpy as np
import pytest
from examples.results.heated_cantilever import (
    TIMES,
    heat,
    observe,
    prepare,
    run,
    thermal_model,
)
from firedesign.model.structural_fire.planar_heating import advance_heating
from firethermalpy.section.history import solve_history


def test_linked_cantilever():
    _, rows, _ = run()
    assert tuple(r["time_s"] for r in rows) == TIMES
    assert all(a["generation"] < b["generation"] for a, b in itertools.pairwise(rows))
    assert rows[0]["tip_mm"] < 0 < rows[-1]["tip_mm"]
    assert rows[-1]["min_C"] < rows[-1]["max_C"]
    assert max(r["max_error_C"] for r in rows) < 1e-11


@pytest.mark.parametrize(
    "change", ["position", "material", "boundary", "time", "digest"]
)
def test_reject_changed_source_before_publication(tmp_path, change):
    model, h = heat()
    digest = h.digest
    if change == "position":
        model.mesh.node_loc_xy_m[0, 1] += 0.001
    if change == "material":
        model.materials[3].conductivity[0] += 1
    if change == "boundary":
        model.boundary.gas_temperature_C = 550.0
    if change == "time":
        h = replace(h, times_s=(0.0, 20.0, 60.0, 90.0, 120.0))
    if change == "digest":
        digest = "f" * 64
    with pytest.raises(ValueError):
        prepare(model, h, digest, tmp_path)
    assert not list(tmp_path.iterdir())


def test_other_valid_history_cannot_redefine_exposure(tmp_path):
    model = thermal_model()
    model.boundary.gas_temperature_C = 600.0
    h = solve_history(model, 20.0, TIMES, 2.0)
    with pytest.raises(ValueError, match="boundary"):
        prepare(model, h, h.digest, tmp_path)
    assert not list(tmp_path.iterdir())


def test_current_parent_only(tmp_path):
    model, h = heat()
    transfer = prepare(model, h, h.digest, tmp_path)
    session = transfer.binding.analysis
    cold = transfer.advance_ambient(1, parent=session.committed)
    np.testing.assert_array_equal(
        next(iter(cold.state.members.values())).section.layout.source_fiber_id,
        np.arange(7, -1, -1),
    )
    hot = advance_heating(transfer, 30, parent=cold.state).endpoints[-1]
    before = session.snapshot()
    with pytest.raises(ValueError, match="current"):
        observe(transfer, cold, h)
    with pytest.raises(ValueError, match="current"):
        advance_heating(transfer, 60, parent=cold.state)
    other = tmp_path / "other"
    other.mkdir()
    second = prepare(model, h, h.digest, other)
    other_cold = second.advance_ambient(1, parent=second.binding.analysis.committed)
    foreign = advance_heating(second, 30, parent=other_cold.state).endpoints[-1]
    assert foreign.state.generation == hot.state.generation
    with pytest.raises(ValueError, match="current"):
        observe(transfer, foreign, h)
    assert session.committed is hot.state and session.snapshot() == before
    assert (
        advance_heating(transfer, 60, parent=hot.state).path.status == "TARGET_REACHED"
    )
