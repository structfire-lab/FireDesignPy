"""Private fixed-configuration accepted-step ledger, not a production time integrator.

Trial temperatures belong to the unchanged Newton driver. A failed attempt does not
commit temperatures, time or heat. Corrupted prepared data require a new review.
"""
from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ..solver import ENERGY_TOLERANCE, RESIDUAL_TOLERANCE_W_m
from .transient import _FacetTransientReview


@dataclass(frozen=True)
class _AcceptedStepState:
    temperature_bytes: bytes
    time_s: float
    records: tuple[dict, ...]
    heat_J_m: float
    storage_J_m: float


class _FacetStepSession:
    """Single-owner, serial fixed-topology review; explicit caller-selected retries."""

    def __init__(self, review: _FacetTransientReview, temperature_C: ArrayLike):
        if type(review) is not _FacetTransientReview:
            raise ValueError("HT_FACET_SESSION_REVIEW")
        review._check_geometry()
        initial_C = review._admit_reduced_state(temperature_C)
        full_C = review.expand(initial_C)
        if full_C.min() < review.limit_low_C or full_C.max() > review.limit_high_C:
            raise ValueError("HT_FACET_SESSION_INITIAL_DOMAIN")
        self._review = review
        self._accepted = _AcceptedStepState(initial_C.tobytes(), 0., (), 0., 0.)

    @property
    def temperature_C(self) -> np.ndarray:
        return np.frombuffer(self._accepted.temperature_bytes, dtype=np.float64).copy()

    @property
    def time_s(self) -> float:
        return self._accepted.time_s

    @property
    def records(self) -> tuple[dict, ...]:
        return deepcopy(self._accepted.records)

    @property
    def heat_J_m(self) -> float:
        return self._accepted.heat_J_m

    @property
    def storage_J_m(self) -> float:
        return self._accepted.storage_J_m

    def advance(self, dt_s: float) -> tuple[np.ndarray, dict]:
        """Commit only after convergence and admission; failure leaves the ledger intact."""
        self._review._check_geometry()
        raw = np.asarray(dt_s)
        if raw.shape != () or raw.dtype.kind not in "fiu" or not np.isfinite(raw):
            raise ValueError("HT_FACET_SESSION_STEP_TIME")
        step_s = float(raw)
        previous = self._accepted
        end_s = previous.time_s + step_s
        if not math.isfinite(end_s) or end_s <= previous.time_s:
            raise ValueError("HT_FACET_SESSION_STEP_TIME")
        # Use the represented time interval in both solver and ledger.
        step_s = end_s - previous.time_s
        trial_C, record = self._review.advance(self.temperature_C, step_s, end_s)
        self._review._check_geometry()
        admitted_C = self._review._admit_reduced_state(trial_C)
        if (not all(math.isfinite(record[key]) for key in
                    ("heat_J_m", "storage_J_m", "energy_relative", "residual_inf_W_m"))
                or not 0. <= record["energy_relative"] <= ENERGY_TOLERANCE
                or not 0. <= record["residual_inf_W_m"] <= RESIDUAL_TOLERANCE_W_m
                or record["storage_status"] != self._review._storage_status):
            raise ValueError("HT_FACET_SESSION_ACCEPTED_RECORD")
        accepted_record = dict(deepcopy(record), time_s=end_s, dt_s=step_s)
        records = (*previous.records, accepted_record)
        heat_J_m = math.fsum(row["heat_J_m"] for row in records)
        storage_J_m = math.fsum(row["storage_J_m"] for row in records)
        if not math.isfinite(heat_J_m) or not math.isfinite(storage_J_m):
            raise ValueError("HT_FACET_SESSION_ENERGY")
        # Build all owned outputs before the single accepted-state assignment.
        result = admitted_C.copy(), deepcopy(accepted_record)
        self._accepted = _AcceptedStepState(
            admitted_C.tobytes(), end_s, records, heat_J_m, storage_J_m,
        )
        return result
