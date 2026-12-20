"""Accepted-step views independent of result sampling, for private section integrations."""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from ..facets.step_session import _FacetStepSession


@dataclass(frozen=True)
class AcceptedFrame:
    record: MappingProxyType
    temperature_C: np.ndarray


def accepted_frames(session, increments_s):
    """Stream all accepted full fields and cumulative energies without adding internal exchange.

    This is the sole driver while the iterator is active.
    The caller chooses which fields to persist after observing their accepted records.
    """
    if type(session) is not _FacetStepSession:
        raise ValueError("expected a section session")
    previous_s = session.time_s
    for dt_s in increments_s:
        if previous_s != session.time_s:
            raise ValueError("interleaved section writers")
        reduced, record = session.advance(dt_s)
        previous_s = session.time_s
        full = session._review.expand(reduced)
        record.update(
            cumulative_heat_J_m=session.heat_J_m,
            cumulative_storage_J_m=session.storage_J_m,
            cumulative_defect_J_m=session.heat_J_m - session.storage_J_m,
        )
        yield AcceptedFrame(
            MappingProxyType(record), np.frombuffer(full.tobytes(), dtype=np.float64)
        )
