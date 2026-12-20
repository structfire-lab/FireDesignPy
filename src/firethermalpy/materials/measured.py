"""Reproducible protection curves from source-bound, discrete SI measurements."""

import csv
import io
from hashlib import sha256
from math import isfinite
from numbers import Real

import numpy as np

from ..material_registry import SourceRef, text
from .catalog import _PRIMITIVE, ThermalRecord, _series


def _scalar(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError("expected a finite real scalar")
    return float(value)


def refine_protection(
    parent: ThermalRecord,
    raw: bytes,
    *,
    revision: str,
    max_step_C: float = 1.0,
    cp_observation: tuple[float, float, str] | None = None,
    ambient_lower_C: float | None = None,
) -> tuple[ThermalRecord, bytes]:
    """Derive a new record and its exact CSV. Keep the original as the measured series.

    An optional (temperature_C, cp_J_kgK, clause) is an additional observation
    from the same source. Interpolate k and density independently at that point.
    A lower bound explicitly requests constant first-knot properties down to it.
    """
    if (
        type(parent) is not ThermalRecord
        or parent.family not in ("sprayed_fireproofing", "gypsum_board")
        or parent.storage != "PRIMITIVE"
    ):
        raise ValueError("expected primitive protection measurements")
    text(revision)
    if revision == parent.revision or type(raw) is not bytes:
        raise ValueError("supply original bytes and a distinct revision")
    parent.source.verify_bytes(raw)
    _, (t, k, rho, cp) = _series(raw, parent.source)
    step = _scalar(max_step_C)
    if step <= 0:
        raise ValueError("positive temperature step required")
    knots = t
    cp_t = t
    details = [f"piecewise linear v1, step <= {step!r} C"]
    if cp_observation is not None:
        temp, capacity, clause = cp_observation
        text(clause)
        temp, capacity = _scalar(temp), _scalar(capacity)
        if not t[0] < temp < t[-1] or temp in t or capacity <= 0:
            raise ValueError("expected a new interior positive specific heat observation")
        pos = t.searchsorted(temp)
        cp_t = knots = np.insert(t, pos, temp)
        cp = np.insert(cp, pos, capacity)
        details.append(f"cp({temp!r} C) = {capacity!r} J/kg/K from {clause}")
    if ambient_lower_C is not None:
        low = _scalar(ambient_lower_C)
        if not 0 <= low < t[0] <= 25:
            raise ValueError("expected a lower bound below a room-temperature first knot")
        knots = np.r_[low, knots]
        details.append(f"assumed constant below {float(t[0])!r} C to {low!r} C")
    intervals = np.ceil(np.diff(knots) / step)
    if not np.all(intervals >= 1) or intervals.sum() > 100_000:
        raise ValueError("unsupported refinement size")
    mesh = np.concatenate(
        [
            np.linspace(lo, hi, int(count), endpoint=False)
            for lo, hi, count in zip(knots[:-1], knots[1:], intervals, strict=True)
        ]
        + [knots[-1:]]
    )
    if np.any(np.diff(mesh) <= 0):
        raise ValueError("unresolved temperature knots")
    # Choi (2020), DOI 10.1007/s13296-020-00322-8, Eq. (1) and Table 2.
    # Reported k already incorporates diffusivity. Preserve k at source knots.
    # Linear interpolation and optional low-temperature extension are modeling choices.
    # supplied_table integrates rho*cp exactly between these knots. No extra latent heat.
    cols = [np.interp(mesh, grid, values) for grid, values in ((t, k), (t, rho), (cp_t, cp))]
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(_PRIMITIVE)
    ref = parent.source
    for row in zip(mesh, *cols, strict=True):
        writer.writerow((ref.source_preset_id, *row))
    data = buf.getvalue().encode()
    origin = "synthetic" if ref.is_fictional else "derived"
    source = SourceRef(
        f"{origin}://protection/{parent.digest}",
        sha256(data).hexdigest(),
        ref.is_fictional,
        "RECOMPUTED_BYTES",
        ref.source_preset_id,
        document_edition=ref.document_edition,
        doi=ref.doi,
        clause=", ".join(details),
    )
    return ThermalRecord(parent.family, revision, source, parent.rights, data), data
