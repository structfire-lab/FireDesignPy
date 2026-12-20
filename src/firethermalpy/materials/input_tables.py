"""Bounded SI input for a reviewer-supplied thermal property table."""

import csv
import io
from hashlib import sha256

import numpy as np

from .tables import supplied_table

PROPERTY_COLUMNS = ("degC", "k_W_mK", "rho_kg_m3", "cp_J_kgK")


def series_bytes(raw: bytes, digest: str, columns: tuple[str, ...]) -> np.ndarray:
    """Read exact UTF-8 CSV bytes in memory. The caller supplies trusted column names."""
    if type(raw) is not bytes or len(raw) > 1_048_576 or sha256(raw).hexdigest() != digest:
        raise ValueError("source digest or size mismatch")
    try:
        reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        if tuple(next(reader, ())) != columns:
            raise ValueError("unexpected SI columns")
        data = []
        for row in reader:
            if len(row) != len(columns) or len(data) >= 10000:
                raise ValueError("invalid row size or row limit")
            data.append([float(value) for value in row])
    except csv.Error as exc:
        raise ValueError("invalid CSV") from exc
    values = np.asarray(data, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all() or np.any(np.diff(values[:, 0]) <= 0):
        raise ValueError("expected finite rows with strictly increasing abscissas")
    return values.T


def property_table(raw: bytes, digest: str, *, lower_C: float, upper_C: float):
    """Use the supplied density curve directly. Do not infer moisture or dry density.

    The caller provides a finite working envelope including the initial temperature.
    Any extension must be explicit in the reviewed table. The existing supplied_table
    integrates the product of piecewise linear density and specific heat.
    """
    t, k, rho, cp = series_bytes(raw, digest, PROPERTY_COLUMNS)
    if not t[0] <= lower_C <= upper_C <= t[-1] or np.any(k <= 0):
        raise ValueError("table must cover the temperature envelope with positive conductivity")
    return supplied_table(t, k, rho, cp, source=digest)
