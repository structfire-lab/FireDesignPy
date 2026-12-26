"""Time integration of signed mean heat fluxes at a fixed reference temperature."""

from dataclasses import dataclass

import numpy as np


def _numeric(value, rank):
    if np.ma.isMaskedArray(value):
        raise ValueError("masked data are not supported")
    raw = np.asarray(value)
    if (
        raw.ndim != rank
        or raw.dtype.kind not in "iuf"
        or (
            not isinstance(value, np.ndarray)
            and any(
                type(v) in (bool, np.bool_)
                for v in np.asarray(value, dtype=object).flat
            )
        )
    ):
        raise ValueError("real numeric array required")
    a = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError("finite values required")
    return np.frombuffer(a.tobytes(), dtype=np.float64).reshape(a.shape)


def _clock(value):
    t = _numeric(value, 1)
    if len(t) < 2 or t[0] < 0 or np.any(np.diff(t) <= 0):
        raise ValueError(
            "strictly increasing nonnegative interval edges in seconds required"
        )
    return t


@dataclass(frozen=True, slots=True, eq=False)
class MeanHeatFlux:
    """One row per interval (left, right], one column per receiving face.

    Supply inward-positive, signed fluxes at a common reference temperature.
    The caller owns face mapping and physical interpretation. This type never
    interprets point observations or computes surface losses.
    """

    edges_s: np.ndarray
    values: np.ndarray
    faces: tuple[str, ...]
    reference_C: float
    unit: str
    sign: str
    statistic: str

    def __post_init__(self):
        if any(type(v) is not str for v in (self.unit, self.sign, self.statistic)) or (
            self.unit,
            self.sign,
            self.statistic,
        ) != ("W/m2", "inward", "interval_mean"):
            raise ValueError("expected W/m2, inward and interval_mean")
        t = _clock(self.edges_s)
        q = _numeric(self.values, 2)
        ref = float(_numeric(self.reference_C, 0))
        if ref < -273.15:
            raise ValueError("reference temperature below absolute zero")
        if (
            type(self.faces) is not tuple
            or not self.faces
            or any(type(s) is not str or not s or s.strip() != s for s in self.faces)
            or len(set(self.faces)) != len(self.faces)
            or q.shape != (len(t) - 1, len(self.faces))
        ):
            raise ValueError("expected one mean per interval and unique named face")
        object.__setattr__(self, "edges_s", t)
        object.__setattr__(self, "values", q)
        object.__setattr__(self, "reference_C", ref)

    def at_end(self, end_s):
        """Return a held value for a substep contained in one source interval."""
        t = float(_numeric(end_s, 0))
        if not self.edges_s[0] < t <= self.edges_s[-1]:
            raise ValueError("end time outside flux support")
        return self.values[np.searchsorted(self.edges_s, t, side="left") - 1]

    def rebin(self, edges_s):
        """Average over explicit, fully covered windows using overlap duration.

        For a target (a,b], integrate q_i times its overlap with (t_i,t_{i+1}]
        and divide by b-a. Each column is integrated independently. Do not
        assume that equal exposure at the reference implies equal temperatures.
        """
        t = _clock(edges_s)
        s = self.edges_s
        if t[0] < s[0] or t[-1] > s[-1]:
            raise ValueError("target outside flux support")
        # Merge all internal cuts once. Each part belongs to one source row.
        inner = s[np.searchsorted(s, t[0], "right") : np.searchsorted(s, t[-1])]
        cuts = np.union1d(t, inner)
        start = np.searchsorted(cuts, t[:-1])
        rows = np.searchsorted(s, cuts[1:], side="left") - 1
        widths = np.diff(cuts) / np.repeat(
            np.diff(t), np.diff(np.append(start, len(rows)))
        )
        with np.errstate(over="raise", invalid="raise"):
            means = np.add.reduceat(self.values[rows] * widths[:, None], start, axis=0)
        return MeanHeatFlux(
            t, means, self.faces, self.reference_C, self.unit, self.sign, self.statistic
        )
