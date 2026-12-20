"""Opt-in fixed first-order force-transfer stopping contract (R16B research).

The maps consume physical end wrenches once. They are already scaled in the
retained chart; no force correction is applied to any returned response.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from dataclasses import dataclass

import numpy as np

from ..mixed.fiber_bowing3d import _immutable


@dataclass(frozen=True, slots=True, eq=False)
class NativeTransferPolicy:
    physical_scale: np.ndarray
    free_map: np.ndarray
    support_map: np.ndarray
    native_count: int
    norm: str

    def __post_init__(self):
        if type(self.native_count) is not int or self.native_count < 1:
            raise ValueError('positive participating native count required')
        if self.norm not in ('l2', 'inf'):
            raise ValueError('explicit existing solver norm required')
        for name in ('physical_scale', 'free_map', 'support_map'):
            value = np.asarray(getattr(self, name), dtype=float)
            if not np.isfinite(value).all():
                raise ValueError('nonfinite transfer map')
            if name == 'physical_scale':
                if value.shape != (12,) or np.any(value <= 0):
                    raise ValueError('positive physical end wrench scales required')
            elif value.ndim != 2 or value.shape[1] != 12:
                raise ValueError('retained transfer map must have 12 columns')
            object.__setattr__(self, name, _immutable(value))

    @property
    def budget(self):
        return 0.1 * 1e-9 / self.native_count

    def measure(self, transfer):
        t = np.asarray(transfer, dtype=float)
        if t.shape != (12,) or not np.isfinite(t).all():
            raise ValueError('finite end wrench transfer required')
        vectors = (self.physical_scale * t, self.free_map @ t, self.support_map @ t)
        norms = tuple(
            float(np.linalg.norm(v, 2 if self.norm == 'l2' else np.inf)) if v.size else 0.
            for v in vectors
        )
        return TransferEstimate(
            _immutable(t),
            *(_immutable(v) for v in vectors),
            norms,
            self.budget,
            self.norm,
            self.native_count,
        )


@dataclass(frozen=True, slots=True, eq=False)
class TransferEstimate:
    physical_wrench: np.ndarray
    physical_scaled: np.ndarray
    free_scaled: np.ndarray
    support_scaled: np.ndarray
    norms: tuple[float, float, float]
    budget: float
    norm: str
    native_count: int

    @property
    def satisfied(self):
        return max(self.norms) <= self.budget
