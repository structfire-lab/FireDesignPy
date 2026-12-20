"""First-heating material histories from a declared 0 to 20 °C datum."""

from dataclasses import replace

from .ambient_start import _finite
from .history import ConcreteHistoryPoint, SteelHistoryPoint


class AmbientStartHistory:
    """Own one virgin history. All trial inputs and published states use the actual datum.

    Below 20 °C use the 20 °C mechanical law and a caller-specified constant
    expansion coefficient. Cooling and checkpoint conversion are outside this scope.
    """

    __slots__ = ("_alpha", "_committed", "_pending", "_point", "_reference")

    def __init__(self, *, reference_C, alpha_per_K, fy20=None, fc20=None, E20=None):
        reference, alpha = _finite(reference_C), _finite(alpha_per_K)
        if not 0 <= reference <= 20 or alpha <= 0:
            raise ValueError("expected reference in [0,20] C and positive expansion")
        if (fy20 is None) == (fc20 is None):
            raise ValueError("specify exactly one of fy20 (steel) or fc20 (concrete)")
        if fy20 is None:
            if E20 is not None:
                raise ValueError("E20 is a steel parameter")
            point = ConcreteHistoryPoint(fc20)
            initial = replace(point.committed, T=reference, Tmax=reference)
        else:
            point = (
                SteelHistoryPoint(fy20) if E20 is None else SteelHistoryPoint(fy20, E20)
            )
            initial = replace(point.committed, T=reference)
        self._point = point
        self._reference = reference
        self._alpha = alpha
        self._committed = initial
        self._pending = None

    @property
    def committed(self):
        return self._committed

    @property
    def pending(self):
        return self._pending

    def trial(self, total, T):
        self.rollback()
        temperature = _finite(T)
        strain = _finite(total)
        if temperature < self._committed.T:
            raise ValueError("first heating only")
        # FD381 research convention. The original laws measure thermal elongation
        # from 20 °C. Shift total strain once by the low-temperature contribution
        # so the original stress update, plasticity and ETC increment remain intact.
        offset = self._alpha * (min(temperature, 20.0) - self._reference)
        state = self._point.trial(strain - offset, max(temperature, 20.0))
        changes = (
            {} if isinstance(self._point, SteelHistoryPoint) else {"Tmax": temperature}
        )
        self._pending = replace(
            state,
            T=temperature,
            total=strain,
            thermal=state.thermal + offset,
            **changes,
        )
        return self._pending

    def rollback(self):
        self._point.rollback()
        self._pending = None
        return self._committed

    def commit(self):
        if self._pending is None:
            raise RuntimeError("no valid trial")
        self._point.commit()
        self._committed = self._pending
        self._pending = None
        return self._committed
