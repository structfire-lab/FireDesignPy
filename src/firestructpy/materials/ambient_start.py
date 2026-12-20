"""Optional 0-20 C start for stateless point checks with an explicit stress-free datum."""

from dataclasses import dataclass, replace
from math import isfinite
from numbers import Real

from .concrete import ConcreteEnvelope, ConcreteResponse, thermal_strain_relative
from .steel import SteelEnvelope, SteelResponse, thermal_strain


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError("expected a finite real scalar")
    return float(value)


@dataclass(frozen=True, slots=True)
class AmbientStartEnvelope:
    """Point diagnostic only. The caller supplies the sub-20 C expansion coefficient.

    Free strain below 20 C is linear. Strength and stiffness use the 20 C point
    envelope there. The input to evaluate_total is total strain since reference_C.
    No change to thermal history, unloading, cooling or checkpoint semantics.
    """

    law: SteelEnvelope | ConcreteEnvelope
    reference_C: float
    alpha_per_K: float

    def __post_init__(self):
        if type(self.law) is not SteelEnvelope and not (
            type(self.law) is ConcreteEnvelope and self.law.mode == "EC4"
        ):
            raise ValueError("only steel and EC4 monotonic envelopes are supported")
        reference = _finite(self.reference_C)
        alpha = _finite(self.alpha_per_K)
        if not 0 <= reference <= 20 or alpha <= 0:
            raise ValueError(
                "expected a reference in [0,20] C and a positive coefficient"
            )
        object.__setattr__(self, "reference_C", reference)
        object.__setattr__(self, "alpha_per_K", alpha)

    def free_strain(self, temperature_C: float) -> float:
        # FD381 research assumption below 20 C. Integrate alpha from the stress-free
        # datum to 20 C, then add the original steel or EC4 relative elongation.
        value = _finite(temperature_C)
        if value < 0 or value < self.reference_C:
            raise ValueError("heating from the declared reference only")
        if value <= 20:
            return self.alpha_per_K * (value - self.reference_C)
        if type(self.law) is SteelEnvelope:
            hot = thermal_strain(value)
        else:
            if value > 1100:
                raise ValueError("outside the EC4 envelope range")
            hot = thermal_strain_relative(value)
        return self.alpha_per_K * (20 - self.reference_C) + hot

    def evaluate_total(
        self, total_strain: float, temperature_C: float
    ) -> SteelResponse | ConcreteResponse:
        """Subtract free strain once. Return stress and tangent in Pa."""
        value = _finite(temperature_C)
        free = self.free_strain(value)
        mechanical = _finite(total_strain) - free
        response = self.law.evaluate(mechanical, 20.0 if value < 20 else value)
        if isinstance(response, SteelResponse):
            return replace(response, thermal_strain=free)
        return response
