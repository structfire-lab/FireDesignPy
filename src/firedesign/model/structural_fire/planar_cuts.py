"""Equilibrium cuts for straight corotational steel elements under nodal actions only."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import fsum, hypot, isfinite
from numbers import Real

import numpy as np
from firestructpy.domain import Dof
from firestructpy.solve.fiber_nonlinear2d import NonlinearStep

from .planar_frame import PlanarTransfer
from .planar_sections import SteelFrameResponse, SteelStation, capture_steel_sections


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError("finite real quantity required")
    return float(value)


@dataclass(frozen=True, slots=True)
class PlanarCut:
    """Positive tension, V=dM/ds along the current i-to-j chord, positive sagging."""

    ratio: float
    axial_N: float
    shear_N: float
    moment_Nm: float


@dataclass(frozen=True, slots=True)
class ChordResultants:
    length_m: float
    axial_N: float
    mid_moment_Nm: float
    half_change_Nm: float

    def __post_init__(self):
        if _number(self.length_m) <= 0:
            raise ValueError("positive current chord length required")
        for x in (self.axial_N, self.mid_moment_Nm, self.half_change_Nm):
            _number(x)
        _number(2 * self.half_change_Nm / self.length_m)

    def at(self, ratio: float) -> PlanarCut:
        """Evaluate on this element only, including its own side of either joint."""
        r = _number(ratio)
        if not 0 <= r <= 1:
            raise ValueError("cut ratio must lie in [0, 1]")
        moment = self.mid_moment_Nm + (2 * r - 1) * self.half_change_Nm
        return PlanarCut(
            r, self.axial_N, 2 * self.half_change_Nm / self.length_m, _number(moment)
        )


@lru_cache(maxsize=7)
def _rule(order):
    if not 2 <= order <= 8:
        raise ValueError("two to eight ordered Gauss sections required")
    xi, weights = np.polynomial.legendre.leggauss(order)
    return tuple(zip(map(float, xi), map(float, weights / 2), strict=True))


def project_gauss_resultants(length_m: float, axial_N, moment_Nm) -> ChordResultants:
    """Numerical projection only. Supply ordered Gauss-Legendre N and M, no span load.

    Virtual work of constant axial strain and the two linear bending strain
    functions in firestructpy.thermoelastic.strain_matrix gives N = mean(Ng)
    and M(xi) = mean(Mg) + 3 xi mean(xi_g Mg). The element length used for
    shear is the deformed length. No history or load admissibility is inferred.
    """
    n = tuple(map(_number, axial_N))
    m = tuple(map(_number, moment_Nm))
    rule = _rule(len(n))
    if len(n) != len(m):
        raise ValueError("mismatched station counts")
    return ChordResultants(
        _number(length_m),
        fsum(w * v for (_, w), v in zip(rule, n, strict=True)),
        fsum(w * v for (_, w), v in zip(rule, m, strict=True)),
        3 * fsum(x * w * v for (x, w), v in zip(rule, m, strict=True)),
    )


@dataclass(frozen=True, slots=True)
class StationCut:
    section: SteelStation
    equilibrium: PlanarCut


@dataclass(frozen=True, slots=True)
class ElementCuts:
    element: str
    start: str
    end: str
    resultants: ChordResultants
    stations: tuple[StationCut, ...]


@dataclass(frozen=True, slots=True)
class SteelCuts:
    frame: SteelFrameResponse
    elements: tuple[ElementCuts, ...]


def capture_steel_cuts(transfer: PlanarTransfer, step: NonlinearStep) -> SteelCuts:
    """Return both constitutive observations and equilibrium cuts from one current step.

    No trial evaluation, spatial averaging across joints or load redistribution.
    The existing planar transfer supports nodal loading only.
    """
    analysis = transfer.binding.analysis
    with analysis._lock:
        frame = capture_steel_sections(transfer, step)
        groups = defaultdict(list)
        for s in frame.stations:
            groups[s.element].append(s)
        elements = []
        nodes = analysis.domain.coordinates_glb_m
        dofs = analysis.domain.dofs
        u = step.state.displacement_glb
        for e in frame.actions.elements:
            if not step.state.members[e.element].corotational:
                raise ValueError("expected corotational element")
            stations = groups[e.element]
            delta = [
                (nodes[e.end][i] - nodes[e.start][i])
                + (u[dofs.index(e.end, d)] - u[dofs.index(e.start, d)])
                for i, d in enumerate((Dof.UX, Dof.UY))
            ]
            field = project_gauss_resultants(
                hypot(*delta),
                (s.axial_N for s in stations),
                (s.moment_Nm for s in stations),
            )
            cuts = tuple(
                StationCut(s, field.at((x + 1) / 2))
                for s, (x, _) in zip(stations, _rule(len(stations)), strict=True)
            )
            elements.append(ElementCuts(e.element, e.start, e.end, field, cuts))
        return SteelCuts(frame, tuple(elements))
