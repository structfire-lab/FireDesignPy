"""Read steel section resultants and algorithmic tangents from a current planar step."""

from dataclasses import dataclass

from firestructpy.materials.steel_batch import SteelHistoryMaterial
from firestructpy.solve.fiber_nonlinear2d import NonlinearStep

from ..structural_fire.planar_actions import PlanarActions, capture_actions
from ..structural_fire.planar_frame import PlanarTransfer


@dataclass(frozen=True, slots=True)
class SteelStation:
    """Member abscissa and section response in the positive-tension convention."""

    element: str
    member_id: str
    station: int
    s_m: float
    axial_N: float
    moment_Nm: float
    axial_tangent_N: float
    coupling_tangent_Nm: float
    bending_tangent_Nm2: float
    min_temperature_C: float
    max_temperature_C: float
    peak_abs_stress_Pa: float
    max_accumulated_plastic_strain: float


@dataclass(frozen=True, slots=True)
class SteelFrameResponse:
    actions: PlanarActions
    stations: tuple[SteelStation, ...]


def capture_steel_sections(transfer: PlanarTransfer, step: NonlinearStep) -> SteelFrameResponse:
    """Capture actions and station data under one lock. No material trials are repeated."""
    with transfer.binding.analysis._lock:
        actions = capture_actions(transfer, step)
        stations = []
        for element in actions.elements:
            key = element.element
            receipt = transfer.binding.receipts[key]
            member = step.state.members[key]
            section = member.section
            if not all(isinstance(m, SteelHistoryMaterial) for m in section.materials):
                raise ValueError("steel history sections required")
            results = step.assembled.member_responses[key].station_results
            for i, (s, result) in enumerate(zip(receipt.evaluation_s_m, results, strict=True)):
                tangent = result.tangent_basic
                if tangent is None:
                    raise ValueError("missing section tangent")
                section.verify_steel_response(member.committed[i], result, member.temperature_C[i])
                blocks = result.trial_state.blocks
                stations.append(
                    SteelStation(
                        key,
                        receipt.member_id,
                        i,
                        float(s),
                        *map(float, result.force_basic),
                        float(tangent[0, 0]),
                        float(tangent[0, 1]),
                        float(tangent[1, 1]),
                        min(float(b.field("temperature_C").min()) for b in blocks),
                        max(float(b.field("temperature_C").max()) for b in blocks),
                        float(abs(result.stress_Pa).max()),
                        max(float(b.field("strain_plastic_accumulated").max()) for b in blocks),
                    )
                )
        return SteelFrameResponse(actions, tuple(stations))
