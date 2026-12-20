"""Point histories paired with the current accepted planar steel frame."""

from dataclasses import dataclass

from firestructpy.solve.fiber_nonlinear2d import NonlinearStep

from ..structural_fire.planar_frame import PlanarTransfer
from ..structural_fire.planar_sections import SteelFrameResponse, capture_steel_sections


@dataclass(frozen=True, slots=True)
class SteelFiber:
    """One material point. Station and fiber indices are zero based."""

    element: str
    station: int
    fiber: int
    fiber_id: str
    source_fiber_id: int
    material_index: int
    y_m: float
    z_m: float
    area_m2: float
    temperature_C: float
    strain_total: float
    strain_thermal: float
    strain_plastic: float
    strain_plastic_accumulated: float
    stress_Pa: float

    @property
    def strain_mechanical(self) -> float:
        return self.strain_total - self.strain_thermal


@dataclass(frozen=True, slots=True)
class SteelFiberResponse:
    frame: SteelFrameResponse
    fibers: tuple[SteelFiber, ...]


def capture_steel_fibers(transfer: PlanarTransfer, step: NonlinearStep) -> SteelFiberResponse:
    """Read committed blocks in layout order, including interleaved steel materials."""
    with transfer.binding.analysis._lock:
        frame = capture_steel_sections(transfer, step)
        points = []
        for section in frame.stations:
            key, station = section.element, section.station
            member = step.state.members[key]
            layout = member.section.layout
            blocks = member.committed[station].blocks
            result = step.assembled.member_responses[key].station_results[station]
            offsets = [0] * len(blocks)
            for i, material in enumerate(layout.material_index):
                block = blocks[material]
                j = offsets[material]
                offsets[material] += 1
                source_id = int(layout.source_fiber_id[i])
                if (
                    block.material_point_id[j] != source_id
                    or block.field("stress_Pa")[j] != result.stress_Pa[i]
                    or block.field("strain_total")[j] != result.strain_total[i]
                ):
                    raise ValueError("inconsistent steel fiber observation")
                y, z = layout.centroid_loc_yz_m[i]
                points.append(
                    SteelFiber(
                        key,
                        station,
                        i,
                        layout.fiber_id[i],
                        source_id,
                        int(material),
                        float(y),
                        float(z),
                        float(layout.area_m2[i]),
                        float(block.field("temperature_C")[j]),
                        float(result.strain_total[i]),
                        float(block.field("strain_thermal")[j]),
                        float(block.field("strain_plastic")[j]),
                        float(block.field("strain_plastic_accumulated")[j]),
                        float(result.stress_Pa[i]),
                    )
                )
        return SteelFiberResponse(frame, tuple(points))
