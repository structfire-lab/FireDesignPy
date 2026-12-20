"""FD#77 ambient stateful element candidate; no equilibrium or commit controller.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

import math
from dataclasses import dataclass

import numpy as np

from structdesignpy.elements.corotational3d import basic_kinematics as basic_kinematics
from structdesignpy.elements.fiber_station import basic_interpolation as basic_interpolation
from structdesignpy.elements.fiber_station import lobatto_rule as lobatto_rule
from structdesignpy.elements.fiber_station import spatial_fiber_pullback

from ..materials.steel_batch import SteelHistoryMaterial
from ..sections.fiber3d import FiberSection3D, SectionResult3D, SectionState3D
from .frame3d_reference import NodePose3D, ReferenceFrame3D

_BASIC = (6, 3, 4, 5, 9, 10, 11)


@dataclass(frozen=True, slots=True, eq=False)
class FiberElementState:
    element: "AmbientFiberElement3D"
    stations: tuple[SectionState3D, ...]


@dataclass(frozen=True, slots=True, eq=False)
class FiberElementResponse:
    base_state: FiberElementState
    trial_state: FiberElementState
    poses: tuple[NodePose3D, NodePose3D]
    section_results: tuple[SectionResult3D, ...]
    _force: bytes
    _spatial: bytes
    _chart: bytes

    @property
    def internal_force_N_Nm(self):
        return np.frombuffer(self._force, dtype=np.float64)

    @property
    def spatial_tangent(self):
        return np.frombuffer(self._spatial, dtype=np.float64).reshape(12, 12)

    @property
    def chart_hessian(self):
        return np.frombuffer(self._chart, dtype=np.float64).reshape(12, 12)


class FiberLineageError(ValueError):
    """An element or station does not belong to the expected parent."""


@dataclass(frozen=True, slots=True, eq=False, init=False)
class AmbientFiberElement3D:
    """One element owns distinct station identities; only ambient K0 steel history.

    The caller supplies a complete parent and receives a complete immutable trial.
    There is no commit, global solver, thermal binding or energy merit here.
    """

    frame: ReferenceFrame3D
    rigidity_Nm2: float
    rule: tuple[tuple[float, float], ...]
    _stations: tuple[FiberSection3D, ...]

    def __init__(self, frame, section, rigidity_Nm2, count):
        if type(frame) is not ReferenceFrame3D or type(section) is not FiberSection3D:
            raise ValueError("reference frame and FiberSection3D required")
        # A directly constructed inconsistent reference frame is not admissible.
        expected = ReferenceFrame3D.from_endpoints(frame.origin_m, frame.end_m, frame.vecxz)
        if (
            frame.length_m != expected.length_m
            or frame.basis_rows != expected.basis_rows
            or frame.reference_chord_m != expected.reference_chord_m
        ):
            raise ValueError("inconsistent reference frame")
        if (
            isinstance(rigidity_Nm2, (bool, np.bool_))
            or not math.isfinite(rigidity_Nm2)
            or rigidity_Nm2 <= 0.0
        ):
            raise ValueError("positive finite constant torsional rigidity required")
        if any(type(m) is not SteelHistoryMaterial for m in section.materials):
            raise ValueError("only ambient SteelHistoryMaterial is supported")
        rule = lobatto_rule(count)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "rigidity_Nm2", float(rigidity_Nm2))
        object.__setattr__(self, "rule", rule)
        # Same immutable layout/parameters, distinct section owners per station.
        object.__setattr__(
            self,
            "_stations",
            tuple(FiberSection3D(section.layout, section.materials) for _ in rule),
        )

    def initialize_state(self):
        return FiberElementState(
            self, tuple(section.initialize_state() for section in self._stations)
        )

    def evaluate(self, pose_i, pose_j, committed_state, *, dt_s):
        if (
            type(committed_state) is not FiberElementState
            or committed_state.element is not self
            or type(committed_state.stations) is not tuple
            or len(committed_state.stations) != len(self.rule)
        ):
            raise FiberLineageError("complete parent for this element required")
        for section, parent in zip(self._stations, committed_state.stations, strict=True):
            if (
                type(parent) is not SectionState3D
                or parent.section is not section
                or any(not np.all(block.temperature_C == 20.0) for block in parent.blocks)
            ):
                raise FiberLineageError("wrong station owner or nonambient parent")
        d, jacobian, hessians = basic_kinematics(self.frame, pose_i, pose_j)
        length = self.frame.length_m
        force = np.zeros(7)
        tangent = np.zeros((7, 7))
        results = []
        for (station, weight), section, parent in zip(
            self.rule, self._stations, committed_state.stations, strict=True
        ):
            B, torsion = basic_interpolation(length, station)
            temperature = np.full(len(section.layout.fiber_id), 20.0)
            out = section.evaluate(B @ d, temperature, parent, temperature, dt_s=dt_s)
            force += length * weight * (B.T @ out.force_basic)
            tangent += length * weight * (B.T @ out.tangent_basic @ B)
            results.append(out)
        # Constant torsion is integrated analytically, independently of axial plasticity.
        force += length * self.rigidity_Nm2 * (torsion @ d) * torsion
        tangent += length * self.rigidity_Nm2 * np.outer(torsion, torsion)
        spatial_force, chart, spatial = spatial_fiber_pullback(jacobian, hessians, force, tangent)
        trial = FiberElementState(self, tuple(out.trial_state for out in results))
        return FiberElementResponse(
            committed_state,
            trial,
            (pose_i, pose_j),
            tuple(results),
            spatial_force.tobytes(),
            spatial.tobytes(),
            chart.tobytes(),
        )
