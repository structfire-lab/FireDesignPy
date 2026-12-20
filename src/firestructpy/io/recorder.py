"""Internal K0 records of accepted structural responses and numerical stops."""

import json
from dataclasses import asdict

import numpy as np

from ..elements.fiber_member2d import _stations
from ..solve.fiber_nonlinear2d import NonlinearAnalysis, NonlinearState, NonlinearStep
from ..solve.fiber_path2d import PathResult
from ..thermal.binding import ThermalBinding


def _json(record: dict) -> bytes:
    return json.dumps(record, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


_NODE_DOF = ("UX", "UY", "RZ")
_END_FORCE = ("Fx", "Fy", "Mz")
_COMPONENTS = {
    "node_displacement": {"names": _NODE_DOF, "units": ("m", "m", "rad")},
    "global_action": {"names": _END_FORCE, "units": ("N", "N", "Nm")},
    "local_end_action": {"names": ("N", "Vy", "Mz"), "units": ("N", "N", "Nm")},
    "section_force": {"names": ("N", "Mz"), "units": ("N", "Nm")},
    "section_deformation": {"names": ("strain_axial", "curvature_z"), "units": ("1", "1_m")},
    "fiber_stress": {"units": "Pa"},
    "fiber_strain": {"units": "1"},
    "fiber_temperature": {"units": "C", "basis": "absolute"},
}


class Recorder:
    """Capture engine values after publication and label derived end actions separately."""

    def __init__(self, analysis: NonlinearAnalysis, thermal: ThermalBinding | None = None) -> None:
        if thermal is not None and thermal.analysis is not analysis:
            raise ValueError("thermal binding belongs to a different structural analysis")
        self._analysis = analysis
        self._thermal = thermal
        self._last_state = analysis.committed
        self._records: list[bytes] = []

    def write_commit(self, *steps: NonlinearStep) -> None:
        """Record one published step or both fine steps of a published interval."""
        if not steps or steps[-1].state is not self._analysis.committed:
            raise ValueError("records must end at the currently committed state")
        parent = self._last_state
        records = []
        for step in steps:
            self._verify_lineage(parent, step)
            if self._thermal is not None:
                self._thermal.verify_state(step.state)
            records.append(_json(self._record(step)))
            parent = step.state
        if self._analysis.committed is not parent:
            raise ValueError("committed state advanced while recording")
        self._records.extend(records)
        self._last_state = parent

    def write_failure(self, result: PathResult) -> None:
        """Record the stop and the last accepted generation without trial responses."""
        if (
            result.state is not self._last_state
            or result.state is not self._analysis.committed
            or result.event is None
        ):
            raise ValueError("a stop must belong to the last recorded committed state")
        self._records.append(
            _json(
                {
                    "kind": "stop",
                    "status": result.status,
                    "generation": result.state.generation,
                    "time_s": result.state.time_s,
                    "load_factor": result.state.load_factor,
                    "trials": result.trials,
                    "event": asdict(result.event),
                }
            )
        )

    def to_bytes(self) -> bytes:
        """Return internal JSON bytes, with sequence order and provenance preserved."""
        provenance = (
            {}
            if self._thermal is None
            else {element_id: asdict(ref) for element_id, ref in self._thermal.receipts.items()}
        )
        return _json(
            {
                "schema": "firestructpy.k0.internal_record/1",
                "components": _COMPONENTS,
                "field_provenance": provenance,
                "records": [json.loads(entry) for entry in self._records],
            }
        )

    @staticmethod
    def _verify_lineage(parent: NonlinearState, step: NonlinearStep) -> None:
        state = step.state
        if (
            state.generation != parent.generation + 1
            or set(step.assembled.member_responses) != set(parent.members)
            or set(state.members) != set(parent.members)
        ):
            raise ValueError("record must follow the last recorded generation")
        for name, response in step.assembled.member_responses.items():
            for station, base, trial in zip(
                response.station_results,
                parent.members[name].committed,
                state.members[name].committed,
                strict=True,
            ):
                if station.base_state is not base or station.trial_state is not trial:
                    raise ValueError("record has a mismatched station lineage")

    def _record(self, step: NonlinearStep) -> dict:
        domain = self._analysis.domain
        state = step.state
        nodes = domain.dofs.node_ids
        members = {}
        for group in domain.groups:
            local_displacements = group.gather(state.displacement_glb).reshape(-1, 2, 3)
            for name, endpoints, displacement in zip(
                group.element_ids, group.connectivity, local_displacements, strict=True
            ):
                member = state.members[name]
                response = step.assembled.member_responses[name]
                start, end = (domain.coordinates_glb_m[n] for n in endpoints)
                chord = end - start
                if member.corotational:
                    chord += displacement[1, :2] - displacement[0, :2]
                cosine, sine = chord / np.hypot(*chord)
                rotation = np.array([[cosine, sine, 0.0], [-sine, cosine, 0.0], [0.0, 0.0, 1.0]])
                end_action = response.force_glb.reshape(2, 3)
                stations = []
                for i, (station, (ratio, weight)) in enumerate(
                    zip(
                        response.station_results,
                        _stations(len(response.station_results)),
                        strict=True,
                    )
                ):
                    stations.append(
                        {
                            "station_id": f"g{i + 1}",
                            "position_ratio": float(ratio),
                            "weight": float(weight),
                            "force_basic": station.force_basic.tolist(),
                            "tangent_basic": station.tangent_basic.tolist(),
                            "temperature_C": member.temperature_C[i].tolist(),
                            "strain_total": station.strain_total.tolist(),
                            "stress_Pa": station.stress_Pa.tolist(),
                        }
                    )
                layout = member.section.layout
                members[name] = {
                    "node_ids": endpoints,
                    "fiber_ids": layout.fiber_id,
                    "source_fiber_ids": tuple(map(str, layout.source_fiber_id)),
                    "raw_global_end_action": end_action.tolist(),
                    "raw_stations": stations,
                    "recovered_local_end_action": (end_action @ rotation.T).tolist(),
                    "rotation_glb_to_loc": rotation.tolist(),
                    "recovery_frame": "current_chord" if member.corotational else "reference_chord",
                }
        return {
            "kind": "commit",
            "generation": state.generation,
            "time_s": state.time_s,
            "load_factor": state.load_factor,
            "iterations": step.iterations,
            "backtracks": step.backtracks,
            "node_ids": nodes,
            "raw_displacement": state.displacement_glb.reshape(-1, 3).tolist(),
            "raw_reaction_glb": step.reaction_glb.reshape(-1, 3).tolist(),
            "raw_external_load_glb": step.assembled.external_force_glb.reshape(-1, 3).tolist(),
            "residual_reduced": step.residual_reduced.tolist(),
            "independent_dofs": domain.transformation.independent_dofs,
            "reaction_sign": "internal_minus_external",
            "members": members,
        }
