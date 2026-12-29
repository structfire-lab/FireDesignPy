"""Read-only accepted records for direct ThermalT3 solves with deterministic Robin data.

The external digest must be retained separately. This is a content check, not a
signature, restart format or extension to the facet and contact sessions.
"""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256

import numpy as np

from .boundary import RobinRadiation
from .material_table import MaterialTable
from .mesh import ThermalMesh
from .solver import ThermalSolver


def _hash(value):
    return sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def _array(value):
    a = np.asarray(value)
    dtype = "<i8" if a.dtype.kind in "iu" else "<f8"
    if not np.isfinite(a).all():
        raise ValueError("nonfinite thermal input")
    return (dtype, a.shape, sha256(a.astype(dtype, copy=False).tobytes()).hexdigest())


@dataclass(frozen=True, slots=True)
class MaterialRecord:
    material_id: int
    table_sha256: str
    steel_options: tuple[float, float | None, str] | None


@dataclass(frozen=True, slots=True)
class AcceptedStep:
    time_s: float
    iterations: int
    backtracks: int
    storage_J_m: float
    heat_J_m: float
    energy_relative: float
    residual_inf_W_m: float
    boundary_sha256: str


@dataclass(frozen=True, slots=True)
class DirectHistory:
    mesh_sha256: str
    relative_conduction: bool
    limits_C: tuple[float, float]
    materials: tuple[MaterialRecord, ...]
    times_s: tuple[float, ...]
    max_dt_s: float
    steps: tuple[AcceptedStep, ...]
    _frames: bytes

    @property
    def temperatures_c(self):
        """Read-only nodal temperatures in degrees Celsius at the requested times."""
        return np.frombuffer(self._frames, dtype="<f8").reshape(len(self.times_s), -1)

    @property
    def digest(self):
        return _hash(
            [
                "direct-tri3/1",
                self.mesh_sha256,
                self.relative_conduction,
                self.limits_C,
                [asdict(r) for r in self.materials],
                self.times_s,
                self.max_dt_s,
                [asdict(r) for r in self.steps],
                sha256(self._frames).hexdigest(),
            ]
        )


def _table_arrays(table):
    return table.temperature_C, table.conductivity, table.capacity, table.enthalpy


def _snapshot(solver):
    from ..materials import code_table, steel

    if (
        type(solver) is not ThermalSolver
        or type(solver.mesh) is not ThermalMesh
        or type(solver.boundary) is not RobinRadiation
        or type(solver._relative_conduction) is not bool
        or getattr(solver, "_facet_factory_admission", None) is not None
    ):
        raise ValueError("expected ThermalSolver with a ThermalT3 mesh and Robin boundary")
    mesh = solver.mesh
    args = mesh.node_loc_xy_m, mesh.tri_nodes, mesh.tri_material_id, mesh.boundary_edge_nodes
    copy = ThermalMesh(*args)
    if not all(np.array_equal(getattr(mesh, k), v) for k, v in vars(copy).items()):
        raise ValueError("inconsistent mesh operators")
    tables = {}
    records = []
    for (key, table), (mask, active) in zip(
        solver.materials.items(), solver.material_rows, strict=True
    ):
        if (
            type(table) is not MaterialTable
            or table.kernel is not None
            or table is not active
            or not np.array_equal(mask, mesh.tri_material_id == key)
        ):
            raise ValueError("expected matching uncompiled material tables")
        tables[key] = MaterialTable(*_table_arrays(table))
        fingerprint = _hash(list(map(_array, _table_arrays(tables[key]))))
        options = getattr(table, "_steel_options", None)
        if options is not None:
            step, low, policy = options
            original = code_table(steel, step, ambient_lower_C=low, ambient_extension=policy)
            if fingerprint != _hash(list(map(_array, _table_arrays(original)))):
                raise ValueError("steel table no longer matches its recorded options")
        records.append(MaterialRecord(int(key), fingerprint, options))
    limits = float(solver.limit_low_C), float(solver.limit_high_C)
    config = (
        _hash(list(map(_array, args))),
        solver._relative_conduction,
        limits,
        tuple(sorted(records, key=lambda r: r.material_id)),
    )
    return config, copy, tables


class _ObservedRobin(RobinRadiation):
    def __init__(self, source):
        self.source = source
        self.samples = {}

    def arrays(self, n_edge, time_s):
        values = self.source.arrays(n_edge, time_s)
        digest = _hash(list(map(_array, values)))
        if self.samples.setdefault(float(time_s), digest) != digest:
            raise ValueError("boundary changed within one increment")
        return values


def solve_history(
    solver: ThermalSolver, initial_temperature_C, output_times_s, max_dt_s
) -> DirectHistory:
    """Solve on isolated copies and return a complete accepted history or raise."""
    config, mesh, tables = _snapshot(solver)
    wall = _ObservedRobin(solver.boundary)
    direct = ThermalSolver(mesh, tables, wall, config[2], relative_conduction=config[1])
    times = np.array(output_times_s, dtype=float, copy=True)
    frames, ledger = direct.solve(initial_temperature_C, times, max_dt_s)
    steps = tuple(AcceptedStep(**r, boundary_sha256=wall.samples[r["time_s"]]) for r in ledger)
    result = DirectHistory(
        *config,
        tuple(map(float, times)),
        float(max_dt_s),
        steps,
        frames.astype("<f8", copy=False).tobytes(),
    )
    verify_history(solver, result, expected_digest=result.digest)
    return result


def verify_history(solver: ThermalSolver, history: DirectHistory, *, expected_digest: str) -> None:
    """Check the trusted digest, current settings and boundary at every accepted time."""
    if type(history) is not DirectHistory or history.digest != expected_digest:
        raise ValueError("thermal history digest mismatch")
    config, mesh, _ = _snapshot(solver)
    if config != (
        history.mesh_sha256,
        history.relative_conduction,
        history.limits_C,
        history.materials,
    ):
        raise ValueError("thermal history configuration mismatch")
    for row in history.steps:
        values = solver.boundary.arrays(mesh.n_edge, row.time_s)
        if _hash(list(map(_array, values))) != row.boundary_sha256:
            raise ValueError("thermal history boundary mismatch")
