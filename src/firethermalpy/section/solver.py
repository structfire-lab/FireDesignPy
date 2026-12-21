"""Backward-Euler TRI3 section heat solver with a consistent storage tangent."""
from __future__ import annotations

import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from ..material_registry import ContractError
from ._edge_laws import _EdgeLawSet
from .boundary import RobinRadiation
from .facets.lifetime import _data_seal
from .material_table import MaterialTable
from .mesh import ThermalMesh

STEFAN_BOLTZMANN_W_m2K4 = 5.67e-8
KELVIN_OFFSET = 273.15
ABSOLUTE_ZERO_C = -273.15
EDGE_WEIGHT = np.array([[2.0, 1.0], [1.0, 2.0]]) / 6.0
NEWTON_MAX_ITERATIONS = 60
LINE_SEARCH_MAX_HALVINGS = 24
ARMIJO_FACTOR = 1e-4
RESIDUAL_TOLERANCE_W_m = 1e-7
ENERGY_TOLERANCE = 1e-7


class StepFailure(RuntimeError):
    """A time step could not be solved; this is a numerical failure, not a physical one."""


def _finite(*arrays: object) -> bool:
    return all(np.isfinite(np.asarray(value)).all() for value in arrays)


class _FacetFactoryAdmission:
    """Single-use, process-local receipt of the admitted R09 configuration.

    This private serial contract is not a capability against arbitrary Python code.
    The completed review retains responsibility for its full configuration lifetime.
    """

    def __init__(self, review, mesh, materials, boundary):
        from .facets.transient import _FacetTransientReview

        if type(review) is not _FacetTransientReview or hasattr(review, "_base"):
            raise ValueError("HT_FACET_FACTORY_ADMISSION")
        network = review._network
        if (mesh is not review._mesh or boundary is not review._boundary
                or type(boundary) is not _EdgeLawSet or not boundary._ast_schedule
                or network.admitted_contact is None or network.open_radiation is not None
                or review._has_nested_contact
                or review._constraint is not network.admitted_contact.matching_constraint
                or any(table.kernel is None for table in materials.values())):
            raise ValueError("HT_FACET_FACTORY_ADMISSION")
        self._review = review
        self._mesh = mesh
        self._materials = materials
        self._boundary = boundary
        self._network = network
        self._constraint = review._constraint
        self._owners = review._edge_owners
        self._seal = self._configuration_seal()
        self._solver = None
        self._solver_materials = None

    def _configuration_seal(self):
        return _data_seal((self._mesh, self._materials, self._boundary, self._network,
                           self._constraint, self._owners))

    def _check_owner(self):
        if (getattr(self._review, "_invalidated", False)
                or self._review._factory_admission is not self
                or self._review._mesh is not self._mesh
                or self._review._boundary is not self._boundary
                or self._review._network is not self._network
                or self._review._constraint is not self._constraint
                or self._review._edge_owners is not self._owners):
            raise ValueError("HT_FACET_FACTORY_ADMISSION")

    def consume(self, solver, mesh, materials, boundary):
        self._check_owner()
        if (self._solver is not None or mesh is not self._mesh
                or materials is not self._materials or boundary is not self._boundary
                or self._configuration_seal() != self._seal):
            raise ValueError("HT_FACET_FACTORY_ADMISSION")
        self._solver = solver

    def complete(self, solver):
        """Bind the actual solver-owned map after successful initialization."""
        self.check_solver(solver)
        if self._configuration_seal() != self._seal:
            raise ValueError("HT_FACET_FACTORY_ADMISSION")
        self._solver_materials = solver.materials

    def check_solver(self, solver):
        self._check_owner()
        if (solver is not self._solver
                or getattr(self._review, "_base", solver) is not solver
                or solver.mesh is not self._mesh
                or solver.boundary is not self._boundary
                or (self._solver_materials is not None
                    and solver.materials is not self._solver_materials)
                or solver.materials.keys() != self._materials.keys()
                or any(solver.materials[key] is not table
                       for key, table in self._materials.items())):
            raise ValueError("HT_EXT_DYNAMIC_AST_SCOPE")


class ThermalSolver:
    """Backward-Euler enthalpy solver with Newton iterations and backtracking line search."""

    _relative_conduction = False

    def __init__(self, mesh: ThermalMesh, materials: dict[int, MaterialTable],
                 boundary: RobinRadiation, limits_C=None, *, relative_conduction: bool = False):
        """Opt into pairwise TRI3 temperature differences on direct section solves."""
        if type(relative_conduction) is not bool:
            raise TypeError("relative_conduction requires a boolean")
        self._initialize(mesh, materials, boundary, limits_C, facet_admission=None)
        self._relative_conduction = relative_conduction

    @staticmethod
    def _from_facet_preparation(mesh, materials, boundary, *, admission=None):
        """Internal base solver of an already admitted R09 facet preparation only."""
        if type(admission) is not _FacetFactoryAdmission:
            raise ValueError("HT_FACET_FACTORY_ADMISSION")
        solver = ThermalSolver.__new__(ThermalSolver)
        admission.consume(solver, mesh, materials, boundary)
        solver._initialize(mesh, materials, boundary, None, facet_admission=admission)
        admission.complete(solver)
        return solver

    def _initialize(self, mesh, materials, boundary, limits_C, *, facet_admission):
        self._facet_factory_admission = facet_admission
        self._facet_dynamic_boundary = boundary if facet_admission is not None else None
        self.mesh = mesh
        self.materials = dict(materials)
        self.boundary = boundary
        self._check_dynamic_boundary_scope()
        if set(np.unique(mesh.tri_material_id).tolist()) != set(self.materials):
            raise ValueError("material tables must match the mesh material ids exactly")
        self.material_rows = [
            (mesh.tri_material_id == material_id, table)
            for material_id, table in self.materials.items()
        ]
        table_low = max(float(table.temperature_C[0]) for table in self.materials.values())
        table_high = min(float(table.temperature_C[-1]) for table in self.materials.values())
        low, high = (table_low, table_high) if limits_C is None else limits_C
        if not table_low <= low < high <= table_high:
            raise ValueError("solver temperature limits must lie inside every material table")
        self.limit_low_C = float(low)
        self.limit_high_C = float(high)

    def _check_dynamic_boundary_scope(self):
        # Direct solver consumption is not R09 admission, even with FD10 tables.
        admission = self._facet_factory_admission
        dynamic = type(self.boundary) is _EdgeLawSet and getattr(self.boundary, "_ast_schedule", ())
        if admission is not None or dynamic:
            if (type(admission) is not _FacetFactoryAdmission
                    or self.boundary is not self._facet_dynamic_boundary
                    or any(table.kernel is None for table in self.materials.values())
                    or any(table.kernel is None
                           for _, table in getattr(self, "material_rows", ()))):
                raise ValueError("HT_EXT_DYNAMIC_AST_SCOPE")
            admission.check_solver(self)

    lo = property(lambda self: self.limit_low_C)
    hi = property(lambda self: self.limit_high_C)
    groups = property(lambda self: self.material_rows)

    def element_properties(self, element_temperature_C=None, **legacy) -> list[np.ndarray]:
        """Return k, Cv, H, dk/dT and dH/dT for element-indexed temperatures.

        The legacy keyword ``T_elem`` remains accepted.
        """
        if "T_elem" in legacy:
            if element_temperature_C is not None:
                raise TypeError("both element_temperature_C and T_elem were supplied")
            element_temperature_C = legacy.pop("T_elem")
        if legacy:
            raise TypeError(
                f"unexpected element_properties keyword(s): {', '.join(sorted(legacy))}")
        if element_temperature_C is None:
            raise TypeError("element_properties requires element_temperature_C")
        output = [np.empty_like(element_temperature_C) for _ in range(5)]
        for rows, table in self.material_rows:
            for target, value in zip(
                output, table.at(element_temperature_C[rows]), strict=True
            ):
                target[rows] = value
        return output

    _props = element_properties

    def _check_state(self, temperature_old_C: np.ndarray, temperature_new_C: np.ndarray,
                     dt_s: float) -> None:
        expected_shape = (self.mesh.n_node,)
        if (temperature_old_C.shape != expected_shape or temperature_new_C.shape != expected_shape
                or not _finite(temperature_old_C, temperature_new_C)):
            raise ValueError("temperature vectors must be finite with one value per node")
        if (min(temperature_old_C.min(), temperature_new_C.min()) < self.limit_low_C
                or max(temperature_old_C.max(), temperature_new_C.max()) > self.limit_high_C):
            raise ValueError("temperature outside solver limits")
        if not (math.isfinite(dt_s) and dt_s > 0.0):
            raise ValueError("time step must be positive and finite")

    def residual(self, temperature_old_C=None, temperature_new_C=None, dt_s=None,
                 time_s=None, with_tangent=False, **legacy):
        """Return nodal residual [W/m], optionally with its consistent tangent.

        Legacy keywords ``old``, ``new``, ``dt`` and ``jac`` remain accepted.
        """
        if "old" in legacy:
            if temperature_old_C is not None:
                raise TypeError("both temperature_old_C and old were supplied")
            temperature_old_C = legacy.pop("old")
        if "new" in legacy:
            if temperature_new_C is not None:
                raise TypeError("both temperature_new_C and new were supplied")
            temperature_new_C = legacy.pop("new")
        if "dt" in legacy:
            if dt_s is not None:
                raise TypeError("both dt_s and dt were supplied")
            dt_s = legacy.pop("dt")
        if "jac" in legacy:
            if with_tangent:
                raise TypeError("both with_tangent and jac were supplied")
            with_tangent = legacy.pop("jac")
        if legacy:
            raise TypeError(f"unexpected residual keyword(s): {', '.join(sorted(legacy))}")
        if any(value is None for value in
               (temperature_old_C, temperature_new_C, dt_s, time_s)):
            raise TypeError("residual requires old/new temperatures, dt_s and time_s")

        self._check_dynamic_boundary_scope()
        mesh = self.mesh
        temperature_old_C = np.asarray(temperature_old_C, dtype=float)
        temperature_new_C = np.asarray(temperature_new_C, dtype=float)
        dt_s = float(dt_s)
        self._check_state(temperature_old_C, temperature_new_C, dt_s)

        temperature_old_elem = temperature_old_C[mesh.tri_nodes]
        temperature_new_elem = temperature_new_C[mesh.tri_nodes]
        temperature_mean_old_C = temperature_old_elem.mean(axis=1)
        temperature_mean_new_C = temperature_new_elem.mean(axis=1)
        delta_temperature_mean_K = temperature_mean_new_C - temperature_mean_old_C
        conductivity, _, _, conductivity_slope, capacity_new = (
            self.element_properties(temperature_mean_new_C)
        )
        use_secant = delta_temperature_mean_K != 0.0
        secant_capacity = np.empty_like(delta_temperature_mean_K)
        enthalpy_change = np.empty_like(delta_temperature_mean_K)
        # The nodal residual and the energy check must use the same H(T).
        # Keep compiled material laws on their native incremental path.
        for rows, table in self.material_rows:
            old = temperature_mean_old_C[rows]
            new = temperature_mean_new_C[rows]
            secant_capacity[rows] = table.trial_secant_capacity(old, new)
            if table.kernel is None:
                enthalpy_change[rows] = secant_capacity[rows] * delta_temperature_mean_K[rows]
            else:
                enthalpy_change[rows] = table.trial_enthalpy_change(old, new)

        lumped_capacity = mesh.tri_area_m2 / (3.0 * dt_s)
        geometry = mesh.tri_conduction_geometry
        if self._relative_conduction:
            # Fourier weak form, G = area * B.T @ B (elements.tri3.tri3_geometry).
            # Partition of unity gives G @ 1 = 0. Evaluate each Gij*(Tj-Ti)
            # once, with opposite signs at its ends. k times this term is W/m.
            t0, t1, t2 = temperature_new_elem.T
            g01, g02, g12 = geometry[:, 0, 1], geometry[:, 0, 2], geometry[:, 1, 2]
            f01 = g01 * (t1 - t0)
            f02 = g02 * (t2 - t0)
            f12 = g12 * (t2 - t1)
            conduction_flux = np.column_stack((f01 + f02, f12 - f01, -f02 - f12))
            if with_tangent:
                # Differentiate the same differences. Never mutate shared geometry.
                geometry = geometry.copy()
                geometry[:, 0, 0] = -g01 - g02
                geometry[:, 1, 1] = -g01 - g12
                geometry[:, 2, 2] = -g02 - g12
        else:
            conduction_flux = np.einsum("eij,ej->ei", geometry, temperature_new_elem)
        step_temperature_change = temperature_new_elem - temperature_old_elem
        element_residual = (
            lumped_capacity[:, None] * secant_capacity[:, None] * step_temperature_change
            + conductivity[:, None] * conduction_flux
        )

        gauss3 = type(self.boundary) is _EdgeLawSet
        if gauss3:
            edge_residual, edge_tangent = self.boundary.evaluate(
                mesh, temperature_new_C, time_s, with_tangent=with_tangent,
                kelvin_offset=KELVIN_OFFSET, sigma=STEFAN_BOLTZMANN_W_m2K4,
            )
        else:
            gas_temperature_C, radiation_temperature_C, h_conv, emissivity = (
                self.boundary.arrays(mesh.n_edge, time_s)
            )
            edge_temperature_C = temperature_new_C[mesh.boundary_edge_nodes]
            edge_temperature_K = edge_temperature_C.mean(axis=1) + KELVIN_OFFSET
            radiation_temperature_K = radiation_temperature_C + KELVIN_OFFSET
            emissivity_sigma = emissivity * STEFAN_BOLTZMANN_W_m2K4
            h_rad = emissivity_sigma * (edge_temperature_K + radiation_temperature_K) * (
                edge_temperature_K**2 + radiation_temperature_K**2
            )
            convective_difference = (edge_temperature_C - gas_temperature_C[:, None]) @ EDGE_WEIGHT
            radiative_difference = (
                edge_temperature_C - radiation_temperature_C[:, None]
            ) @ EDGE_WEIGHT
            edge_length = mesh.edge_length_m[:, None]
            edge_residual = edge_length * (
                h_conv[:, None] * convective_difference + h_rad[:, None] * radiative_difference
            )

        n_node = mesh.n_node
        residual_vector = np.bincount(
            mesh.tri_nodes.ravel(), weights=element_residual.ravel(), minlength=n_node)
        residual_vector += np.bincount(
            mesh.boundary_edge_nodes.ravel(), weights=edge_residual.ravel(), minlength=n_node)
        stored_energy_J_m = float(np.sum(mesh.tri_area_m2 * enthalpy_change))
        heat_in_J_m = float(-dt_s * np.sum(edge_residual))
        energy_scale = max(abs(stored_energy_J_m), abs(heat_in_J_m), 1.0)
        info = {
            "storage_J_m": stored_energy_J_m,
            "heat_J_m": heat_in_J_m,
            "energy_relative": abs(stored_energy_J_m - heat_in_J_m) / energy_scale,
            "residual_inf_W_m": float(np.linalg.norm(residual_vector, np.inf)),
        }
        if not with_tangent:
            return residual_vector, info

        derivative_secant = np.divide(
            capacity_new - secant_capacity, delta_temperature_mean_K,
            out=np.zeros_like(secant_capacity), where=use_secant)
        mean_row_term = (
            lumped_capacity[:, None] * derivative_secant[:, None] * step_temperature_change
            + conductivity_slope[:, None] * conduction_flux
        )
        element_tangent = (
            conductivity[:, None, None] * geometry
            + np.eye(3)[None, :, :] * (lumped_capacity * secant_capacity)[:, None, None]
            + mean_row_term[:, :, None] / 3.0
        )
        if not gauss3:
            derivative_h_rad = emissivity_sigma * (
                3.0 * edge_temperature_K**2
                + 2.0 * edge_temperature_K * radiation_temperature_K
                + radiation_temperature_K**2
            )
            edge_tangent = mesh.edge_length_m[:, None, None] * (
                (h_conv + h_rad)[:, None, None] * EDGE_WEIGHT
                + derivative_h_rad[:, None, None] * radiative_difference[:, :, None] / 2.0
            )
        tangent = coo_matrix(
            (element_tangent.ravel(), (mesh.tri_coo_row, mesh.tri_coo_col)),
            shape=(n_node, n_node),
        ).tocsr()
        tangent += coo_matrix(
            (edge_tangent.ravel(), (mesh.edge_coo_row, mesh.edge_coo_col)),
            shape=(n_node, n_node),
        ).tocsr()
        return residual_vector, tangent, info

    def _check_accepted_path(self, temperature_old_C: np.ndarray,
                             temperature_new_C: np.ndarray) -> None:
        temperature_old_elem = temperature_old_C[self.mesh.tri_nodes].mean(axis=1)
        temperature_new_elem = temperature_new_C[self.mesh.tri_nodes].mean(axis=1)
        for rows, table in self.material_rows:
            if table.kernel is not None:
                try:
                    table.check_accepted_transition(
                        temperature_old_elem[rows], temperature_new_elem[rows])
                except ContractError as error:
                    raise StepFailure(str(error)) from error

    def advance(self, temperature_C=None, dt_s=None, time_s=None, **legacy):
        """Solve one step; only a converged and accepted state is returned."""
        if "old" in legacy:
            if temperature_C is not None:
                raise TypeError("both temperature_C and old were supplied")
            temperature_C = legacy.pop("old")
        if "dt" in legacy:
            if dt_s is not None:
                raise TypeError("both dt_s and dt were supplied")
            dt_s = legacy.pop("dt")
        if legacy:
            raise TypeError(f"unexpected advance keyword(s): {', '.join(sorted(legacy))}")
        if temperature_C is None or dt_s is None or time_s is None:
            raise TypeError("advance requires temperature_C, dt_s and time_s")
        temperature_old_C = np.asarray(temperature_C, dtype=float)
        current_temperature_C = temperature_old_C.copy()
        backtracks = 0
        for iteration in range(NEWTON_MAX_ITERATIONS):
            residual_vector, tangent, info = self.residual(
                temperature_old_C, current_temperature_C, dt_s, time_s, with_tangent=True)
            if (info["residual_inf_W_m"] <= RESIDUAL_TOLERANCE_W_m
                    and info["energy_relative"] <= ENERGY_TOLERANCE):
                self._check_accepted_path(temperature_old_C, current_temperature_C)
                return current_temperature_C, {
                    "iterations": iteration, "backtracks": backtracks, **info
                }
            step = spsolve(tangent, -residual_vector)
            if not _finite(step):
                raise StepFailure("Newton direction is not finite")
            merit = np.linalg.norm(residual_vector)
            for halving in range(LINE_SEARCH_MAX_HALVINGS):
                fraction = 2.0**-halving
                trial_temperature_C = current_temperature_C + fraction * step
                if (trial_temperature_C.min() < self.limit_low_C
                        or trial_temperature_C.max() > self.limit_high_C):
                    continue
                trial_residual, _ = self.residual(
                    temperature_old_C, trial_temperature_C, dt_s, time_s)
                if np.linalg.norm(trial_residual) < merit * (1.0 - ARMIJO_FACTOR * fraction):
                    current_temperature_C = trial_temperature_C
                    backtracks += halving
                    break
            else:
                worst = info["residual_inf_W_m"]
                raise StepFailure(
                    f"line search exhausted at t={time_s} s; residual {worst} W/m")
        raise StepFailure(f"Newton iteration limit reached at t={time_s} s")

    def solve(self, initial_temperature_C=None, output_times_s=None, max_dt_s=None, **legacy):
        """March to each output time and return nodal frames plus internal step records."""
        if "initial_C" in legacy:
            if initial_temperature_C is not None:
                raise TypeError("both initial_temperature_C and initial_C were supplied")
            initial_temperature_C = legacy.pop("initial_C")
        if "times_s" in legacy:
            if output_times_s is not None:
                raise TypeError("both output_times_s and times_s were supplied")
            output_times_s = legacy.pop("times_s")
        if legacy:
            raise TypeError(f"unexpected solve keyword(s): {', '.join(sorted(legacy))}")
        if initial_temperature_C is None or output_times_s is None or max_dt_s is None:
            raise TypeError("solve requires initial_temperature_C, output_times_s and max_dt_s")
        outputs = np.asarray(output_times_s, dtype=float)
        if (outputs.ndim != 1 or outputs.size < 2 or not _finite(outputs)
                or np.any(np.diff(outputs) <= 0.0) or outputs[0] != 0.0
                or not (math.isfinite(max_dt_s) and max_dt_s > 0.0)):
            raise ValueError(
                "output times must start at 0, increase, and max_dt_s must be positive")
        temperature_C = np.broadcast_to(
            np.asarray(initial_temperature_C, dtype=float), (self.mesh.n_node,)).copy()
        if (not _finite(temperature_C) or temperature_C.min() < self.limit_low_C
                or temperature_C.max() > self.limit_high_C):
            raise ValueError("initial temperature outside solver limits")
        frames, records, previous_time_s = [temperature_C.copy()], [], 0.0
        for target_time_s in outputs[1:]:
            count = math.ceil((target_time_s - previous_time_s) / max_dt_s)
            for end_time_s in np.linspace(previous_time_s, target_time_s, count + 1)[1:]:
                temperature_C, record = self.advance(
                    temperature_C, end_time_s - previous_time_s, end_time_s)
                records.append({"time_s": float(end_time_s), **record})
                previous_time_s = end_time_s
            frames.append(temperature_C.copy())
        return np.asarray(frames), records

