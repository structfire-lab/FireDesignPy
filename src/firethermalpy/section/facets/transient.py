"""Private fixed-topology transient review with exact matching and nested contact constraints.

Origin: Independent virtual-work reduction of the existing TRI3 backward-Euler residual.
See CAVITY_HEAT_TRANSFER_SPEC_KR.md and the facet and contact constraint modules.
The existing Newton tolerances and accepted material path remain authoritative.
Open radiation uses a fixed prescribed source per group.
No production solver, cache, exchange or changing topology admission.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import csr_matrix

from .._edge_laws import _EdgeLawSet
from ..contact.constraint import (
    prepare_matching_contact_constraint,
    prepare_nested_contact_constraint,
)
from ..material_table import MaterialTable
from ..mesh import ThermalMesh
from ..solver import StepFailure, ThermalSolver, _FacetFactoryAdmission
from .assembly import (
    _ClosedGeometryProvider,
    _immutable_snapshot,
    prepare_facet_boundaries,
)
from .lifetime import _data_seal


@runtime_checkable
class _ReducedNewtonHooks(Protocol):
    """Private structural contract for the existing Newton driver (no solve/cache API)."""

    limit_low_C: float
    limit_high_C: float

    def residual(self, temperature_old_C: ArrayLike, temperature_new_C: ArrayLike,
                 dt_s: float, time_s: float, with_tangent: bool = False) -> tuple: ...

    def _check_accepted_path(self, temperature_old_C: np.ndarray,
                             temperature_new_C: np.ndarray) -> None: ...


def _advance_reduced(hooks: _ReducedNewtonHooks, temperature_C: ArrayLike,
                     dt_s: float, time_s: float) -> tuple[np.ndarray, dict]:
    """Bind only the declared hooks to the unchanged production Newton algorithm."""
    if not isinstance(hooks, _ReducedNewtonHooks):
        raise TypeError("HT_FACET_NEWTON_HOOK_CONTRACT")
    return ThermalSolver.advance(hooks, temperature_C, dt_s, time_s)


class _FacetReviewStepFailure(StepFailure):
    """Preserve original failure and independent storage qualification status."""

    def __init__(self, failure_kind: str, storage_status: str, original: StepFailure):
        self.failure_kind = failure_kind
        self.storage_status = storage_status
        super().__init__(f"{failure_kind} [{storage_status}]: {original}")


class _FacetTransientReview:
    """Fixed local xy mesh, reduced temperatures in Celsius, time in seconds.

    Endpoint pairs and contact edge rows are zero-based int64 mesh indices.
    Full temperatures have shape (n_node,) and reduced temperatures (n_reduced,).
    Residual is outward-positive float64 W/m and its CSR tangent W/(m K).
    Matching rows use equality; nested slave rows use nonnegative P1 weights.
    The review owns a copied mesh and does not admit an externally prepared network.
    """

    def __init__(
        self, mesh: ThermalMesh, materials: dict[int, MaterialTable], boundary: _EdgeLawSet,
        cavity_facet_node_ids: list[ArrayLike], cavity_emissivity: list[ArrayLike],
        cavity_h_conv_W_m2K: list[ArrayLike],
        contact_specs: list[tuple[ArrayLike, ArrayLike, float]],
        contact_pairs: list[tuple[ArrayLike, ArrayLike]], *,
        nested_contact_pairs: list[tuple[ArrayLike, ArrayLike]] | None = None,
        open_facet_node_ids: list[ArrayLike] | None = None,
        open_emissivity: list[ArrayLike] | None = None,
        opening_radiosity_W_m2: ArrayLike | None = None,
        island_facet_node_ids: ArrayLike | None = None,
        island_aperture_edge_index: int | None = None,
        experimental_opening: bool = False,
        experimental_contact: bool = False,
        closed_geometry_provider: (
            _ClosedGeometryProvider | tuple[_ClosedGeometryProvider, _ClosedGeometryProvider] | None
        ) = None,
    ) -> None:
        if type(mesh) is not ThermalMesh or type(boundary) is not _EdgeLawSet:
            raise ValueError("HT_FACET_TRANSIENT_MESH_AND_G1")
        experimental_matching_pairs = None
        if experimental_contact:
            if closed_geometry_provider is None or nested_contact_pairs:
                raise ValueError("HT_FACET_PROVIDER_CONTACT_SCOPE")
            experimental_matching_pairs = tuple(contact_pairs)
        elif closed_geometry_provider is not None and (contact_pairs or nested_contact_pairs):
            raise ValueError("HT_FACET_PROVIDER_CLOSED_SCOPE")
        if closed_geometry_provider is not None:
            contact_pairs, nested_contact_pairs = (), ()
        owned_mesh = ThermalMesh(
            mesh.node_loc_xy_m, mesh.tri_nodes, mesh.tri_material_id, mesh.boundary_edge_nodes,
        )
        if type(materials) is not dict or any(
                type(table) is not MaterialTable for table in materials.values()):
            raise ValueError("HT_FACET_LIFETIME_MATERIAL_TYPE")
        # The caller may edit its inputs later; this review owns a fixed configuration.
        materials = deepcopy(materials)
        if closed_geometry_provider is not None:
            for table in (owned_mesh, *materials.values()):
                for name, array in vars(table).items():
                    if isinstance(array, np.ndarray):
                        setattr(table, name, _immutable_snapshot(array))
        if boundary._ast_schedule and (
            not experimental_contact or closed_geometry_provider is None
            or experimental_opening or island_facet_node_ids is not None
            or open_facet_node_ids is not None or nested_contact_pairs
            or any(table.kernel is None for table in materials.values())
        ):
            raise ValueError("HT_FACET_DYNAMIC_AST_SCOPE")
        boundary = _EdgeLawSet([
            dict(id=edge_id, nodes=nodes, kind=kind, parameters=dict(parameters))
            for edge_id, nodes, kind, parameters in boundary._edges
        ], boundary._support_s, ast_schedule=boundary._ast_schedule or None)
        self._network = prepare_facet_boundaries(
            owned_mesh, boundary, cavity_facet_node_ids, cavity_emissivity,
            cavity_h_conv_W_m2K, contact_specs, open_facet_node_ids=open_facet_node_ids,
            open_emissivity=open_emissivity, opening_radiosity_W_m2=opening_radiosity_W_m2,
            closed_geometry_provider=closed_geometry_provider,
            island_facet_node_ids=island_facet_node_ids, experimental_opening=experimental_opening,
            island_aperture_edge_index=island_aperture_edge_index,
            experimental_matching_pairs=experimental_matching_pairs,
        )
        occupied_edge_ids = np.array([
            index for index, owner in enumerate(self._network.edge_owners) if owner is not None
        ], dtype=np.int64)
        self._has_nested_contact = bool(nested_contact_pairs)
        if nested_contact_pairs:
            self._constraint = prepare_nested_contact_constraint(
                owned_mesh, boundary, contact_pairs, nested_contact_pairs,
                occupied_edge_ids=occupied_edge_ids,
            )
            self._independent_node_ids = self._constraint.independent_node_ids
        else:
            admitted_contact = self._network.admitted_contact
            self._constraint = (
                admitted_contact.matching_constraint if admitted_contact is not None
                else prepare_matching_contact_constraint(
                    owned_mesh, boundary, contact_pairs, occupied_edge_ids=occupied_edge_ids,
                )
            )
            _, self._independent_node_ids = np.unique(
                self._constraint.reduced_node_ids, return_index=True,
            )
        # One complete ownership ledger, including the exact constraint edges.
        owners = list(self._network.edge_owners)
        for edge_idx in self._constraint.boundary_edge_ids:
            if owners[edge_idx] is not None or boundary._edges[edge_idx][2] != "disabled":
                raise ValueError("HT_FACET_LIFETIME_EDGE_OWNERSHIP")
            owners[edge_idx] = "perfect_contact"
        self._edge_owners = tuple(
            owner if owner is not None else ("disabled" if edge[2] == "disabled" else "g1")
            for owner, edge in zip(owners, boundary._edges, strict=True)
        )
        self._mesh = owned_mesh
        self._boundary = boundary
        # Only the admitted R09 path may construct a dynamic base solver.
        self._factory_admission = None
        if boundary._ast_schedule:
            self._factory_admission = _FacetFactoryAdmission(self, owned_mesh, materials, boundary)
            try:
                self._base = ThermalSolver._from_facet_preparation(
                    owned_mesh, materials, boundary, admission=self._factory_admission,
                )
            except Exception:
                # A failed constructor does not leave an admissible factory receipt.
                self._invalidated = True
                raise
        else:
            self._base = ThermalSolver(owned_mesh, materials, boundary)
        self._storage_status = ("LEGACY_STORAGE_HOLD" if any(
            table.kernel is None for table in materials.values()
        ) else "FD10_ONLY_DEVELOPMENT")
        self._mesh_counts = (owned_mesh.n_node, owned_mesh.n_elem, owned_mesh.n_edge)
        self._mesh_arrays = {name: value for name, value in vars(owned_mesh).items()
                             if isinstance(value, np.ndarray)}
        for value in self._mesh_arrays.values():
            value.setflags(write=False)
        self._prolongation = self._constraint.prolongation
        for value in (self._prolongation.data, self._prolongation.indices,
                      self._prolongation.indptr):
            value.setflags(write=False)
        self.limit_low_C = self._base.limit_low_C
        self.limit_high_C = self._base.limit_high_C
        self._invalidated = False
        self._lifetime_seal = self._configuration_seal()
        if boundary._ast_schedule:
            self._check_geometry()

    @property
    def n_reduced(self) -> int:
        return self._prolongation.shape[1]

    def _configuration_seal(self):
        # Include both the authoritative material map and the derived solver row masks.
        # Include the actual kernel slots, not only the kernel's precomputed digest.
        return _data_seal((id(self._base), self._mesh, self._boundary,
                           self._base.materials, self._base.material_rows,
                           self._network, self._constraint, self._prolongation, self._edge_owners,
                           self._independent_node_ids, self._has_nested_contact,
                           self._storage_status, self.limit_low_C, self.limit_high_C,
                           self._base.limit_low_C, self._base.limit_high_C))

    def _check_geometry(self) -> None:
        """Fail closed on stale prepared data; construct a new review to recover."""
        if self._invalidated:
            raise ValueError("HT_FACET_LIFETIME_INVALIDATED")
        try:
            self._check_geometry_identity()
            if self._configuration_seal() != self._lifetime_seal:
                raise ValueError("HT_FACET_LIFETIME_REPREPARE")
            if self._boundary._ast_schedule:
                if (type(self._factory_admission) is not _FacetFactoryAdmission
                        or self._base._facet_factory_admission is not self._factory_admission):
                    raise ValueError("HT_FACET_FACTORY_ADMISSION")
                self._factory_admission.check_solver(self._base)
        except ValueError:
            self._invalidated = True
            raise
        except (TypeError, AttributeError, OverflowError, RecursionError) as error:
            self._invalidated = True
            raise ValueError("HT_FACET_LIFETIME_REPREPARE") from error

    def _check_geometry_identity(self) -> None:
        if self._base.mesh is not self._mesh or self._base.boundary is not self._boundary:
            raise ValueError("HT_FACET_TRANSIENT_REPREPARE")
        if (self._mesh.n_node, self._mesh.n_elem, self._mesh.n_edge) != self._mesh_counts:
            raise ValueError("HT_FACET_TRANSIENT_REPREPARE_COUNTS")
        if any(getattr(self._mesh, name) is not value or value.flags.writeable
               for name, value in self._mesh_arrays.items()):
            raise ValueError("HT_FACET_TRANSIENT_REPREPARE_ARRAYS")

    def _admit_reduced_state(self, reduced_temperature_C: ArrayLike) -> np.ndarray:
        """Validate the inferred raw dtype before any Newton float conversion."""
        try:
            raw = np.asarray(reduced_temperature_C)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("HT_FACET_TRANSIENT_REDUCED_STATE") from error
        if (raw.dtype.kind not in "fiu" or raw.shape != (self.n_reduced,)
                or not np.isfinite(raw).all()):
            raise ValueError("HT_FACET_TRANSIENT_REDUCED_STATE")
        # Own the admitted vector and reject overflow in the binary64 representation.
        with np.errstate(over="ignore", invalid="ignore"):
            admitted_C = raw.astype(np.float64, copy=True)
        if not np.isfinite(admitted_C).all():
            raise ValueError("HT_FACET_TRANSIENT_REDUCED_STATE")
        return admitted_C

    def expand(self, reduced_temperature_C: ArrayLike) -> np.ndarray:
        """Expand a real finite reduced vector with no averaging or unit conversion."""
        self._check_geometry()
        return self._prolongation @ self._admit_reduced_state(reduced_temperature_C)

    def restrict_initial(self, temperature_C: ArrayLike) -> np.ndarray:
        """Reject incompatible initial traces, allowing interpolation roundoff only."""
        self._check_geometry()
        raw = np.asarray(temperature_C)
        if (raw.dtype.kind not in "fiu" or raw.shape != (self._mesh.n_node,)
                or not np.isfinite(raw).all()):
            raise ValueError("HT_FACET_TRANSIENT_FULL_STATE")
        reduced_temperature_C = raw[self._independent_node_ids].astype(float)
        reconstructed_C = self.expand(reduced_temperature_C)
        if self._has_nested_contact:
            roundoff_K = 8 * np.finfo(float).eps * np.maximum(
                1., np.maximum(np.abs(raw), np.abs(reconstructed_C)),
            )
            compatible = np.all(np.abs(reconstructed_C - raw) <= roundoff_K)
        else:
            compatible = np.array_equal(reconstructed_C, raw)
        if not compatible:
            raise ValueError("HT_FACET_TRANSIENT_INITIAL_TIE")
        return reduced_temperature_C

    def residual(
        self, temperature_old_C: ArrayLike, temperature_new_C: ArrayLike, dt_s: float,
        time_s: float, with_tangent: bool = False,
    ) -> tuple[np.ndarray, dict] | tuple[np.ndarray, csr_matrix, dict]:
        """Evaluate the full weak form before exact virtual-work reduction."""
        self._check_geometry()
        old_full_C = self.expand(temperature_old_C)
        new_full_C = self.expand(temperature_new_C)
        base = self._base.residual(old_full_C, new_full_C, dt_s, time_s,
                                   with_tangent=with_tangent)
        internal = self._network.evaluate(new_full_C)
        full_residual_W_m = base[0] + internal.residual_W_m
        # Origin: T_full=P T_reduced implies delta T_full=P delta T_reduced.
        residual_W_m = self._prolongation.T @ full_residual_W_m
        info = dict(base[-1])
        info["storage_status"] = self._storage_status
        info["residual_inf_W_m"] = float(np.linalg.norm(residual_W_m, np.inf))
        info["full_residual_inf_W_m"] = float(np.linalg.norm(full_residual_W_m, np.inf))
        opening_net_W_m = sum(internal.opening_net_inward_power_W_m)
        opening_energy_J_m = dt_s * opening_net_W_m
        if self._network.open_radiation is not None:
            # First law: only net aperture power is external heat, not gross irradiation.
            info["opening_inward_power_W_m"] = internal.opening_inward_power_W_m
            info["opening_outgoing_power_W_m"] = internal.opening_outgoing_power_W_m
            info["opening_net_inward_power_W_m"] = internal.opening_net_inward_power_W_m
            info["opening_balance_W_m"] = internal.opening_balance_W_m
            info["opening_energy_J_m"] = opening_energy_J_m
            info["g1_heat_J_m"] = info["heat_J_m"]
            info["heat_J_m"] += opening_energy_J_m
            info["energy_relative"] = abs(info["storage_J_m"]-info["heat_J_m"])/max(
                abs(info["storage_J_m"]), abs(info["heat_J_m"]), 1.)
        info["internal_balance_W_m"] = float(internal.residual_W_m.sum()+opening_net_W_m)
        info["reduction_balance_W_m"] = float(residual_W_m.sum()-full_residual_W_m.sum())
        if with_tangent:
            tangent_W_mK = self._prolongation.T @ (base[1] + internal.tangent_W_mK)
            tangent_W_mK = (tangent_W_mK @ self._prolongation).tocsr()
            return residual_W_m, tangent_W_mK, info
        return residual_W_m, info

    def _check_accepted_path(self, temperature_old_C: np.ndarray,
                             temperature_new_C: np.ndarray) -> None:
        try:
            self._base._check_accepted_path(self.expand(temperature_old_C),
                                            self.expand(temperature_new_C))
            self._check_geometry()
        except StepFailure as error:
            raise _FacetReviewStepFailure(
                "ACCEPTED_PATH_REJECTED", self._storage_status, error,
            ) from error

    def advance(self, temperature_C: ArrayLike, dt_s: float,
                time_s: float) -> tuple[np.ndarray, dict]:
        """Reuse the existing Newton driver on reduced rows, not its full-mesh solve."""
        self._check_geometry()
        admitted_C = self._admit_reduced_state(temperature_C)
        try:
            result = _advance_reduced(self, admitted_C, dt_s, time_s)
            self._check_geometry()
            return result
        except _FacetReviewStepFailure:
            self._check_geometry()
            raise
        except StepFailure as error:
            self._check_geometry()
            raise _FacetReviewStepFailure(
                "NEWTON_STEP_FAILED", self._storage_status, error,
            ) from error
        except Exception:
            # Preserve the first lifetime error if the guard already invalidated the review.
            if not self._invalidated:
                self._check_geometry()
            raise
