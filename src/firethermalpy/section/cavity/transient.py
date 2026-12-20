"""Private transient coupling candidate for closed cavities and TRI3 storage.

Origin: Independent sum of the weak-form residuals in solver.py and the consistent
projection in cavity/consistent_assembly.py. No third-party solver code is used.
Franssen and Gernay (2017), Section 3.1, DOI 10.1108/JSFE-07-2016-0010,
provides cavity assumptions, not this solver coupling.
The existing backward-Euler Newton and accepted-path checks remain authoritative.
Only explicit G1 disabled rows may own cavity facets. No cache or exchange admission.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import csr_matrix

from .._edge_laws import _EdgeLawSet
from ..material_table import MaterialTable
from ..mesh import ThermalMesh
from ..solver import ThermalSolver
from .consistent_assembly import prepare_consistent_cavity_boundaries


class _CavityTransientSolver(ThermalSolver):
    """Review-only solver using fixed geometry, fixed coefficients and no gas storage.

    Mesh coordinates are float64 (n_node,2), local xy in m. Triangle and declared
    boundary rows are int64, zero-based. Each cavity group lists cyclic node rows
    (n_edge,) and float64 emissivity and h_conv_W_m2K arrays of the same shape.
    Here n_edge counts facets of that group. Group rows are not persistent IDs.
    The mesh is copied. Boundary laws must be ordered, immutable G1 records.
    Temperatures are nodal Celsius, above absolute zero and within material limits.
    Outward-positive residuals are W/m and tangents W/(m K), per unit axial length.
    Open, nonconvex and participating gas cavities are unsupported.
    """

    def __init__(
        self, mesh: ThermalMesh, materials: dict[int, MaterialTable], boundary: _EdgeLawSet,
        cavity_vertex_node_ids: list[ArrayLike], cavity_emissivity: list[ArrayLike],
        cavity_h_conv_W_m2K: list[ArrayLike], *, limits_C: tuple[float, float] | None = None,
    ) -> None:
        if type(mesh) is not ThermalMesh or type(boundary) is not _EdgeLawSet:
            raise ValueError("HT_CAV_TRANSIENT_REQUIRES_MESH_AND_G1")
        if boundary._ast_schedule:
            raise ValueError("HT_EXT_DYNAMIC_AST_SCOPE")
        owned_mesh = ThermalMesh(
            mesh.node_loc_xy_m, mesh.tri_nodes, mesh.tri_material_id, mesh.boundary_edge_nodes,
        )
        declared = tuple(tuple(pair) for pair in owned_mesh.boundary_edge_nodes)
        if tuple(edge[1] for edge in boundary._edges) != declared:
            raise ValueError("HT_CAV_TRANSIENT_EDGE_BINDING")
        disabled_edge_ids = np.array([
            index for index, edge in enumerate(boundary._edges) if edge[2] == "disabled"
        ], dtype=np.int64)
        self._cavity = prepare_consistent_cavity_boundaries(
            owned_mesh, cavity_vertex_node_ids, cavity_emissivity, cavity_h_conv_W_m2K,
            disabled_edge_ids=disabled_edge_ids,
        )
        super().__init__(owned_mesh, materials, boundary, limits_C=limits_C)
        self._prepared_boundary = boundary
        self._prepared_mesh = owned_mesh
        self._prepared_counts = (owned_mesh.n_node, owned_mesh.n_elem, owned_mesh.n_edge)
        self._prepared_arrays = {
            name: value for name, value in vars(owned_mesh).items()
            if isinstance(value, np.ndarray)
        }
        for value in self._prepared_arrays.values():
            value.setflags(write=False)

    def _check_prepared_geometry(self) -> None:
        """Require re-preparation if the private fixed boundary or mesh is replaced."""
        if self.boundary is not self._prepared_boundary or self.mesh is not self._prepared_mesh:
            raise ValueError("HT_CAV_TRANSIENT_REPREPARE_BOUNDARY_OR_MESH")
        if (self.mesh.n_node, self.mesh.n_elem, self.mesh.n_edge) != self._prepared_counts:
            raise ValueError("HT_CAV_TRANSIENT_REPREPARE_MESH_COUNTS")
        if any(getattr(self.mesh, name) is not value or value.flags.writeable
               for name, value in self._prepared_arrays.items()):
            raise ValueError("HT_CAV_TRANSIENT_REPREPARE_MESH_ARRAYS")

    def residual(
        self, temperature_old_C: ArrayLike, temperature_new_C: ArrayLike, dt_s: float,
        time_s: float, with_tangent: bool = False,
    ) -> tuple[np.ndarray, dict] | tuple[np.ndarray, csr_matrix, dict]:
        """Return float64 (n_node,) residual and optional CSR (n_node,n_node) tangent.

        Nodal rows are zero-based local mesh rows, Celsius levels and seconds.
        Diagnostics separate external heat J/m, solid storage J/m and cavity W/m.
        This private method deliberately does not expose legacy keyword aliases.
        """
        self._check_prepared_geometry()
        base = super().residual(
            temperature_old_C, temperature_new_C, dt_s, time_s, with_tangent=with_tangent,
        )
        cavity = self._cavity.evaluate(temperature_new_C)
        # Origin: Add internal boundary virtual heat flow to the existing solid weak form.
        residual_W_m = base[0] + cavity.residual_W_m
        info = dict(base[-1])
        cavity_balance_W_m = float(np.sum(cavity.residual_W_m))
        cavity_balance_relative = 0.0
        for group, radiation_W_m2, convection_W_m2 in zip(
            self._cavity.base.geometry.groups, cavity.group_radiation_flux_W_m2,
            cavity.group_convection_flux_W_m2, strict=True,
        ):
            for flux_W_m2 in (radiation_W_m2, convection_W_m2):
                exchange_W_m = group.edge_length_m * flux_W_m2
                scale_W_m = max(float(np.sum(np.abs(exchange_W_m))), 1.0)
                cavity_balance_relative = max(
                    cavity_balance_relative, abs(float(np.sum(exchange_W_m))) / scale_W_m,
                )
        # Internal exchange is not external heat input. Preserve the solid energy criterion.
        info.update(
            residual_inf_W_m=float(np.linalg.norm(residual_W_m, np.inf)),
            cavity_balance_W_m=cavity_balance_W_m,
            cavity_balance_relative=cavity_balance_relative,
            cavity_energy_J_m=float(dt_s)*cavity_balance_W_m,
        )
        if cavity_balance_relative > 1e-8:
            raise ValueError("HT_CAV_TRANSIENT_INTERNAL_ENERGY_IMBALANCE")
        if with_tangent:
            return residual_W_m, base[1] + cavity.tangent_W_mK, info
        return residual_W_m, info
