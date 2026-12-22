"""First-law check for scheduled exposure of convex open recesses (SI).

Verification only. No direct-history, AST, contact or facet-session admission.
Use time in seconds and temperatures in degrees Celsius.
"""

import itertools
from dataclasses import dataclass

import numpy as np
from firethermalpy.section._edge_laws import _EdgeLawSet
from firethermalpy.section.boundary import RobinRadiation
from firethermalpy.section.cavity.open_radiation import prepare_open_cavity_boundaries
from firethermalpy.section.cavity.radiosity import _STEFAN_BOLTZMANN_W_m2K4
from firethermalpy.section.solver import KELVIN_OFFSET, ThermalSolver


def h_recesses(mesh, *, width_m, web_m, bottom_m, top_m):
    """Trace the two clear recesses of a sharp H centered on local x = 0.

    bottom_m and top_m locate the two inner flange faces on the vertical axis.
    Return bottom-to-top chains and the corresponding boundary row mask.
    """
    if not 0 < web_m < width_m or not bottom_m < top_m:
        raise ValueError("invalid clear recess")
    x, y = mesh.node_loc_xy_m.T
    chains = []
    mask = np.zeros(mesh.n_edge, dtype=bool)
    edge_ids = {
        tuple(sorted(pair)): i for i, pair in enumerate(mesh.boundary_edge_nodes)
    }
    for sign in (-1, 1):
        u = sign * x
        inside = (u >= web_m / 2) & (u <= width_m / 2)
        lower = np.flatnonzero(inside & (y == bottom_m))
        upper = np.flatnonzero(inside & (y == top_m))
        web = np.flatnonzero((u == web_m / 2) & (y > bottom_m) & (y < top_m))
        if any(
            len(row) < 2 or min(u[row]) != web_m / 2 or max(u[row]) != width_m / 2
            for row in (lower, upper)
        ):
            raise ValueError("flange endpoints missing")
        chain = np.concatenate(
            [
                lower[np.argsort(-u[lower])],
                web[np.argsort(y[web])],
                upper[np.argsort(u[upper])],
            ]
        )
        for a, b in itertools.pairwise(chain):
            pair = tuple(sorted((a, b)))
            if pair not in edge_ids:
                raise ValueError("missing recess edge")
            mask[edge_ids[pair]] = True
        chains.append(chain)
    return chains, mask


def _vector(values, shape):
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf" or raw.shape != shape or not np.isfinite(raw).all():
        raise ValueError(f"expected finite real data of shape {shape}")
    result = raw.astype(float, copy=True)
    result.flags.writeable = False
    return result


@dataclass(frozen=True, slots=True, eq=False)
class _Direct:
    times: np.ndarray
    gas: np.ndarray
    exterior: np.ndarray
    h: np.ndarray
    eps: np.ndarray

    def arrays(self, n_edge, time_s):
        return RobinRadiation(
            np.interp(time_s, self.times, self.gas),
            np.interp(time_s, self.times, self.exterior),
            np.interp(time_s, self.times, self.h),
            self.eps,
        ).arrays(n_edge, time_s)


class OpenHeating(ThermalSolver):
    """Independent gas and radiation histories on a fixed direct TRI3 mesh.

    For each recess, list the nodes along its solid chain. The last-to-first
    segment is the virtual aperture. Exterior emissivity must be explicitly
    zero on all chain edges. Convection acts once on all declared edges.
    """

    def __init__(
        self,
        mesh,
        materials,
        chains,
        wall_emissivity,
        *,
        times_s,
        gas_C,
        exterior_C,
        opening_C,
        h_W_m2K,
        exterior_emissivity,
    ):
        times = _vector(times_s, (len(times_s),))
        if len(times) < 2 or times[0] != 0 or np.any(np.diff(times) <= 0):
            raise ValueError("schedule must increase from zero")
        gas = _vector(gas_C, times.shape)
        exterior = _vector(exterior_C, times.shape)
        openings = _vector(opening_C, (len(times), len(chains)))
        h = _vector(h_W_m2K, times.shape)
        if np.any(h < 0) or any(
            np.any(v <= -KELVIN_OFFSET) for v in (gas, exterior, openings)
        ):
            raise ValueError("invalid temperature or convection coefficient")
        eps = _vector(exterior_emissivity, (mesh.n_edge,))
        if np.any((eps < 0) | (eps > 1)):
            raise ValueError("invalid exterior emissivity")
        # The preparation helper owns only the aperture radiation. The
        # direct edge contribution is checked separately against its roster.
        disabled = _EdgeLawSet(
            [
                {
                    "id": f"edge_{i}",
                    "nodes": pair.tolist(),
                    "kind": "disabled",
                    "parameters": {},
                }
                for i, pair in enumerate(mesh.boundary_edge_nodes)
            ],
            [0.0, float(times[-1])],
        )
        self._open = prepare_open_cavity_boundaries(
            mesh, disabled, chains, [len(c) - 1 for c in chains], wall_emissivity
        )
        for group in self._open.groups:
            if np.any(eps[group.boundary_edge_ids] != 0):
                raise ValueError("duplicate radiation on a recess wall")
        self._times = times
        self._sources = openings
        self._gas = gas
        self._h = h
        self._direct = _Direct(times, gas, exterior, h, eps)
        super().__init__(mesh, materials, self._direct, relative_conduction=True)

    def residual(
        self, temperature_old_C, temperature_new_C, dt_s, time_s, with_tangent=False
    ):
        if self.boundary is not self._direct:
            raise ValueError("changed direct edge law")
        if not 0 <= time_s <= self._times[-1]:
            raise ValueError("time outside prescribed history")
        temperature_new_C = np.asarray(temperature_new_C, dtype=float)
        base = super().residual(
            temperature_old_C, temperature_new_C, dt_s, time_s, with_tangent
        )
        # Wang (2010), Eqs. (1)–(9), (12)–(16), DOI 10.1016/j.ijheatmasstransfer.2009.11.013.
        # Interpolate temperatures before applying the aperture kernel's
        # blackbody law. Prescribed sources are fixed in the nodal derivative.
        source_C = np.array(
            [np.interp(time_s, self._times, c) for c in self._sources.T]
        )
        source = _STEFAN_BOLTZMANN_W_m2K4 * (source_C + KELVIN_OFFSET) ** 4
        opened = self._open.evaluate(temperature_new_C, source)
        residual = base[0] + opened.residual_W_m
        info = base[-1]
        # Integrating the linear convection law gives h*L*(Tg-Tmean).
        edge_C = temperature_new_C[self.mesh.boundary_edge_nodes].mean(axis=1)
        conv = (
            dt_s
            * np.interp(time_s, self._times, self._h)
            * (
                self.mesh.edge_length_m
                @ (np.interp(time_s, self._times, self._gas) - edge_C)
            )
        )
        net = dt_s * sum(opened.opening_net_inward_power_W_m)
        direct = info["heat_J_m"]
        heat = direct + net
        storage = info["storage_J_m"]
        info.update(
            convection_J_m=float(conv),
            exterior_radiation_J_m=float(direct - conv),
            opening_net_J_m=net,
            opening_balance_W_m=opened.group_balance_W_m,
            opening_power_W_m=opened.opening_net_inward_power_W_m,
            heat_J_m=heat,
            energy_relative=abs(storage - heat) / max(abs(storage), abs(heat), 1.0),
            residual_inf_W_m=float(np.linalg.norm(residual, np.inf)),
        )
        if with_tangent:
            return residual, base[1] + opened.tangent_W_mK, info
        return residual, info
