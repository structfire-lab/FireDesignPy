"""Conforming H-section meshes for manufactured heating and fiber checks."""

from collections import Counter
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from firedesign.model.geometry.h_section import (
    HSectionGeometry,
    HSectionQuadrature,
    h_section_layout,
)


@dataclass(frozen=True)
class HGrid:
    """Local y across width, z upward. Three-sided heating omits only the top face."""

    geometry: HSectionGeometry
    flange: int
    web: int
    sides: int = 4

    def __post_init__(self):
        if type(self.geometry) is not HSectionGeometry or self.geometry.root_radius_m:
            raise ValueError("sharp H section required, do not discard fillets")
        if any(type(v) is not int or v < 1 or v > 12 for v in (self.flange, self.web)):
            raise ValueError("integer refinement factors from 1 to 12 required")
        if type(self.sides) is not int or self.sides not in (3, 4):
            raise ValueError("three or four exposed sides required")

    @cached_property
    def mesh(self):
        # Subdivide both flange overhangs and the clear web. Share the web
        # strip through both flanges so no hanging nodes occur at the roots.
        g = self.geometry
        f, w = self.flange, self.web
        t, d = g.flange_thickness_m, g.depth_m / 2
        inner = g.web_thickness_m / 2
        y = np.r_[
            np.linspace(0, inner, w + 1),
            np.linspace(inner, g.width_m / 2, 3 * f + 1)[1:],
        ]
        z = np.r_[np.linspace(0, d - t, 5 * w + 1), np.linspace(d - t, d, f + 1)[1:]]
        y, z = np.r_[-y[:0:-1], y], np.r_[-z[:0:-1], z]
        ids, quads, tri, regions = {}, [], [], []
        for j in range(len(z) - 1):
            region = "bottom" if j < f else "top" if j >= f + 10 * w else "web"
            for i in range(len(y) - 1):
                if region == "web" and not 3 * f <= i < 3 * f + 2 * w:
                    continue
                a, b, c, e = (
                    ids.setdefault(k, len(ids))
                    for k in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
                )
                quads.append((a, b, c, e))
                # Alternate diagonals on a grid with even row and column counts.
                tri.extend(
                    ((a, b, c), (a, c, e)) if (i + j) % 2 else ((a, b, e), (b, c, e))
                )
                regions.extend([region, region])
        nodes = np.array([(y[i], z[j]) for i, j in ids])
        freq = Counter(
            tuple(sorted(edge))
            for q in quads
            for edge in zip(q, q[1:] + q[:1], strict=True)
        )
        boundary = np.array(
            [
                edge
                for edge, count in freq.items()
                if count == 1
                and (self.sides == 4 or not np.all(nodes[list(edge), 1] == d))
            ]
        )
        result = nodes, np.array(tri), np.array(quads), boundary, np.array(regions)
        for a in result:
            a.flags.writeable = False
        return result

    @property
    def count(self):
        return len(self.mesh[1])

    def properties(self):
        """Check exact TRI3 geometry separately from the centroid-point stiffness."""
        g = self.geometry
        p = g.properties()
        h_section_layout(g, HSectionQuadrature())
        nodes, tri, _, edges, regions = self.mesh
        v = nodes[tri]
        area = np.linalg.det(v[:, 1:] - v[:, :1]) / 2
        if not np.all(area > 0):
            raise ValueError("triangle orientation or area invalid")
        # Integral Ni*Nj = A*(1+delta_ij)/12 on a linear triangle.
        center = v.mean(axis=1)
        sums = v.sum(axis=1)
        second = (
            np.einsum("i,ijk,ijl->kl", area, v, v) + sums.T @ (sums * area[:, None])
        ) / 12
        point = center.T @ (area[:, None] * center)
        length = np.linalg.norm(nodes[edges[:, 0]] - nodes[edges[:, 1]], axis=1).sum()
        perimeter = 2 * g.depth_m + self.sides * g.width_m - 2 * g.web_thickness_m
        expected = [
            g.width_m * g.flange_thickness_m,
            (g.depth_m - 2 * g.flange_thickness_m) * g.web_thickness_m,
            g.width_m * g.flange_thickness_m,
        ]
        np.testing.assert_allclose(
            [area[regions == r].sum() for r in ("bottom", "web", "top")],
            expected,
            rtol=1e-12,
            atol=0,
        )
        np.testing.assert_allclose(
            [area.sum(), second[1, 1], second[0, 0], length],
            [p.area_m2, p.Iy_m4, p.Iz_m4, perimeter],
            rtol=1e-12,
            atol=0,
        )
        np.testing.assert_allclose(area @ center / area.sum(), 0, rtol=0, atol=1e-14)
        np.testing.assert_allclose(
            [second[0, 1], point[0, 1]], 0, atol=p.Iy_m4 * 1e-12, rtol=0
        )
        return {
            "area_m2": p.area_m2,
            "Iy_m4": p.Iy_m4,
            "Iz_m4": p.Iz_m4,
            "heated_m": float(length),
            "point_Iy_m4": float(point[1, 1]),
            "point_Iz_m4": float(point[0, 0]),
            "triangles": self.count,
        }
