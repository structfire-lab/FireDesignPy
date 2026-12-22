import itertools
from collections import Counter

import firethermalpy as ft
import numpy as np


def grid(spans, counts):
    return np.concatenate(
        [[spans[0]]]
        + [
            np.linspace(a, b, n + 1)[1:]
            for a, b, n in zip(spans[:-1], spans[1:], counts, strict=True)
        ]
    )


def build(H, B, W, F, S, D):
    z = grid([-S / 2, -B / 2, -W / 2, W / 2, B / 2, S / 2], [10, 6, 2, 6, 10])
    y = grid([0, F, H - F, H, H + D], [3, 22, 3, 12])
    ids = {}
    tri = []
    tags = []
    layers = []
    for j, (a, b) in enumerate(itertools.pairwise(y)):
        for i, (l, r) in enumerate(itertools.pairwise(z)):
            if (j < 28 and (i < 10 or i >= 24)) or (3 <= j < 25 and i not in [16, 17]):
                continue
            p, q, u, v = [
                ids.setdefault(pt, len(ids)) for pt in [(l, a), (r, a), (r, b), (l, b)]
            ]
            tri.extend(
                [(p, q, u), (p, u, v)] if (i + j) % 2 else [(p, q, v), (q, u, v)]
            )
            tags.extend([int(j >= 28)] * 2)
            layers.extend([j] * 2)
    edges = Counter(
        tuple(sorted(e)) for i, j, k in tri for e in ((i, j), (j, k), (k, i))
    )
    xy = np.array(list(ids))
    edge = [e for e, n in edges.items() if n == 1 and xy[list(e), 1].mean() <= H]
    mesh = ft.ThermalMesh(xy, tri, tags, edge)
    area = mesh.tri_area_m2
    np.testing.assert_allclose(
        np.bincount(tags, area), [2 * B * F + (H - 2 * F) * W, S * D], rtol=1e-12
    )
    np.testing.assert_allclose(mesh.edge_length_m.sum(), S + 2 * (B - W) + 2 * H)
    return mesh, np.array(layers)


def factors(mesh, B, H, F):
    # Hottel crossed strings for an infinitely long rectangular notch.
    # Only direct exchange with a black opening. Missing exchange within
    # the recess is suppressed. This is not a complete radiosity solution.
    edge = mesh.node_loc_xy_m[mesh.boundary_edge_nodes]
    u = edge.copy()
    u[:, :, 0] = abs(u[:, :, 0])
    a, b = u.mean(axis=1).T
    mask = (a < B / 2) & (b >= F - 1e-10) & (b <= H - F + 1e-10)

    def d(y):
        return np.linalg.norm(u - [B / 2, y], axis=2)

    v = np.ones(len(edge))
    v[mask] = abs(np.diff(d(H - F) - d(F), axis=1).ravel()[mask]) / (
        2 * mesh.edge_length_m[mask]
    )
    assert v.min() > 0 and v.max() <= 1
    np.testing.assert_allclose(
        mesh.edge_length_m[mask] @ v[mask], 2 * (H - 2 * F), atol=1e-12
    )
    return v
