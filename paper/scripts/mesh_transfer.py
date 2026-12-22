"""Manufactured cross-mesh checks. Run with python -I -B mesh_transfer.py."""

import numpy as np
from firedesign.model.thermal_transfer.tri3_temperature import (
    prepare_tri3_projection,
    refine_fiber_projection,
)
from fireexchange import MemberFrame


def grid(n, step, rising):
    xy = np.array([(i * step, j * step) for j in range(n + 1) for i in range(n + 1)])
    cells = []
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            b, c, d = a + 1, a + n + 2, a + n + 1
            cells.extend([(a, b, c), (a, c, d)] if rising else [(a, b, d), (b, c, d)])
    return xy, np.array(cells)


def case(square):
    """The first coordinate is y. Only material 2 (coating) is excluded."""
    n, step = (1, 0.1) if square else (12, 1 / 128)
    xy, tri = grid(n, step, True)
    dst, t = grid(1 if square else 5, step if square else 2 * step, False)
    tags = np.zeros(len(tri), int)
    cells = dst[t]
    ids = np.arange(len(t))
    labels = np.zeros(len(t), int)
    if square:
        field = np.array([20.0, 80.0, 40.0, 200.0])
    else:
        y, z = xy.T / (n * step)
        field = 20 + 480 * y**2 + 300 * z**3 + 100 * y * z
        tags = np.searchsorted([8 * step, 10 * step], xy[tri].max(axis=(1, 2)))
        labels = (cells.max(axis=(1, 2)) > 8 * step).astype(int)
    frame = MemberFrame(np.zeros(3), np.eye(3), np.eye(2), np.zeros(2))
    source = {"nodes_m": xy, "triangles": tri, "material_id": tags}
    target = {
        "target_vertices_yz_m": cells,
        "target_material_id": labels,
        "target_fiber_id": ids,
    }

    def prepare(args):
        return prepare_tri3_projection(
            **source, frame=frame, excluded_material_ids=() if square else (2,), **args
        )

    def project(op):
        v = op.project(
            **source,
            time_s=np.array([0.0, 1.0]),
            temperature_C=np.array([np.full(len(xy), 20.0), field]),
        ).temperature_C
        np.testing.assert_allclose(v[0], 20.0, rtol=0, atol=1e-13)
        return v[1]

    op = prepare(target)
    temp = project(op)
    assert all(len(f.contributions) == (2 if square else 6) for f in op.fibers)
    rev = prepare({k: v[::-1].copy() for k, v in target.items()})
    np.testing.assert_allclose(project(rev)[::-1], temp, atol=1e-12, rtol=0)

    # The source diagonal sets the center value. Each quarter cell has
    # three known vertices. Assign it by the centroid's side of the target cut.
    block = 1 if square else 2
    reference = np.zeros_like(temp)

    for j in range(n if square else 10):
        for i in range(n if square else 10):
            a = j * (n + 1) + i
            q = field[[a, a + 1, a + n + 2, a + n + 1]]
            center = (q[0] + q[2]) / 2
            for dx, dy, u, v in [
                (3, 1, 0, 1),
                (5, 3, 1, 2),
                (3, 5, 2, 3),
                (1, 3, 3, 0),
            ]:
                side = (6 * (i % block + j % block) + dx + dy) > 6 * block
                k = 2 * ((j // block) * (1 if square else 5) + i // block) + int(side)
                reference[k] += (q[u] + q[v] + center) / (3 * 2 * block**2)
    corners = field[
        np.rint(cells[:, :, 0] / step).astype(int)
        + (n + 1) * np.rint(cells[:, :, 1] / step).astype(int)
    ].mean(axis=1)
    np.testing.assert_allclose(temp, reference, atol=2e-13, rtol=0)
    print(
        "Targets, range (C), max common-subdivision and corner errors (K)",
        len(t),
        min(temp),
        max(temp),
        max(abs(temp - reference)),
        max(abs(temp - corners)),
    )
    if square:
        np.testing.assert_allclose(temp, [190 / 3, 370 / 3])
        return
    for material in (0, 1):
        avg = temp[labels == material].mean()
        np.testing.assert_allclose(
            avg, field[tri[tags == material]].mean(), atol=1e-12, rtol=0
        )
        print("Material ID and mean (C)", material, avg)
    active = tri[tags != 2]
    y = xy[active, 0]
    T = field[active]
    exact = ((y.sum(1) * T.sum(1) + (y * T).sum(1)) / 12).mean()
    for level in range(3):
        if level:
            op = refine_fiber_projection(op, frame=frame, **source)
        u = project(op)
        yc = np.array([f.centroid_yz_m[0] for f in op.fibers])
        error = 100 * ((u * yc).mean() / exact - 1)
        print(
            "Fibers, first moment error (%), relative integral difference",
            len(u),
            error,
            abs(u.mean() / T.mean() - 1),
        )
        np.testing.assert_allclose(u.mean(), T.mean(), atol=1e-12, rtol=0)
    wrong = labels.copy()
    wrong[np.flatnonzero(labels)[0]] = 0
    crossing = cells.copy()
    crossing[:, :, 0][crossing[:, :, 0] == 8 * step] = 9 * step
    for reason, bad in [
        ("crosses material boundary", dict(target, target_material_id=wrong)),
        ("crosses material boundary", dict(target, target_vertices_yz_m=crossing)),
        ("incomplete coverage of donor", {k: v[:-1] for k, v in target.items()}),
    ]:
        try:
            prepare(bad)
        except ValueError as exc:
            assert reason in str(exc)
            print("Expected rejection", exc)
        else:
            raise AssertionError("Invalid input accepted")
    altered = xy.copy()
    altered[0, 0] += step / 8
    try:
        op.project(
            triangles=tri,
            nodes_m=altered,
            material_id=tags,
            time_s=np.array([0.0, 1.0]),
            temperature_C=np.array([field, field]),
        )
    except ValueError as exc:
        assert "source mesh mismatch" in str(exc)
        print("Expected rejection", exc)
    else:
        raise AssertionError("Changed mesh accepted")


if __name__ == "__main__":
    case(True)
    case(False)
