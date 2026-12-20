"""Material-preserving TRI3 nodal temperature transfer to triangular section fibers."""

import json
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from fireexchange import MemberFrame, array_digest, digest


def _numbers(values, *, integer=False):
    if integer and not isinstance(values, np.ndarray):
        # NumPy otherwise promotes a mixed list such as [True, 2] to integer IDs.
        objects = np.asarray(values, dtype=object)
        if any(isinstance(value, (bool, np.bool_)) for value in objects.flat):
            raise ValueError("boolean index or ID")
    data = np.asarray(values)
    if integer:
        if data.dtype.kind not in "iu" or np.any(data < 0) or np.any(data > np.iinfo(np.int64).max):
            raise ValueError("nonnegative integer indices and IDs required")
        return data.astype("<i8")
    if data.dtype.kind not in "fiu":
        raise ValueError("real values required")
    data = data.astype("<f8")
    if not np.isfinite(data).all():
        raise ValueError("finite values required")
    return data


def _mesh(nodes_m, triangles, material_id):
    xy = _numbers(nodes_m)
    tri = _numbers(triangles, integer=True)
    mat = _numbers(material_id, integer=True)
    if xy.ndim != 2 or xy.shape[1] != 2 or tri.ndim != 2 or tri.shape[1] != 3 or not len(tri):
        raise ValueError("expected node pairs and TRI3 connectivity")
    if mat.shape != (len(tri),) or np.any(tri >= len(xy)):
        raise ValueError("invalid TRI3 roster")
    hashes = [array_digest(a) for a in (xy, tri, mat)]
    return xy, tri, mat, digest(json.dumps(hashes, separators=(",", ":")).encode())


def _cross(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _edges(poly):
    return zip(poly, poly[1:] + poly[:1], strict=True)


def _intersection(target, source):
    """Return twice the area and centroid. Touching edges carry no area."""
    poly = target
    orientation = 1 if _cross(*source) > 0 else -1
    for a, b in _edges(source):
        if len(poly) < 3:
            return 0, None
        result = []
        prev = poly[-1]
        before = orientation * _cross(a, b, prev)
        for point in poly:
            after = orientation * _cross(a, b, point)
            if (before < 0) != (after < 0):
                t = before / (before - after)
                result.append(tuple(prev[i] + t * (point[i] - prev[i]) for i in range(2)))
            if after >= 0:
                result.append(point)
            prev, before = point, after
        poly = result
    area = 0
    moment = [0, 0]
    for j in range(2, len(poly)):
        a, b, c = poly[0], poly[j - 1], poly[j]
        part = abs(_cross(a, b, c))
        area += part
        for i in range(2):
            moment[i] += part * (a[i] + b[i] + c[i])
    return (area, tuple(x / (3 * area) for x in moment)) if area else (0, None)


class _Partition:
    """Use exact predicates on the supplied binary64 section coordinates."""

    def __init__(self, cells):
        self.lo = cells.min(axis=1)
        self.hi = cells.max(axis=1)
        self.vertices = [
            tuple((Fraction(float(y)), Fraction(float(z))) for y, z in cell) for cell in cells
        ]
        self.area2 = [abs(_cross(*v)) for v in self.vertices]
        for i, vertices in enumerate(self.vertices):
            if not self.area2[i]:
                raise ValueError(f"degenerate triangle {i}")
            if not 0 < self.area2[i] / 2 <= np.finfo(float).max or float(self.area2[i] / 2) == 0:
                raise ValueError(f"unrepresentable area of triangle {i}")
            for j in self.candidates(self, i):
                if j < i and _intersection(vertices, self.vertices[j])[0]:
                    raise ValueError(f"overlapping triangles {j}, {i}")

    def candidates(self, other, index):
        return np.flatnonzero(
            (self.hi > other.lo[index]).all(axis=1) & (self.lo < other.hi[index]).all(axis=1)
        )


@dataclass(frozen=True, slots=True)
class Contribution:
    """Weights include the fraction of the target covered by this donor."""

    source_element_id: int
    node_ids: tuple[int, int, int]
    area_m2: float
    weights: tuple[float, float, float]
    whole_source: bool


@dataclass(frozen=True, slots=True)
class FiberCell:
    fiber_id: int
    material_id: int
    vertices_yz_m: tuple[tuple[float, float], ...]
    area_m2: float
    centroid_yz_m: tuple[float, float]
    contributions: tuple[Contribution, ...]


@dataclass(frozen=True, slots=True, eq=False)
class FiberHistory:
    projection: "Tri3Projection"
    time_s: tuple[float, ...]
    temperature_C: np.ndarray


@dataclass(frozen=True, slots=True)
class Tri3Projection:
    mesh_sha256: str
    frame_sha256: str
    fibers: tuple[FiberCell, ...]
    excluded_material_ids: tuple[int, ...]
    excluded_area_m2: float

    def project(self, *, nodes_m, triangles, material_id, time_s, temperature_C):
        """Apply to one station's ordered source history without time interpolation."""
        xy, _, _, mesh = _mesh(nodes_m, triangles, material_id)
        if mesh != self.mesh_sha256:
            raise ValueError("source mesh mismatch")
        times = _numbers(time_s)
        values = _numbers(temperature_C)
        if times.ndim != 1 or not times.size or times[0] < 0 or np.any(np.diff(times) <= 0):
            raise ValueError("invalid time axis")
        if values.shape != (len(times), len(xy)) or np.any(values < -273.15):
            raise ValueError("invalid nodal temperatures")
        output = np.zeros((len(times), len(self.fibers)))
        for i, fiber in enumerate(self.fibers):
            parts = fiber.contributions
            if len(parts) == 1 and parts[0].whole_source:
                # Preserve the original TRI3 mean and its operation order.
                output[:, i] = values[:, parts[0].node_ids].mean(axis=1)
            else:
                for part in parts:
                    output[:, i] += values[:, part.node_ids] @ part.weights
        # Preserve an exactly uniform source (including the preload datum).
        # Do not classify near-uniform gradients by a numerical tolerance.
        uniform = np.all(values == values[:, :1], axis=1)
        output[uniform] = values[uniform, :1]
        if not np.isfinite(output).all():
            raise ValueError("nonfinite projected temperature")
        frozen = np.frombuffer(output.tobytes(), dtype=output.dtype).reshape(output.shape)
        return FiberHistory(self, tuple(times.tolist()), frozen)


def prepare_tri3_projection(
    *,
    nodes_m,
    triangles,
    material_id,
    frame: MemberFrame,
    excluded_material_ids,
    target_vertices_yz_m,
    target_fiber_id,
    target_material_id,
) -> Tri3Projection:
    """Bind complete, nonoverlapping section partitions. IDs need not be consecutive."""
    xy, tri, mat, mesh = _mesh(nodes_m, triangles, material_id)
    if not isinstance(frame, MemberFrame):
        raise TypeError("MemberFrame required")
    frame = MemberFrame(**frame.metadata())
    frame_hash = digest(json.dumps(frame.metadata(), sort_keys=True).encode())
    cells = _numbers(target_vertices_yz_m)
    ids = _numbers(target_fiber_id, integer=True)
    tags = _numbers(target_material_id, integer=True)
    if ids.ndim != 1 or not ids.size or len(set(ids)) != ids.size:
        raise ValueError("distinct target fiber IDs required")
    if cells.shape != (len(ids), 3, 2) or tags.shape != ids.shape:
        raise ValueError("target roster mismatch")
    excluded = tuple(excluded_material_ids)
    if excluded:
        codes = _numbers(excluded, integer=True)
        if codes.ndim != 1:
            raise ValueError("expected a sequence of material IDs")
        excluded = tuple(codes.tolist())
    if len(set(excluded)) != len(excluded) or not set(excluded) <= set(mat):
        raise ValueError("invalid excluded material IDs")
    if set(mat) - set(excluded) != set(tags):
        raise ValueError("target material inventory mismatch")
    source = _Partition(_numbers(frame.section(xy))[tri])
    target = _Partition(cells)
    covered = [0] * len(tri)
    fibers = []
    for i, vertices in enumerate(target.vertices):
        total = target.area2[i]
        parts = []
        received = 0
        for j in source.candidates(target, i):
            donor = source.vertices[j]
            area, center = _intersection(vertices, donor)
            if not area:
                continue
            if tags[i] != mat[j]:
                raise ValueError(f"fiber {ids[i]} crosses material boundary at donor {j}")
            # A linear TRI3 field integrates exactly at the overlap centroid.
            # The edge opposite node k gives its signed barycentric numerator.
            scale = area / (total * _cross(*donor))
            weights = tuple(
                float(_cross(donor[k - 2], donor[k - 1], center) * scale) for k in range(3)
            )
            parts.append(
                Contribution(
                    int(j),
                    tuple(tri[j].tolist()),
                    float(area / 2),
                    weights,
                    area == source.area2[j],
                )
            )
            covered[j] += area
            received += area
        if received != total:
            raise ValueError(f"incomplete coverage of fiber {ids[i]}")
        center = tuple(float(sum(p[k] for p in vertices) / 3) for k in range(2))
        fibers.append(
            FiberCell(
                int(ids[i]),
                int(tags[i]),
                tuple(map(tuple, cells[i].tolist())),
                float(total / 2),
                center,
                tuple(parts),
            )
        )
    omitted = 0
    for j, area in enumerate(source.area2):
        if mat[j] in excluded:
            omitted += area
        elif covered[j] != area:
            raise ValueError(f"incomplete coverage of donor {j}")
    return Tri3Projection(mesh, frame_hash, tuple(fibers), excluded, float(omitted / 2))


def refine_fiber_projection(
    parent: Tri3Projection, *, nodes_m, triangles, material_id, frame: MemberFrame
) -> Tri3Projection:
    """Quarter each target on the same thermal mesh before creating a new section.

    The local child IDs are 4 * parent ID + corner index (3 for the center).
    They belong to a new section revision and cannot carry material history.
    Reject unrepresentable splits instead of moving material interfaces.
    """
    if not isinstance(parent, Tri3Projection):
        raise TypeError("Tri3Projection required")
    vertices, ids, tags = [], [], []
    for cell in parent.fibers:
        if not 0 <= cell.fiber_id <= np.iinfo(np.int64).max // 4:
            raise ValueError("child fiber ID outside int64 range")
        a, b, c = tuple(tuple(map(Fraction, point)) for point in cell.vertices_yz_m)
        midpoints = []
        for u, v in ((a, b), (b, c), (c, a)):
            midpoint = tuple((x + y) / 2 for x, y in zip(u, v, strict=True))
            raw = tuple(map(float, midpoint))
            if raw != midpoint:
                raise ValueError("fiber midpoint is not exactly representable")
            midpoints.append(raw)
        ab, bc, ca = midpoints
        x, y, z = cell.vertices_yz_m
        vertices.extend(((x, ab, ca), (ab, y, bc), (ca, bc, z), (ab, bc, ca)))
        ids.extend(4 * cell.fiber_id + j for j in range(4))
        tags.extend([cell.material_id] * 4)
    refined = prepare_tri3_projection(
        nodes_m=nodes_m,
        triangles=triangles,
        material_id=material_id,
        frame=frame,
        excluded_material_ids=parent.excluded_material_ids,
        target_vertices_yz_m=vertices,
        target_fiber_id=ids,
        target_material_id=tags,
    )
    if (refined.mesh_sha256, refined.frame_sha256) != (parent.mesh_sha256, parent.frame_sha256):
        raise ValueError("refinement changed the thermal mesh or section frame")
    return refined
