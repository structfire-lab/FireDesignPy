"""Batched second-order chart differentiation of the existing elastic EB energy.

Origin: FireStructPy elements/corotational3d.py (internal independent formulation).
No new external constitutive or element theory. Batch axis is an implementation choice.
Retain the reference kinematic domain checks and spatial (not chart) tangent.

Status: research module (see docs/development/MODULE_STATUS.json). Not part of a production
element catalog; its results are development evidence, not validation verdicts.
"""

from dataclasses import dataclass

import numpy as np

from .frame3d_reference import (
    _use_reference_chord_increment,
    corotating_kinematics,
    local_reference_tangent,
)


class _BatchJet:
    """Scalar per member, gradient and Hessian along the last axes."""

    __slots__ = ('v', 'g', 'h')
    __array_priority__ = 1000

    def __init__(self, v, g, h):
        self.v, self.g, self.h = v, g, h

    def __add__(self, b):
        if isinstance(b, _BatchJet):
            return _BatchJet(self.v + b.v, self.g + b.g, self.h + b.h)
        return _BatchJet(self.v + b, self.g, self.h)

    __radd__ = __add__

    def __neg__(self):
        return _BatchJet(-self.v, -self.g, -self.h)

    def __sub__(self, b):
        return self + (-b)

    def __rsub__(self, b):
        return -self + b

    def __mul__(self, b):
        if not isinstance(b, _BatchJet):
            b = np.broadcast_to(b, self.v.shape)
            return _BatchJet(self.v * b, self.g * b[:, None], self.h * b[:, None, None])
        cross = self.g[:, :, None] * b.g[:, None, :]
        return _BatchJet(
            self.v * b.v,
            self.g * b.v[:, None] + b.g * self.v[:, None],
            self.h * b.v[:, None, None]
            + b.h * self.v[:, None, None]
            + cross
            + cross.transpose(0, 2, 1),
        )

    __rmul__ = __mul__

    def unary(self, v, first, second):
        return _BatchJet(
            v,
            first[:, None] * self.g,
            first[:, None, None] * self.h
            + second[:, None, None] * self.g[:, :, None] * self.g[:, None, :],
        )

    def __truediv__(self, b):
        if not isinstance(b, _BatchJet):
            return self * (1.0 / b)
        inv = 1.0 / b.v
        return self * b.unary(inv, -(inv**2), 2 * inv**3)

    def sqrt(self):
        root = np.sqrt(self.v)
        return self.unary(root, 0.5 / root, -0.25 / root**3)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _normalize(a):
    n = _dot(a, a).sqrt()
    return [x / n for x in a]


def _atan2(y, x):
    r2 = x.v * x.v + y.v * y.v
    r4 = r2 * r2
    dx, dy = -y.v / r2, x.v / r2
    hxx, hyy, hxy = 2 * x.v * y.v / r4, -2 * x.v * y.v / r4, (y.v * y.v - x.v * x.v) / r4
    xy = x.g[:, :, None] * y.g[:, None, :]
    return _BatchJet(
        np.arctan2(y.v, x.v),
        dx[:, None] * x.g + dy[:, None] * y.g,
        dx[:, None, None] * x.h
        + dy[:, None, None] * y.h
        + hxx[:, None, None] * x.g[:, :, None] * x.g[:, None, :]
        + hyy[:, None, None] * y.g[:, :, None] * y.g[:, None, :]
        + hxy[:, None, None] * (xy + xy.transpose(0, 2, 1)),
    )


def _log_rotation(r):
    v = [(r[2][1] - r[1][2]) * 0.5, (r[0][2] - r[2][0]) * 0.5, (r[1][0] - r[0][1]) * 0.5]
    s2 = _dot(v, v)
    c = (r[0][0] + r[1][1] + r[2][2] - 1.0) * 0.5
    small = (c.v > 0) & (s2.v < 1e-6)
    # Same small-angle series as scalar implementation. Evaluate regular branch
    # only on its own subset; never take derivatives of sqrt(0).
    factor = 1.0 + s2 * (1.0 / 6 + s2 * (3.0 / 40 + s2 * 5.0 / 112))
    if not np.all(small):
        large = ~small

        def subset(a):
            return _BatchJet(a.v[large], a.g[large], a.h[large])

        s = subset(s2).sqrt()
        regular = _atan2(s, subset(c)) / s
        factor.v[large], factor.g[large], factor.h[large] = regular.v, regular.g, regular.h
    return [x * factor for x in v]


def _rotation_jets(rotation, offset):
    # exp([delta]) R, derivatives at delta=0; same chart as scalar response.
    generators = np.array(
        [
            [[0, 0, 0], [0, 0, -1], [0, 1, 0]],
            [[0, 0, 1], [0, 0, 0], [-1, 0, 0]],
            [[0, -1, 0], [1, 0, 0], [0, 0, 0]],
        ],
        dtype=float,
    )
    n = len(rotation)
    g = np.zeros((n, 3, 3, 12))
    h = np.zeros((n, 3, 3, 12, 12))
    for i in range(3):
        g[..., offset + i] = generators[i] @ rotation
        for j in range(3):
            h[..., offset + i, offset + j] = (
                0.5 * (generators[i] @ generators[j] + generators[j] @ generators[i]) @ rotation
            )
    return [
        [_BatchJet(rotation[:, i, j], g[:, i, j], h[:, i, j]) for j in range(3)] for i in range(3)
    ]


@dataclass(frozen=True)
class ElasticBatchResponse:
    energy_J: np.ndarray
    internal_force_N_Nm: np.ndarray
    spatial_tangent: np.ndarray
    chart_hessian: np.ndarray


def response_batch(frames, sections, poses_i, poses_j):
    """Evaluate nonempty batches; shape (n_elem, 12) and (n_elem, 12, 12)."""
    frames, sections, poses_i, poses_j = map(tuple, (frames, sections, poses_i, poses_j))
    n = len(frames)
    if n == 0 or not len(sections) == len(poses_i) == len(poses_j) == n:
        raise ValueError('nonempty equal-sized member batches required')
    for frame, pi, pj in zip(frames, poses_i, poses_j, strict=True):
        corotating_kinematics(frame, pi, pj)
    q0 = np.array([f.basis for f in frames])
    reference = np.array([f.reference_chord_m for f in frames])
    length0 = np.array([f.length_m for f in frames])
    displacement = np.array([p.displacement_m for p in poses_j]) - np.array(
        [p.displacement_m for p in poses_i]
    )
    dg = np.zeros((n, 3, 12))
    for i in range(3):
        dg[:, i, i], dg[:, i, i + 6] = -1.0, 1.0
    d = [_BatchJet(displacement[:, i], dg[:, i], np.zeros((n, 12, 12))) for i in range(3)]
    chord = [d[i] + reference[:, i] for i in range(3)]
    length = _dot(chord, chord).sqrt()
    # Origin: equivalent reference-local chart, as in scalar deformation jets.
    local_chord = [_dot(q0[:, i, :].T, d) + (length0 if i == 0 else 0.0) for i in range(3)]
    use_increment = np.array(
        [
            _use_reference_chord_increment(f, c)
            for f, c in zip(frames, (reference + displacement), strict=True)
        ]
    )
    if not np.all(use_increment):
        direct = [_dot(q0[:, i, :].T, chord) for i in range(3)]
        local_chord = [
            _BatchJet(
                np.where(use_increment, a.v, b.v),
                np.where(use_increment[:, None], a.g, b.g),
                np.where(use_increment[:, None, None], a.h, b.h),
            )
            for a, b in zip(local_chord, direct, strict=True)
        ]
    x = _normalize(local_chord)

    def local_rotation(rotation, offset):
        r = _rotation_jets(rotation, offset)
        delta = [[r[i][j] - float(i == j) for j in range(3)] for i in range(3)]
        left = [
            [_dot(q0[:, i, :].T, [delta[k][j] for k in range(3)]) for j in range(3)]
            for i in range(3)
        ]
        return [[_dot(left[i], q0[:, j, :].T) + float(i == j) for j in range(3)] for i in range(3)]

    ri = local_rotation(np.array([p.rotation for p in poses_i]), 3)
    rj = local_rotation(np.array([p.rotation for p in poses_j]), 9)
    director = [0.5 * (ri[i][2] + rj[i][2]) for i in range(3)]
    y = _normalize(_cross(director, x))
    q = [x, y, _cross(x, y)]

    def end_log(r):
        return _log_rotation(
            [[_dot(q[i], [r[k][j] for k in range(3)]) for j in range(3)] for i in range(3)]
        )

    extension = _dot(d, [2 * reference[:, i] + d[i] for i in range(3)]) / (length + length0)
    jets = [*end_log(ri), extension, *end_log(rj)]
    ids = [3, 4, 5, 6, 9, 10, 11]
    k = np.array(
        [
            local_reference_tangent(f, s)[np.ix_(ids, ids)]
            for f, s in zip(frames, sections, strict=True)
        ]
    )
    v = np.stack([a.v for a in jets], axis=1)
    g = np.stack([a.g for a in jets], axis=1)
    h = np.stack([a.h for a in jets], axis=1)
    stress = np.einsum('bij,bj->bi', k, v)
    energy = 0.5 * np.einsum('bi,bi->b', v, stress)
    force = np.einsum('bi,bij->bj', stress, g)
    hessian = g.transpose(0, 2, 1) @ k @ g + np.einsum('bi,bijk->bjk', stress, h)
    tangent = hessian.copy()
    for start in (3, 9):
        a, b, c = force[:, start : start + 3].T
        tangent[:, start, start + 1] += 0.5 * c
        tangent[:, start + 1, start] -= 0.5 * c
        tangent[:, start, start + 2] -= 0.5 * b
        tangent[:, start + 2, start] += 0.5 * b
        tangent[:, start + 1, start + 2] += 0.5 * a
        tangent[:, start + 2, start + 1] -= 0.5 * a
    if not all(np.isfinite(a).all() for a in (energy, force, hessian, tangent)):
        raise ValueError('nonfinite batch response')
    return ElasticBatchResponse(energy, force, tangent, hessian)
