"""Fixed plus proportional loading and upper free bodies on S74 ambient frames.

Elevations use reference global Z. Cuts lie just below a named floor. Forces are
global and moments are taken about the same fixed global origin for every cut.
"""

from dataclasses import dataclass, replace
from math import fsum

import numpy as np
from numpy.polynomial.legendre import leggauss

from structdesignpy.assembly import NodalLoad
from structdesignpy.core.element_inputs import exact_real
from structdesignpy.core import Dof
from structdesignpy.elements.fiber_bowing import FiberBowingFrame3D
from structdesignpy.elements.fiber_bowing_load import AffineReferenceForce, _LoadChart
from structdesignpy.elements.stateful import BowingMemberLoad, FiberBowingAdapter
from structdesignpy.core.kinematics.spatial import corotating_kinematics

from ..ambient.mesh import AmbientMemberRun, AmbientMesh, MemberSnapshot


@dataclass(frozen=True, slots=True)
class LoadPattern:
    """One named source. Combine input forces before solving, never solved states."""

    name: str
    nodal: tuple[NodalLoad, ...] = ()
    lines: tuple[tuple[str, AffineReferenceForce], ...] = ()

    def __post_init__(self):
        if type(self.name) is not str or not self.name.strip() or self.name.strip() != self.name:
            raise ValueError("explicit load pattern name required")
        loads = tuple(self.nodal)
        lines = tuple((key, load) for key, load in self.lines)
        if any(type(n) is not NodalLoad or n.dof not in (Dof.UX, Dof.UY, Dof.UZ) for n in loads):
            raise ValueError("global nodal forces only")
        if any(
            type(key) is not str or type(load) is not AffineReferenceForce for key, load in lines
        ):
            raise ValueError("explicit affine reference forces required")
        if len({(n.node_id, n.dof) for n in loads}) != len(loads) or len(dict(lines)) != len(lines):
            raise ValueError("duplicate action within pattern")
        object.__setattr__(self, 'nodal', loads)
        object.__setattr__(self, 'lines', lines)


@dataclass(frozen=True, slots=True)
class LoadTerm:
    pattern: LoadPattern
    fixed: float
    proportional: float

    def __post_init__(self):
        if type(self.pattern) is not LoadPattern:
            raise TypeError("LoadPattern required")
        for key in ("fixed", "proportional"):
            object.__setattr__(self, key, exact_real(getattr(self, key), key))


def _combine(terms, coefficient):
    nodes, lines = {}, {}
    for term in terms:
        scale = getattr(term, coefficient)
        for n in term.pattern.nodal:
            nodes.setdefault((n.node_id, n.dof), []).append(scale * n.value)
        for key, line in term.pattern.lines:
            pair = np.array((line.start_N_m, line.end_N_m))
            lines.setdefault(key, []).append(scale * pair)
    return (
        tuple(NodalLoad(k, d, fsum(values)) for (k, d), values in nodes.items()),
        {k: AffineReferenceForce(*np.sum(v, axis=0)) for k, v in lines.items()},
    )


def _portion(line, interval, length):
    a, b = np.asarray(line.start_N_m), np.asarray(line.end_N_m)

    def at(s):
        t = s / length
        return a * (1 - t) + b * t

    return AffineReferenceForce(at(interval.s_start_m), at(interval.s_end_m))


def _prepare(mesh, specifications, terms, force_scale_N, strain_scale):
    fixed, dead = _combine(terms, "fixed")
    reference, live = _combine(terms, "proportional")
    specs = dict(specifications)
    if dead.keys() - mesh.meshes.keys():
        raise ValueError("foreign line load member")
    members = {m.element_id: m for m in mesh.fiber_members(specs)}
    for key in dead:
        span = mesh.meshes[key]
        if specs[key].station_count != 7:
            raise ValueError("distributed Bowing load requires seven stations")
        for interval in span.elements:
            eid = interval.element_id
            m = members[eid]
            e = m.element
            bow = FiberBowingFrame3D(
                eid,
                e.frame,
                e.section,
                e.rigidity_Nm2,
                force_scale_N=force_scale_N,
                strain_scale=strain_scale,
            )
            load = BowingMemberLoad(
                bow,
                m.nodes,
                m.section_revision,
                _portion(dead[key], interval, span.length_m),
                _portion(live[key], interval, span.length_m),
            )
            members[eid] = replace(m, element=FiberBowingAdapter(bow, member_load=load))
    return tuple(members.values()), fixed, reference


@dataclass(frozen=True, slots=True)
class StoryCut:
    """Signed upper-end demand across the cut and its free-body defect."""

    elevation_m: float
    crossing_elements: tuple[str, ...]
    demand_N: tuple
    transmitted_N: tuple
    demand_moment_Nm: tuple
    transmitted_moment_Nm: tuple
    force_error_N: tuple
    moment_error_Nm: tuple


@dataclass(frozen=True, slots=True)
class FrameBalance:
    snapshot: MemberSnapshot
    factors: tuple[tuple[str, float], ...]
    cuts: tuple[StoryCut, ...]
    applied_N: tuple
    applied_moment_Nm: tuple
    force_error_N: tuple
    moment_error_Nm: tuple


def _wrench(position, force, moment=(0.0, 0.0, 0.0)):
    return np.r_[force, np.cross(position, force) + moment]


def _line_wrench(binding, state, poses, factor):
    """Integrate on the accepted Bowing centerline using its existing shape operators."""
    beam = binding.element
    i, j = (poses[n] for n in binding.nodes)
    load = binding.at(factor)
    chart = _LoadChart(beam, i, j, load)
    axes, _, _ = corotating_kinematics(beam.frame, i, j)
    coordinates = np.r_[chart.basic, state.internal_coordinates]
    a, b = np.asarray(load.start_N_m), np.asarray(load.end_N_m)
    # Use a separate ten-point rule for the physical moment of the applied load.
    x, w = leggauss(10)
    moment = np.zeros(3)
    for t, weight in zip((x + 1) / 2, w / 2, strict=True):
        base, linear, gram = chart.local_operators(t)
        relative = base + linear @ coordinates
        relative[0] += 0.5 * coordinates @ gram @ coordinates
        position = i.position_m + axes.T @ relative
        moment += weight * np.cross(position, (1 - t) * a + t * b)
    return beam.frame.length_m * np.r_[(a + b) / 2, moment]


def _sum(rows):
    values = tuple(rows)
    if not values:
        return np.zeros(6)
    result = np.array([fsum(c) for c in zip(*values, strict=True)])
    if result.shape != (6,) or not np.isfinite(result).all():
        raise ArithmeticError("invalid frame wrench")
    return result


def _vec(a):
    return tuple(map(float, a))


def _audit(run, snapshot, elevations):
    session = run.session
    state = session._actual.state
    model = session._model
    poses = dict(zip(model.dofs.node_ids, state.poses, strict=True))
    z = {k: v.reference_position_m[2] for k, v in poses.items()}
    position = {k: v.position_m for k, v in poses.items()}
    load = snapshot.factor * session._reference
    if session._fixed is not None:
        load = load + session._fixed
    external = [
        (z[k], _wrench(position[k], load[rows[:3]]))
        for k, rows in zip(model.dofs.node_ids, model._spatial_rows, strict=True)
    ]
    segments = [e for m in snapshot.members for e in m.segments]
    for e in segments:
        if e.basis == "NET":
            binding = model._history_elements[e.element_id].member_load
            internal = state.material_history.elements[e.element_id]
            external.append((z[e.i.node], _line_wrench(binding, internal, poses, snapshot.factor)))
    applied = _sum(row for _, row in external)
    for r in snapshot.reactions:
        values = np.zeros(6)
        values[Dof[r.dof]] = r.value
        external.append((z[r.node], _wrench(position[r.node], values[:3], values[3:])))
    total = _sum(row for _, row in external)
    cuts = []
    for h in elevations:
        upper = _sum(row for height, row in external if height >= h)
        crossing = {}
        for e in segments:
            i, j = z[e.i.node] >= h, z[e.j.node] >= h
            if i != j:
                end = e.i if i else e.j
                crossing[e.element_id] = _wrench(
                    position[end.node], end.global_force_N, end.global_moment_Nm
                )
        transmitted = _sum(crossing.values())
        defect = upper - transmitted
        cuts.append(
            StoryCut(
                h,
                tuple(crossing),
                _vec(upper[:3]),
                _vec(transmitted[:3]),
                _vec(upper[3:]),
                _vec(transmitted[3:]),
                _vec(defect[:3]),
                _vec(defect[3:]),
            )
        )
    return tuple(cuts), applied, total


@dataclass(frozen=True, slots=True, init=False)
class StoryRun:
    """Floor-level loads, explicit global elevations and one accepted ambient session.

    A loaded member or rigid arm may not straddle a cut. This keeps each line
    resultant and both constraint actions on the same side of every free body.
    """

    run: AmbientMemberRun
    terms: tuple[LoadTerm, ...]
    elevations_m: tuple[float, ...]

    def __init__(
        self,
        mesh,
        specifications,
        supports,
        terms,
        elevations_m,
        *,
        run_id,
        force_scale_N,
        length_scale_m,
        strain_scale,
        links=(),
    ):
        if type(mesh) is not AmbientMesh:
            raise TypeError("AmbientMesh required")
        terms, links = tuple(terms), tuple(links)
        if not terms or any(type(t) is not LoadTerm for t in terms):
            raise ValueError("explicit load terms required")
        if len({t.pattern.name for t in terms}) != len(terms):
            raise ValueError("duplicate pattern")
        heights = tuple(exact_real(h, "elevation_m") for h in elevations_m)
        z = {n.key: n.reference_position_m[2] for n in mesh.geometry.nodes}
        if (
            not heights
            or heights != tuple(sorted(set(heights)))
            or any(h not in z.values() or h <= min(z.values()) for h in heights)
        ):
            raise ValueError("strictly increasing registered elevations above base required")
        members, fixed, reference = _prepare(
            mesh, specifications, terms, force_scale_N, strain_scale
        )
        for h in heights:

            def crosses(a, b, level=h):
                return (z[a] >= level) != (z[b] >= level)

            if any(crosses(link.master, link.slave) for link in links):
                raise ValueError("rigid arm crosses a story cut")
            crossing = [m for m in members if crosses(*m.nodes)]
            if not crossing or any(type(m.element) is FiberBowingAdapter for m in crossing):
                raise ValueError("each cut must cross members without line loads")
        run = AmbientMemberRun(
            mesh,
            members,
            supports,
            reference,
            run_id=run_id,
            force_scale_N=force_scale_N,
            length_scale_m=length_scale_m,
            fixed_loads=fixed,
            links=links,
        )
        object.__setattr__(self, "run", run)
        object.__setattr__(self, "terms", terms)
        object.__setattr__(self, "elevations_m", heights)

    @property
    def session(self):
        """The original solver session, also usable with CommonAmbientRecorder."""
        return self.run.session

    def capture(self, point):
        with self.session._lock:
            snapshot = self.run.capture(point)
            cuts, applied, total = _audit(self.run, snapshot, self.elevations_m)
            factors = tuple(
                (t.pattern.name, t.fixed + point.factor * t.proportional) for t in self.terms
            )
            return FrameBalance(
                snapshot,
                factors,
                cuts,
                _vec(applied[:3]),
                _vec(applied[3:]),
                _vec(total[:3]),
                _vec(total[3:]),
            )
