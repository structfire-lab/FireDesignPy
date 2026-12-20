"""Exact-predicate, bounded conforming square hollow section development geometry."""
from collections import defaultdict
from fractions import Fraction
import math

from fireexchange.canonical import ContractError


def require(ok, message):
    if not ok:
        raise ContractError(message)


def cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def bounds(a, b):
    return min(a[0], b[0]), max(a[0], b[0]), min(a[1], b[1]), max(a[1], b[1])


def overlap(a, b):
    return a[0] <= b[1] and b[0] <= a[1] and a[2] <= b[3] and b[2] <= a[3]


def on(a, b, c):
    return cross(a, b, c) == 0 and overlap(bounds(a, b), bounds(c, c))


def check_segments(points, keys):
    segments = [(a, b, bounds(points[a], points[b])) for a, b in keys]
    for i, (a, b, box) in enumerate(segments):
        p, q = points[a], points[b]
        for c, d, other in segments[i+1:]:
            if not overlap(box, other):
                continue
            u, v = points[c], points[d]
            common = {a, b} & {c, d}
            if common:
                # A shared vertex is legal; overlapping collinear rays are not.
                k = next(iter(common))
                i1 = b if a == k else a
                i2 = d if c == k else c
                require(not on(points[k], points[i1], points[i2])
                        and not on(points[k], points[i2], points[i1]),
                        "overlapping collinear edges")
            else:
                x, y = cross(p, q, u), cross(p, q, v)
                z, w = cross(u, v, p), cross(u, v, q)
                hit = (x*y < 0 and z*w < 0 or on(p, q, u) or on(p, q, v)
                       or on(u, v, p) or on(u, v, q))
                require(not hit, "crossing edge or T-junction")


def ring_boundary(xy, triangles, declared_edges):
    """Return per-declared-edge (exterior, normal, geometric side) from incidence.

    The limit is a development resource bound, not a physical geometry tolerance.
    All geometry predicates use exact rational values of the input binary64.
    The declared pair order is retained; normal is from the incident CCW TRI3.
    """
    n, m = len(xy), len(triangles)
    require(8 <= n <= 1024 and 8 <= m <= 1024, "SHS development mesh size")
    require(len(declared_edges) <= 3*m, "SHS boundary size exceeds incidence bound")
    numeric = [tuple(float(v) for v in p) for p in xy]
    points = [tuple(Fraction(v) for v in p) for p in numeric]
    require(len(set(points)) == n, "duplicate coordinates")
    tri = [tuple(map(int, t)) for t in triangles]
    require(all(0 <= k < n for t in tri for k in t), "node index outside mesh")
    require(set(k for t in tri for k in t) == set(range(n)), "orphan node")
    require(len({frozenset(t) for t in tri}) == m, "duplicate TRI3")
    incidence = defaultdict(list)
    area2 = Fraction(0)
    for j, (a, b, c) in enumerate(tri):
        signed = cross(points[a], points[b], points[c])
        numeric_signed = cross(numeric[a], numeric[b], numeric[c])
        require(signed > 0 and math.isfinite(numeric_signed) and numeric_signed > 0,
                "positive finite TRI3 required")
        area2 += signed
        for edge in ((a,b),(b,c),(c,a)):
            incidence[tuple(sorted(edge))].append((*edge,j))
    adjacent = defaultdict(set)
    single = {}
    for key, uses in incidence.items():
        require(len(uses) <= 2, "nonmanifold edge")
        if len(uses) == 1:
            single[key] = uses[0][:2]
        else:
            a,b,i = uses[0]
            c,d,j = uses[1]
            require((a,b) == (d,c), "inconsistent incident direction")
            adjacent[i].add(j)
            adjacent[j].add(i)
    seen, todo = set(), [0]
    while todo:
        j = todo.pop()
        if j not in seen:
            seen.add(j)
            todo.extend(adjacent[j] - seen)
    require(len(seen) == m, "disconnected TRI3")
    check_segments(points, list(incidence))
    successor = {}
    predecessor = set()
    for a,b in single.values():
        require(a not in successor and b not in predecessor, "branched boundary")
        successor[a] = b
        predecessor.add(b)
    require(set(successor) == predecessor, "open boundary")
    unused, loops = set(successor), []
    while unused:
        a = start = min(unused)
        loop = []
        while a in unused:
            unused.remove(a)
            loop.append(a)
            a = successor[a]
        require(a == start and len(loop) >= 4, "invalid boundary cycle")
        loops.append(loop)
    require(len(loops) == 2, "exactly exterior and cavity loops required")
    records = []
    for loop in loops:
        pp = [points[i] for i in loop]
        x0,x1 = min(p[0] for p in pp), max(p[0] for p in pp)
        y0,y1 = min(p[1] for p in pp), max(p[1] for p in pp)
        require(x1-x0 == y1-y0 and x1 > x0, "square loop required")
        sides = {}
        signed = Fraction(0)
        for a,b in zip(loop, loop[1:]+loop[:1]):
            p,q = points[a], points[b]
            signed += p[0]*q[1]-p[1]*q[0]
            dx,dy = q[0]-p[0], q[1]-p[1]
            require((dx == 0) != (dy == 0), "non-axis-aligned boundary")
            axis = 0 if dx == 0 else 1
            lo,hi = (x0,x1) if axis == 0 else (y0,y1)
            require(p[axis] in (lo,hi), "boundary not on square side")
            normal = (float(dy > 0)-float(dy < 0),
                      float(dx < 0)-float(dx > 0))
            sides[tuple(sorted((a,b)))] = (normal, (axis, p[axis] == hi))
        require(abs(signed) == 2*(x1-x0)**2, "incomplete square loop")
        records.append((signed, (x0,x1,y0,y1), sides))
    outer, inner = sorted(records, key=lambda v: v[0], reverse=True)
    require(outer[0] > 0 > inner[0], "wrong exterior/cavity loop direction")
    a,b,c,d = outer[1]
    e,f,g,h = inner[1]
    require(e-a == b-f == g-c == d-h and e>a and f>e and h>g,
            "concentric uniform wall required")
    require(area2 == outer[0]+inner[0], "ring area coverage mismatch")
    pairs = [tuple(sorted(map(int, row))) for row in declared_edges]
    require(len(pairs) == len(set(pairs)) and set(pairs) == set(single),
            "incomplete or duplicate single-incident boundary")
    result = []
    for pair in pairs:
        exterior = pair in outer[2]
        normal, side = (outer if exterior else inner)[2][pair]
        result.append((exterior, normal, (exterior, *side)))
    return result
