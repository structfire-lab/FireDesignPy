"""Review-only square tube inputs and explicit, offline thermal analysis.

No file paths or dispatch directives are read from the proposed model. The reviewer
provides a separately pinned record, including all physical tables and run settings.
"""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from firethermalpy import TabulatedFire
from firethermalpy.materials.input_tables import property_table, series_bytes
from firethermalpy.section import RobinRadiation, ThermalMesh, ThermalSolver

from ..results.review_input import basis_ok, canonical, compare_record, parse_draft

_NAMES = ("steel", "concrete", "coating", "interface")


def _keys(obj, *keys):
    if type(obj) is not dict or set(obj) != set(keys):
        raise ValueError(f"expected exactly {keys}")


def _number(n, low, high):
    if type(n) not in (int, float) or not low <= n <= high:
        raise ValueError(f"expected number in [{low}, {high}]")
    return n


def _integer(n, low, high):
    if type(n) is not int:
        raise ValueError("expected integer")
    return _number(n, low, high)


def _validate(model):
    _keys(
        model,
        "schema_id",
        "intent",
        "units",
        "section",
        "local_basis",
        "exposed_faces",
        "thermal",
        "outputs",
    )
    if (
        model["schema_id"] != "sfrm-review-draft/0.1"
        or model["intent"] != "review_only"
        or model["units"] != ["m", "s", "degC", "W/(m K)", "kg/m3", "J/(kg K)"]
        or model["exposed_faces"] != ["+y", "-y", "+z", "-z"]
        or model["outputs"] != ["steel_face_degC", "steel_corner_degC"]
    ):
        raise ValueError("expected SI four-sided SFRM review profile")
    basis = model["local_basis"]
    if (
        type(basis) is not list
        or len(basis) != 3
        or any(type(row) is not list or len(row) != 3 for row in basis)
        or any(type(n) not in (int, float) or abs(n) > 1 for row in basis for n in row)
        or not basis_ok(basis)
    ):
        raise ValueError("invalid local basis")
    s = model["section"]
    _keys(s, "shape", "side_m", "wall_m", "coating_m", "core")
    if s["shape"] != "square_tube" or s["core"] not in ("empty", "concrete"):
        raise ValueError("unsupported section")
    if 2 * _number(s["wall_m"], 0.001, 0.1) >= _number(s["side_m"], 0.05, 2):
        raise ValueError("closed bore")
    _number(s["coating_m"], 0.001, 0.1)
    t = model["thermal"]
    _keys(
        t,
        "initial_degC",
        "duration_s",
        "step_s",
        "gas_series_sha256",
        "coating_table_sha256",
        "range_policy",
    )
    _number(t["initial_degC"], 0, 60)
    if (
        _integer(t["duration_s"], 1, 86400) % _integer(t["step_s"], 1, 60)
        or t["range_policy"] != "stop_outside_table"
    ):
        raise ValueError("invalid time grid or range policy")


def _mesh(s, env):
    """Quarter in local y,z. Expose outer edges only. Symmetry and empty bore are adiabatic."""
    filled = s["core"] == "concrete"
    half = s["side_m"] * 500
    wall = s["wall_m"] * 1000
    depth = s["coating_m"] * 1000
    gap = _number(env["interface_m"], 0, 0.005) * 1000
    if filled != (gap > 0) or half - wall <= gap:
        raise ValueError("interface must fit inside a filled section")
    # Construct in mm to preserve historical knot locations, then convert to SI.
    edge = half - wall - gap
    split = min(half * 0.75, edge * 0.9)
    axis = np.r_[np.linspace(0, split, 13), np.linspace(split, edge, 5)[1:]]
    if filled:
        axis = np.r_[axis, half - wall]
    layers = _integer(env["coating_layers"], 1, 40)
    axis = np.r_[
        axis,
        np.linspace(half - wall, half, 4)[1:],
        np.linspace(half, half + depth, layers + 1)[1:],
    ]
    nodes = {}
    xy = []
    cells = []
    materials = []
    heated = []

    def node(i, j):
        if (i, j) not in nodes:
            nodes[i, j] = len(xy)
            xy.append((axis[i] / 1000, axis[j] / 1000))
        return nodes[i, j]

    n = len(axis) - 1
    for i in range(n):
        for j in range(n):
            r = max(axis[i + 1], axis[j + 1])
            if not filled and r <= half - wall:
                continue
            k = 1 if r <= edge else 3 if r <= half - wall else 0 if r <= half else 2
            a, b, c, d = node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)
            cells.extend([(a, b, c), (a, c, d)])
            materials.extend([k, k])
            if i == n - 1:
                heated.append([b, c])
            if j == n - 1:
                heated.append([c, d])
    mesh = ThermalMesh(
        np.array(xy), np.array(cells), np.array(materials), np.array(heated)
    )
    h = n - layers
    return mesh, (nodes[0, h], nodes[h, 0], nodes[h, h])


@dataclass(frozen=True)
class TubeReview:
    """Disposable preview. The explicit analysis function always rebuilds from source bytes."""

    model: dict
    reference: dict
    mesh: ThermalMesh
    probes: tuple[int, int, int]
    properties: dict
    gas: np.ndarray


def review_tube(
    draft: bytes, *, reference: bytes, pin: str, files: dict[str, bytes]
) -> TubeReview:
    """Verify the draft, independent record and named byte buffers without solving."""
    model = parse_draft(draft)
    _validate(model)
    if type(reference) is not bytes or sha256(reference).hexdigest() != pin:
        raise ValueError("SOURCE_REQUIRED")
    record = parse_draft(reference)
    _keys(record, "draft", "sha256", "environment", "basis")
    if record["basis"] not in ("synthetic", "nominal"):
        raise ValueError("unknown source basis")
    ref = canonical(record["draft"])
    if compare_record(model, ref, sha256(ref).hexdigest()):
        raise ValueError("RECORD_MISMATCH")
    env = record["environment"]
    _keys(env, "h_W_m2K", "emissivity", "interface_m", "coating_layers")
    _number(env["h_W_m2K"], 0, 1000)
    _number(env["emissivity"], 0, 1)
    mesh, probes = _mesh(model["section"], env)
    t = model["thermal"]
    dig = record["sha256"]
    materials = {int(k): _NAMES[int(k)] for k in np.unique(mesh.m)}
    for mapping in (dig, files):
        _keys(mapping, "gas", *materials.values())
    if (
        dig["gas"] != t["gas_series_sha256"]
        or dig["coating"] != t["coating_table_sha256"]
    ):
        raise ValueError("inconsistent draft file digests")
    gas = series_bytes(files["gas"], dig["gas"], ("second", "degC"))
    if (
        gas[0, 0] != 0
        or gas[0, -1] != t["duration_s"]
        or gas[1].min() < 0
        or gas[1].max() > 1600
    ):
        raise ValueError("invalid furnace range or timeline")
    props = {
        k: property_table(
            files[name],
            dig[name],
            lower_C=min(t["initial_degC"], gas[1].min()),
            upper_C=max(t["initial_degC"], gas[1].max()),
        )
        for k, name in materials.items()
    }
    return TubeReview(model, record, mesh, probes, props, gas)


@dataclass(frozen=True)
class TubeField:
    """Detached nodal temperatures in the pinned quarter mesh's node order."""

    second: int
    pin: str
    nodal_f64le: bytes

    @property
    def temperatures_C(self):
        return np.frombuffer(self.nodal_f64le, dtype="<f8")


def _advance(case):
    env = case.reference["environment"]
    t = case.model["thermal"]

    furnace = TabulatedFire(*case.gas)
    boundary = RobinRadiation(furnace, furnace, env["h_W_m2K"], env["emissivity"])
    solver = ThermalSolver(case.mesh, case.properties, boundary)
    u = np.full(case.mesh.n_node, float(t["initial_degC"]))
    step = t["step_s"]
    for sec in range(0, t["duration_s"] + 1, step):
        if sec:
            u, _info = solver.advance(u, float(step), float(sec))
        yield sec, u


def tube_fields(draft: bytes, *, reference: bytes, pin: str, files: dict[str, bytes]):
    """Run locally and yield initial and completed fields without trial states."""
    case = review_tube(draft, reference=reference, pin=pin, files=files)
    for sec, u in _advance(case):
        yield TubeField(sec, pin, np.asarray(u, dtype="<f8").tobytes())


def tube_history(draft: bytes, *, reference: bytes, pin: str, files: dict[str, bytes]):
    """Explicit local research call. Yield (seconds, face +z, face +y, corner) in degC.

    Only completed increments are returned. Errors propagate without recovery.
    """
    case = review_tube(draft, reference=reference, pin=pin, files=files)
    for sec, u in _advance(case):
        yield (sec, *(float(u[i]) for i in case.probes))
