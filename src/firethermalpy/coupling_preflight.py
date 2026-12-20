"""FD78 INT-01 input-only harness; actual coupled execution remains LOCKED."""
from dataclasses import dataclass
from hashlib import sha256
import io
from pathlib import Path

import numpy as np
from fireexchange import MemberField as SharedMemberField, MemberFrame
from fireexchange.canonical import ContractError, canonical_bytes, canonical_sha256
from fireexchange.exposure import FireExposure

from .cache_identity import LOCAL, local_record, prepare_identity
from .member_exchange import MemberField, mesh_digest
from .section.mesh import ThermalMesh
from .section.boundary import RobinRadiation

FA_COMMIT = "f8099635fb150d69a1347ef076329cbd8138db0a"
FA_VERSION = "0.1.0.dev1"
FE_COMMIT = "25045f5de1a0654b9bb0944dd1ba7507f0bc6a26"
FA_SOURCE = "6cac5dec1e7cb2719549796ea22b1a77990b8b1c2f9057c87b9dd23516d860b5"
WINDOWS_BUILD = "0655093ab0fa5d381bee6724d3d0146c57013c2caa6c69e95e2d277de95ee1ff"
PLAN = "firethermalpy.int01-plan/0.1"
FA_60S_TRANSPORT = "a6f9b96cb0bd2aafa7bbffa5e95e9c9bb90d33a77dc27e08934cd484e7c4212c"
FA_60S_CONTENT = "2f074b76eedb0d32a2b884c40e95e0e406bd1c76093f098fc61673d1db0dad30"
LAYOUT_ORACLE = "f79135835068d3315897174d6bceb50e9e9ec7bf14d6a03732e9bb67f2b2a8d6"


def require(condition, message):
    if not condition:
        raise ContractError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def _mesh(request):
    m = request["mesh"]
    return ThermalMesh(m["coordinates"].array(), m["connectivity"].array(),
                       m["material_ids"].array(), m["edge_nodes"].array())


def _frame():
    return MemberFrame([0.,0.,0.], np.eye(3), np.eye(2), [0.,0.])


def mapping_record(request):
    """Compute expected geometry layout to compare with a separately pinned mapping.

    This computation is not owner authentication. The K0 layout must be provided
    independently and checked against this exact record before any solver call.
    """
    mesh = _mesh(request)
    ids = list(range(mesh.n_elem))
    material_ids = list(map(int, mesh.tri_material_id))
    return {"member_id": request["binding"]["member_id"],
            "section_id": request["section"]["section_id"], "length_m": 3.,
            "station_ids": [request["binding"]["station_id"]], "station_s_m": [1.5],
            "mode": "uniform", "frame": _frame().metadata(),
            "mesh_sha256": mesh_digest(mesh), "fiber_id": ids, "source_element_id": ids,
            "material_id": material_ids, "material_role": ["steel"]*len(ids),
            "material_keys": [[i, "steel"] for i in sorted(set(material_ids))],
            "area_m2": mesh.tri_area_m2.tolist(),
            "centroid_yz_m": _frame().section(
                mesh.node_loc_xy_m[mesh.tri_nodes].mean(axis=1)).tolist(),
            "start_s_m": 0., "end_s_m": 3., "excluded_area_m2": 0.}


@dataclass(frozen=True, slots=True)
class PreparedINT01:
    """Immutable input receipt, not a run permit."""
    status: str
    evidence_class: str
    plan_bytes: bytes
    plan_sha256: str
    identity_key: str


def prepare_int01(request, verified, *, transport, transport_sha256,
                  expected_mapping, mapping_sha256, expected_build_sha256,
                  fixture_only):
    """Validate exact input bytes and prepare a locked receipt, never a solver."""
    require(type(fixture_only) is bool, "explicit fixture/observed scope required")
    result = prepare_identity(request, verified)
    require(result.status == "CACHE_MISS", "identity preflight: " + result.reason)
    require(type(transport) is bytes and digest(transport) == transport_sha256,
            "exposure transport digest mismatch")
    exposure = FireExposure.from_json(transport)
    require(exposure == request["exposure"] and exposure.to_json() == transport,
            "exposure transport/identity mismatch")
    require(exposure.time_origin_s == 0. and exposure.time_end_s == 60.
            and exposure.terminal_policy == "closed", "INT01 closed 60 s support required")
    producer = request["producer"]
    require(producer["build_sha256"] == expected_build_sha256
            and digest(request["producer_raw"]) == expected_build_sha256,
            "producer build pin mismatch")
    if not fixture_only:
        require(producer["commit"] == FA_COMMIT and producer["version"] == FA_VERSION
                and exposure.source_sha256 == FA_SOURCE
                and expected_build_sha256 == WINDOWS_BUILD
                and transport_sha256 == FA_60S_TRANSPORT
                and exposure.content_sha256 == FA_60S_CONTENT,
                "unrecognized observed FA01 Windows/source pins")
    time, binding = request["time"], request["binding"]
    require(time["output_times_s"] == [0.,30.,60.] and time["max_dt_s"] == 10.
            and time["step_times_s"] == [0.,10.,20.,30.,40.,50.,60.],
            "INT01 time grid mismatch")
    require(bool(np.all(request["initial_temperature"].array() == 20.)),
            "INT01 initial temperature mismatch")
    require(binding["member_axis"] == [1.,0.,0.]
            and binding["local_u_global"] == [0.,1.,0.]
            and binding["local_v_global"] == [0.,0.,1.]
            and binding["member_length_m"] == 3. and binding["station_m"] == 1.5,
            "INT01 planar frame/member/station mismatch")
    mesh = _mesh(request)
    require(mesh.n_node > 8 and mesh.n_elem > 8, "INT01 refined SHS required")
    require(np.isfinite(mesh.tri_area_m2).all()
            and np.isfinite(mesh.tri_conduction_geometry).all(), "invalid numerical mesh")
    require(np.array_equal(mesh.node_loc_xy_m.min(axis=0), [-.05,-.05])
            and np.array_equal(mesh.node_loc_xy_m.max(axis=0), [.05,.05]),
            "INT01 100 mm exterior required")
    local = local_record(request)
    inner = [face for face in local["boundary"] if face["state"] == "disabled"]
    interior_nodes = sorted({i for face in inner for i in face["node_pair"]})
    inner_xy = mesh.node_loc_xy_m[interior_nodes]
    require(np.array_equal(inner_xy.min(axis=0), [-.04,-.04])
            and np.array_equal(inner_xy.max(axis=0), [.04,.04]),
            "INT01 80 mm interior required")
    actual_mapping = mapping_record(request)
    require(canonical_sha256(PLAN, expected_mapping) == mapping_sha256
            and canonical_bytes(PLAN, expected_mapping) == canonical_bytes(PLAN, actual_mapping),
            "K0 layout/mapping pin mismatch")
    if not fixture_only:
        require(mapping_sha256 == LAYOUT_ORACLE, "unregistered INT01 K0 layout")
    faces = local["boundary"]
    coefficients = [{"edge_id": face["edge_id"], "node_pair": face["node_pair"],
                     "normal": face["normal"], "state": face["state"],
                     "h_conv_W_m2K": face["h_conv_W_m2K"] if face["state"] == "B1" else 0.,
                     "emissivity": face["emissivity"] if face["state"] == "B1" else 0.}
                    for face in faces]
    plan = {"scope": "FIXTURE_ONLY" if fixture_only else "OBSERVED_INPUT_ONLY",
            "gate": "LOCKED", "reuse": False, "identity_key": result.cache_key,
            "local_sha256": result.local_sha256,
            "binding_receipt_sha256": result.binding_receipt_sha256,
            "producer": producer, "dependency_commit": FE_COMMIT,
            "exposure_sha256": exposure.content_sha256,
            "transport_sha256": transport_sha256,
            "source_sha256": exposure.source_sha256,
            "mapping_sha256": mapping_sha256, "mapping": actual_mapping,
            "time": time, "solver": local["solver"], "coefficients": coefficients,
            "temperature_evaluator": "fireactionpy.evaluate_iso834_C",
            "actual_solver_calls": 0}
    raw = canonical_bytes(PLAN, plan)
    return PreparedINT01("LOCKED", plan["scope"], raw, digest(raw), result.cache_key)


def fixture_boundary(request, prepared, verified, *, evaluator, **pins):
    """Construct and inspect actual Robin arrays for a synthetic fixture only.

    Evaluator is a development callable, not authenticated production FA-01.
    The actual installed evaluator is an execution-time gate obligation.
    """
    require(type(prepared) is PreparedINT01 and prepared.evidence_class == "FIXTURE_ONLY",
            "fixture-only Robin assembly")
    current = prepare_int01(request, verified, fixture_only=True, **pins)
    require(current == prepared, "stale preflight receipt")
    exposure = request["exposure"]
    faces = local_record(request)["boundary"]
    h_conv = np.array([f["h_conv_W_m2K"] if f["state"] == "B1" else 0. for f in faces])
    eps = np.array([f["emissivity"] if f["state"] == "B1" else 0. for f in faces])

    def temperature(time_s):
        exposure.validate_point_time(time_s)
        value = evaluator(exposure, time_s)
        require(type(value) is float and np.isfinite(value) and value >= -273.15,
                "invalid fixture temperature evaluation")
        return value

    return RobinRadiation(gas_temperature_C=temperature,
                          radiation_temperature_C=temperature,
                          h_conv_W_m2K=h_conv, emissivity=eps)


def fixture_member_handoff(request, prepared, verified, *, transport, transport_sha256,
                           expected_mapping, mapping_sha256, expected_build_sha256,
                           source_path, source_sha256, output):
    """Check a synthetic saved field and write a member bundle; no heat/K0 solve.

    Original source hash is a separately supplied pin. Do not infer it from
    an untrusted input file. Exact edge array is mandatory for INT01.
    """
    require(type(prepared) is PreparedINT01 and prepared.evidence_class == "FIXTURE_ONLY",
            "fixture-only member handoff")
    current = prepare_int01(request, verified, transport=transport,
                            transport_sha256=transport_sha256, expected_mapping=expected_mapping,
                            mapping_sha256=mapping_sha256,
                            expected_build_sha256=expected_build_sha256, fixture_only=True)
    require(current == prepared, "stale preflight receipt")
    mesh = _mesh(request)
    raw = Path(source_path).read_bytes()
    require(digest(raw) == source_sha256, "original source SHA256 mismatch")
    times = np.asarray(request["time"]["output_times_s"], dtype="<f8")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        required = {"nodes_m", "triangles", "material_id", "boundary_edges",
                    "time_s", "temperature_C"}
        require(set(z.files) == required and len(z.files) == len(required),
                "exact INT01 original source fields required")
        for name, expected in (("nodes_m", mesh.node_loc_xy_m),
                               ("triangles", mesh.tri_nodes),
                               ("material_id", mesh.tri_material_id),
                               ("boundary_edges", mesh.boundary_edge_nodes), ("time_s", times)):
            value = z[name]
            require(value.dtype.str == expected.dtype.str and value.shape == expected.shape
                    and value.tobytes() == expected.tobytes(), "original array mismatch: "+name)
        temperature = z["temperature_C"]
        require(temperature.dtype.str == "<f8"
                and temperature.shape == (len(times),mesh.n_node)
                and np.isfinite(temperature).all() and (temperature >= -273.15).all()
                and np.array_equal(temperature[0], request["initial_temperature"].array()),
                "original nodal temperature mismatch")
        # Keep the raw snapshot for the existing adapter's own byte verification.
    output = Path(output)
    require(not output.exists(), "output directory already exists")
    output.mkdir(parents=True)
    original = output / "thermal_field.npz"
    original.write_bytes(raw)
    binding = request["binding"]
    member = MemberField.from_saved_fields(
        member_id=binding["member_id"], section_id=request["section"]["section_id"],
        length_m=3., frame=_frame(), mode="uniform",
        stations=[(binding["station_id"],1.5,mesh,times,original,source_sha256)],
        role_by_material={i:"steel" for i in request["materials"]})
    member.write(output / "member")
    stored = SharedMemberField.read(output / "member")
    for name in ("fiber_id","source_element_id","area_m2","centroid_yz_m",
                 "material_id","material_role"):
        require(np.array_equal(stored.arrays[name], expected_mapping[name]),
                "member layout mismatch: "+name)
    require(stored.source_sha256 == (source_sha256,), "member original source mismatch")
    require(np.array_equal(stored.arrays["temperature_C"][0],
                           temperature[:,mesh.tri_nodes].mean(axis=2)),
            "nodal-to-fiber temperature mismatch")
    manifest_sha = digest((output/"member/manifest.json").read_bytes())
    npz_sha = digest((output/"member/arrays.npz").read_bytes())
    field_ref = {k: expected_mapping[k] for k in (
        "member_id", "section_id", "length_m", "frame", "station_ids", "mesh_sha256",
        "start_s_m", "end_s_m", "material_keys")}
    field_ref.update(directory="member", manifest_sha256=manifest_sha, npz_sha256=npz_sha,
                     source_sha256=[source_sha256],
                     source_element_ids=expected_mapping["source_element_id"])
    keys = expected_mapping["material_keys"]
    k0_layout = {"source_fiber_id": expected_mapping["fiber_id"],
                 "centroid_loc_yz_m": expected_mapping["centroid_yz_m"],
                 "area_m2": expected_mapping["area_m2"],
                 "material_index": [keys.index([i, r]) for i, r in zip(
                     expected_mapping["material_id"], expected_mapping["material_role"],
                     strict=True)]}
    return {"status": "FIXTURE_HANDOFF_ONLY", "actual_solver_calls": 0,
            "field_ref": field_ref, "k0_layout": k0_layout,
            "plan_sha256": prepared.plan_sha256, "original_sha256": source_sha256,
            "manifest_sha256": manifest_sha, "npz_sha256": npz_sha,
            "mapping": expected_mapping, "source_sha256": [source_sha256],
            "structural_source_bytes_verified": False}


def execute_int01(*args, **kwargs):
    """A distinct approved execution entrypoint is required after prerequisite merges."""
    raise ContractError("INT-01 actual analysis LOCKED; no execution authority")
