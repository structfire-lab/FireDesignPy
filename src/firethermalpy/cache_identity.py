"""FD#75 TC-01: identity-only synthetic development candidate.

No solver, artifact lookup, execution authority or production eligibility is provided.
The shared FE-02 codec is the only new canonical encoder.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, replace
import hashlib
import math
import os
from pathlib import Path
import platform
import re
import sys

import numpy as np
import scipy
from fireexchange.canonical import ContractError, canonical_bytes, canonical_sha256
from fireexchange.exposure import FireExposure

from .thermal_properties import ThermalPropertyTable
from .section.material_table import MaterialTable
from .section import solver as solver_module
from .shs_geometry import ring_boundary

LOCAL = "firethermalpy.local-input/0.2"
KEY = "firethermalpy.cache-identity/0.2"
BINDING = "firethermalpy.binding-receipt/0.2"
BOUNDARY = "firethermalpy.local-boundary/0.2"
SECTION = "firethermalpy.section-revision/0.1"
SOURCE = "firethermalpy.source-manifest/0.1"
RUNTIME = "firethermalpy.runtime/0.2"
BUILD = "firethermalpy.build/0.2"
RUN_RECEIPT = "firethermalpy.synthetic-run-receipt/0.2"
PROJECTION = "firethermalpy.synthetic-projection/0.2"
SCOPE = "SYNTHETIC_TC01_ONLY"


def _require(condition, message):
    if not condition:
        raise ContractError(message)


def _text(value):
    _require(type(value) is str and bool(value.strip()) and "\x00" not in value,
             "explicit nonempty text required")
    return value


def _sha(value):
    _require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
             "explicit lowercase SHA-256 required")
    return value


def _raw(value, expected):
    _require(type(value) is bytes and hashlib.sha256(value).hexdigest() == _sha(expected),
             "raw/payload SHA-256 mismatch")
    return expected


def _fields(record, names):
    _require(type(record) is dict and set(record) == set(names.split()),
             "missing or unknown fields: " + names)
    return record


def _float(value):
    _require(type(value) is float and math.isfinite(value), "finite binary64 required")
    return value


@dataclass(frozen=True, slots=True)
class ArraySnapshot:
    dtype: str
    shape: tuple[int, ...]
    payload: bytes
    payload_sha256: str

    def __post_init__(self):
        _require(type(self.dtype) is str and self.dtype in ("<f8", "<i8"),
                 "unsupported dtype/byte order")
        _require(type(self.payload) is bytes, "owned immutable bytes required")
        _require(type(self.shape) is tuple and all(type(n) is int and n > 0
                 for n in self.shape), "invalid shape")
        _require(len(self.payload) == math.prod(self.shape) * 8, "payload size mismatch")
        _raw(self.payload, self.payload_sha256)
        if self.dtype == "<f8":
            _require(bool(np.isfinite(self.array()).all()), "nonfinite payload")

    @classmethod
    def capture(cls, array, dtype, shape):
        _require(type(array) is np.ndarray and array.dtype.str == dtype
                 and array.shape == shape and array.flags.c_contiguous,
                 "exact ndarray dtype/shape/C order required")
        payload = array.tobytes(order="C")
        return cls(dtype, shape, payload, hashlib.sha256(payload).hexdigest())

    def array(self):
        return np.frombuffer(self.payload, dtype=self.dtype).reshape(self.shape)

    def record(self):
        return {"dtype": self.dtype, "shape": self.shape, "order": "C",
                "payload_sha256": self.payload_sha256}


@dataclass(frozen=True, slots=True)
class IdentityResult:
    status: str
    reason: str
    object_ids: tuple[str, ...] = ()
    cache_key: str | None = None
    local_sha256: str | None = None
    binding_receipt_sha256: str | None = None
    canonical_payload: bytes | None = None


def source_manifest():
    """Exact installed Python source bytes; no source checkout or solver execution."""
    root = Path(__file__).resolve().parent
    paths = sorted(root.rglob("*.py"))
    _require(bool(paths), "installed source unavailable")
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def runtime_record():
    """Pin actual runtime and declared thread policy, not cross-platform equivalence."""
    backend = {"numpy": np.show_config(mode="dicts"),
               "scipy": scipy.show_config(mode="dicts")}
    _require(all(type(v) is dict and v for v in backend.values()),
             "numerical backend metadata unavailable")
    policy = {name: os.environ.get(name) for name in
              ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    _require(all(type(v) is str and re.fullmatch(r"[1-9][0-9]*", v)
                 for v in policy.values()), "missing/invalid declared thread settings")
    record = {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
              "platform": platform.platform(), "architecture": platform.machine(),
              "backend": canonical_sha256(RUNTIME, backend),
              "thread_policy": canonical_sha256(RUNTIME, policy),
              "declared_threads": policy, "backend_observation": "BUILD_CONFIG_ONLY",
              "active_threads": "NOT_OBSERVED", "native_binary": "NOT_AUTHENTICATED"}
    return {**record, "environment_sha256": canonical_sha256(RUNTIME, record)}


def effective_solver_settings(limits_C):
    """Read actual solver constants, without constructing a solver.

    The legacy solver has an inline storage threshold. Read the single exact
    assignment from its pinned source, rejecting changes in expression shape.
    This preserves the evidence-locked solver bytes.
    """
    mod = solver_module
    tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == "ThermalSolver"]
    _require(len(classes) == 1, "unrecognized solver class")
    methods = [n for n in classes[0].body if isinstance(n, ast.FunctionDef)
               and n.name == "residual"]
    _require(len(methods) == 1, "unrecognized solver residual")
    residual = methods[0]
    assignments = [n.value for n in residual.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "use_secant" for t in n.targets)]
    _require(len(assignments) == 1, "unrecognized solver storage threshold")
    comp = assignments[0]
    _require(isinstance(comp, ast.Compare) and len(comp.ops) == 1
             and isinstance(comp.ops[0], ast.Gt) and len(comp.comparators) == 1
             and isinstance(comp.comparators[0], ast.Constant)
             and ast.unparse(comp.left) == "np.abs(delta_temperature_mean_K)",
             "unrecognized solver storage threshold")
    threshold = _float(comp.comparators[0].value)
    return {"newton_max": mod.NEWTON_MAX_ITERATIONS,
            "line_search_max": mod.LINE_SEARCH_MAX_HALVINGS,
            "armijo": mod.ARMIJO_FACTOR,
            "residual_tolerance_W_m": mod.RESIDUAL_TOLERANCE_W_m,
            "energy_tolerance": mod.ENERGY_TOLERANCE,
            "kelvin_offset": mod.KELVIN_OFFSET,
            "stefan_boltzmann_W_m2K4": mod.STEFAN_BOLTZMANN_W_m2K4,
            "edge_weight": mod.EDGE_WEIGHT.tolist(), "secant_threshold_K": threshold,
            "limits_C": limits_C}


def solver_attestation(commit, runtime):
    """Digest the installed source manifest and its effective runtime build context."""
    _require(type(commit) is str and re.fullmatch(r"[0-9a-f]{40}", commit),
             "explicit solver commit required")
    code = canonical_sha256(SOURCE, source_manifest())
    return {"commit": commit, "code_sha256": code,
            "build_sha256": canonical_sha256(BUILD, {"code_sha256": code, "runtime": runtime})}


def builder_attestation():
    manifest = source_manifest()
    names = ("section/material_table.py", "thermal_properties.py",
             "thermal_properties_float64.py", "material_registry.py")
    return canonical_sha256(SOURCE, {name: manifest[name] for name in names})


@dataclass(frozen=True, slots=True)
class VerifiedLedger:
    """Immutable synthetic owner-supplied revision/binding pins.

    Construction does not establish authenticity or production rights.
    """
    entries: tuple[tuple[str, tuple[str, ...], str], ...]

    def __post_init__(self):
        _require(type(self.entries) is tuple, "immutable ledger required")
        seen = set()
        for entry in self.entries:
            _require(type(entry) is tuple and len(entry) == 3, "invalid ledger entry")
            namespace, key, digest = entry
            _text(namespace)
            _require(type(key) is tuple and bool(key) and all(_text(v) for v in key),
                     "explicit immutable logical key required")
            _sha(digest)
            _require((namespace, key) not in seen, "duplicate/conflicting ledger key")
            seen.add((namespace, key))

    def verify(self, namespace, key, digest):
        matches = [value for label, logical, value in self.entries
                   if label == namespace and logical == key]
        _require(matches == [digest], "unknown/conflicting immutable " + namespace)


def section_key(section):
    return tuple(section[name] for name in ("section_id", "geometry_revision",
                                             "assignment_revision", "mesh_revision"))


def binding_key(binding):
    return tuple(binding[name] for name in ("case_id", "member_id", "station_id",
                                             "assignment_revision"))


def projection_record(binding, local):
    """Explicit assignment, section/exposure identity and transformed edge normals."""
    u, v = binding["local_u_global"], binding["local_v_global"]
    faces = []
    for face in local["boundary"]:
        nx, ny = face["normal"]
        faces.append({"edge_id": face["edge_id"], "face_id": face["face_id"],
                      "node_pair": face["node_pair"], "state": face["state"],
                      "global_normal": [nx*a + ny*b for a, b in zip(u, v, strict=True)]})
    return {"binding": {k: value for k, value in binding.items()
                        if k != "projection_evidence_sha256"},
            "section_sha256": canonical_sha256(SECTION, {
                "section": local["section"], "mesh": local["mesh"]}),
            "exposure_sha256": local["exposure_sha256"],
            "boundary_sha256": local["boundary_sha256"], "faces": faces}


def _check_projection(binding, raw, local):
    _fields(binding, "member_id station_id case_id assignment_revision "
            "projection_evidence_sha256 member_length_m station_m member_axis "
            "local_u_global local_v_global")
    for name in ("member_id", "station_id", "case_id", "assignment_revision"):
        _text(binding[name])
    length, station = _float(binding["member_length_m"]), _float(binding["station_m"])
    _require(length > 0.0 and 0.0 <= station <= length, "invalid member/station extent")
    vectors = []
    for name in ("member_axis", "local_u_global", "local_v_global"):
        v = binding[name]
        _require(type(v) in (tuple, list) and len(v) == 3
                 and all(type(x) is float and x in (-1., 0., 1.) for x in v)
                 and sum(x*x for x in v) == 1., "unsupported synthetic frame")
        vectors.append(np.asarray(v, dtype="<f8"))
    axis, u, v = vectors
    _require(bool(np.array_equal(np.cross(u, v), axis)), "non-right-handed section frame")
    _raw(raw, binding["projection_evidence_sha256"])
    _require(raw == canonical_bytes(PROJECTION, projection_record(binding, local)),
             "projection proof does not bind section/exposure/face assignment")


def _inspect_synthetic_receipt(prior, cache_key):
    """Verify supplied synthetic metadata only; no file, cache or result access."""
    if prior is None:
        return
    _fields(prior, "scope status run_id cache_key artifact_payload artifact_sha256 "
            "receipt_sha256")
    _require(prior["scope"] == SCOPE and prior["status"] == "SYNTHETIC_METADATA",
             "unsupported prior receipt")
    _require(prior["cache_key"] == cache_key, "prior receipt key mismatch")
    _raw(prior["artifact_payload"], prior["artifact_sha256"])
    receipt = {"scope": prior["scope"], "status": prior["status"],
               "run_id": _text(prior["run_id"]), "cache_key": cache_key,
               "artifact_sha256": prior["artifact_sha256"]}
    _require(canonical_sha256(RUN_RECEIPT, receipt) == _sha(prior["receipt_sha256"]),
             "invalid synthetic run receipt")


def _array(record, name, dtype, shape):
    value = record[name]
    _require(type(value) is ArraySnapshot and value.dtype == dtype and value.shape == shape,
             "array contract mismatch: " + name)
    return value.array()


def _boundary(mesh, faces, exposure):
    xy = mesh["coordinates"].array()
    tri = mesh["connectivity"].array()
    edges = mesh["edge_nodes"].array()
    geometry = ring_boundary(xy, tri, edges)
    ids = mesh["edge_ids"]
    _require(type(ids) in (list, tuple) and len(ids) == len(edges)
             and len(set(ids)) == len(edges) and all(_text(v) for v in ids),
             "invalid ordered edge IDs")
    _require(type(faces) in (tuple, list) and len(faces) == len(edges),
             "complete face coverage required")
    face_sides = {}
    face_properties = {}
    output = []
    for edge_id, pair, face, geo in zip(ids, edges.tolist(), faces, geometry, strict=True):
        exterior, expected_normal, side = geo
        common = "edge_id node_pair face_id source normal basis state"
        fields = common + (" epsilon_m Phi epsilon_m_source Phi_source precedence" if exterior
                           else " disabled_reason")
        _fields(face, fields)
        _require(face["edge_id"] == edge_id and list(face["node_pair"]) == pair,
                 "edge order/orientation binding mismatch")
        for name in ("face_id", "source", "basis"):
            _text(face[name])
        normal = face["normal"]
        _require(type(normal) in (tuple, list) and len(normal) == 2
                 and all(type(v) is float and math.isfinite(v) for v in normal),
                 "explicit finite local normal required")
        _require(tuple(normal) == expected_normal, "wrong incident outward normal")
        old_side = face_sides.setdefault(face["face_id"], side)
        _require(old_side == side, "face ID spans different geometric sides")
        property_names = set(face) - {"edge_id", "node_pair", "face_id"}
        properties = canonical_bytes(BOUNDARY, {k: face[k] for k in property_names})
        _require(face_properties.setdefault(face["face_id"], properties) == properties,
                 "inconsistent assignment on one face")
        if exterior:
            _require(face["state"] == "B1", "partial exposure unsupported")
            emissivity, phi = _float(face["epsilon_m"]), _float(face["Phi"])
            _require(0.0 <= emissivity <= 1.0 and 0.0 <= phi <= 1.0, "invalid coefficient")
            for name in ("epsilon_m_source", "Phi_source", "precedence"):
                _text(face[name])
            output.append({**face, "emissivity": phi * emissivity * exposure.fire_emissivity,
                           "h_conv_W_m2K": exposure.convection_coefficient_W_m2K})
        else:
            _require(face["state"] == "disabled", "interior cavity unsupported")
            _text(face["disabled_reason"])
            output.append(dict(face))
    return output


def _material_record(materials, mesh_ids, registry_sha):
    _require(type(materials) is dict and all(type(k) is int for k in materials)
             and set(materials) == set(mesh_ids), "material IDs must match exactly")
    records = []
    builder_sha = builder_attestation()
    for material_id, item in sorted(materials.items()):
        _fields(item, "table resolved_sha256 table_sha256 kernel_sha256 builder_sha256")
        table = item["table"]
        _require(type(table) is ThermalPropertyTable, "actual immutable thermal table required")
        resolved = table.resolved
        # Re-admit the immutable metadata and all overrides at current preflight.
        replace(resolved)
        for override in resolved.overrides:
            override.source.verify_bytes(override.source_bytes)
            override.rights.check_synthetic(override.source, resolved.scope)
        _require(resolved.scope == "SYNTHETIC_V1" and resolved.preset.source.is_fictional
                 and resolved.preset.source_registry_sha256 == registry_sha,
                 "material registry/scope mismatch")
        _require(resolved.resolved_material_sha256 == _sha(item["resolved_sha256"])
                 and table.thermal_property_table_sha256 == _sha(item["table_sha256"]),
                 "resolved material/table hash mismatch")
        _require(builder_sha == _sha(item["builder_sha256"]), "builder attestation mismatch")
        # Build the existing numerical property adapter, never a heat solver.
        adapter = MaterialTable.from_thermal_property_table(table)
        _require(adapter.kernel.kernel_sha256 == _sha(item["kernel_sha256"]),
                 "kernel attestation mismatch")
        arrays = {}
        for name in ("temperature_C", "conductivity_W_mK",
                     "volumetric_heat_capacity_J_m3K", "enthalpy_J_m3"):
            value = getattr(adapter, name)
            arrays[name] = ArraySnapshot.capture(value, "<f8", value.shape).record()
        records.append({"material_id": material_id, "resolved_sha256": item["resolved_sha256"],
                        "table_sha256": item["table_sha256"], "kernel_sha256": item["kernel_sha256"],
                        "builder_sha256": _sha(item["builder_sha256"]), "arrays": arrays})
    return records


def local_record(request):
    """Build a validated synthetic local record, not an eligibility decision."""
    _fields(request, "section mesh materials registry_raw registry_sha256 exposure exposure_raw "
            "faces initial_temperature time solver runtime binding section_raw projection_raw "
            "producer producer_raw")
    section = _fields(request["section"], "section_id geometry_revision assignment_revision "
                      "mesh_revision frame projection_basis source_sha256")
    for field in section:
        _sha(section[field]) if field == "source_sha256" else _text(section[field])
    _raw(request["section_raw"], section["source_sha256"])
    mesh = _fields(request["mesh"], "coordinates connectivity material_ids region_ids "
                   "edge_nodes edge_ids source_ids")
    def count(name, columns):
        value = mesh[name]
        _require(type(value) is ArraySnapshot and len(value.shape) == 2
                 and value.shape[1] == columns, "invalid mesh shape: " + name)
        return value.shape[0]
    n, m, ne = count("coordinates", 2), count("connectivity", 3), count("edge_nodes", 2)
    _array(mesh, "coordinates", "<f8", (n, 2))
    _array(mesh, "connectivity", "<i8", (m, 3))
    ids = _array(mesh, "material_ids", "<i8", (m,)).tolist()
    _array(mesh, "region_ids", "<i8", (m,))
    _array(mesh, "edge_nodes", "<i8", (ne, 2))
    _require(type(mesh["source_ids"]) in (list, tuple) and len(mesh["source_ids"]) == m
             and all(_text(x) for x in mesh["source_ids"]), "region source IDs required")
    exposure = request["exposure"]
    _require(type(exposure) is FireExposure, "merged FireExposure required")
    _raw(request["exposure_raw"], exposure.source_sha256)
    producer = _fields(request["producer"], "producer_id version commit build_sha256 scope")
    _require(producer["scope"] == SCOPE, "producer not admitted for synthetic TC01")
    _text(producer["producer_id"])
    _text(producer["version"])
    _require(type(producer["commit"]) is str
             and re.fullmatch(r"[0-9a-f]{40}", producer["commit"]), "producer commit required")
    _raw(request["producer_raw"], producer["build_sha256"])
    registry_sha = _raw(request["registry_raw"], request["registry_sha256"])
    materials = _material_record(request["materials"], ids, registry_sha)
    boundary = _boundary(mesh, request["faces"], exposure)
    initial = request["initial_temperature"]
    _require(type(initial) is ArraySnapshot and initial.dtype == "<f8"
             and initial.shape == (n,), "exact nodal initial temperature required")
    for item in request["materials"].values():
        lo, hi = item["table"].temperature_range_C
        _require(bool(np.all(initial.array() >= lo) and np.all(initial.array() <= hi)),
                 "initial temperature outside table domain")
    time = _fields(request["time"], "origin_s end_s terminal_policy interior_side event_side "
                   "method max_dt_s output_times_s step_times_s interpolation history knots_s")
    _float(time["end_s"])
    _require(canonical_bytes(LOCAL, time["origin_s"]) ==
             canonical_bytes(LOCAL, exposure.time_origin_s)
             and time["end_s"] == exposure.time_end_s and time["terminal_policy"] == "closed"
             and time["interior_side"] == "right" and time["event_side"] == "left"
             and time["method"] == "backward_euler" and time["interpolation"] == "analytic"
             and time["history"] == "initial_only" and time["knots_s"] in ([], ()),
             "unsupported time/history policy")
    max_dt = _float(time["max_dt_s"])
    _require(max_dt > 0.0, "positive max_dt required")
    outputs = time["output_times_s"]
    _require(type(outputs) in (list, tuple) and len(outputs) >= 2
             and all(_float(x) == x for x in outputs)
             and canonical_bytes(LOCAL, outputs[0]) == canonical_bytes(LOCAL, exposure.time_origin_s)
             and outputs[-1] == exposure.time_end_s
             and all(a < b for a, b in zip(outputs, outputs[1:])), "invalid output grid")
    steps = [outputs[0]]
    for a, b in zip(outputs, outputs[1:]):
        count = math.ceil((b-a) / max_dt)
        _require(count <= 100000 and len(steps) + count <= 100000, "grid too large")
        steps.extend(float(x) for x in np.linspace(a, b, count+1)[1:])
    _require(canonical_bytes(LOCAL, steps) == canonical_bytes(LOCAL, time["step_times_s"]),
             "step grid differs from current solver")
    solver = _fields(request["solver"], "commit code_sha256 build_sha256 settings")
    _require(type(solver["commit"]) is str and re.fullmatch(r"[0-9a-f]{40}", solver["commit"]),
             "explicit solver commit required")
    for name in ("code_sha256", "build_sha256"):
        _sha(solver[name])
    settings = _fields(solver["settings"], "newton_max line_search_max armijo "
                       "residual_tolerance_W_m energy_tolerance kelvin_offset "
                       "stefan_boltzmann_W_m2K4 limits_C edge_weight secant_threshold_K")
    fixed = effective_solver_settings(settings["limits_C"])
    _require(canonical_bytes(LOCAL, settings) == canonical_bytes(LOCAL, fixed),
             "unapproved solver setting")
    limits = settings["limits_C"]
    _require(type(limits) in (tuple, list) and len(limits) == 2
             and _float(limits[0]) < _float(limits[1]), "explicit limits required")
    for item in request["materials"].values():
        lo, hi = item["table"].temperature_range_C
        _require(lo <= limits[0] < limits[1] <= hi, "solver limits outside table")
    _require(bool(np.all(initial.array() >= limits[0]) and np.all(initial.array() <= limits[1])),
             "initial temperature outside solver limits")
    runtime = _fields(request["runtime"], "python numpy scipy platform architecture backend "
                      "thread_policy environment_sha256 declared_threads backend_observation "
                      "active_threads native_binary")
    for field in runtime:
        if field != "declared_threads":
            _sha(runtime[field]) if field == "environment_sha256" else _text(runtime[field])
    _require(canonical_bytes(RUNTIME, runtime) == canonical_bytes(RUNTIME, runtime_record()),
             "runtime attestation mismatch")
    actual_solver = solver_attestation(solver["commit"], runtime)
    _require(all(solver[k] == v for k, v in actual_solver.items()),
             "solver source/build attestation mismatch")
    return {"section": section, "mesh": {k: v.record() if type(v) is ArraySnapshot else v
                                         for k, v in mesh.items()},
            "materials": materials, "registry_sha256": registry_sha,
            "exposure": exposure.to_mapping(), "exposure_sha256": exposure.content_sha256,
            "producer": producer,
            "boundary": boundary, "boundary_sha256": canonical_sha256(BOUNDARY, boundary),
            "initial_temperature": initial.record(), "time": time, "solver": solver,
            "runtime": runtime}


def prepare_identity(request, verified):
    """Fail-closed identity candidate, with explicit synthetic independent evidence.

    The caller must supply a separately controlled evidence record. This function checks
    consistency, not its authenticity; real/project evidence is outside this candidate.
    """
    object_ids = ()
    if type(request) is dict:
        section = request.get("section")
        exposure = request.get("exposure")
        binding = request.get("binding")
        candidates = (section.get("section_id") if type(section) is dict else None,
                      exposure.exposure_id if type(exposure) is FireExposure else None,
                      binding.get("member_id") if type(binding) is dict else None,
                      binding.get("station_id") if type(binding) is dict else None)
        object_ids = tuple(value for value in candidates if type(value) is str)
    try:
        _fields(verified, "scope rights gate section_sha256 exposure_sha256 "
                "local_sha256 binding_sha256 ledger synthetic_prior")
        _require(verified["scope"] == SCOPE and verified["rights"] == "SYNTHETIC_ONLY"
                 and verified["gate"] == "IDENTITY_ONLY", "rights/capability/HOLD")
        local = local_record(request)
        binding = request["binding"]
        _check_projection(binding, request["projection_raw"], local)
        ledger = verified["ledger"]
        _require(type(ledger) is VerifiedLedger, "independent immutable ledger required")
        object_ids = (local["section"]["section_id"], local["exposure"]["exposure_id"],
                      binding["member_id"], binding["station_id"])
        section_digest = canonical_sha256(SECTION, {"section": local["section"],
                                                    "mesh": local["mesh"]})
        _require(section_digest == _sha(verified["section_sha256"]),
                 "unknown/conflicting immutable section revision")
        _require(local["exposure_sha256"] == _sha(verified["exposure_sha256"]),
                 "unknown/conflicting immutable exposure revision")
        ledger.verify("section", section_key(local["section"]), section_digest)
        ledger.verify("exposure", (local["exposure"]["exposure_id"],
                                  local["exposure"]["revision"]), local["exposure_sha256"])
        producer = local["producer"]
        ledger.verify("producer", (producer["producer_id"], producer["version"],
                                   producer["commit"]), canonical_sha256(LOCAL, producer))
        local_digest = canonical_sha256(LOCAL, local)
        _require(local_digest == _sha(verified["local_sha256"]), "unverified local dependency")
        binding_record = {"binding": binding, "local_sha256": local_digest}
        receipt = canonical_sha256(BINDING, binding_record)
        _require(receipt == _sha(verified["binding_sha256"]), "unverified binding")
        ledger.verify("binding", binding_key(binding), receipt)
        key_record = {"case_id": binding["case_id"], "local_sha256": local_digest}
        cache_key = canonical_sha256(KEY, key_record)
        _inspect_synthetic_receipt(verified["synthetic_prior"], cache_key)
        return IdentityResult("CACHE_MISS", "reuse disabled", object_ids,
                              cache_key, local_digest, receipt,
                              canonical_bytes(LOCAL, local))
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, IndexError,
            OSError, SyntaxError) as exc:
        return IdentityResult("BLOCKED", str(exc), object_ids)
