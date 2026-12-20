"""Detached cross-engine research packets; not physical or execution admission.

The original producer identity and payload are retained. The independently supplied
expected digest is a prerequisite, not proof of source authenticity. No solver imports.
"""

import hashlib
import json
import math
import re
from dataclasses import dataclass
from fractions import Fraction

from .canonical import ContractError, canonical_bytes, canonical_sha256, parse_json_object

FIELD = "research.thermal-nodal-field/0.1"
MESH = "research.thermal-field-mesh/0.1"
EXPOSURE = "research.fireaction-exposure-candidate/0.1"
DOMAINS = {
    FIELD: "fireexchange.thermal-nodal-field/0.1",
    EXPOSURE: "fireexchange.sampled-exposure/0.1",
}


def _require(condition, message):
    if not condition:
        raise ContractError(message)


def _keys(record, keys):
    _require(type(record) is dict and set(record) == set(keys.split()), "record fields mismatch")


def _name(value):
    _require(type(value) is str and bool(value) and value.strip() == value and "\0" not in value,
             "explicit identity required")


def _sha(value, size=64):
    _require(type(value) is str and re.fullmatch(f"[0-9a-f]{{{size}}}", value), "invalid digest")


def _num(value):
    _require(type(value) in (int, float) and math.isfinite(value), "finite number required")
    return value


def _index(value, size=None):
    _require(type(value) is int and value >= 0 and (size is None or value < size), "invalid index")
    return value


def _clock(values):
    _require(type(values) is list and bool(values), "nonempty clock required")
    for x in values:
        _require(_num(x) >= 0, "negative time")
    _require(all(a < b for a, b in zip(values, values[1:], strict=False)), "clock order")


def _json(value):
    # Round-trip through the existing strict canonical ingress (no NaN, duplicate keys,
    # implicit numpy conversions, or unbounded integer identities).
    canonical_bytes("fireexchange.research-transport/0.1", value)
    try:
        data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError, OverflowError) as exc:
        raise ContractError("invalid transport data") from exc
    parse_json_object(data)
    return data


def _original_digest(p):
    if p["schema"] == FIELD:
        return canonical_sha256(FIELD, p)
    if p["schema"] == EXPOSURE:
        return hashlib.sha256(_json(p)).hexdigest()
    raise ContractError("unsupported producer schema")


def _field(p):
    _keys(p, "geometry high_temperature interpolation legacy_mesh_sha256 material_laws "
             "mesh_sha256 projection schema scope section_geometry_identity source_revision "
             "source_revision_authority state_status station temperature_C time_s units")
    required = {"scope": "SYNTHETIC_RESEARCH_ONLY", "high_temperature": "LOCKED",
                "interpolation": "NONE", "projection": "MODELER_NOT_PERFORMED",
                "state_status": "ACCEPTED_SYNTHETIC_STEPS",
                "source_revision_authority": "CALLER_DECLARED",
                "units": {"time": "s", "temperature": "degC", "coordinate": "m"}}
    _require(all(p[k] == v for k, v in required.items()), "unsupported field policy")
    _sha(p["source_revision"], 40)
    _sha(p["legacy_mesh_sha256"])
    _sha(p["section_geometry_identity"])
    s = p["station"]
    _keys(s, "member_id section_id station_id station_position_m frame_id geometry_revision "
             "axes metadata_authority")
    for k in ("member_id", "section_id", "station_id", "frame_id"):
        _name(s[k])
    _require(s["axes"] == "thermal_xy" and s["metadata_authority"] == "CALLER_DECLARED"
             and s["geometry_revision"] == p["section_geometry_identity"]
             and _num(s["station_position_m"]) >= 0, "station identity mismatch")
    g = p["geometry"]
    _keys(g, "nodes_xy_m triangles material_region_ids physical_region_ids "
          "boundary_edges interfaces")
    _require(canonical_sha256(MESH, g) == p["mesh_sha256"], "mesh digest mismatch")
    points = []
    for row in g["nodes_xy_m"]:
        _require(type(row) is list and len(row) == 2, "node shape")
        points.append(tuple(Fraction(_num(x)) for x in row))
    n = len(points)
    tri, mats, regs = (g[k] for k in ("triangles", "material_region_ids", "physical_region_ids"))
    _require(n and len(tri) == len(mats) == len(regs) and len(tri), "element roster")
    region_law, seen, edges = {}, set(), set()
    for row, mat, reg in zip(tri, mats, regs, strict=True):
        _index(mat)
        _index(reg)
        _require(region_law.setdefault(reg, mat) == mat, "region law mismatch")
        _require(len(row) == 3 and len(set(row)) == 3, "triangle shape")
        a, b, c = (points[_index(i, n)] for i in row)
        key = tuple(sorted(row))
        det = (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
        _require(det != 0 and key not in seen, "duplicate or degenerate triangle")
        seen.add(key)
        edges.update(tuple(sorted((row[i], row[(i+1) % 3]))) for i in range(3))
    _require(type(p["material_laws"]) is dict and set(p["material_laws"]) == set(map(str, mats)),
             "material law roster")
    for edge in g["boundary_edges"]:
        _require(len(edge) == 2 and tuple(sorted(_index(i, n) for i in edge)) in edges,
                 "boundary edge mismatch")
    ids = set()
    perfect_pairs = []
    for interface in g["interfaces"]:
        _keys(interface, "interface_id mode sides")
        i = _index(interface["interface_id"])
        _require(i not in ids and interface["mode"] in ("perfect", "finite"), "interface identity")
        ids.add(i)
        sides = interface["sides"]
        _require(len(sides) == 2, "two interface sides required")
        for side in sides:
            _keys(side, "element_id material_region node_ids physical_region")
            e = _index(side["element_id"], len(tri))
            ns = side["node_ids"]
            _require(len(ns) == 2 and len(set(ns)) == 2
                     and all(_index(j, n) in tri[e] for j in ns)
                     and _index(side["physical_region"]) == regs[e]
                     and _index(side["material_region"]) == mats[e], "interface side ownership")
        a, b = sides
        _require(a["physical_region"] != b["physical_region"], "same region interface")
        _require(sorted(points[i] for i in a["node_ids"]) ==
                 sorted(points[i] for i in b["node_ids"]), "interface coordinates mismatch")
        if interface["mode"] == "finite":
            _require(not set(a["node_ids"]) & set(b["node_ids"]), "finite contact shared nodes")
        else:
            other = {points[i]: i for i in b["node_ids"]}
            perfect_pairs.extend((i, other[points[i]]) for i in a["node_ids"])
    _clock(p["time_s"])
    _require(p["time_s"][0] == 0 and len(p["temperature_C"]) == len(p["time_s"]), "history axis")
    for row in p["temperature_C"]:
        _require(len(row) == n and all(_num(x) >= -273.15 for x in row), "temperature roster")
        _require(all(row[i] == row[j] for i, j in perfect_pairs),
                 "perfect contact temperature mismatch")


def _exposure(p):
    _keys(p, "schema scope source receiver_plan_sha256 receivers times_s interpolation definition "
             "mapping_ref samples coverage thermal_admission complete")
    _require(p["scope"] == "SYNTHETIC_ONLY" and p["thermal_admission"] == "NOT_ALLOWED"
             and p["interpolation"] == "exact_samples_only", "exposure policy")
    src, d = p["source"], p["definition"]
    _keys(src, "source_id revision artifact_sha256 mesh_revision coordinate_frame "
               "time_origin quantity")
    for value in src.values():
        _name(value)
    _sha(src["artifact_sha256"])
    _sha(p["receiver_plan_sha256"])
    _name(p["mapping_ref"])
    _keys(d, "quantity unit support definition_ref h_W_m2K emissivity reference_wall_state sign")
    q = d["quantity"]
    units = {"gas_temperature": "K", "ast": "K", "incident_radiative_flux": "W/m2",
             "net_wall_heat_flux": "W/m2"}
    _require(q in units and q == src["quantity"] and d["unit"] == units[q]
             and d["support"] == "receiver_point", "quantity/unit/support mismatch")
    _name(d["definition_ref"])
    if q == "ast":
        _require(_num(d["h_W_m2K"]) > 0 and 0 < _num(d["emissivity"]) <= 1, "AST coefficients")
    else:
        _require(d["h_W_m2K"] is None and d["emissivity"] is None, "unexpected AST coefficients")
    if q == "net_wall_heat_flux":
        _name(d["reference_wall_state"])
    else:
        _require(d["reference_wall_state"] is None, "unexpected wall state")
    _require(d["sign"] == ("positive_into_receiver" if "flux" in q else None), "flux sign")
    receivers, faces = {}, set()
    for r in p["receivers"]:
        _keys(r, "receiver_id target_id geometry_revision geometry_sha256 face_id coordinate_frame "
                 "xyz_m outward_normal area_m2 owner")
        for k in ("receiver_id", "target_id", "geometry_revision", "face_id", "coordinate_frame"):
            _name(r[k])
        _sha(r["geometry_sha256"])
        face = (r["target_id"], r["geometry_revision"], r["face_id"])
        _require(r["receiver_id"] not in receivers and face not in faces, "duplicate receiver")
        receivers[r["receiver_id"]] = r["target_id"]
        faces.add(face)
        _require(r["coordinate_frame"] == src["coordinate_frame"] and r["owner"] == "exterior"
                 and _num(r["area_m2"]) > 0, "receiver geometry")
        for vector in (r["xyz_m"], r["outward_normal"]):
            _require(len(vector) == 3, "receiver vector")
            tuple(map(_num, vector))
        _require(abs(math.hypot(*r["outward_normal"])-1) <= 1e-12, "receiver normal")
    _clock(p["times_s"])
    expected = {(t, r) for t in p["times_s"] for r in receivers}
    _require(bool(expected), "empty receiver roster")
    c = p["coverage"]
    _require(c["scope"] == p["scope"] and c["source_id"] == src["source_id"]
             and c["plan_sha256"] == p["receiver_plan_sha256"], "coverage source mismatch")
    rows = {}
    counts = {}
    states = ("valid", "invalid", "undefined", "missing")
    for r in c["receivers"]:
        key = (_num(r["time_s"]), r["receiver_id"])
        _require(key in expected and key not in rows and r["target_id"] == receivers[key[1]],
                 "coverage roster")
        total = sum(_index(r[s]) for s in states)
        _require(total > 0 and _index(r["expected"]) == total
                 and r["complete"] is (r["valid"] == total), "coverage counts")
        rows[key] = r["complete"]
        counts[key] = {s: r[s] for s in states}
    _require(set(rows) == expected and c["complete"] is all(rows.values()), "coverage completeness")
    _require(c["totals"] == {s: sum(row[s] for row in counts.values()) for s in states},
             "coverage total mismatch")
    frames = []
    for t in p["times_s"]:
        frames.append(dict(time_s=t, **{s: sum(counts[t, r][s] for r in receivers) for s in states},
                           complete=all(rows[t, r] for r in receivers)))
    _require(c["frames"] == frames, "coverage frame mismatch")
    samples = {}
    for s in p["samples"]:
        _keys(s, "time_s receiver_id state value reason")
        key = (_num(s["time_s"]), s["receiver_id"])
        _require(key in expected and key not in samples, "sample roster")
        valid = s["state"] == "valid"
        if valid:
            _require(rows[key] and s["reason"] is None, "valid without support")
            value = _num(s["value"])
            _require(q == "net_wall_heat_flux" or value >= 0, "negative absolute quantity")
        else:
            _require(s["state"] in ("invalid", "undefined") and s["value"] is None, "sample state")
            _name(s["reason"])
        samples[key] = valid
    _require(set(samples) == expected and p["complete"] is
             (c["complete"] and all(samples.values())), "sample completeness")


@dataclass(frozen=True, slots=True, init=False)
class ResearchPacket:
    """Immutable JSON transport with explicit original and canonical packet digests."""

    _data: bytes

    @classmethod
    def from_producer(cls, envelope, *, expected_sha256):
        try:
            p = parse_json_object(_json(envelope))["payload"]
            schema = p["schema"]
            key = "sha256" if schema == FIELD else "candidate_sha256"
            _require(set(envelope) == {"payload", key}, "producer envelope mismatch")
            _sha(expected_sha256)
            _require(_original_digest(p) == envelope[key] == expected_sha256,
                     "producer digest mismatch")
            (_field if schema == FIELD else _exposure)(p)
            body = dict(schema=DOMAINS[schema], producer_schema=schema,
                        producer_sha256=expected_sha256, payload=p,
                        authority="DIGEST_MATCH_ONLY", admission="RESEARCH_TRANSPORT_ONLY")
            wire = dict(body=body, sha256=canonical_sha256(body["schema"], body))
            result = object.__new__(cls)
            object.__setattr__(result, "_data", _json(wire))
            return result
        except (KeyError, TypeError, IndexError, OverflowError) as exc:
            raise ContractError("invalid producer payload") from exc

    @classmethod
    def from_json(cls, data, *, expected_sha256, expected_producer_sha256):
        """Require independent packet and original digest; rebuild, never trust status labels."""
        try:
            wire = parse_json_object(data)
            b = wire["body"]
            key = "sha256" if b["producer_schema"] == FIELD else "candidate_sha256"
            result = cls.from_producer({"payload": b["payload"], key: b["producer_sha256"]},
                                       expected_sha256=expected_producer_sha256)
            _require(result.sha256 == wire["sha256"] == expected_sha256
                     and result.to_json() == _json(wire), "packet digest or policy mismatch")
            return result
        except (KeyError, TypeError, IndexError) as exc:
            raise ContractError("invalid packet") from exc

    def to_json(self):
        return self._data

    @property
    def sha256(self):
        return self.mapping()["sha256"]

    def mapping(self):
        return parse_json_object(self._data)

    def producer_envelope(self):
        b = self.mapping()["body"]
        key = "sha256" if b["producer_schema"] == FIELD else "candidate_sha256"
        return {"payload": b["payload"], key: b["producer_sha256"]}

    def exact_exposure_value(self, time_s, receiver_id):
        p = self.mapping()["body"]["payload"]
        _num(time_s)
        _name(receiver_id)
        _require(p["schema"] == EXPOSURE and p["complete"], "incomplete or wrong exposure")
        for sample in p["samples"]:
            if sample["time_s"] == time_s and sample["receiver_id"] == receiver_id:
                return sample["value"]
        raise ContractError("no exact sample")
