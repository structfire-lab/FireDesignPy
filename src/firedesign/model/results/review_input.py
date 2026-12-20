"""Data-only review of one straight, simply supported beam. No solver admission."""

import json
import math
from hashlib import sha256

from .. import Member, ModelGeometry, ReferenceNode


def parse_draft(raw: bytes) -> dict:
    """Read a bounded UTF-8 object. Never resolve a path or command from a draft."""
    if not isinstance(raw, bytes) or len(raw) > 65536:
        raise ValueError("Expected at most 64 KiB of JSON bytes")

    def unique(pairs):
        result = dict(pairs)
        if len(pairs) != len(result):
            raise ValueError("Duplicate JSON key")
        return result

    def number(token):
        value = float(token)
        if not math.isfinite(value):
            raise ValueError("Nonfinite JSON number")
        return value

    def integer(token):
        value = int(token)
        if abs(value) >= 2**53:
            raise ValueError("Integer outside the interoperable range")
        return value

    try:
        model = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=unique,
            parse_constant=number,
            parse_float=number,
            parse_int=integer,
        )
        if not isinstance(model, dict):
            raise ValueError("Expected a JSON object")
        canonical(model).decode("utf-8")
    except (UnicodeError, RecursionError) as exc:
        raise ValueError("Invalid UTF-8 or excessive nesting") from exc
    return model


def canonical(model: dict) -> bytes:
    """Preserve order in arrays, numeric types and string content."""
    return json.dumps(
        model, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


def issue(code, path, actual, expected, basis, suggestion, *, layer="rules"):
    return dict(
        code=code,
        severity="error",
        path=path,
        actual=actual,
        expected=expected,
        basis=basis,
        suggestion=suggestion,
        detected_by=layer,
    )


def compare_record(draft, reference_bytes, pin):
    """Compare all top-level fields with a separately pinned review record."""
    if (
        reference_bytes is None
        or not isinstance(pin, str)
        or sha256(reference_bytes).hexdigest() != pin
    ):
        return [
            issue(
                "SOURCE_REQUIRED",
                "/",
                None,
                "independent pinned review record",
                "Missing source or digest mismatch",
                "Obtain the source from the reviewer.",
                layer="evidence",
            )
        ]
    reference = parse_draft(reference_bytes)
    return [
        issue(
            "RECORD_MISMATCH",
            "/" + key,
            draft.get(key),
            reference.get(key),
            f"Review record {pin}",
            "Check the cited field before changing the draft.",
            layer="evidence",
        )
        for key in sorted(reference.keys() | draft.keys())
        if key not in reference
        or key not in draft
        or canonical(draft[key]) != canonical(reference[key])
    ]


def _array(item, length):
    return dict(type="array", items=item, minItems=length, maxItems=length)


def _object(**fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def beam_schema():
    """Return a new Draft 2020-12 schema for the two supported review profiles."""
    number = dict(type="number")
    positive = dict(type="number", exclusiveMinimum=0)
    name = dict(type="string", pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
    node = _object(id=name, xyz_m=_array(number, 3))
    profile = _object(
        id=name,
        depth_m=positive,
        width_m=positive,
        web_m=positive,
        flange_m=positive,
        slab_width_m=positive,
        slab_depth_m=positive,
        steel_grade=name,
        flange_yield_Pa=positive,
        web_yield_Pa=positive,
        slab_strength_Pa=positive,
        slab_role=dict(enum=["cover_only", "composite"]),
    )
    source = _object(
        sha256=dict(type="string", pattern="^[a-f0-9]{64}$", maxLength=64),
        locator=dict(type="string", pattern=r"\S", maxLength=300),
    )
    schema = _object(
        schema_id=dict(const="fdpy.beam-review/0.1"),
        scope=name,
        units=dict(const=["m", "N", "s", "degC"]),
        member_id=name,
        nodes=_array(node, 2),
        basis=_array(_array(number, 3), 3),
        section=profile,
        station=_object(id=name, x_m=number),
        supports=dict(const=[["UX", "UY"], ["UY"]]),
        point_loads=_array(_object(x_m=number, down_N=positive), 4),
        dead_N_per_m=dict(type="number", minimum=0),
        vertical_axis=dict(const="+Y"),
        load_source=dict(const="external_only"),
        temperature_input=dict(const="steel_history"),
        slab_temperature=dict(enum=["modeled", "unused"]),
        exposure=dict(enum=["three_sides", "unconfirmed"]),
        faces=dict(
            type="array",
            items=dict(enum=["left", "right", "bottom", "top"]),
            maxItems=4,
            uniqueItems=True,
        ),
        measured_positive=dict(enum=["up", "down"]),
        displacement_zero=dict(const="after_preload"),
        sources=_object(
            geometry=source,
            station=source,
            basis=source,
            loads=source,
            exposure=source,
            supports=source,
            temperature=source,
            displacement=source,
        ),
    )
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    return schema


def beam_geometry(draft):
    """Materialize ordered reference geometry for a structurally checked beam draft."""
    a, b = (ReferenceNode(n["id"], n["xyz_m"]) for n in draft["nodes"])
    return ModelGeometry(draft["scope"], (a, b), (Member(draft["member_id"], a.key, b.key),))


def basis_ok(basis):
    """Rows are local x, y and z in global coordinates."""
    x, y, z = basis
    cross = (x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0])
    return (
        all(abs(math.hypot(*v) - 1) <= 1e-12 for v in basis)
        and abs(sum(a * b for a, b in zip(x, y, strict=True))) <= 1e-12
        and math.dist(cross, z) <= 1e-12
    )


def beam_rules(draft):
    """Semantic checks after JSON schema validation. A unit load is positive down."""
    errors = []

    def reject(code, path, actual, expected, reason):
        errors.append(
            issue(code, path, actual, expected, reason, "Review the member and source units.")
        )

    try:
        beam_geometry(draft)
    except (TypeError, ValueError) as exc:
        reject("TOPOLOGY", "/nodes", draft["nodes"], "distinct nodes", str(exc))
        return errors
    a, b = (node["xyz_m"] for node in draft["nodes"])
    length = b[0] - a[0]
    if not math.isfinite(length) or length <= 0 or a[1:] != b[1:]:
        reject("CHORD", "/nodes", draft["nodes"], "horizontal +X", "Planar beam profile")
    basis = draft["basis"]
    if not basis_ok(basis) or basis[0] != [1, 0, 0] or basis[1] != [0, 1, 0]:
        reject("BEAM_AXES", "/basis", basis, "+X along member, +Y up", "Right-handed XY beam")
    section = draft["section"]
    if (section["slab_role"] == "composite") != (draft["slab_temperature"] == "modeled"):
        reject(
            "SLAB_ROLE",
            "/slab_temperature",
            draft["slab_temperature"],
            "modeled for composite, unused for cover",
            "Measured steel history profile",
        )
    if section["web_m"] >= section["width_m"] or 2 * section["flange_m"] >= section["depth_m"]:
        reject(
            "SECTION", "/section", section, "positive clear web and flange outstand", "H section"
        )
    station = draft["station"]["x_m"]
    if not 0 <= station <= length:
        reject("STATION", "/station/x_m", station, "inside member", "Distance from end i")
    points = [p["x_m"] for p in draft["point_loads"]]
    if not all(x < y for x, y in zip([0, *points], [*points, length], strict=True)):
        reject(
            "LOAD_ORDER", "/point_loads", points, "four ordered interior locations", "Span limits"
        )
    if draft["exposure"] == "three_sides" and len(draft["faces"]) != 3:
        reject("EXPOSURE_COUNT", "/faces", draft["faces"], "three faces", "Declared exposure")
    if draft["exposure"] == "unconfirmed":
        if draft["faces"]:
            reject(
                "UNSUPPORTED_FACES",
                "/faces",
                draft["faces"],
                [],
                "Unconfirmed face assignments must stay empty",
            )
        errors.append(
            issue(
                "EXPOSURE_OPEN",
                "/exposure",
                "unconfirmed",
                "exposure record",
                "Measured steel temperatures do not identify heated faces.",
                "Verify the exposure in the drawing or test report.",
                layer="evidence",
            )
        )
    return errors
