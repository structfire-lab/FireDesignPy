"""Independent display checks for the FDPy horizontal beam profile.

Numbers are accepted only as explicit dimensional strings. The drawing uses
global X right, Y up, positive RZ counterclockwise, and zero-based coordinates
from the left support. The limits below describe the examples only.
"""

import json
import math
import re
from decimal import Decimal
from importlib.resources import files

RULES = json.loads(files(__package__).joinpath("rules.json").read_bytes())
_PART = re.compile(
    r"([+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+))\s*([A-Za-z가-힣°℃/]+[24]?)"
)
MAX_SIZE = 32768


def _pairs(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("Duplicate JSON key: " + k)
        result[k] = v
    return result


def decode(raw: bytes) -> dict:
    """Decode one UTF-8 document. Reject duplicate keys, non-finite numbers and bad roots."""
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_SIZE:
        raise ValueError("Expected 1–32768 UTF-8 bytes")
    try:
        obj = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_pairs)
        json.dumps(obj, allow_nan=False, ensure_ascii=False).encode("utf-8")
    except RecursionError as exc:
        raise ValueError("Excessive nesting") from exc
    if type(obj) is not dict:
        raise ValueError("Expected a JSON object")
    return obj


def _quantity(raw, kind):
    if type(raw) is not str or not 0 < len(raw) <= 128:
        raise ValueError
    text = raw.strip().translate(str.maketrans("−²⁴", "-24"))
    last = None
    total = Decimal(0)
    while text:
        part = _PART.match(text)
        if not part or len(part[1]) > 19 or part[2] not in RULES[kind][1]:
            raise ValueError
        factor = Decimal(str(RULES[kind][1][part[2]]))
        v = Decimal(part[1])
        if last is not None and (
            kind != "time" or factor >= last or part[1][0] in "+-" or v * factor >= last
        ):
            raise ValueError
        total += v * factor
        text = text[part.end() :].lstrip()
        if text and (kind != "time" or v < 0 or v != int(v)):
            raise ValueError
        last = factor
    if last is None or not math.isfinite(total):
        raise ValueError
    return total


def _group(field):
    return next((g for g, keys in RULES["groups"].items() if field in keys), "model")


def _has_bool(x):
    if type(x) is bool:
        return True
    if isinstance(x, dict):
        return any(_has_bool(v) for v in x.values())
    return isinstance(x, list) and any(_has_bool(v) for v in x)


def read(data: bytes) -> tuple[dict, dict, list]:
    """Validate one beam. Return normalized quantities, unit names and field issues."""
    raw = decode(data)
    if raw.get("profile") != "fdpy":
        raise ValueError("Unsupported profile")

    values, units, issues, seen = {}, {}, [], set()

    def flag(name, code):
        issues.append({"field": name, "code": code, "group": _group(name)})

    def get(name, required=True):
        seen.add(name)
        v = raw.get(name)
        if _has_bool(v):
            flag(name, "boolean")
            return None
        if v is None or (type(v) is str and not v.strip()):
            if required:
                flag(name, "missing")
            return None
        return v

    def enum(name, options):
        v = get(name)
        if v is not None:
            if v not in options:
                flag(name, "invalid")
            else:
                values[name] = v
                return v

    def number(name, kind, positive=False, required=True):
        v = get(name, required)
        if v is None:
            return None
        try:
            x = _quantity(v, kind)
        except ValueError:
            flag(name, "unit")
            return None
        units[name] = RULES[kind][0]
        values[name] = x
        if positive and x <= 0:
            flag(name, "range")
            return None
        return x

    enum("profile", ["fdpy"])
    for name, want in RULES["supports"].items():
        dof = enum(name, ["free", "blocked"])
        if dof and dof != want:
            flag(name, "unsupported")
    enum("right_x", ["free"])
    span = number("span", "length", True)
    if raw.get("position") == "midspan":
        seen.add("position")
        x = span / 2 if span else None
        if x is not None:
            values["position"] = x
            units["position"] = "mm"
    else:
        x = number("position", "length")
    if span and x is not None:
        if not 0 <= x <= span:
            flag("position", "outside")
        elif x * 2 != span:
            flag("position", "midspan")
    fx = number("fx", "force")
    signed = "fy" in raw
    fy = number("fy", "force", required=signed)
    polar = not signed or "magnitude" in raw or "direction" in raw
    direction = enum("direction", ["up", "down"]) if polar else None
    mag = number("magnitude", "force", True, not signed or "magnitude" in raw)
    if fy is not None:
        if direction and (fy == 0 or (fy > 0) != (direction == "up")):
            flag("direction", "sign")
        if mag and abs(fy) != mag:
            flag("magnitude", "conflict")
    elif not signed and mag and direction:
        fy = mag if direction == "up" else -mag
        values["fy"] = fy
        units["fy"] = "N"
    if fx == 0 and fy == 0:
        flag("fy", "zero")
    if fx is not None and fx != 0:
        flag("fx", "horizontal")
    if fy is not None and not 0 < abs(fy) <= 100000:
        flag("fy", "fire_load")
    for name, want in RULES["section"].items():
        v = number(name, "length", True)
        if v is not None and v != want:
            flag(name, "section")
    if span is not None and not 500 <= span <= 20000:
        flag("span", "fire_span")
    if enum("gas", ["ISO834", "ISO 834", "ISO-834"]):
        values["gas"] = "ISO834"
    initial = number("initial", "temperature")
    if initial is not None and initial != 20:
        flag("initial", "initial")
    faces = get("heat")
    order = RULES["faces"]
    if faces is not None:
        if (
            not isinstance(faces, list)
            or not faces
            or any(f not in order for f in faces)
            or len(set(faces)) != len(faces)
        ):
            flag("heat", "invalid")
        else:
            values["heat"] = [f for f in order if f in faces]
            if values["heat"] not in (order, order[:-1]):
                flag("heat", "exposure")
    step = number("step", "time", True)
    end = number("duration", "time", True)
    interval = number("output_interval", "time", True, "output_interval" in raw)
    grid = True
    for name, v in (
        ("step", step),
        ("duration", end),
        ("output_interval", interval),
    ):
        if v is not None and (v != int(v) or v > 300):
            flag(name, "seconds")
            grid = False
    if grid and step and end and end % step:
        flag("duration", "grid")
    if (
        grid
        and interval
        and ((step and interval % step) or (end and end % interval))
    ):
        flag("output_interval", "interval")
    if raw.keys() - seen:
        raise ValueError("Unexpected input fields")
    return values, units, issues
