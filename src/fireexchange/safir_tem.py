"""Convert an explicit SAFIR beam-fiber TEM dialect to FireExchange member/0.1."""

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .member import MemberField, MemberFrame, array_digest, digest


_TIME = re.compile(r"TIME\s*=\s*(\S+)\s+SECONDS(?:\s+OR\s+.*)?", re.IGNORECASE)


@dataclass(frozen=True)
class TemConversion:
    """The structural field and the ledger for every excluded source row."""

    field: MemberField
    source_fiber_count: int
    excluded_fiber_ids: tuple[int, ...]
    area_by_role_m2: dict[str, float]


def _number(token):
    value = float(token.replace("D", "E").replace("d", "e"))
    if not math.isfinite(value):
        raise ValueError("nonfinite TEM value")
    return value


def _repeat_tag(lines, expected):
    line = next(lines, "").split()
    if not line or line[0] != expected:
        raise ValueError(f"expected TEM {expected}")
    return line[1:]


def _geometry(lines):
    (count_token,) = _repeat_tag(lines, "NFIBERBEAM")
    count = int(count_token)
    if count <= 0:
        raise ValueError("positive NFIBERBEAM required")
    if _repeat_tag(lines, "FIBERS"):
        raise ValueError("invalid FIBERS marker")
    for tag in ("NODELINE", "YC_ZC"):
        header = _repeat_tag(lines, tag)
        if len(header) != 2 or any(_number(x) != 0 for x in header):
            raise ValueError(f"nonzero or malformed {tag} is outside this TEM dialect")

    rows = []
    for _ in range(count):
        y, z, area, material, auxiliary = next(lines, "").split()
        row = (_number(y), _number(z), _number(area), int(material))
        if row[2] <= 0 or row[3] <= 0 or _number(auxiliary) != 0:
            raise ValueError("invalid TEM geometry or unsupported fiber auxiliary value")
        rows.append(row)
    if _repeat_tag(lines, "HOT"):
        raise ValueError("invalid HOT marker")
    return rows


def _temperatures(lines, count):
    times, values = [], []
    for line in lines:
        match = _TIME.fullmatch(line)
        if not match:
            raise ValueError("invalid TEM time header")
        time_s = _number(match[1])
        if time_s < 0 or (times and time_s <= times[-1]):
            raise ValueError("TEM times must be nonnegative and strictly increasing")
        delimiter = next(lines, "")
        if not delimiter or set(delimiter) != {"="}:
            raise ValueError("missing TEM frame delimiter")
        frame = {}
        for _ in range(count):
            fields = next(lines, "").split()
            if len(fields) != 2 or not fields[0].isdecimal():
                raise ValueError("missing TEM fiber ID or temperature")
            fiber_id = int(fields[0])
            if fiber_id not in range(1, count + 1) or fiber_id in frame:
                raise ValueError("invalid or duplicate TEM fiber ID")
            temperature = _number(fields[1])
            if temperature < -273.15:
                raise ValueError("TEM temperature is below absolute zero")
            frame[fiber_id] = temperature
        times.append(time_s)
        values.append([frame[i] for i in range(1, count + 1)])
    if not times:
        raise ValueError("no TEM temperature frames")
    return np.asarray(times), np.asarray(values)


def convert_tem(
    path: Path, *, expected_sha256: str, member_id: str, section_id: str,
    length_m: float, frame: MemberFrame, role_by_material: dict[int, str],
    station_id: str, station_m: float,
) -> TemConversion:
    """Read an SI beam TEM with 1-based IDs defined by the geometry row order.

    The caller supplies the material-card interpretation and the single axis mapping.
    One explicitly uniform longitudinal station is published. The original time grid is retained.
    """
    payload = Path(path).read_bytes()
    if digest(payload) != expected_sha256:
        raise ValueError("TEM source SHA256 mismatch")
    lines = (line.strip() for line in payload.decode("ascii").splitlines() if line.strip())
    geometry = _geometry(lines)
    count = len(geometry)
    times, temperatures = _temperatures(lines, count)
    materials = np.array([row[3] for row in geometry], dtype="<i8")
    if set(materials) - role_by_material.keys():
        raise ValueError("TEM material has no declared role")
    roles = np.array([role_by_material[m] for m in materials])
    if not set(roles) <= {"steel", "concrete", "void"}:
        raise ValueError("invalid TEM material role")
    ids = np.arange(1, count + 1, dtype="<i8")
    area_m2 = np.array([row[2] for row in geometry], dtype="<f8")
    coordinates_m = np.array([row[:2] for row in geometry], dtype="<f8")
    keep = roles != "void"
    if not keep.any():
        raise ValueError("TEM contains no structural fibers")
    area_by_role = {
        role: math.fsum(area_m2[roles == role]) for role in ("steel", "concrete", "void")
    }
    layout_digest = digest(
        "".join(array_digest(a) for a in (coordinates_m, area_m2, materials)).encode("ascii")
    )
    field = MemberField(
        member_id=member_id, section_id=section_id, length_m=length_m, frame=frame,
        mode="uniform", station_ids=(station_id,), source_sha256=(expected_sha256,),
        mesh_sha256=layout_digest, excluded_area_m2=area_by_role["void"],
        arrays={
            "s_m": [station_m], "time_s": times, "centroid_yz_m": frame.section(coordinates_m[keep]),
            "area_m2": area_m2[keep], "temperature_C": temperatures[:, keep][None, :, :],
            "fiber_id": ids[keep], "source_element_id": ids[keep],
            "material_id": materials[keep], "material_role": roles[keep],
        },
    )
    return TemConversion(field, count, tuple(int(i) for i in ids[~keep]), area_by_role)
