"""Data contract extracted from the FireThermalPy member/0.1 implementation.

Rows of the member basis contain global components of the local x, y, z
axes. Section xy to yz is explicit and may include a reflection. This
module handles serialized fields and bounded interpolation.
"""

import hashlib
import io
import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np


SCHEMA = "fireexchange.member/0.1"
UNITS = {"length": "m", "area": "m2", "time": "s", "temperature": "C_absolute"}
SIGN = "right_handed_local_xyz; x_along_member; tension_positive; no_thermal_strain_conversion"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _float(values):
    values = np.array(values, dtype="<f8", copy=True)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite numeric array")
    return values


def _int(values):
    values = np.asarray(values)
    outside_i8 = values.dtype.kind == "u" and np.any(values > np.iinfo(np.int64).max)
    if values.dtype.kind not in "iu" or outside_i8:
        raise ValueError("integer array required")
    return np.array(values, dtype="<i8", copy=True)


def _name(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("nonempty identifier required")
    return value


def _sha(value):
    if not isinstance(value, str) or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError("SHA256 required")
    return value


def array_digest(values):
    return digest(np.ascontiguousarray(values).tobytes())


def _array_metadata(values):
    return {
        "shape": list(values.shape),
        "dtype": values.dtype.str,
        "sha256": array_digest(values),
    }


def _unique_fields(pairs):
    fields = {}
    for name, value in pairs:
        if name in fields:
            raise ValueError(f"duplicate manifest field: {name}")
        fields[name] = value
    return fields


@dataclass(frozen=True)
class MemberFrame:
    origin_m: object
    basis: object
    xy_to_yz: object
    offset_yz_m: object

    def __post_init__(self):
        shapes = {"origin_m": (3,), "basis": (3, 3), "xy_to_yz": (2, 2), "offset_yz_m": (2,)}
        for name, shape in shapes.items():
            values = _float(getattr(self, name))
            if values.shape != shape:
                raise ValueError(f"invalid member frame shape: {name}")
            values.flags.writeable = False
            object.__setattr__(self, name, values)

        ortho = np.allclose(self.basis @ self.basis.T, np.eye(3), atol=1e-12, rtol=0)
        if not ortho or abs(np.linalg.det(self.basis) - 1) > 1e-12:
            raise ValueError("right-handed orthonormal member basis required")
        if not np.allclose(self.xy_to_yz @ self.xy_to_yz.T, np.eye(2), atol=1e-12, rtol=0):
            raise ValueError("orthogonal section transform required")

    def section(self, xy):
        return np.asarray(xy) @ self.xy_to_yz.T + self.offset_yz_m

    def global_points(self, s, yz):
        yz = _float(yz)
        if yz.ndim != 2 or yz.shape[1] != 2 or not np.isfinite(s):
            raise ValueError("invalid point coordinates")
        return np.column_stack((np.full(len(yz), s), yz)) @ self.basis + self.origin_m

    def metadata(self):
        return {
            name: getattr(self, name).tolist()
            for name in ("origin_m", "basis", "xy_to_yz", "offset_yz_m")
        }


class MemberField:
    """Temperatures indexed by station, time, then fiber.

    source_sha256 binds each station to an original input file. The caller
    verifies those original file bytes when it has access to them.
    """

    FLOATS = ("s_m", "time_s", "centroid_yz_m", "area_m2", "temperature_C")
    INTS = ("fiber_id", "source_element_id", "material_id")
    KEYS = frozenset(FLOATS + INTS + ("material_role",))

    def __init__(
        self, *, member_id, section_id, length_m, frame, mode, station_ids,
        source_sha256, mesh_sha256, arrays, excluded_area_m2,
    ):
        self.member_id = _name(member_id)
        self.section_id = _name(section_id)
        self.length_m = float(length_m)
        if not np.isfinite(self.length_m) or self.length_m <= 0 or not isinstance(frame, MemberFrame):
            raise ValueError("invalid member")
        self.frame = frame
        self.mode = mode
        self.station_ids = tuple(map(_name, station_ids))
        self.source_sha256 = tuple(map(_sha, source_sha256))
        self.mesh_sha256 = _sha(mesh_sha256)
        self.excluded_area_m2 = float(excluded_area_m2)
        if not np.isfinite(self.excluded_area_m2) or self.excluded_area_m2 < 0 or set(arrays) != self.KEYS:
            raise ValueError("invalid arrays or excluded area")

        data = {key: _float(arrays[key]) for key in self.FLOATS}
        data.update({key: _int(arrays[key]) for key in self.INTS})
        roles = np.asarray(arrays["material_role"])
        if roles.dtype.kind != "U" or roles.ndim != 1 or any(not role.strip() for role in roles):
            raise ValueError("invalid material roles")
        data["material_role"] = roles.copy()
        self._validate_layout(data)
        for values in data.values():
            values.flags.writeable = False
        self.arrays = MappingProxyType(data)

    def _validate_layout(self, data):
        positions, times, fiber_ids = data["s_m"], data["time_s"], data["fiber_id"]
        if (
            positions.ndim != 1 or times.ndim != 1 or not len(positions) or not len(times)
            or positions[0] < 0 or positions[-1] > self.length_m or times[0] < 0
            or np.any(np.diff(positions) <= 0) or np.any(np.diff(times) <= 0)
        ):
            raise ValueError("invalid station/time grid")
        station_count = len(positions)
        if not len(self.station_ids) == len(set(self.station_ids)) == len(self.source_sha256) == station_count:
            raise ValueError("station identity/provenance mismatch")
        if self.mode == "uniform":
            if station_count != 1:
                raise ValueError("uniform requires one source station")
        elif self.mode == "stations":
            if station_count < 2 or len(set(self.source_sha256)) != station_count:
                raise ValueError("distinct station sources required; use explicit uniform mode for broadcast")
        else:
            raise ValueError("unknown station mode")

        fiber_count = len(fiber_ids) if fiber_ids.ndim == 1 else 0
        per_fiber = self.INTS + ("area_m2", "material_role")
        if (
            not fiber_count or any(data[key].shape != (fiber_count,) for key in per_fiber)
            or data["centroid_yz_m"].shape != (fiber_count, 2)
            or data["temperature_C"].shape != (station_count, len(times), fiber_count)
        ):
            raise ValueError("fiber shape mismatch")
        if (
            any(np.any(data[key] < 0) for key in ("fiber_id", "source_element_id"))
            or len(set(fiber_ids)) != fiber_count
            or len(set(data["source_element_id"])) != fiber_count
            or np.any(data["area_m2"] <= 0)
            or np.any(data["temperature_C"] < -273.15)
        ):
            raise ValueError("invalid fiber identity/area/temperature")

    @staticmethod
    def _bracket(grid, evaluation_point):
        if not np.isfinite(evaluation_point) or not grid[0] <= evaluation_point <= grid[-1]:
            raise ValueError("outside interpolation domain")
        right = int(np.searchsorted(grid, evaluation_point))
        if right == 0 or grid[right] == evaluation_point:
            return right, right, 0.0
        left = right - 1
        weight = float((evaluation_point - grid[left]) / (grid[right] - grid[left]))
        return left, right, weight

    def at(self, s_m, time_s):
        if not np.isfinite(s_m) or not 0 <= s_m <= self.length_m:
            raise ValueError("outside member")
        data = self.arrays
        i, j, w = (0, 0, 0.0) if self.mode == "uniform" else self._bracket(data["s_m"], s_m)
        k, l, v = self._bracket(data["time_s"], time_s)
        temp = data["temperature_C"]
        return ((1 - w) * ((1 - v) * temp[i, k] + v * temp[i, l])
                + w * ((1 - v) * temp[j, k] + v * temp[j, l])).copy()

    def metadata(self):
        return {
            "schema_version": SCHEMA, "units": UNITS.copy(), "sign_convention": SIGN,
            "member_id": self.member_id, "section_id": self.section_id,
            "length_m": self.length_m, "frame": self.frame.metadata(), "mode": self.mode,
            "station_ids": list(self.station_ids), "source_sha256": list(self.source_sha256),
            "mesh_sha256": self.mesh_sha256, "excluded_area_m2": self.excluded_area_m2,
        }

    def write(self, directory):
        """Write a checked bundle to a new directory."""
        target = Path(directory)
        if target.exists():
            raise FileExistsError(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
            output = Path(scratch) / "payload"
            output.mkdir()
            npz = output / "arrays.npz"
            np.savez_compressed(npz, **self.arrays)
            metadata = self.metadata()
            metadata.update(
                npz_sha256=digest(npz.read_bytes()),
                arrays={key: _array_metadata(value) for key, value in self.arrays.items()},
            )
            (output / "manifest.json").write_text(
                json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8"
            )
            output.rename(target)

    @classmethod
    def read(cls, directory):
        """Validate a stored member/0.1 manifest and its exact NPZ payload."""
        path = Path(directory)
        metadata = json.loads(
            (path / "manifest.json").read_text(encoding="utf-8"),
            object_pairs_hook=_unique_fields,
        )
        expected = {"schema_version": SCHEMA, "units": UNITS, "sign_convention": SIGN}
        if not isinstance(metadata, dict) or any(
            metadata.pop(key, None) != value for key, value in expected.items()
        ):
            raise ValueError("unsupported contract")
        payload = (path / "arrays.npz").read_bytes()
        if digest(payload) != metadata.pop("npz_sha256", None):
            raise ValueError("NPZ digest mismatch")
        spec = metadata.pop("arrays", None)
        if not isinstance(spec, dict) or set(spec) != cls.KEYS:
            raise ValueError("array keys mismatch")
        with np.load(io.BytesIO(payload), allow_pickle=False) as bundle:
            if len(bundle.files) != len(cls.KEYS) or set(bundle.files) != cls.KEYS:
                raise ValueError("array keys mismatch")
            arrays = {key: bundle[key] for key in bundle.files}
        for key, values in arrays.items():
            if (
                spec[key] != _array_metadata(values)
                or (key in cls.FLOATS and values.dtype.str != "<f8")
                or (key in cls.INTS and values.dtype.str != "<i8")
            ):
                raise ValueError(f"array metadata mismatch: {key}")
        try:
            frame = MemberFrame(**metadata.pop("frame"))
            return cls(frame=frame, arrays=arrays, **metadata)
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError("invalid member manifest fields") from exc
