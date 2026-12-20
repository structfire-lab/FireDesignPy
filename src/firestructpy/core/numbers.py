"""Strict native little-endian numeric boundaries, without implicit coercion.

Independent contract: imports only the standard library, NumPy and the other two
contracts (core.errors, core.numbers, materials.contracts); never a solver, element or
engine module. Origin: K0-2A contracts (FS#6). Moved in R12 (DEC-02) from
``firestructpy.k0.core.numbers`` with the code unchanged; the old path is an import alias.
"""

import math
import sys

import numpy as np
from numpy.typing import NDArray

from .errors import InputError

DTYPES = ("float64", "int64", "int32", "bool")
ABSOLUTE_ZERO_C = -273.15


def reject(code: str, field: str, detail: str, operation: str = "validate") -> None:
    """Reject an invalid input with a typed diagnostic."""
    raise InputError(code, operation, detail, field=field)


def validate_array(value: object, dtype: str, field: str, size: int | None = None) -> NDArray:
    """Validate (n_point_kind,), exact dtype, no coordinate frame, ordered by point ID."""
    if isinstance(value, (int, float, np.number)):
        reject("INVALID_SHAPE", field, "scalar supplied instead of point array")
    if type(value) is not np.ndarray:
        reject("INVALID_DTYPE", field, f"expected ndarray, got {type(value).__name__}")
    if value.ndim != 1 or not value.size or (size is not None and value.size != size):
        reject("INVALID_SHAPE", field, f"expected nonempty length {size}, got {value.shape}")
    if dtype not in DTYPES or sys.byteorder != "little" or value.dtype != np.dtype(dtype):
        reject("INVALID_DTYPE", field, f"expected native {dtype}, got {value.dtype}")
    return value


def validate_finite(value: NDArray, field: str) -> None:
    """Reject nonfinite numeric values, identifying the first offending index."""
    finite = np.isfinite(value)
    if not finite.all():
        invalid = np.flatnonzero(~finite)
        reject("NONFINITE_INPUT", field, f"nonfinite at index {int(invalid[0])}")


def validate_temperature(value: NDArray, field: str = "temperature_C") -> None:
    """Absolute Celsius values (n_point_kind,), not a material-specific domain."""
    validate_finite(value, field)
    below = value < ABSOLUTE_ZERO_C
    if below.any():
        index = int(np.flatnonzero(below)[0])
        reject("TEMPERATURE_DOMAIN", field, f"below absolute zero at index {index}")


def validate_ids(value: object) -> NDArray[np.int64]:
    """Nonnegative unique int64 point IDs, no cast or renumbering."""
    array = validate_array(value, "int64", "material_point_id")
    if np.any(array < 0) or np.unique(array).size != array.size:
        reject("INVALID_ID", "material_point_id", "negative or duplicate ID")
    return array


def validate_integer(value: object, field: str, maximum: int = 2**63 - 1) -> int:
    """Accept exact integer scalars only, within the specified nonnegative range."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        reject("INVALID_ID", field, "integer scalar required")
    number = int(value)
    if not 0 <= number <= maximum:
        reject("INVALID_ID", field, f"integer outside [0, {maximum}]")
    return number


def validate_real(value: object, field: str, code: str = "INVALID_REAL") -> float:
    """Finite float64 scalar or integer exactly representable as float64."""
    if isinstance(value, (bool, np.bool_)) or not (
        type(value) in (float, np.float64) or isinstance(value, (int, np.integer))
    ):
        reject(code, field, "float64 or exact integer scalar required")
    try:
        number = float(value)
    except (OverflowError, ValueError) as error:
        raise InputError(code, "validate", "scalar conversion overflow", field=field) from error
    if not math.isfinite(number):
        reject(code, field, "finite scalar required")
    if isinstance(value, (int, np.integer)) and int(number) != int(value):
        reject(code, field, "integer loses precision in float64")
    return number


def validate_dt(value: object) -> float:
    """Finite nonnegative time increment in seconds."""
    number = validate_real(value, "dt_s", "INVALID_DT")
    if number < 0:
        reject("INVALID_DT", "dt_s", "negative increment")
    return number


def validate_bool(value: object, field: str) -> bool:
    """Exact Python bool, not integer or NumPy bool."""
    if type(value) is not bool:
        reject("INVALID_BOOL", field, "Python bool required")
    return value


__all__ = [
    "DTYPES",
    "ABSOLUTE_ZERO_C",
    "reject",
    "validate_array",
    "validate_finite",
    "validate_temperature",
    "validate_ids",
    "validate_integer",
    "validate_real",
    "validate_dt",
    "validate_bool",
]
