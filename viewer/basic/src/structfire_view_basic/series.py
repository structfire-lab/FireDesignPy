"""One manually supplied time series, with strict decimal parsing and no resampling."""

import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext
from hashlib import sha256

from .reader import MAX_SIZE, _pairs


@dataclass(frozen=True)
class Series:
    point: str
    quantity: str
    component: str
    time_unit: str
    unit: str
    samples: tuple[tuple[Decimal, Decimal], ...]
    digest: str

    def display(self, alternate: bool) -> "Series":
        """Return display samples in seconds or minutes with Celsius."""
        time_unit = "min" if alternate else "s"
        unit = "degC"
        with localcontext() as ctx:
            ctx.prec = 40
            rows = []
            for time, value in self.samples:
                if self.time_unit != time_unit:
                    time = time / 60 if alternate else time * 60
                if self.unit == "K":
                    value -= Decimal("273.15")
                rows.append((time, value))
        return Series(
            self.point,
            self.quantity,
            self.component,
            time_unit,
            unit,
            tuple(rows),
            self.digest,
        )


def _number(x, path):
    if type(x) is not Decimal or not x.is_finite():
        raise ValueError(f"{path}: expected a finite JSON number")
    if (
        len(x.as_tuple().digits) > 16
        or not -15 <= x.as_tuple().exponent <= 12
        or abs(x) > 10**12
    ):
        raise ValueError(f"{path}: number outside supported precision")
    return x


def read_series(data: bytes) -> Series:
    """Read one explicit profile. Times increase strictly. Keep the supplied global sign."""
    if type(data) is not bytes or not 0 < len(data) <= MAX_SIZE:
        raise ValueError("Expected 1 to 32768 bytes")
    try:
        obj = json.loads(
            data.decode("utf-8-sig"),
            object_pairs_hook=_pairs,
            parse_int=Decimal,
            parse_float=Decimal,
        )
    except (InvalidOperation, ValueError, RecursionError) as exc:
        raise ValueError("Invalid or duplicate JSON input") from exc
    if type(obj) is not dict or obj.get("quantity") != "temperature":
        raise ValueError("/quantity: expected temperature")
    keys = {"quantity", "point", "time_unit", "unit", "samples"}
    if set(obj) != keys:
        raise ValueError("Unexpected or missing fields")
    if type(obj["point"]) is not str or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]{0,23}", obj["point"]
    ):
        raise ValueError("/point: expected a short point ID")
    if obj["time_unit"] not in ("s", "min"):
        raise ValueError("/time_unit: expected s or min")
    if obj["unit"] not in ("degC", "K"):
        raise ValueError("/unit: incompatible with quantity")
    raw = obj["samples"]
    if type(raw) is not list or not 2 <= len(raw) <= 512:
        raise ValueError("/samples: expected 2 to 512 rows")
    samples = []
    for i, pair in enumerate(raw):
        path = f"/samples/{i}"
        if type(pair) is not list or len(pair) != 2:
            raise ValueError(f"{path}: expected [time, value]")
        time = _number(pair[0], path + "/0")
        value = _number(pair[1], path + "/1")
        if time < 0 or (samples and time <= samples[-1][0]):
            raise ValueError(
                f"{path}/0: expected a nonnegative, strictly increasing time"
            )
        if value < (
            0 if obj["unit"] == "K" else Decimal("-273.15")
        ):
            raise ValueError(f"{path}/1: below absolute zero")
        samples.append((time, value))
    return Series(
        obj["point"],
        obj["quantity"],
        obj.get("component", ""),
        obj["time_unit"],
        obj["unit"],
        tuple(samples),
        sha256(data).hexdigest(),
    )
