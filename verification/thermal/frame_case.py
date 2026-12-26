"""Explicit first-heating inputs for one or two rigidly connected bays."""

from dataclasses import dataclass
from math import isfinite


def _check(value, low, high):
    if (
        type(value) not in (int, float)
        or not low <= value <= high
        or not isfinite(value)
    ):
        raise ValueError("Unsupported case value")


@dataclass(frozen=True)
class FrameCase:
    """One 2 m bay per center load. Columns run from the base to the roof.

    Beam sources are left, center, right gas temperatures (°C) on the chosen
    perimeter. Column sources run bottom to top, on the negative global X face for
    rectangles or around the full perimeter for heated H columns.
    A whole cold member requires explicit None. Loads are positive downward.
    """

    loads_N: tuple[float, ...]
    beams_C: tuple[tuple[float, float, float] | None, ...]
    columns_C: tuple[tuple[float, float] | None, ...]
    parts: int = 1
    reverse: bool = False
    connection: str = "rigid"

    outer_gravity_N: float = 0.0
    vertical_guides: bool = False
    # Distance from the physical left of each bay, regardless of member order.
    # Use a fixed 0.5 m grid and uniform gas within each nonempty interval.
    windows_m: tuple[tuple[float, float] | None, ...] | None = None
    column_parts: int | None = None

    def subdivisions(self, line):
        if line.startswith("C") and self.column_parts is not None:
            return self.column_parts
        return self.parts

    def __post_init__(self):
        if self.column_parts is not None and (
            type(self.column_parts) is not int or self.column_parts not in (1, 2, 4)
        ):
            raise ValueError("Unsupported column subdivision")
        _check(self.outer_gravity_N, 0, 50000)
        if type(self.vertical_guides) is not bool:
            raise ValueError("Expected a Boolean vertical guide flag")
        if not all(
            type(x) is tuple for x in (self.loads_N, self.beams_C, self.columns_C)
        ):
            raise ValueError("Use immutable input sequences")
        n = len(self.loads_N)
        if n not in (1, 2) or len(self.beams_C) != n or len(self.columns_C) != n + 1:
            raise ValueError("Assign each bay and each column explicitly")
        if self.windows_m is not None:
            if type(self.windows_m) is not tuple or len(self.windows_m) != n:
                raise ValueError("Specify one heating window per bay")
            for span, gas in zip(self.windows_m, self.beams_C, strict=True):
                if span is None and gas is None:
                    continue
                if type(span) is not tuple or len(span) != 2:
                    raise ValueError("Heated beams require a bounded interval")
                for x in span:
                    _check(x, 0, 2)
                    if x * 2 != int(x * 2):
                        raise ValueError(
                            "Heating edges must coincide with the 0.5 m grid"
                        )
                if (
                    span[0] >= span[1]
                    or type(gas) is not tuple
                    or len(gas) != 3
                    or not gas[0] == gas[1] == gas[2]
                ):
                    raise ValueError("Use an increasing interval and uniform gas")
        if self.vertical_guides and n != 2:
            raise ValueError("Vertical guides require a fixed center column")
        if self.connection != "rigid" or type(self.reverse) is not bool:
            raise ValueError("Shared rigid nodes only")
        if type(self.parts) is not int or self.parts not in (1, 2, 4):
            raise ValueError("Unsupported subdivision")
        for force in self.loads_N:
            _check(force, 1.0, 50000.0)
        for fields, count in ((self.beams_C, 3), (self.columns_C, 2)):
            for field in fields:
                if field is None:
                    continue
                if type(field) is not tuple or len(field) != count:
                    raise ValueError("Incomplete thermal stations")
                for gas in field:
                    _check(gas, 20.0, 800.0)

    def geometry(self):
        """Return node coordinates and named lines with start/end gas in local order."""
        nodes = {}
        lines = {}
        for i, temp in enumerate(self.columns_C):
            base, roof = f"B{i}", f"R{i}"
            nodes[base] = (2 * i, 0, 0)
            nodes[roof] = (2 * i, 0, 3)
            lines[f"C{i}"] = (base, roof, temp)
        for i, temp in enumerate(self.beams_C):
            mid = f"M{i}"
            nodes[mid] = (2 * i + 1, 0, 3)
            if self.windows_m is not None:
                span = self.windows_m[i]
                ids = (f"R{i}", f"Q{i}a", mid, f"Q{i}b", f"R{i + 1}")
                for j in (1, 3):
                    nodes[ids[j]] = (2 * i + j / 2, 0, 3)
                for j in range(4):
                    a, b = ids[j : j + 2]
                    hot = (
                        span is not None and span[0] <= j / 2 and (j + 1) / 2 <= span[1]
                    )
                    if self.reverse:
                        a, b = b, a
                    lines[f"H{i}_{j}"] = (a, b, temp[:2] if hot else None)
                continue
            for j, (a, b) in enumerate(((f"R{i}", mid), (mid, f"R{i + 1}"))):
                gas = None if temp is None else temp[j : j + 2]
                if self.reverse:
                    a, b = b, a
                    if gas is not None:
                        gas = gas[::-1]
                lines[f"H{i}_{j}"] = (a, b, gas)
        return nodes, lines
