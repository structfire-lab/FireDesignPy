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

    def __post_init__(self):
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
            for j, (a, b) in enumerate(((f"R{i}", mid), (mid, f"R{i + 1}"))):
                gas = None if temp is None else temp[j : j + 2]
                if self.reverse:
                    a, b = b, a
                    if gas is not None:
                        gas = gas[::-1]
                lines[f"H{i}_{j}"] = (a, b, gas)
        return nodes, lines
