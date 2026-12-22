"""Reconstruct the assumed steel strength curves from Sheet 84, 2% column."""

import csv
import sys
from pathlib import Path

import numpy as np
from firestructpy.materials.steel import SteelEnvelope


def curves(folder):
    with (folder / "WK84_2pct.csv").open(encoding="utf-8-sig") as file:
        data = list(csv.DictReader(file))
    # Unit normalization. The assumed bridge ends are study choices.
    base = SteelEnvelope(267e6, 200e9)

    def law(t):
        return base.properties(float(t)).fy / 267e6

    for rate, limit, n in [(20, 700, 4), (10, 900, 6), (5, 1000, 7)]:
        series = sorted(
            (float(row["T_C"]), float(row["stress_MPa"]) / 267)
            for row in data
            if float(row["rate_C_min"]) == rate
        )
        if len(series) != n or any(y <= 0 or not np.isfinite(y) for x, y in series):
            raise ValueError("Incomplete or invalid Sheet 84 input")
        x, y = zip((400, law(400)), *series, (limit, law(limit)), strict=True)
        if not np.all(np.diff(x) > 0):
            raise ValueError("Check temperature order and bridge endpoints")
        for t in sorted({20, 100, 200, 300, *range(400, 901, 10), 1000, 1100, *x}):
            if t <= 400 or t >= limit:
                value, origin = law(t), "reference"
            else:
                value = float(np.interp(t, x, y))
                origin = (
                    "observed"
                    if t in x
                    else "lower_bridge"
                    if t < x[1]
                    else "upper_bridge"
                    if t > x[-2]
                    else "interpolated"
                )
            yield [84, rate, t, value, origin]


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    values = list(curves(folder))
    with (folder / "factors.csv").open("x", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["sheet", "rate", "T", "ratio", "origin"])
        writer.writerows(values)
