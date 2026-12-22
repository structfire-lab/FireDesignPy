"""Coupon sensitivity metrics. Measured displacement is positive downward."""

import csv
import json
import sys
from pathlib import Path

import numpy as np


def calculate(folder, output):
    records = json.loads((folder / "cases.json").read_bytes())
    samples = next(r["raw"]["samples"] for r in records if r["raw"]["id"] == "WK12")
    if [row[0] for row in samples[:7]] != list(range(3, 22, 3)):
        raise ValueError("Expected seven three-minute observations")
    for mode in ("observed", "direct"):
        for rate in (0, 5, 10, 20):
            tag = f"WK12_{mode}_{rate}"
            t, _, u, *_ = np.loadtxt(
                output / (tag + "_tail.csv"), skiprows=1, delimiter=","
            ).T
            if not (np.all(np.diff(t) > 0) and np.all(u[:-1] > -150) and u[-1] <= -150):
                raise ValueError("Limit not bracketed in " + tag)
            index = dict(zip(t, u, strict=True))
            errors = [abs(index[60 * m] + v) for m, v in samples[:7] if 60 * m in index]
            if len(errors) < 4:
                raise ValueError("Incomplete first 12 minutes")
            crossing = (t[-2] + (t[-1] - t[-2]) * (-150 - u[-2]) / (u[-1] - u[-2])) / 60
            yield [
                "measured" if mode == "observed" else mode,
                "EN 1993-1-2" if not rate else f"WK84-{rate}",
                index[720],
                np.mean(errors[:4]),
                np.mean(errors) if len(errors) == 7 else "",
                crossing,
            ]


if __name__ == "__main__":
    folder, output = map(Path, sys.argv[1:])
    rows = list(calculate(folder, output))
    with (output / "summary.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "temperature_input",
                "strength_curve",
                "displacement_12min_mm",
                "mae_12min_mm",
                "mae_21min_mm",
                "time_at_limit_min",
            ]
        )
        writer.writerows(rows)
