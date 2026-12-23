"""Measure replay differences without assigning experimental acceptance."""

import csv
import math
import sys
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.reader(stream))


def compare(ref, new):
    left, right = rows(ref), rows(new)
    if len(left) < 2 or left[0] != right[0]:
        raise ValueError(f"Missing records or different columns in {new}")
    out = {}
    exact = {
        "n",
        "station",
        "increments",
        "time_s",
        "generation",
        "triangles",
        "cells",
        "dt",
        "dt_s",
        "elements",
        "example",
        "nx",
        "ny",
        "layers",
        "readings",
        "plastic_fibers",
        "p",
        "top_C",
        "bottom_C",
    }
    for i, (a, b) in enumerate(zip(left[1:], right[1:], strict=True), 2):
        for key, v, w in zip(left[0], a, b, strict=True):
            try:
                x, y = float(v), float(w)
            except ValueError:
                if v != w:
                    raise ValueError(f"{new} row {i} {key} differs") from None
                continue
            if not (math.isfinite(x) and math.isfinite(y)) or (key in exact and x != y):
                raise ValueError(f"{new} row {i} {key} differs or is nonfinite")
            if x != y:
                out[key] = max(out.get(key, 0.0), abs(x - y))
    return len(left) - 1, out


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1] / "results"
    run = Path(sys.argv[1])
    extra = {"sensitivity", "thermocouple_errors.csv", "limit_temperatures.csv"}
    if "--extra-only" in sys.argv and "--open-only" in sys.argv:
        raise ValueError("Choose one comparison subset")
    for file in sorted(base.rglob("*.csv")):
        rel = file.relative_to(base)
        if "--extra-only" in sys.argv and rel.parts[0] not in extra:
            continue
        if "--open-only" in sys.argv and rel.parts[0] in extra | {
            "beam",
            "thermal",
            "coupon",
            "sections.csv",
        }:
            continue
        n, deltas = compare(file, run / rel)
        print(rel.as_posix(), n, "rows", deltas or "identical values")
