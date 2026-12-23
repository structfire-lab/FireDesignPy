"""Recompute WK09 errors at thermocouple locations on the steel section."""

import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import heat
import numpy as np

# Wainman and Kirby, Test 9, Sheets 9a and 9b. The thermal field is
# uniform along the span. Distinct sensors can project to the same point.
ZONES = {
    "lower": ("F1", "F2", "F4", "F6", "F7"),
    "web": ("W1", "W2", "W3", "W4"),
    "upper": ("F3", "F5"),
}
IDS = sum(ZONES.values(), ())
MINUTES = (3, 6, 9, 12, 15, 18, 21, 24, 24.5)
MODES = ("direct", "opening", "exchange")


def observations(file):
    values = {}
    with file.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["time_min", "sensor", "observed_C"]:
            raise ValueError("Unexpected thermocouple header")
        for row in reader:
            key = float(row["time_min"]), row["sensor"]
            value = float(row["observed_C"])
            if None in row or key in values or not np.isfinite(value):
                raise ValueError("Extra column, duplicate or nonfinite observation")
            values[key] = value
    if set(values) != {(m, k) for m in MINUTES for k in IDS}:
        raise ValueError("Expected one temperature for each WK09 sensor and time")
    return np.array([[values[m, k] for k in IDS] for m in MINUTES])


def sample(mesh, times, fields, *, spec):
    h, b, tf = (float(spec[k + "_mm"]) / 1000 for k in ("D", "B", "tf"))
    points = {k: (0, h / 2) for k in ZONES["web"]}
    points.update({k: (b / 4, h - tf / 2) for k in ZONES["upper"]})
    points.update(
        {k: (-b / 4 if k in ("F6", "F7") else b / 4, tf / 2) for k in ZONES["lower"]}
    )
    tri = mesh.node_loc_xy_m[mesh.tri_nodes]
    basis = (tri[:, 1:] - tri[:, :1]).transpose(0, 2, 1)
    target = np.array(MINUTES) * 60
    index = np.searchsorted(times, target)
    if np.any(index >= len(times)) or not np.array_equal(times[index], target):
        raise ValueError("A thermocouple time is missing from the thermal solution")
    temperature = np.asarray(fields)[index]
    columns = []
    for k in IDS:
        point = points[k]
        ab = np.linalg.solve(basis, (point - tri[:, 0])[..., None])[:, :, 0]
        weights = np.c_[1 - ab.sum(1), ab]
        cells = np.flatnonzero(weights.min(1) >= -1e-10)
        if not len(cells):
            raise ValueError("Sensor outside the mesh")
        i = cells[0]
        np.testing.assert_allclose(weights[i] @ tri[i], point, rtol=0, atol=1e-12)
        columns.append(temperature[:, mesh.tri_nodes[i]] @ weights[i])
    return np.column_stack(columns)


def aggregate(mode, errors):
    if errors.shape != (len(MINUTES), len(IDS)) or not np.isfinite(errors).all():
        raise ValueError("Invalid sensor error matrix")
    yield mode, "pooled", errors.size, float(np.abs(errors).mean())
    for zone, keys in ZONES.items():
        # Average the signed differences at each time before taking magnitudes.
        series = errors[:, [IDS.index(k) for k in keys]].mean(axis=1)
        yield mode, zone, len(series), float(np.abs(series).mean())


def calculate(job):
    folder, mode, spec, measured = job
    predicted = heat.run(
        (folder, None, "WK09_" + mode), sample=partial(sample, spec=spec)
    )
    return list(aggregate(mode, predicted - measured))


def main(folder, file, out):
    measured = observations(file)
    spec = next(
        r["spec"]
        for r in json.loads((folder / "cases.json").read_bytes())
        if r["raw"]["id"] == "WK09"
    )
    with ProcessPoolExecutor(3) as pool:
        tables = list(pool.map(calculate, [(folder, m, spec, measured) for m in MODES]))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "scope", "n", "mae_K"])
        for table in tables:
            writer.writerows(table)
            print(table)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
