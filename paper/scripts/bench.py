"""Computed results only. See methods references 10 and 13. No DIN reference tables."""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from beam_and_bar import bar, beam
from firestructpy.materials.history import SteelHistoryPoint

from thermal import temperatures


def run(job):
    ex, n, m, dt = job
    if ex == 1:
        data = {
            "grid": [0, 1000],
            "conductivity": [1, 1],
            "capacity": 1000,
            "lengths": (1, 1),
            "initial": 1000,
            "gas": 0,
            "h": 1,
            "emissivity": 0,
            "times": [0, 60, 300, 600, 900, 1200, 1500, 1800],
        }
    else:
        data = {
            "grid": [0, 200, 1000],
            "conductivity": [1.5, 0.7, 0.5],
            "capacity": 2400000,
            "lengths": (0.1, 0.1),
            "initial": 0,
            "gas": 1000,
            "h": 10,
            "emissivity": 0.8,
            "times": list(range(1800, 10801, 1800)),
        }
    values, stop = temperatures(
        **data, counts=((n // 2, m // 2) if ex == 2 else (n, m)), dt=dt, quarter=ex == 2
    )
    if ex == 1 and stop is not None:
        raise RuntimeError(job)
    return [[ex, n, m, dt, t, v, "ACCEPTED"] for t, v in values.items()] + (
        [] if stop is None else [[ex, n, m, dt, stop, "", "REJECTED"]]
    )


def save(path, header, rows):
    with path.open("x", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(header.split(","))
        w.writerows(rows)


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    jobs = [
        (1, 25, 1, 0.5),
        (1, 50, 2, 0.5),
        (1, 100, 4, 0.5),
        (1, 100, 4, 1),
        (1, 100, 4, 2),
    ] + [(2, n, n, s) for n, s in [(12, 5), (24, 5), (48, 5), (48, 10), (48, 20)]]
    with ProcessPoolExecutor(4) as pool:
        rows = [r for group in pool.map(run, jobs) for r in group]
    save(
        out / "cooling_heating.csv",
        "example,nx,ny,dt_s,time_s,temperature_C,status",
        rows,
    )
    print([r for r in rows if r[-1] == "REJECTED"], flush=True)
    save(
        out / "expansion.csv",
        "top_C,bottom_C,extension_mm,N_kN,M_kNm",
        bar(
            0.1,
            0.1,
            0.1,
            355e6,
            210e9,
            10,
            [(t, t) for t in [100, 300, 500, 600, 700, 900]],
            True,
        ),
    )
    fixed = []
    for n in (10, 20, 40, 100, 200):
        for top, bottom in [(120, 120), (20, 220)]:
            (result,) = bar(1, 0.1, 0.1, 650e6, 210e9, n, [(top, bottom)], False)
            probe = SteelHistoryPoint(650e6, 210e9)
            probe.trial(0.0, bottom)
            fixed.append([n, *result, probe.commit().stress / 1e6])
    save(
        out / "restrained.csv",
        "layers,top_C,bottom_C,extension_mm,N_kN,M_kNm,surface_MPa",
        fixed,
    )
    rows = [
        [p, n, f, *beam(p, n, f)]
        for p in (0, 1, 2)
        for n in (2, 4, 8, 16, 32, 64)
        for f in (False, True)
    ]
    save(
        out / "longitudinal.csv", "p,elements,blocked,mid_mm,right_mm,reaction_kN", rows
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
