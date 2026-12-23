"""Displacement of the furnace-tested beams WK09 and WK12 for prescribed steel temperatures.

Used for Sections 3.3 to 3.6 of the paper. Needs FireDesignPy 0.1.0rc3 and StructDesignPy 0.1.0rc7.

Temperature inputs (lower flange, web, upper flange; uniform along the span)
  observed                    mean of the thermocouples of each region
  direct, opening, exchange   calculated temperatures for three exposure models
  measured_mean_calc_diff     measured section mean + calculated deviations (direct exposure)
  calc_mean_measured_diff     calculated section mean + measured deviations; not below the initial temperature
  measured_mean_uniform       measured section mean, no deviations

usage:
  python furnace_beams.py --cases cases.json --model wk_steel_span.py --model-short wk_steel_span_4m.py \
         --temperatures DIR --out DIR [--only WK12]
DIR of --temperatures holds <test>_<input>_thermal.csv with time (s) and the three temperatures (deg C).
--model-short is the model in which the two end elements stay at the initial temperature (heated length 4.0 m).
"""

import argparse
import csv
import importlib.util
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

LIMIT = -150.0  # mm, span/30
READINGS = 4  # 3, 6, 9 and 12 min
THERMAL = ("observed", "direct", "opening", "exchange")


def load(path):
    spec = importlib.util.spec_from_file_location("wk_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def temperatures(folder, record, test, name):
    """Times (s) and temperatures of lower flange, web and upper flange."""

    def read(k):
        a = np.loadtxt(
            Path(folder) / f"{test}_{k}_thermal.csv", delimiter=",", skiprows=1
        )
        return a[:, 0], a[:, 1:4]

    if name in THERMAL:
        return read(name)
    H, B, tw, tf = (float(record["spec"][k + "_mm"]) for k in ("D", "B", "tw", "tf"))
    area = np.array([B * tf, (H - 2 * tf) * tw, B * tf])
    share = area / area.sum()
    t, measured = read("observed")
    t2, calculated = read("direct")
    assert np.array_equal(t, t2)
    mm = (measured @ share)[:, None]
    cm = (calculated @ share)[:, None]
    if name == "measured_mean_calc_diff":
        return t, mm + calculated - cm
    if name == "calc_mean_measured_diff":
        return t, np.maximum(cm + measured - mm, measured[0])
    if name == "measured_mean_uniform":
        return t, np.repeat(mm, 3, axis=1)
    raise KeyError(name)


def solve(job):
    a, test, name, short, strength, split = job
    record = {r["raw"]["id"]: r for r in json.loads(Path(a["cases"]).read_bytes())}[
        test
    ]
    s, raw = record["spec"], record["raw"]
    ambient = float(s["initial_ambient_C"])
    lib = load(a["model_short"] if short else a["model"])
    section = lib.steel_section(
        [float(s[k + "_mm"]) * 1e-3 for k in ("D", "B", "tw", "tf")],
        [strength * float(s[f"fy_{k}_MPa"]) * 1e6 for k in ("flange", "web")],
    )
    x = np.array(s["load_points_mm"].split(";"), float) * 1e-3
    q = np.array(s["load_values_N"].split(";"), float)
    dead = raw["dead"] * 1000
    model, (left, mid, right) = lib.build_span(
        section, 4.5, x, q, dead, subdivisions=a.get("subdivisions", 1)
    )
    ids = model.domain.groups[0].element_ids
    if short and set(ids) != {f"B{i}" for i in range(8)}:
        raise ValueError("Expected two unheated end elements and six heated elements")
    if a.get("wk09_sensitivity") and len(ids) != (8 if short else 12):
        raise ValueError("Unexpected WK09 mesh")
    t, field = temperatures(a["temperatures"], record, test, name)
    field = field.copy()
    field[0] = ambient
    field = field[:, section.layout.material_index]
    steps = np.r_[
        t[t <= split], np.arange(split + 3, int(t[-1]) + 1, 3)
    ]  # 15 s, then 3 s
    fibers = np.column_stack([np.interp(steps, t, z) for z in field.T])
    model.advance(
        0.0, {e: np.full((3, 28), ambient) for e in ids}, dt_s=1.0, strict_balance=True
    )
    previous = 0
    history = []
    status = "END"
    crossing = None
    for time, u in zip(steps, fibers):
        load_ = {
            e: np.broadcast_to(
                ambient if short and e in ("B0", "B7") else u, (3, 28)
            ).copy()
            for e in ids
        }
        try:
            r = model.advance(
                1.0, load_, dt_s=float(time - previous), strict_balance=True
            )
        except (ArithmeticError, ValueError, RuntimeError):
            status = f"REJECTED at {int(time)} s"
            break
        y = r.state.displacement_glb[mid] * 1000
        if time == 0:
            start = y
        assert (
            abs(r.reaction_glb[[left, right]].sum() - q.sum() - dead * 4.5) < 1e-6
        )  # vertical equilibrium, N
        history.append((int(time), y - start))
        if y - start <= LIMIT:
            t0, y0 = history[-2]
            crossing = (t0 + (time - t0) * (LIMIT - y0) / (y - start - y0)) / 60
            status = "REACHED"
            break
        previous = time
    key = (
        f"{test}_{name}"
        + ("_heated4m" if short else "")
        + ("_elements12" if a.get("subdivisions") == 2 else "")
        + ("" if strength == 1 else f"_fy{strength}")
    )
    np.savetxt(
        Path(a["out"]) / f"{key}.csv",
        history,
        delimiter=",",
        header="time_s,displacement_mm",
        comments="",
    )
    d = dict(history)
    read = np.array(raw["samples"], float)[:READINGS, [0, 1]]
    error = [d[int(m * 60)] + v for m, v in read if int(m * 60) in d]
    return {
        "case": key,
        "status": status,
        "time_at_limit_min": crossing,
        "displacement_12min_mm": d.get(720),
        "readings": len(error),
        "mae_mm": float(np.mean(np.abs(error))),
        "mean_signed_error_mm": float(np.mean(error)),
    }


def jobs(a):
    if a.get("wk09_sensitivity"):
        if a["wk09_sensitivity"] in ("both", "heated4m"):
            yield a, "WK09", "observed", True, 1, 1185
        if a["wk09_sensitivity"] in ("both", "elements12"):
            yield dict(a, subdivisions=2), "WK09", "observed", False, 1, 1185
        return
    mixed = (
        "measured_mean_calc_diff",
        "calc_mean_measured_diff",
        "measured_mean_uniform",
    )
    for test in ("WK09", "WK12"):
        if a["only"] and test != a["only"]:
            continue
        for name in (THERMAL if test == "WK09" else THERMAL[:2]) + mixed:
            yield a, test, name, False, 1, 1185 if name == "observed" else 795
        for f in (0.9, 1.1):
            yield a, test, "observed", False, f, 795
        if test == "WK12" and a["model_short"]:
            for name, split in (("observed", 1185), ("direct", 795)):
                yield a, test, name, True, 1, split


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for k in ("cases", "model", "temperatures", "out"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--model-short")
    p.add_argument("--only", choices=("WK09", "WK12"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--wk09-sensitivity",
        nargs="?",
        const="both",
        choices=("both", "heated4m", "elements12"),
        help="Run observed-field WK09 checks separately. The elements12 option bisects each original element.",
    )
    a = vars(p.parse_args())
    if a["wk09_sensitivity"] and (
        (a["wk09_sensitivity"] != "elements12" and not a["model_short"])
        or a["only"] == "WK12"
    ):
        p.error("Select WK09 and provide --model-short for the 4 m run")
    if (
        a["wk09_sensitivity"]
        and Path(a["out"]).exists()
        and any(Path(a["out"]).iterdir())
    ):
        p.error("Use an empty sensitivity directory to preserve the baseline summary")
    Path(a["out"]).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.pop("workers")) as pool:
        rows = list(pool.map(solve, list(jobs(a))))
    with open(Path(a["out"]) / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
