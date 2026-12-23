"""Applied steel temperatures when the calculated displacement reaches -150 mm (Tables 4 and 5, Figs. 8 and 9).

usage: python temperature_summary.py DATA THERMAL BEAM COUPON OUT
DATA     folder with cases.json (section dimensions)
THERMAL  output of heat.py;  BEAM  output of furnace_beams.py;  COUPON  output of strength.py
The cases with measured input need the *_observed_thermal.csv files, which heat.py writes from the original records.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

LIMIT = -150.0


def read(path, columns):
    a = np.loadtxt(path, delimiter=",", skiprows=1, usecols=columns, ndmin=2)
    if len(a) < 2 or not np.isfinite(a).all() or not np.all(np.diff(a[:, 0]) > 0):
        raise ValueError(f"Invalid time history in {path.name}")
    return a


def field(thermal, test, name, share):
    """Time (s) and the applied temperatures of lower flange, web and upper flange."""

    def get(k):
        a = read(thermal / f"{test}_{k}_thermal.csv", (0, 1, 2, 3))
        return a[:, 0], a[:, 1:]

    if name in ("observed", "direct", "opening", "exchange"):
        return get(name)
    t, measured = get("observed")
    other, calculated = get("direct")
    if not np.array_equal(t, other):
        raise ValueError("Temperature grids differ")
    mm, cm = (measured @ share)[:, None], (calculated @ share)[:, None]
    if name == "measured_mean_calc_diff":
        return t, mm + calculated - cm
    if name == "calc_mean_measured_diff":
        return t, np.maximum(cm + measured - mm, measured[0])
    if name == "measured_mean_uniform":
        return t, np.repeat(mm, 3, axis=1)
    raise KeyError(name)


def crossing(history):
    """Linear interpolation between the last two accepted steps, in seconds."""
    if np.any(history[:-1, 1] <= LIMIT):
        raise ValueError("Expected a history stopped at the first crossing")
    (t0, y0), (t1, y1) = history[-2:]
    if not y0 > LIMIT >= y1:
        return None
    return t0 + (t1 - t0) * (LIMIT - y0) / (y1 - y0)


def shares(data):
    out = {}
    for r in json.loads((data / "cases.json").read_bytes()):
        h, b, tw, tf = (float(r["spec"][k + "_mm"]) for k in ("D", "B", "tw", "tf"))
        a = np.array([b * tf, (h - 2 * tf) * tw, b * tf])
        out[r["raw"]["id"]] = a / a.sum()
    return out


def main(data, thermal, beam, coupon, out):
    share = shares(data)
    rows = []
    for path in sorted(beam.glob("WK*.csv")):
        test, name = path.stem.split("_", 1)
        base = name.split("_fy")[0].removesuffix("_heated4m")
        rows.append((path.stem, test, base, read(path, (0, 1))))
    for path in sorted(coupon.glob("WK12_*_tail.csv")):
        test, mode, rate, _ = path.stem.split("_")
        rows.append((f"{test}_{mode}_coupon{rate}", test, mode, read(path, (0, 2))))
    expected = {
        f"{test}_{mode}"
        for test in ("WK09", "WK12")
        for mode in (
            "observed",
            "direct",
            "measured_mean_calc_diff",
            "calc_mean_measured_diff",
            "measured_mean_uniform",
            "observed_fy0.9",
            "observed_fy1.1",
        )
    }
    expected.update(
        {
            "WK09_opening",
            "WK09_exchange",
            "WK12_observed_heated4m",
            "WK12_direct_heated4m",
        }
    )
    expected.update(
        f"WK12_{mode}_coupon{rate}"
        for mode in ("observed", "direct")
        for rate in (0, 5, 10, 20)
    )
    if len(rows) != len(expected) or {r[0] for r in rows} != expected:
        raise ValueError("Expected 18 baseline and eight strength histories")
    output = []
    for case, test, name, history in rows:
        t = crossing(history)
        if t is None:
            output.append([case, "", "", "", ""])
            continue
        time, temp = field(thermal, test, name, share[test])
        if not time[0] <= t <= time[-1]:
            raise ValueError("Limit time outside applied temperature history")
        output.append([case, t / 60, *(np.interp(t, time, c) for c in temp.T)])
    with (out / "limit_temperatures.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "time_at_limit_min", "lower_C", "web_C", "upper_C"])
        w.writerows(output)


if __name__ == "__main__":
    folders = [Path(p) for p in sys.argv[1:]]
    folders[-1].mkdir(parents=True, exist_ok=True)
    main(*folders)
