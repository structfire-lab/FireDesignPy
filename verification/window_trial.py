"""Fixed-grid, synthetic one-bay trials on the installed candidate pair."""

import csv
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from firedesign.response import screen
from verification.thermal.frame_case import FrameCase
from verification.thermal.frame_transfer import trace

out = Path(sys.argv[1])
rows = []
report = {}
for key, span in (
    ("cold", None),
    ("left", (0.0, 1.0)),
    ("reverse", (0.0, 1.0)),
    ("right", (1.0, 2.0)),
    ("center", (0.5, 1.5)),
    ("full", (0.0, 2.0)),
    ("original", (0.0, 2.0)),
    ("original_1", (0.0, 2.0)),
):
    case = FrameCase(
        (10000.0,),
        ((500.0,) * 3 if span else None,),
        (None, None),
        windows_m=(span,),
        reverse=key == "reverse",
    )
    if key.startswith("original"):
        case = replace(case, windows_m=None, parts=2 if key == "original" else 1)
    stop = None
    try:
        for r in trace(case, donor=2):
            rows.append(
                dict(
                    case=key,
                    **{
                        k: r[k]
                        for k in (
                            "time_s",
                            "M0_relative_mm",
                            "max_C",
                            "B0_Y_N",
                            "B1_Y_N",
                            "balance_N",
                            "balance_Nm",
                            "error_K",
                        )
                    },
                )
            )
    except RuntimeError as exc:
        if key != "original" or exc.args != ((30.0, "NUMERICAL_BRACKET", 1),):
            raise
        stop = exc.args[0]
    pairs = [(s["time_s"], s["M0_relative_mm"]) for s in rows if s["case"] == key]
    report[key] = dict(
        stop=stop,
        **asdict(screen(pairs, limit_mm=0.2, rate_mm_min=0.03, completed=stop is None)),
    )
    print(rows[-1], flush=True)
(out / "screen.json").write_text(json.dumps(report, indent=2))
with (out / "windows.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)


def series(key, column):
    return [r[column] for r in rows if r["case"] == key]


for case in ("reverse", "right"):
    for k in ("M0_relative_mm", "max_C"):
        np.testing.assert_allclose(
            series("left", k), series(case, k), rtol=0, atol=1e-7
        )
    np.testing.assert_allclose(
        series("left", "B0_Y_N"),
        series(case, "B1_Y_N" if case == "right" else "B0_Y_N"),
        rtol=0,
        atol=1e-5,
    )
print(
    "Full vs two beam elements, same columns, max mm",
    max(
        abs(
            np.subtract(
                series("full", "M0_relative_mm"), series("original_1", "M0_relative_mm")
            )
        )
    ),
)
