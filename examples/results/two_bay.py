"""Selective heating in two bays. Run python -m examples.results.two_bay."""

from importlib.util import find_spec

from firedesign.response import crossing, index
from verification.thermal.frame_case import FrameCase
from verification.thermal.frame_transfer import trace


def main():
    if find_spec("shapely") is None:
        raise SystemExit('Install section-history with python -m pip install ".[section-history]"')
    case = FrameCase((10000.0, 8000.0), ((500, 350, 200), None), (None, (100, 200), None))
    rows = list(trace(case, donor=2))
    print("time_s  max_steel_C  left_chord_mm  right_chord_mm  sum_Ry_N")
    for row in rows:
        total = sum(row[f"B{i}_Y_N"] for i in range(3))
        print(
            f"{row['time_s']:6.1f} {row['max_C']:12.3f} {row['M0_relative_mm']:14.6f}"
            f" {row['M1_relative_mm']:15.6f} {total:10.3f}"
        )
    left = index((r["time_s"], r["M0_relative_mm"]) for r in rows)
    print("Illustrative 5 mm threshold:", crossing(left, 5.0, completed=True))


if __name__ == "__main__":
    main()
