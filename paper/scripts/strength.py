"""Research-only material substitution for the published steel-beam example."""

import csv
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

folder, thermal, root = map(Path, sys.argv[1:])
work = root / "research"
if __name__ == "__main__":
    import importlib.util

    src = Path(importlib.util.find_spec("firestructpy").origin).parent
    root.mkdir(exist_ok=False, parents=True)
    out = work / "firestructpy"
    shutil.copytree(src, out, ignore=shutil.ignore_patterns("__pycache__"))
    f = out / "sections/fiber2d.py"
    text = f.read_text(encoding="utf8")
    if text.count("type(material) is SteelHistoryMaterial") != 3:
        raise ValueError("Use the pinned release")
    text = text.replace(
        "type(material) is SteelHistoryMaterial", "_batch_type(material)"
    )
    text += "\n\ndef _batch_type(material):\n    from coupon import History\n    return type(material) in (SteelHistoryMaterial, History)\n"
    f.write_text(text, encoding="utf8")
sys.path.insert(0, str(work.resolve()))
import firestructpy

assert Path(firestructpy.__file__).is_relative_to(work.resolve())
import coupon
import wk_steel_span as beam


def write(name, rows):
    with (root / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def run(tag):

    mode, rate = tag[5:].split("_")
    r = next(
        r
        for r in json.loads((folder / "cases.json").read_bytes())
        if r["raw"]["id"] == "WK12"
    )
    s = r["spec"]
    assert s["specimen_id"] == tag[:4]
    H, B, W, F, _S, _D = [
        float(s[x + "_mm"]) / 1000
        for x in ("D", "B", "tw", "tf", "slab_width", "slab_depth")
    ]
    base = folder
    db = np.loadtxt(
        base / (tag[:4] + "_temperature.csv"),
        skiprows=1,
        delimiter=",",
        usecols=(0, 1, 3, 4, 5),
    )
    t = db[:, 0] * 60
    ambient = float(s["initial_ambient_C"])
    assert np.all(db[0, 1:] == ambient) and t[0] == 0
    times = np.arange(0, int(t[-1]) + 1, 15)

    temp = np.loadtxt(
        thermal / (tag.rsplit("_", 1)[0] + "_thermal.csv"), delimiter=",", skiprows=1
    )[:, 1:]
    split = 1185 if mode == "observed" else 795
    assert tag.startswith("WK12_") and mode in ("observed", "direct")
    sec = beam.steel_section(
        [H, B, W, F], [float(s["fy_" + k + "_MPa"]) * 1e6 for k in ("flange", "web")]
    )
    sec = coupon.apply(sec, int(rate), folder)
    x = np.array(s["load_points_mm"].split(";"), float) * 0.001
    loads = np.array(s["load_values_N"].split(";"), float)
    dead = r["raw"]["dead"] * 1000
    assert float(s["span_mm"]) == 4500
    out = []
    for dt in [15]:
        model, (l, mid, right) = beam.build_span(sec, 4.5, x, loads, dead)
        ids = model.domain.groups[0].element_ids
        assert len(ids) == 6
        model.advance(
            0.0,
            {k: np.full((3, 28), ambient) for k in ids},
            dt_s=1.0,
            strict_balance=True,
        )
        history = []
        meta = {
            "case": tag,
            "dt": "tail",
            "state": "END",
            "first_rejected_s": None,
            "reason": None,
            "retained": None,
            "L30_min": None,
        }
        for ti in list(range(0, split + 1, 15)) + list(
            range(split + 3, int(t[-1]) + 1, 3)
        ):
            dt = 15 if ti <= split else 3
            u = np.array([np.interp(ti, times, col) for col in temp.T])[
                sec.layout.material_index
            ]
            parent = model.committed
            try:
                z = model.advance(
                    1.0,
                    {k: np.broadcast_to(u, (3, 28)).copy() for k in ids},
                    dt_s=float(dt if ti else 1),
                    strict_balance=True,
                )
            except (ArithmeticError, ValueError, RuntimeError) as exc:
                assert parent is model.committed
                meta.update(
                    state="REJECTED",
                    first_rejected_s=ti,
                    reason=str(exc),
                    retained=True,
                )
                break
            y = z.state.displacement_glb[mid] * 1000
            if ti == 0:
                zero = y
            residual = z.reaction_glb[[l, right]].sum() - loads.sum() - dead * 4.5
            assert (
                abs(residual) < 1e-6
                and parent.generation + 1 == model.committed.generation
            )
            history.append(
                {
                    "time_s": ti,
                    "total_mm": y,
                    "uy_mm": y - zero,
                    "residual_N": residual,
                    "generation": model.committed.generation,
                }
            )
            if y - zero <= -150:
                old = history[-2]["uy_mm"]
                meta.update(
                    state="BRACKETED",
                    L30_min=(ti - dt + dt * (-150 - old) / (y - zero - old)) / 60,
                )
                break
        meta["last_s"] = history[-1]["time_s"]
        write(tag + "_tail.csv", history)
        out.append(meta)
        print(meta, flush=True)
        if meta["state"] != "REJECTED":
            break
    write(tag + "_run.csv", out)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        list(
            pool.map(
                run,
                [
                    f"WK12_{mode}_{rate}"
                    for mode in ("observed", "direct")
                    for rate in (0, 5, 10, 20)
                ],
            )
        )
