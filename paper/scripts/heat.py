"""Use three-second integration and retain every fifth state. Input time in minutes."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import firethermalpy as ft
import numpy as np
from firethermalpy.materials import code_table, concrete, steel
from mesh import build, factors


def run(item, *, sample=None):
    folder, root, tag = item
    r = next(
        r
        for r in json.loads((Path(folder) / "cases.json").read_bytes())
        if r["raw"]["id"] == tag[:4]
    )
    mode = tag[5:]
    s = r["spec"]
    assert s["specimen_id"] == tag[:4]
    H, B, W, F, S, D = [
        float(s[x + "_mm"]) / 1000
        for x in ("D", "B", "tw", "tf", "slab_width", "slab_depth")
    ]
    base = Path(folder)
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
    mesh, layer = build(H, B, W, F, S, D)
    print(tag, len(mesh.tri_nodes), len(mesh.node_loc_xy_m), flush=True)
    if mode == "observed":
        temp = np.stack([np.interp(times, t, x) for x in db[:, 2:].T], axis=1)
    else:
        mat = {0: code_table(steel), 1: code_table(concrete)}
        gas = db[:, 1]
        if mode == "exchange":
            import open_heating as tool

            chains, mask = tool.h_recesses(
                mesh, width_m=B, web_m=W, bottom_m=F, top_m=H - F
            )
            assert mask.sum() == 68
            thermal = tool.OpenHeating(
                mesh,
                mat,
                chains,
                [np.full(len(c) - 1, 0.7) for c in chains],
                times_s=t,
                gas_C=gas,
                exterior_C=gas,
                opening_C=np.column_stack([gas, gas]),
                h_W_m2K=np.full(len(t), 25.0),
                exterior_emissivity=np.where(mask, 0.0, 0.7),
            )
        else:

            def f(time):
                return np.interp(time, t, gas)

            assert mode in ("direct", "opening")
            e = 0.7 if mode == "direct" else 0.7 * factors(mesh, B, H, F)
            thermal = ft.ThermalSolver(mesh, mat, ft.RobinRadiation(f, f, 25.0, e))
        fields, ledger = thermal.solve(ambient, times, 3.0)
        assert len(ledger) == int(t[-1]) // 3
        if sample is not None:
            return sample(mesh, times, fields)
        area = mesh.tri_area_m2
        weights = np.bincount(layer, area)[:28]
        convert = np.eye(3)[np.repeat(np.arange(3), [3, 22, 3])].T * weights
        convert /= convert.sum(1)[:, None]
        temp = np.array(
            [
                convert
                @ (np.bincount(layer, area * T[mesh.tri_nodes].mean(1))[:28] / weights)
                for T in fields
            ]
        )
        assert np.max(abs(temp[0] - ambient)) < 1e-10
        temp[0] = ambient
    np.savetxt(
        root / (tag + "_thermal.csv"),
        np.c_[times, temp],
        delimiter=",",
        header="time_s,lower_C,web_C,upper_C",
        comments="",
    )


if __name__ == "__main__":
    folder, root = map(Path, sys.argv[1:])
    root.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(4) as pool:
        list(
            pool.map(
                run,
                [
                    (folder, root, t)
                    for t in [
                        "WK09_observed",
                        "WK09_direct",
                        "WK09_opening",
                        "WK09_exchange",
                        "WK12_observed",
                        "WK12_direct",
                    ]
                ],
            )
        )
