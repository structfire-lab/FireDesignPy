"""Research sensitivity adapter. Identical history update, change ky only."""

import csv
from dataclasses import dataclass

import numpy as np
from firestructpy.materials.steel import SteelEnvelope, SteelProperties
from firestructpy.materials.steel_batch import SteelHistoryMaterial
from firestructpy.sections.fiber2d import FiberSection


@dataclass(frozen=True, kw_only=True)
class Envelope(SteelEnvelope):
    rate: int
    temperatures: tuple
    ratios: tuple

    def properties(self, T):
        base = super().properties(T)
        if T <= 400 or T >= self.temperatures[-1]:
            return base
        y = self.fy20 * float(np.interp(T, self.temperatures, self.ratios))
        gap = y - base.fp
        if gap < 0 or 2 * gap >= (0.02 - base.ep) * base.E:
            raise ValueError("Invalid transition")
        return SteelProperties(y, base.fp, base.E, base.ep, gap)


class History(SteelHistoryMaterial):
    _source_id = "beam.WK84.research.v1"

    def __init__(self, m, rate, temp, ratio):
        e = m._envelope
        super().__init__(
            m.material_id, f"beam_WK84_r{rate}_{m.material_id}", e.fy20, e.E20
        )
        env = Envelope(e.fy20, e.E20, rate=rate, temperatures=temp, ratios=ratio)
        for T, r in zip(temp, ratio):
            a = env.properties(T)
            b = e.properties(T)
            assert abs(a.fy / e.fy20 - r) < 1e-12 and a.fp == b.fp and a.E == b.E
            assert abs(env.evaluate(0.02, T).stress / e.fy20 - r) < 1e-12
        object.__setattr__(self, "_envelope", env)


def apply(section, rate, folder):
    if not rate:
        return section
    with (folder / "factors.csv").open(encoding="utf-8-sig") as f:
        rows = [
            (float(r["T"]), float(r["ratio"]))
            for r in csv.DictReader(f)
            if r["sheet"] == "84" and float(r["rate"]) == rate
        ]
    t, y = zip(*sorted(set(rows)))
    assert min(np.diff(t)) > 0 and t[0] == 20 and t[-1] == 1100
    return FiberSection(
        section.layout, tuple(History(m, rate, t, y) for m in section.materials)
    )
