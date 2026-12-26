"""Check a hand-entered table of signed interval means before integration."""

import numpy as np

from fireexchange.intervals import MeanHeatFlux


def energy_per_area(table: MeanHeatFlux) -> dict[str, float]:
    """Check this example's input layout and return signed J/m² for each face."""
    if table.faces != ("bottom", "side"):
        raise ValueError("expected columns bottom, side in that order")
    if table.reference_C != 20.0:
        raise ValueError("expected a reference temperature of 20 °C")
    if not np.array_equal(table.edges_s, [0, 2, 5]):
        raise ValueError("expected intervals (0, 2] and (2, 5] seconds")
    energy = np.diff(table.edges_s) @ table.values
    return dict(zip(table.faces, map(float, energy), strict=True))


def sample() -> MeanHeatFlux:
    return MeanHeatFlux(
        edges_s=[0, 2, 5],
        values=[[300, -100], [100, 40]],
        faces=("bottom", "side"),
        reference_C=20.0,
        unit="W/m2",
        sign="inward",
        statistic="interval_mean",
    )


if __name__ == "__main__":
    for face, energy in energy_per_area(sample()).items():
        print(f"{face} {energy:+g} J/m2")
