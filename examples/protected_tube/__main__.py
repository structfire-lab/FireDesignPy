"""Check a proposed input, run a synthetic thermal case, or verify saved files."""

import argparse
from importlib.metadata import version
from pathlib import Path

from firedesign.model.thermal_transfer.protected_tube import review_tube, tube_fields

from .field import field_report
from .run_files import digest, encode, publish, verify
from .tube_preview import preview

ROOT = Path(__file__).resolve().parent
PIN = "3aea609b7cb2fcf5e9e7f5a50def57260ab620a277297cf360938530b1080bff"


def inputs(draft):
    folder = ROOT / "fixtures"
    with draft.open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError("draft exceeds 64 KiB")
    return {
        "draft": raw,
        "reference": (folder / "reference.json").read_bytes(),
        "pin": PIN,
        "files": {
            key: (folder / f"{key}.csv").read_bytes()
            for key in ("gas", "steel", "coating")
        },
    }


def solve(data):
    case = review_tube(**data)
    frames = list(tube_fields(**data))
    clock = case.model["thermal"]
    times = list(range(0, clock["duration_s"] + 1, clock["step_s"]))
    if [f.second for f in frames] != times:
        raise ValueError("incomplete history")
    page, transfer = field_report(frames, **data)
    history = {
        "schema": "fdpy.tube-probes/1",
        "versions": {k: version(k) for k in ("firedesignpy", "structdesignpy")},
        "draft_sha256": digest(data["draft"]),
        "reference_sha256": data["pin"],
        "sources": {k: digest(v) for k, v in data["files"].items()},
        "probe_indices": list(map(int, case.probes)),
        "probe_order": ["+z", "+y", "corner"],
        "samples": [
            {
                "time_s": f.second,
                "temperature_C": f.temperatures_C[list(case.probes)].tolist(),
                "nodal_sha256": digest(f.nodal_f64le),
            }
            for f in frames
        ],
    }
    return {
        "draft.json": data["draft"],
        "history.json": encode(history),
        "field.html": page.encode(),
        "fibers.json": encode(transfer),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("review", "solve"):
        task = actions.add_parser(name)
        task.add_argument("--draft", type=Path, default=ROOT / "draft.json")
        if name == "review":
            task.add_argument("--preview", type=Path)
        else:
            task.add_argument("directory", type=Path)
    check = actions.add_parser("verify")
    check.add_argument("directory", type=Path)
    check.add_argument("sha256")
    args = parser.parse_args()
    if args.action == "verify":
        verify(args.directory, args.sha256)
        print("Manifest and files match the supplied digest.")
        return
    data = inputs(args.draft)
    if args.action == "review":
        case = review_tube(**data)
        if args.preview:
            with args.preview.open("x", encoding="utf-8") as target:
                target.write(preview(**data))
        print(
            f"Synthetic input matches. {len(case.mesh.c)} triangles. No analysis run."
        )
        return
    if args.directory.exists():
        parser.error("choose a new output directory")
    print(publish(args.directory, solve(data)))


if __name__ == "__main__":
    main()
