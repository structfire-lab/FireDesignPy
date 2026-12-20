"""Create or verify a complete offline synthetic beam review."""

import argparse
import csv
import io
import json
from pathlib import Path

from examples.protected_tube.run_files import encode, publish, verify

from .model import history


def files():
    result = history()
    raw = encode(result)
    rows = []
    for sample in result["samples"]:
        for support in ("roller", "restrained"):
            rows.append(
                {
                    "support": support,
                    **{
                        k: sample[k]
                        for k in ("time_s", "gas_C", "bottom_center_C", "top_center_C")
                    },
                    **sample[support],
                }
            )
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    if template.count("__BEAM__") != 1:
        raise ValueError("invalid viewer template")
    page = template.replace("__BEAM__", raw.decode().replace("<", "\\u003c"))
    return {
        "beam.json": raw,
        "history.csv": stream.getvalue().encode(),
        "beam.html": page.encode(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("solve").add_argument("directory", type=Path)
    check = commands.add_parser("verify")
    check.add_argument("directory", type=Path)
    check.add_argument("sha256")
    args = parser.parse_args()
    if args.action == "solve":
        if args.directory.exists():
            parser.error("choose a new result directory")
        print(publish(args.directory, files()))
    else:
        data = verify(args.directory, args.sha256)
        if (
            set(data) != {"beam.json", "history.csv", "beam.html"}
            or json.loads(data["beam.json"])["schema"] != "fdpy.elastic-beam/1"
        ):
            raise ValueError("expected a beam review")
        print("Beam files match the supplied manifest digest.")


if __name__ == "__main__":
    main()
