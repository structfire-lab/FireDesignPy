"""Heated beam input and one temperature history."""

import argparse
import sys
from pathlib import Path

from .drawing import draw
from .reader import MAX_SIZE


def _plot(args, data):
    from .plot import scene, svg
    from .raster import png
    from .series import read_series
    from .web import page

    series = read_series(data)
    suffix = args.output.suffix.lower()
    if suffix == ".html":
        return page(series, args.lang, args.alternate, args.with_png)
    if args.with_png or suffix not in (".svg", ".png"):
        raise ValueError("Expected .html, .svg or .png. Use --with-png only with HTML.")
    root = scene(series.display(args.alternate), args.lang)
    return svg(root) if suffix == ".svg" else png(root)


def main() -> int:
    """Return 1 for marked beam issues or 2 if the operation was rejected."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--series",
        action="store_true",
        help="Read one temperature series",
    )
    cli.add_argument(
        "--lang",
        choices=("both", "ko", "en"),
        default="both",
        help="Plot language",
    )
    cli.add_argument(
        "--alternate", action="store_true", help="Display minutes instead of seconds"
    )
    cli.add_argument(
        "--with-png",
        action="store_true",
        help="Embed offline PNG downloads in plot HTML",
    )
    args = cli.parse_args()
    try:
        if not args.source.is_file():
            raise ValueError("Expected one input file")
        with args.source.open("rb") as src:
            data = src.read(MAX_SIZE + 1)
        count = 0
        if args.series:
            output = _plot(args, data)
        else:
            if (
                args.output.suffix.lower() != ".html"
                or args.with_png
                or args.alternate
                or args.lang != "both"
            ):
                raise ValueError("Beam drawings require .html and no plot options")
            html, count = draw(data)
            output = html.encode("utf-8")
        with args.output.open("xb") as out:
            out.write(output)
        return int(count > 0)
    except ValueError as exc:
        print(
            str(exc) if args.series else "Invalid beam input or options.",
            file=sys.stderr,
        )
        return 2
    except (OSError, RecursionError):
        print("Cannot read input or create a new output.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
