"""Rebuild the static manual index, or verify it with --check (Python 3.12)."""

import argparse
import json
from html.parser import HTMLParser
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]


class Reader(HTMLParser):
    """Index visible article text under stable section anchors."""

    def __init__(self):
        super().__init__()
        self.article = False
        self.heading = False
        self.sections = [["main", [], []]]

    def handle_starttag(self, tag, attrs):
        if tag == "article":
            self.article = True
        if not self.article:
            return
        key = dict(attrs).get("id")
        if tag in ("h2", "h3", "h4") and key:
            self.sections.append([key, [], []])
            self.heading = True
        if tag == "h1":
            self.heading = True
        if tag in ("p", "li", "br", "td", "dd", "dt", "div", "th", "pre"):
            self.sections[-1][2].append(" ")

    def handle_endtag(self, tag):
        if tag == "article":
            self.article = False
        if tag in ("h1", "h2", "h3", "h4"):
            self.heading = False

    def handle_data(self, data):
        if self.article:
            self.sections[-1][1 if self.heading else 2].append(data)


def clean(parts):
    return " ".join("".join(parts).split())


def records():
    for folder in (DOCS, DOCS / "ko"):
        for path in sorted(folder.glob("*.html"), key=lambda p: p.name):
            file = path.relative_to(DOCS).as_posix()
            html = path.read_text(encoding="utf-8")
            reader = Reader()
            reader.feed(html)
            reader.close()
            title = clean(reader.sections[0][1])
            if not title:
                title = html.split("<title>")[1].split("</title>")[0].split("|")[0].strip()
            keys = set()
            for key, heading, body in reader.sections:
                if key in keys or f'id="{key}"' not in html:
                    raise ValueError(f"Missing or duplicate target {file}#{key}")
                keys.add(key)
                yield [file, key, title, clean(heading) or title, clean(body)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check without writing")
    args = parser.parse_args()
    rows = list(records())
    if not rows:
        raise SystemExit("No manual sections found")
    data = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    expected = ("window.manualSections=" + data + ";\n").encode("utf-8")
    path = DOCS / "lookup.js"
    if args.check:
        if path.read_bytes() != expected:
            raise SystemExit("Rebuild lookup.js with python docs/_tools/search_index.py")
    else:
        path.write_bytes(expected)
    print(f"{len(rows)} indexed sections")


if __name__ == "__main__":
    main()
