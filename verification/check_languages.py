"""Check links, anchors, equations, examples and references in both manuals."""

import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

DOCS = Path(__file__).resolve().parents[1] / "docs"


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids = set()
        self.links = []
        self.lang = None
        self.codes = []
        self.formulas = []
        self.symbols = []
        self.values = []
        self.refs = []
        self.capturing = None
        self.switch = None
        self.path = path
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if tag == "html":
            self.lang = d["lang"]
        if "id" in d:
            name = d["id"]
            if name in self.ids:
                raise ValueError(f"Duplicate ID {name} in {self.path}")
            self.ids.add(name)
            if name == "language":
                self.switch = d["href"]
        if tag in {"a", "link", "img"}:
            self.links.append(d.get("href", d.get("src", "")))
        if tag == "a" and d.get("href", "").startswith("#ref-"):
            self.refs.append(d["href"])
        if tag == "pre":
            self.capturing = (tag, self.codes)
        if tag == "div" and d.get("class") == "eq":
            self.capturing = (tag, self.formulas)
        if tag == "dt":
            self.capturing = (tag, self.symbols)
        if tag == "td":
            self.capturing = (tag, self.values)
        if self.capturing and tag == self.capturing[0]:
            self.capturing[1].append("")

    def handle_data(self, data):
        if self.capturing:
            self.capturing[1][-1] += data

    def handle_endtag(self, tag):
        if self.capturing and tag == self.capturing[0]:
            self.capturing = None


def check():
    pages = {p: Page(p) for d in (DOCS, DOCS / "ko") for p in d.glob("*.html")}
    count = 0
    for p, page in pages.items():
        en = p.parent == DOCS
        other = (DOCS / "ko" if en else DOCS) / p.name
        if page.lang.split("-")[0] != ("en" if en else "ko"):
            raise ValueError(f"Wrong language in {p}")
        if not page.switch or (p.parent / page.switch).resolve() != other:
            raise ValueError(f"Language switch in {p}")
        for href in page.links:
            item = urlsplit(href)
            if item.scheme or item.netloc:
                continue
            count += 1
            path = (p.parent / unquote(item.path)).resolve() if item.path else p
            if path not in pages and not path.is_file():
                raise ValueError(f"{p.name} missing {href}")
            if (
                item.fragment
                and path in pages
                and unquote(item.fragment) not in pages[path].ids
            ):
                raise ValueError(f"{p.name} missing anchor {href}")
        if en:
            ko = pages[other]
            for prop in ("ids", "codes", "formulas", "symbols", "refs"):
                if getattr(page, prop) != getattr(ko, prop):
                    raise ValueError(f"{p.name} mismatch in {prop}")
            for a, b in zip(page.values, ko.values, strict=True):
                if re.fullmatch(r"[-+−,.\d\s]+", a) and a != b:
                    raise ValueError(f"{p.name} changed numeric cell {a}")
            if sorted(t for t in page.links if t.startswith("https:")) != sorted(
                t for t in ko.links if t.startswith("https:")
            ):
                raise ValueError(f"{p.name} external reference mismatch")
    print(f"{len(pages)} pages, {count} local links")
    print(
        {
            k: sum(len(getattr(v, k)) for p, v in pages.items() if p.parent == DOCS)
            for k in ("codes", "formulas", "symbols", "refs")
        }
    )


if __name__ == "__main__":
    check()
