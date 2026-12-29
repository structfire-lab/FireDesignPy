"""Check bilingual links and run manual examples against installed code."""
from html.parser import HTMLParser
import json
from xml.etree import ElementTree
from pathlib import Path
import subprocess
import sys

here=Path(__file__).resolve().parents[1]
docs=here/"docs"
class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links=[]
        self.codes=[]
        self.reading=False
        self.ids=set()
    def handle_starttag(self, tag, attrs):
        a=dict(attrs)
        if "id" in a:
            assert a["id"] not in self.ids
            self.ids.add(a["id"])
        for k in ("src","href"):
            if k in a:
                self.links.append(a[k])
        if tag=="code" and a.get("data-run")=="yes":
            self.reading=True
    def handle_endtag(self,tag):
        if tag=="code":
            self.reading=False
    def handle_data(self,data):
        if self.reading:
            self.codes.append(data)

pages={}
for f in docs.rglob("*.html"):
    page=Page()
    page.feed(f.read_text(encoding="utf-8"))
    pages[f]=page
core = {f for f in pages if f.stem in ("index", "theory", "overview")}
assert len(core) == 6
assert len(pages) - len(core) == 32
for path in core:
    body = path.read_text(encoding="utf8")
    assert 'href="overview.html"' in body
    if path.stem == "overview":
        assert '<ol class="flow">' in body and 'http-equiv="refresh"' not in body
        assert {"packages", "flow", "roles", "check"} <= pages[path].ids
        for asset in ("packages.svg", "packages-narrow.svg"):
            assert f'"{asset}"' in body
            diagram = ElementTree.parse(path.parent / asset)
            labels = set(diagram.getroot().itertext())
            for module in ("structdesignpy", "firethermalpy", "fireexchange", "firestructpy", "firedesign"):
                assert f"<code>{module}</code>" in body
                assert module in labels or any(t.startswith(module + " ") for t in labels)
    assert 'verification.html' not in body and 'id="grid"' not in body
    assert '</aside><svg' not in body
    assert 'class="brand"' in path.read_text(encoding="utf8")
    assert (docs / "fdpy.svg").read_text(encoding="utf8").strip() in path.read_text(encoding="utf8")
lookup=json.loads((docs/"lookup.js").read_text(encoding="utf-8").split("=",1)[1].strip().rstrip(";"))
assert set(lookup)=={"en","ko"}
for lang, rows in lookup.items():
    folder=docs/"ko" if lang=="ko" else docs
    assert len(rows)==12
    assert {row["href"] for row in rows} == {
        f.name + "#" + i for f in core if f.parent == folder
        for i in pages[f].ids if i.startswith("s") and i[1:].isdigit()
    }
    for row in rows:
        name,anchor=row["href"].split("#")
        assert anchor in pages[folder/name].ids
for f,page in pages.items():
    for ref in page.links:
        name, _, anchor = ref.partition("#")
        target=(f.parent/name).resolve() if name else f
        if anchor:
            assert target in pages and anchor in pages[target].ids,ref
        assert target.is_relative_to(docs) and target.is_file(),ref
    for snippet in page.codes:
        subprocess.run([sys.executable,"-I","-B","-c",snippet],check=True)
assert sum(len(x.codes) for x in pages.values())==4
for name in ["index.html","theory.html"]:
    assert pages[docs/name].codes==pages[docs/"ko"/name].codes
print(len(core), "pages,", len(pages)-len(core), "legacy links,", sum(len(t) for t in lookup.values()), "topics, 4 example runs,", sum(len(x.links) for x in pages.values()),"links")
