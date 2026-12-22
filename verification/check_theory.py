"""Run the reviewed Theory Guide examples from this checkout against an installed wheel."""

import hashlib
import json
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


class Snippets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.active = False
        self.code = []

    def handle_starttag(self, tag, attrs):
        if tag == "code" and "python" in dict(attrs).get("class", "").split():
            self.active = True
            self.code.append("")

    def handle_endtag(self, tag):
        if tag == "code":
            self.active = False

    def handle_data(self, data):
        if self.active:
            self.code[-1] += data


def inspect_topic(text, chapter):
    """Check the generated guide's equation, source and reverse-link conventions."""
    eq = re.findall(r'<div class="eq" id="eq-([\d.]+)">', text)
    labels = re.findall(
        r'<p class="basis" data-for="([\d.]+)">(.*?)</p>', text, re.DOTALL
    )
    works = re.findall(r'<li id="ref-(\d+)">(.*?)</li>', text, re.DOTALL)
    if not eq or eq != [f"{chapter}.{j + 1}" for j in range(len(eq))]:
        raise ValueError("Missing or misnumbered equations")
    if not works or [i for i, _ in works] != [str(i + 1) for i in range(len(works))]:
        raise ValueError("Missing or misnumbered references")
    if [n for n, _ in labels] != eq:
        raise ValueError("Each equation needs one source note")
    formulas = re.findall(
        r'<div class="eq" id="eq-[\d.]+">(.*?)</div>', text, re.DOTALL
    )
    symbols = re.findall(
        r'<details class="symbols" data-eq="([\d.]+)" open>(.*?)</details>',
        text,
        re.DOTALL,
    )
    if [n for n, _ in symbols] != eq or len(formulas) != len(eq):
        raise ValueError("Expected one symbol key per equation")
    for n, block in symbols:
        pairs = re.findall(r"<dt>(.*?)</dt><dd>(.*?)</dd>", block, re.DOTALL)
        if not pairs or any(not t.strip() or not d.strip() for t, d in pairs):
            raise ValueError(f"Missing symbol or definition at {n}")
    reverse = {i: [] for i, _ in works}
    for n, label in labels:
        refs = re.findall(r'<a href="#ref-(\d+)">\[(\d+)\]</a>', label)
        if not refs or len(set(refs)) != len(refs) or len(refs) != label.count("<a "):
            raise ValueError(f"Missing, duplicate or malformed citation at {n}")
        for target, shown in refs:
            if target != shown or target not in reverse:
                raise ValueError(f"Invalid source number at {n}")
            reverse[target].append(n)
    for i, entry in works:
        links = re.findall(r'<a href="#eq-([\d.]+)">\(([\d.]+)\)</a>', entry)
        if not reverse[i] or links != [(n, n) for n in reverse[i]]:
            raise ValueError(f"Invalid equation links at reference {i}")
    parser = Snippets()
    parser.feed(text)
    parser.close()
    if parser.active or len(parser.code) != 1 or not parser.code[0].strip():
        raise ValueError("Expected one complete Python example")
    program = parser.code[0]
    data = {
        "python": hashlib.sha256(program.encode()).hexdigest(),
        "references": hashlib.sha256(json.dumps([labels, works]).encode()).hexdigest(),
        "notation": hashlib.sha256(
            json.dumps([formulas, symbols]).encode()
        ).hexdigest(),
        "equations": len(eq),
    }
    return program, data


def collect():
    index = (DOCS / "implementation.html").read_text(encoding="utf8")
    chapters = re.findall(
        r'<h2 id="chapter-(\d+)"><a href="([a-z0-9-]+\.html)">', index
    )
    if not chapters or [n for n, _ in chapters] != [
        str(j + 1) for j in range(len(chapters))
    ]:
        raise ValueError("Invalid source index")
    result = {}
    for n, name in chapters:
        if name in result:
            raise ValueError(f"Duplicate topic {name}")
        try:
            result[name] = inspect_topic((DOCS / name).read_text(encoding="utf8"), n)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
    return result


def main():
    reviewed = json.loads(Path(__file__).with_name("theory.json").read_bytes())
    topics = collect()
    # Verify the entire roster before running even the first code block.
    if reviewed.keys() != topics.keys():
        raise ValueError("Reviewed chapter list differs from the source index")
    for name, (_, actual) in topics.items():
        if actual != reviewed[name]:
            raise ValueError(
                f"{name}: review the example, notation and citations before updating theory.json"
            )
    for name, (program, _) in topics.items():
        print(f"Checking {name}", flush=True)
        subprocess.run(
            [sys.executable, "-I", "-B", "-c", program],
            cwd=ROOT,
            check=True,
            timeout=90,
        )
    print(f"{len(topics)} examples passed")


if __name__ == "__main__":
    main()
