"""Check the release archives against the checkout before upload."""

import hashlib
import os
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path


def require(condition, item):
    if not condition:
        raise ValueError(f"Release check failed for {item}")


def verify(root, folder, name, version, count):
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf8"))[
        "project"
    ]
    require((project["name"], project["version"]) == (name, version), "identity")
    license_data = (root / "LICENSE").read_bytes()
    require(
        hashlib.sha256(license_data).hexdigest()
        == "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
        "Apache-2.0",
    )
    files = {
        p.relative_to(root / "src").as_posix(): p.read_bytes()
        for p in (root / "src").rglob("*.py")
    }
    require(len(files) == count, "source count")
    names = (root / ".github/modules.txt").read_text(encoding="utf8").splitlines()
    require(sorted(files) == names, "approved modules")
    stem = f"{name}-{version}"
    expected = {stem + "-py3-none-any.whl", stem + ".tar.gz"}
    require({p.name for p in folder.iterdir()} == expected, "artifact roster")
    info = stem + ".dist-info/"
    with zipfile.ZipFile(folder / (stem + "-py3-none-any.whl")) as z:
        allowed = set(files) | {
            info + f
            for f in (
                "METADATA",
                "WHEEL",
                "RECORD",
                "licenses/LICENSE",
                "top_level.txt",
            )
        }
        require(
            len(z.namelist()) == len(allowed) and set(z.namelist()) == allowed,
            "wheel paths",
        )
        require(z.read(info + "licenses/LICENSE") == license_data, "wheel license")
        require(all(z.read(k) == v for k, v in files.items()), "wheel source")
        metadata = z.read(info + "METADATA")
    with tarfile.open(folder / (stem + ".tar.gz")) as t:
        entries = [m for m in t if not m.isdir()]
        require(
            all(m.isfile() and m.name.startswith(stem + "/") for m in entries),
            "sdist paths",
        )
        data = {m.name.split("/", 1)[1]: t.extractfile(m).read() for m in entries}
        source = {"src/" + k: v for k, v in files.items()}
        source.update(
            {
                f: (root / f).read_bytes()
                for f in ("LICENSE", "pyproject.toml", "README.md")
            }
        )
        allowed = (
            set(source)
            | {"setup.cfg", "PKG-INFO"}
            | {
                f"src/{name}.egg-info/{f}"
                for f in (
                    "PKG-INFO",
                    "SOURCES.txt",
                    "dependency_links.txt",
                    "requires.txt",
                    "top_level.txt",
                )
            }
        )
        require(len(data) == len(entries) and set(data) == allowed, "sdist contents")
        require(all(data[k] == v for k, v in source.items()), "sdist source")
    for raw in (data["PKG-INFO"], metadata):
        meta = BytesParser().parsebytes(raw)
        require((meta["Name"], meta["Version"]) == (name, version), "package identity")
        declared = project["urls"]
        expected_urls = {f"{label}, {url}" for label, url in declared.items()}
        actual_urls = meta.get_all("Project-URL", [])
        require(
            {"Documentation", "Korean manual", "Source", "Issues"} <= declared.keys()
            and all(url.startswith("https://") for url in declared.values())
            and len(actual_urls) == len(expected_urls)
            and set(actual_urls) == expected_urls,
            "project links",
        )
        require(meta.get_all("License-Expression") == ["Apache-2.0"], "license")
        require(meta.get_all("License-File") == ["LICENSE"], "license file")
        require(
            meta.get_all("Classifier") == ["Development Status :: 4 - Beta"],
            "classifier",
        )
        require(
            "structdesignpy==0.1.0rc11"
            in meta.get_all("Requires-Dist", [])
            if name == "firedesignpy"
            else True,
            "companion",
        )
    for path in sorted(folder.iterdir()):
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name)


if __name__ == "__main__":
    package = os.environ["GITHUB_REPOSITORY"].split("/")[-1].lower()
    selected = {
        "structdesignpy": ("0.1.0rc11", 33),
        "firedesignpy": ("0.1.0rc8", 33),
    }
    verify(Path.cwd(), Path("dist"), package, *selected[package])
