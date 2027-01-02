"""Check the entire importable Python source tree against the package manifest."""

from importlib.util import find_spec
from pathlib import Path


def test_package_contents():
    root = Path(__file__).resolve().parents[1]
    expected = (root / ".github/modules.txt").read_text(encoding="utf8").splitlines()
    actual = []
    for name in sorted({path.split("/")[0] for path in expected}):
        folder = Path(find_spec(name).origin).parent
        actual.extend(p.relative_to(folder.parent).as_posix() for p in folder.rglob("*.py"))
    assert sorted(actual) == expected
