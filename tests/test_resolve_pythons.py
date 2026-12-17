"""tools/resolve_pythons.py: the Pythons audiointake says it supports agree with each other and with CI, and the
release runs the resolve check before its first gate (0.1.5 said 3.12 while its librosa pin needs 3.13)."""
from __future__ import annotations

import importlib.util
import re
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _tool():
    spec = importlib.util.spec_from_file_location("resolve_pythons", ROOT / "tools" / "resolve_pythons.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _project() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def _classifiers(*minors: int) -> list[str]:
    return [f"Programming Language :: Python :: 3.{n}" for n in minors] + ["Operating System :: MacOS"]


def test_the_project_declares_one_set_of_pythons():
    assert _tool().declared(_project()) == ["3.13", "3.14"]


@pytest.mark.parametrize("project", [
    {"requires-python": ">=3.12,<3.15", "classifiers": _classifiers(13, 14)},
    {"requires-python": ">=3.13,<3.15", "classifiers": _classifiers(12, 13, 14)},
    {"requires-python": ">=3.13,<3.15", "classifiers": _classifiers(13)},
    {"requires-python": ">=3.13", "classifiers": _classifiers(13, 14)},
])
def test_pythons_that_disagree_stop_it(project):
    with pytest.raises(SystemExit):
        _tool().declared(project)


def test_ci_tests_the_oldest_and_resolves_every_declared_python():
    versions = _tool().declared(_project())
    test = yaml.safe_load((ROOT / ".github" / "workflows" / "test.yml").read_text(encoding="utf-8"))
    rows = {r["job"]: r["python"] for r in test["jobs"]["suite"]["strategy"]["matrix"]["include"]}
    assert rows["mac-floor"] == versions[0]
    resolve = yaml.safe_load((ROOT / ".github" / "workflows" / "resolve.yml").read_text(encoding="utf-8"))
    (job,) = resolve["jobs"].values()
    assert job["strategy"]["matrix"]["python"][: len(versions)] == versions


def test_the_release_resolves_every_python_before_its_first_gate():
    script = (ROOT / "scripts" / "release.sh").read_text(encoding="utf-8")
    call = re.search(r'^"\$py" tools/resolve_pythons\.py \|\| exit 1$', script, re.M)
    gate1 = script.index("# Gate 1:")
    assert call and call.start() < gate1
