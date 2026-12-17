"""Check that audiointake's pinned dependencies resolve on every Python it says it supports.

pyproject.toml names the supported Pythons twice: ``requires-python`` and the ``Programming Language :: Python ::
3.N`` classifiers. A pin can need a newer Python than that: 0.1.5 shipped saying 3.12 while its librosa 1.1.0 needs
3.13, so ``uv tool install`` on 3.12 failed to resolve, and the local gates, which run on 3.14, never saw it. This
checks that the classifiers cover exactly the versions ``requires-python`` allows, then resolves the runtime
dependencies for each with ``uv pip compile`` the way the weekly resolve.yml does (macOS on Apple silicon, wheels
only), and exits 1 naming each version that doesn't resolve. scripts/release.sh runs it before its first gate.

    python3 tools/resolve_pythons.py          # needs uv (UV names another) and the network; Python 3.11+
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSIFIER = re.compile(r"^Programming Language :: Python :: 3\.(\d+)$")
RANGE = re.compile(r"^>=\s*3\.(\d+)\s*,\s*<\s*3\.(\d+)$")


def declared(project: dict) -> list[str]:
    """The Python versions the project declares, checked to agree: classifiers == the requires-python range."""
    m = RANGE.match(project.get("requires-python", "").strip())
    if not m:
        raise SystemExit(f"requires-python {project.get('requires-python')!r} isn't of the form '>=3.A,<3.B'")
    allowed = list(range(int(m.group(1)), int(m.group(2))))
    named = sorted(int(c.group(1)) for c in map(CLASSIFIER.match, project.get("classifiers", [])) if c)
    if named != allowed:
        raise SystemExit(f"the Python classifiers name 3.{named} but requires-python allows 3.{allowed}: make them agree")
    return [f"3.{n}" for n in allowed]


def main() -> int:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    versions = declared(project)
    uv = os.environ.get("UV", "uv")
    env = dict(os.environ, MACOSX_DEPLOYMENT_TARGET="14.0")   # mlx's oldest macOS wheels, audiointake's floor
    bad = []
    with tempfile.TemporaryDirectory() as tmp:
        req = Path(tmp) / "requirements.in"
        req.write_text("\n".join(project["dependencies"]) + "\n", encoding="utf-8")
        for v in versions:
            p = subprocess.run([uv, "pip", "compile", str(req), "--python-version", v,
                                "--python-platform", "aarch64-apple-darwin", "--only-binary", ":all:", "--no-header",
                                "-o", str(Path(tmp) / f"resolved-{v}.txt")],
                               capture_output=True, text=True, env=env)
            if p.returncode == 0:
                print(f"Python {v}: resolves")
            else:
                cause = [line.strip() for line in p.stderr.splitlines() if line.strip()][-3:]
                print(f"Python {v}: does NOT resolve: {' / '.join(cause)}", file=sys.stderr)
                bad.append(v)
    if bad:
        print(f"the pins don't resolve on Python {', '.join(bad)}, which pyproject.toml says audiointake supports: "
              "raise requires-python and the classifiers, or change the pin", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
