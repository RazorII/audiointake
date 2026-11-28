"""Check every file audiointake downloads from someone else's GitHub release against its pin.

A release's owner can replace an asset under the same name, and a non-immutable release says nothing when that
happens: setup then refuses the new bytes (``model_changed``) on every fresh Mac. This reads each such pin from the
source (``setup/swiftpm.py``'s ``PINNED`` and any ``github_release`` model in the shipped packs), asks GitHub's API
for the asset's size and SHA-256 digest, and exits 1 on any difference, so the weekly ``pins.yml`` run goes red.
An asset whose digest the API doesn't give is downloaded and hashed. Standard library only.

    python3 tools/check_release_pins.py [--json]      # GITHUB_TOKEN, when set, is sent to api.github.com only
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETUP = ROOT / "src" / "audiointake" / "setup"
API = "https://api.github.com"
RELEASE_URL = re.compile(r"^https://github\.com/([^/]+/[^/]+)/releases/download/([^/]+)/([^/]+)$")


def pins() -> list[dict]:
    """Every pinned file on a GitHub release: {url, repo, tag, name, size, sha256}."""
    found = []
    tree = ast.parse((SETUP / "swiftpm.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PINNED" for t in node.targets):
            for a in ast.literal_eval(node.value):
                found.append({"url": a["url"], "size": a["size"], "sha256": a["checksum"]})
    for pack in sorted((SETUP / "packs").glob("*.json")):
        for m in json.loads(pack.read_text(encoding="utf-8")).get("models", []):
            if m.get("kind") == "github_release":
                for f in m["files"]:
                    found.append({"url": f"https://github.com/{m['repo']}/releases/download/{m['release_tag']}/{f['path']}",
                                  "size": f["size"], "sha256": f["sha256"]})
    for p in found:
        m = RELEASE_URL.match(p["url"])
        if not m:
            raise SystemExit(f"check_release_pins: not a release download URL: {p['url']}")
        p.update(repo=m.group(1), tag=m.group(2), name=m.group(3))
    return found


def _get(url: str, *, api: bool) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "audiointake-pin-check"})
    if api:
        req.add_header("Accept", "application/vnd.github+json")
        if os.environ.get("GITHUB_TOKEN"):
            req.add_header("Authorization", "Bearer " + os.environ["GITHUB_TOKEN"])
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def check(pin: dict, release: dict, download=None) -> dict:
    """The verdict for one pin against the release JSON GitHub returned."""
    asset = next((a for a in release.get("assets", []) if a.get("name") == pin["name"]), None)
    v = {"repo": pin["repo"], "tag": pin["tag"], "name": pin["name"], "immutable": bool(release.get("immutable"))}
    if asset is None:
        return {**v, "ok": False, "why": "the release no longer has this asset"}
    digest = (asset.get("digest") or "").removeprefix("sha256:")
    if not digest:
        data = (download or (lambda u: _get(u, api=False)))(pin["url"])
        digest, size = hashlib.sha256(data).hexdigest(), len(data)
    else:
        size = asset.get("size")
    v.update(size=size, sha256=digest, updated_at=asset.get("updated_at"))
    if size != pin["size"] or digest != pin["sha256"]:
        return {**v, "ok": False, "why": f"pinned {pin['size']} bytes {pin['sha256'][:8]}, served {size} bytes "
                                         f"{digest[:8]} (updated {asset.get('updated_at')})"}
    return {**v, "ok": True}


def main(argv: list[str]) -> int:
    results = []
    for p in pins():
        rel = json.loads(_get(f"{API}/repos/{p['repo']}/releases/tags/{p['tag']}", api=True))
        results.append(check(p, rel))
    if "--json" in argv:
        print(json.dumps({"ok": all(r["ok"] for r in results), "pins": results}, indent=1))
    else:
        for r in results:
            print(("ok   " if r["ok"] else "FAIL ") + f"{r['repo']} {r['tag']} {r['name']}" + ("" if r["ok"] else f": {r['why']}"))
        print(f"{sum(r['ok'] for r in results)} of {len(results)} pinned release files match")
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
