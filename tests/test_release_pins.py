"""tools/check_release_pins.py: it finds every file audiointake downloads from someone else's GitHub release, and
says when GitHub serves other bytes under the pinned name. Offline: the release JSON is made up here."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _tool():
    spec = importlib.util.spec_from_file_location("check_release_pins", ROOT / "tools" / "check_release_pins.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_it_finds_the_build_components_release_file():
    from audiointake.setup import swiftpm

    found = _tool().pins()
    assert [(p["url"], p["size"], p["sha256"]) for p in found] == [
        (a["url"], a["size"], a["checksum"]) for a in swiftpm.PINNED]
    assert {(p["repo"], p["tag"]) for p in found} == {("FluidInference/text-processing-rs", "v0.3.1")}


def test_a_github_release_model_in_a_pack_would_be_checked_too(tmp_path, monkeypatch):
    t = _tool()
    setup = tmp_path / "src" / "audiointake" / "setup"
    (setup / "packs").mkdir(parents=True)
    (setup / "swiftpm.py").write_text("PINNED = ()\n", encoding="utf-8")
    (setup / "packs" / "core.json").write_text(json.dumps({"models": [
        {"kind": "hf", "repo": "a/b", "files": []},
        {"kind": "github_release", "repo": "o/r", "release_tag": "t1",
         "files": [{"path": "m.onnx", "size": 3, "sha256": "ab" * 32}]}]}), encoding="utf-8")
    monkeypatch.setattr(t, "SETUP", setup)
    assert t.pins() == [{"url": "https://github.com/o/r/releases/download/t1/m.onnx", "size": 3, "sha256": "ab" * 32,
                         "repo": "o/r", "tag": "t1", "name": "m.onnx"}]


def _pin(data: bytes) -> dict:
    return {"url": "https://github.com/o/r/releases/download/t1/m.onnx", "repo": "o/r", "tag": "t1",
            "name": "m.onnx", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def test_verdicts():
    t, data = _tool(), b"the pinned bytes"
    pin = _pin(data)
    same = {"assets": [{"name": "m.onnx", "size": len(data), "digest": "sha256:" + pin["sha256"],
                        "updated_at": "2026-01-01T00:00:00Z"}]}
    assert t.check(pin, same)["ok"]
    # the 2026-11-19 shape: the same name, one byte more, another digest
    swapped = {"assets": [{"name": "m.onnx", "size": len(data) + 1, "digest": "sha256:" + "cd" * 32,
                           "updated_at": "2026-11-19T07:54:53Z"}]}
    v = t.check(pin, swapped)
    assert not v["ok"] and "updated 2026-11-19T07:54:53Z" in v["why"] and v["sha256"] == "cd" * 32
    gone = t.check(pin, {"assets": []})
    assert not gone["ok"] and "no longer has" in gone["why"]
    # no digest from the API: the asset is downloaded and hashed
    nodigest = {"assets": [{"name": "m.onnx", "size": len(data), "digest": None}]}
    assert t.check(pin, nodigest, download=lambda url: data)["ok"]
    assert not t.check(pin, nodigest, download=lambda url: data + b"!")["ok"]
