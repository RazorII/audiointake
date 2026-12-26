"""The Norwegian model tests' own assertions, on made-up outputs, and how the Norwegian clip is fetched. No model runs, so
this belongs to the ordinary suite: every way a run can be wrong has to be caught here, or the real tests prove
nothing."""
from __future__ import annotations

import array
import copy
import io
import json
import os
import struct
import subprocess
import tarfile
from pathlib import Path

import conftest
import pytest

from models_support import (NORWEGIAN_CHILD, NORWEGIAN_CLIP, REPO, build_fixtures, check_norwegian_transcript,
                            check_route, same_but_for_norwegian)

CORE = "parakeet-ultra-mlx+parakeet-tdt-0.6b-v3-gapfill"
REF = "Hvis du ønsker å være i nærheten, må du komme tidlig."
CHILDREN = [{"kind": "audiointake.steps.parakeet_guard", "peak_footprint_bytes": 1},
            {"kind": NORWEGIAN_CHILD, "peak_footprint_bytes": 2}]


def norwegian(text: str = REF) -> tuple[dict, dict]:
    """(record, transcript) of a clip read as Norwegian, one word every 0.5 s."""
    tokens = [{"text": f" {w}", "start": 0.5 + 0.5 * i, "end": 0.9 + 0.5 * i} for i, w in enumerate(text.split())]
    rec = {"signals": {"norwegian_turns": 1}, "engines": {"asr_tag": f"{CORE}+whisper-large-v3-norwegian"},
           "warnings": [], "notes": []}
    return rec, {"asr": {"sentences": [{"start": 0.5, "end": tokens[-1]["end"], "text": f" {text}", "lang": "nb",
                                        "tokens": tokens}]}}


def test_a_norwegian_transcript_passes():
    assert check_norwegian_transcript(*norwegian(), CHILDREN, REF) == 0
    assert check_norwegian_transcript(*norwegian(REF.replace("tidlig", "tidligere")), CHILDREN, REF) == 1


@pytest.mark.parametrize("says, broken", [
    ("no turn was read as Norwegian", lambda rec, doc: rec["signals"].update(norwegian_turns=0)),
    ("no turn was read as Norwegian", lambda rec, doc: rec["signals"].clear()),
    ("tag", lambda rec, doc: rec["engines"].update(asr_tag=CORE)),
    ("tag", lambda rec, doc: rec["engines"].update(asr_tag=f"{CORE}+nb-failed")),
    ("norwegian_failed", lambda rec, doc: rec["warnings"].append({"code": "norwegian_failed"})),
    ("the transcript is empty", lambda rec, doc: doc["asr"]["sentences"].clear()),
    ("languages", lambda rec, doc: doc["asr"]["sentences"][0].pop("lang")),
    ("languages", lambda rec, doc: doc["asr"]["sentences"].append({"start": 9, "end": 10, "text": " Hej.", "tokens": []})),
    ("without its words' times", lambda rec, doc: doc["asr"]["sentences"][0].pop("tokens")),
    ("without its words' times", lambda rec, doc: doc["asr"]["sentences"][0]["tokens"].pop()),
    ("out of order", lambda rec, doc: doc["asr"]["sentences"][0]["tokens"][3].update(start=0.1)),
    ("out of order", lambda rec, doc: [w.update(start=1.0, end=1.0) for w in doc["asr"]["sentences"][0]["tokens"]]),
    ("in a turn at", lambda rec, doc: doc["asr"]["sentences"][0].update(start=0.6)),
    ("in a turn at", lambda rec, doc: doc["asr"]["sentences"][0].update(end=3.0)),
])
def test_a_transcript_that_is_not_norwegian_fails(says, broken):
    rec, doc = norwegian()
    broken(rec, doc)
    with pytest.raises(AssertionError, match=says):
        check_norwegian_transcript(rec, doc, CHILDREN, REF)


def test_wrong_words_or_no_child_fail():
    with pytest.raises(AssertionError, match="words wrong"):
        check_norwegian_transcript(*norwegian("Hvis du önsker att vara i närheten, må du komma tidigt."), CHILDREN, REF)
    with pytest.raises(AssertionError, match="child wasn't seen"):
        check_norwegian_transcript(*norwegian(), CHILDREN[:1], REF)


def test_norwegian_failed_is_a_fallback_on_every_route():
    rec = norwegian()[0]
    check_route(rec, None, "x")
    for code in ("norwegian_failed", "thai_failed", "pack_broken"):
        with pytest.raises(AssertionError, match=code):
            check_route({**rec, "warnings": [{"code": code}]}, None, "x")


# ---- an English clip, without and with nb
def english(folder: Path, *notes: str) -> tuple[dict, Path]:
    folder.mkdir()
    doc = {"asr": {"sentences": [{"start": 0.0, "end": 1.0, "text": " Good morning."}]}, "rttm": "SPEAKER x\n",
           "turns": [{"label": "speaker_0", "display": "Speaker 1", "start": 0.0, "end": 1.0, "text": "Good morning."}],
           "displays": {"speaker_0": "Speaker 1"}, "options": {"lang": ["en"]}}
    (folder / "x (transcript).json").write_text(json.dumps(doc), encoding="utf-8")
    (folder / "x.txt").write_text("Speaker 1: Good morning.\n", encoding="utf-8")
    (folder / "x.asr.json").write_text(json.dumps(doc["asr"]), encoding="utf-8")
    return {"engines": {"asr_tag": CORE}, "signals": {}, "warnings": [], "notes": [{"code": c} for c in notes]}, folder


def test_an_english_clip_left_alone_passes(tmp_path):
    plain, asked = english(tmp_path / "a"), english(tmp_path / "b", "norwegian_none")
    same_but_for_norwegian(plain, asked, CHILDREN, "x")


def _doc(d: Path, **change) -> None:
    p = d / "x (transcript).json"
    p.write_text(json.dumps({**json.loads(p.read_text(encoding="utf-8")), **change}), encoding="utf-8")


@pytest.mark.parametrize("says, broken", [
    ("notes", lambda plain, asked, d: asked["notes"].clear()),
    ("notes", lambda plain, asked, d: plain["notes"].append({"code": "norwegian_none"})),
    ("norwegian_failed", lambda plain, asked, d: asked["warnings"].append({"code": "norwegian_failed"})),
    ("tags", lambda plain, asked, d: asked["engines"].update(asr_tag=f"{CORE}+whisper-large-v3-norwegian")),
    ("x.txt.* changed", lambda plain, asked, d: (d / "x.txt").write_text("Speaker 1: God morgen.\n", encoding="utf-8")),
    ("sidecars", lambda plain, asked, d: (d / "x.asr.json").unlink()),
    ("sidecars", lambda plain, asked, d: (d / "x.norwegian.json").write_text("{}", encoding="utf-8")),
    ("'asr'.* changed", lambda plain, asked, d: _doc(d, asr={"sentences": []})),
    ("'turns'.* changed", lambda plain, asked, d: _doc(d, turns=[])),
    ("'displays'.* changed", lambda plain, asked, d: _doc(d, displays={})),
    ("'rttm'.* changed", lambda plain, asked, d: _doc(d, rttm="")),
])
def test_an_english_clip_that_changed_fails(tmp_path, says, broken):
    plain, asked = english(tmp_path / "a"), english(tmp_path / "b", "norwegian_none")
    broken(plain[0], asked[0], asked[1])
    with pytest.raises(AssertionError, match=says):
        same_but_for_norwegian(plain, asked, CHILDREN, "x")


def test_an_english_clip_whose_step_never_ran_fails(tmp_path):
    with pytest.raises(AssertionError, match="child wasn't seen"):
        same_but_for_norwegian(english(tmp_path / "a"), english(tmp_path / "b", "norwegian_none"), CHILDREN[:1], "x")


# ---- the clip: tools/fetch_test_audio.py finds it by its samples
def float_wav(samples: list[float]) -> bytes:
    """A WAV as FLEURS has them: 32-bit float, 16 kHz, mono, a 58-byte header."""
    data = array.array("f", samples).tobytes()
    return (b"RIFF" + struct.pack("<I", 50 + len(data)) + b"WAVEfmt " + struct.pack("<IHHIIHHH", 18, 3, 1, 16000, 64000, 4, 32, 0)
            + b"fact" + struct.pack("<II", 4, len(samples)) + b"data" + struct.pack("<I", len(data)) + data)


@pytest.fixture
def archive(monkeypatch):
    """The fetch tool with one made-up Norwegian clip pinned, and a FLEURS that holds it between two others."""
    tool = conftest._fetch_tool()
    want = [0.0, 0.5, -0.5, 1.0, -1.0, 1.5 / 32768, 2.5 / 32768, -1.5 / 32768]
    clip = tool.wav_bytes(struct.pack("<8h", 0, 16384, -16384, 32767, -32768, 2, 3, -1))
    pins = copy.deepcopy(tool.AUDIO)
    pins[NORWEGIAN_CLIP].update(bytes=len(clip), sha256=tool.sha256_bytes(clip))
    pins[f"{NORWEGIAN_CLIP}-ref"].update(bytes=len(REF.encode()), sha256=tool.sha256_bytes(REF.encode()))
    monkeypatch.setattr(tool, "AUDIO", pins)
    members = {"test/1.wav": float_wav([0.25] * 8), "test/2.wav": b"\0" * 90, "test/3.wav": float_wav(want),
               "test/4.wav": float_wav([0.1] * 5)}
    tsv = f"7\t1.wav\tNoe annet.\tnoe annet\n8\t3.wav\t{REF}\thvis\n"

    class Reply(io.BytesIO):
        status, headers = 200, {"Content-Length": "123"}

    def urlopen(req, timeout):
        if req.full_url.endswith("/nb_no/test.tsv"):
            return Reply(tsv.encode("utf-8"))
        assert req.full_url.endswith("/nb_no/audio/test.tar.gz"), req.full_url
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for name, data in members.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        return Reply(buf.getvalue())
    monkeypatch.setattr(tool.urllib.request, "urlopen", urlopen)
    return tool, members, clip


def test_the_clip_is_found_by_its_samples(archive, tmp_path):
    tool, _, clip = archive
    keys = ["--only", NORWEGIAN_CLIP, "--only", f"{NORWEGIAN_CLIP}-ref"]
    assert tool.main(["--root", str(tmp_path), *keys]) == 0
    folder = tmp_path / "fleurs" / "fl" / "nb_no"
    assert (folder / "1825-0128.wav").read_bytes() == clip
    assert (folder / "1825-0128.ref").read_text(encoding="utf-8") == REF
    assert sorted(p.name for p in folder.iterdir()) == ["1825-0128.ref", "1825-0128.wav"]
    assert tool.main(["--root", str(tmp_path), "--check", *keys]) == 0


def test_only_a_float_clip_is_converted(archive):
    tool, members, clip = archive
    assert tool.as_16_bit(members["test/3.wav"]) == clip
    assert tool.as_16_bit(clip) is None and tool.as_16_bit(members["test/2.wav"]) is None


def test_a_clip_or_text_that_is_not_there_is_said(archive, tmp_path, capsys):
    tool, members, _ = archive
    members["test/3.wav"] = float_wav([0.0, 0.5, -0.5, 1.0, -1.0, 0.0, 0.0, 0.0])
    assert tool.main(["--root", str(tmp_path), "--only", NORWEGIAN_CLIP]) == 1
    assert "nb_no: 1 clips weren't in the archive" in capsys.readouterr().err
    tool.AUDIO[f"{NORWEGIAN_CLIP}-ref"]["sha256"] = "0" * 64
    assert tool.main(["--root", str(tmp_path), "--only", f"{NORWEGIAN_CLIP}-ref"]) == 1
    assert "no line of nb_no's test.tsv has this text" in capsys.readouterr().err
    assert not (tmp_path / "fleurs").exists()


def test_the_fixtures_do_not_ask_for_the_norwegian_clip(monkeypatch, tmp_path):
    asked = []

    def pinned(key):
        asked.append(key)
        return tmp_path / "ami" / "x.wav"
    monkeypatch.setattr("models_support.bench_module",
                        lambda name: type("Fixtures", (), {"build": staticmethod(lambda *a: 0)}))
    build_fixtures(pinned, tmp_path / "out")
    assert "fleurs-hu_hu-1660" in asked and not any("nb_no" in k for k in asked)


# ---- scripts/models-local.sh asks for the packs
@pytest.mark.skipif(not Path("/bin/bash").exists(), reason="a bash script")
def test_the_models_gate_names_the_missing_packs(tmp_path):
    fake = tmp_path / "bin"
    fake.mkdir()
    for name, says in (("uname", 'case "$1" in -s) echo Darwin;; *) echo arm64;; esac'), ("sysctl", "echo 0"),
                       ("python", 'echo "past the packs" >&2; exit 1')):
        (fake / name).write_text(f"#!/bin/sh\n{says}\n", encoding="utf-8")
        (fake / name).chmod(0o755)
    packs = tmp_path / "data" / "packs"
    packs.mkdir(parents=True)
    env = {"PATH": f"{fake}:{os.environ['PATH']}", "AUDIOINTAKE_TEST_HOME": str(tmp_path / "data"), "PYTHON": str(fake / "python")}

    def gate() -> str:
        r = subprocess.run(["/bin/bash", str(REPO / "scripts" / "models-local.sh")], env=env, capture_output=True, text=True)
        assert r.returncode == 1
        return r.stderr
    for pack in ("core", "hu", "th"):
        (packs / f"{pack}.json").write_text("{}", encoding="utf-8")
    assert "lacks the packs: nb." in gate() and "--pack hu --pack th --pack nb" in gate()
    (packs / "nb.json").write_text("{}", encoding="utf-8")
    assert "lacks the packs" not in gate() and "past the packs" in gate()
