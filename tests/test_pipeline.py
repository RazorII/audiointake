"""transcribe, apply and relabel on fakes: the steps, every classic sidecar row, warnings, inputs, resume, plan."""
from __future__ import annotations

import dataclasses
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import conftest
import pytest

from audiointake import __version__, errors, fsutil, outputs, pipeline, platforms, record, render, voices

from fakes import CANARY, audio, cli, cli_json, stub_steps, use_fakes, voiceprint

GAPFILL = "parakeet-ultra-mlx+parakeet-tdt-0.6b-v3-gapfill"
A, B, C = "Vandrel Oskel", "Nirvo Crondi", "Quibbet Lumvar"


@pytest.fixture
def fx(monkeypatch, tmp_path):
    stub_steps.CALLS.clear()
    return use_fakes(monkeypatch, tmp_path)


def voices_dir() -> Path:
    return platforms.data_dir() / "voices"


def run(capsys, *args):
    code, obj, err = cli_json(capsys, "transcribe", *args)
    return code, obj["records"], err


def codes(rec, key="warnings"):
    return [w["code"] for w in rec[key]]


def diarmeta(folder: Path, stem: str) -> str:
    return (folder / f"{stem}.diarmeta.txt").read_text(encoding="utf-8")


# --------------------------------------------------------------------------- the basic run
def test_default_run_writes_md_and_json(fx, tmp_path, capsys):
    a = audio(tmp_path / "Team sync.m4a")
    code, recs, err = run(capsys, a)
    assert code == 0
    rec = recs[0]
    assert rec["status"] == "done" and rec["exit"] == 0 and rec["command"] == "transcribe"
    md, js = tmp_path / "Team sync (transcript).md", tmp_path / "Team sync (transcript).json"
    assert {o["path"] for o in rec["outputs"]} == {str(md), str(js)}
    for o in rec["outputs"]:
        assert fsutil.sha256_file(o["path"]) == o["sha256"]
    text = md.read_text()
    assert text.startswith("# Team sync\n\n") and "· 2 speakers (0 named)" in text and "**Speaker 1** [00:00]" in text
    doc = json.loads(js.read_text())
    assert outputs.seal_ok(js.read_bytes())
    assert doc["record_id"] == rec["id"] and doc["engines"]["asr_tag"] == GAPFILL
    # the version that wrote the file, right after the record that names the run (docs/transcript-json.md)
    assert doc["tool"] == {"version": __version__} == rec["tool"]
    assert list(doc)[:5] == ["format", "version", "seal", "record_id", "tool"]
    assert doc["outputs"] == [{"kind": "md", "name": md.name, "sha256": fsutil.sha256_file(md)}]
    assert doc["displays"] == {"speaker_0": "Speaker 1", "speaker_1": "Speaker 2"}
    assert doc["rttm"].startswith("SPEAKER Team sync.16k 1 ")
    assert "1 of 1: Team sync.m4a: transcribing" in err and "1 of 1: Team sync.m4a: speakers" in err
    assert stub_steps.CALLS[-1]["template"] == "Team sync" and stub_steps.CALLS[-1]["fmt"] == "all"
    assert stub_steps.CALLS[-1]["duration_s"] == pytest.approx(60.0)
    assert list((platforms.cache_dir() / "work").iterdir()) == []      # the run's work folder is gone
    assert record.speed_median("core") is not None


def test_txt_and_sidecars(fx, tmp_path, capsys):
    a = audio(tmp_path / "Call.m4a")
    code, recs, _ = run(capsys, a, "--format", "txt,sidecars")
    assert code == 0
    names = sorted(Path(o["path"]).name for o in recs[0]["outputs"])
    assert names == ["Call (transcript).txt", "Call.asr.json", "Call.diar.rttm", "Call.diarmeta.txt", "Call.txt"]
    assert (tmp_path / "Call.txt").read_bytes() == (tmp_path / "Call (transcript).txt").read_bytes()
    assert (tmp_path / "Call.txt").read_text().startswith("Speaker 1: ")
    assert diarmeta(tmp_path, "Call") == (f"speakers=2 runs=1 threshold=0.4 engine=fluidaudio-v0.18.0-nemotron3-offline "
                                          f"spatial=no asr={GAPFILL} named=-\n")
    assert json.loads((tmp_path / "Call.asr.json").read_text())["sentences"]
    assert (tmp_path / "Call.diar.rttm").read_text().startswith("SPEAKER Call.16k 1 ")
    kinds = {o["kind"] for o in recs[0]["outputs"]}
    assert kinds == {"txt", "sidecar"}


# --------------------------------------------------------------------------- every classic diarmeta row
ROWS = [
    # id, setup, desc, speakers=, runs=, named=, .diar.rttm?, .speakers.json?, prints?, extra warning
    ("no-fluidaudiocli", {"fluidaudio": False}, {}, "?", "-", "-", False, False, True, "no_speaker_labels"),
    ("diar-wav-failed", {}, {"fail": {"diar_wav": 1}}, "?", "-", "-", False, False, True, "speakers_failed"),
    ("diarize-failed", {}, {"fail": {"diarize": "exit"}}, "?", "-", "-", False, False, True, "speakers_failed"),
    ("diarize-failed-left-a-file", {}, {"fail": {"diarize": "partial"}}, "?", "-", "-", True, False, True,
     "speakers_failed"),
    ("empty-rttm", {}, {"fail": {"diarize": "empty"}}, "0", "1", "-", False, False, True, None),
    ("diarize-ok-no-file", {}, {"fail": {"diarize": "nofile"}}, "0", "1", "-", False, False, True, None),
    ("counting-crashed", {}, {"fail": {"diarize": "malformed"}, "match": {"speaker_0": A}}, "0", "1", A, True, True,
     True, "merge_failed"),
    ("no-voiceprints", {}, {}, "2", "1", "-", True, False, False, None),
    ("speaker-id-failed", {}, {"fail": {"match": "exit"}}, "2", "1", "-", True, False, True, "speakers_failed"),
    ("speaker-id-failed-left-a-file", {}, {"fail": {"match": "partial"}}, "2", "1", "-", True, True, True,
     "speakers_failed"),
    ("nobody-named", {}, {}, "2", "1", "-", True, True, True, None),
    ("named", {}, {"match": {"speaker_0": A, "speaker_1": B}}, "2", "1", f"{B},{A}", True, True, True, None),
    ("names-unreadable", {}, {"fail": {"match": "garbage"}}, "2", "1", "?", True, True, True, None),
    ("names-missing", {}, {"fail": {"match": "nofile"}}, "2", "1", "?", True, False, True, None),
]


@pytest.mark.parametrize("row", ROWS, ids=[r[0] for r in ROWS])
def test_every_diarmeta_row(monkeypatch, tmp_path, capsys, row):
    rid, setup, desc, spk, runs, named, has_rttm, has_spk, prints, warn = row
    use_fakes(monkeypatch, tmp_path, **setup)
    if prints:
        voiceprint(voices_dir(), A)
        voiceprint(voices_dir(), B)
        voiceprint(voices_dir(), C)
    a = audio(tmp_path / "Row.m4a", **desc)
    code, recs, _ = run(capsys, a, "--format", "sidecars")
    assert code == 0, recs[0]["error"]
    line = diarmeta(tmp_path, "Row")
    assert line == (f"speakers={spk} runs={runs} threshold=0.4 engine=fluidaudio-v0.18.0-nemotron3-offline "
                    f"spatial=no asr={GAPFILL} named={named}\n")
    assert (tmp_path / "Row.diar.rttm").exists() == has_rttm
    assert (tmp_path / "Row.speakers.json").exists() == has_spk
    assert (tmp_path / "Row.txt").exists() and (tmp_path / "Row.asr.json").exists()
    rec = recs[0]
    if warn:
        assert warn in codes(rec)
    else:
        assert not {"speakers_failed", "merge_failed"} & set(codes(rec))
    txt = (tmp_path / "Row.txt").read_text()
    if warn == "merge_failed":
        assert ":" not in txt.split(" ", 1)[0] and txt.count("\n") == 1      # the ensemble's one-line text
    if rid == "named":
        assert txt.startswith(f"{A}: ") or txt.startswith(f"{B}: ")


def test_spatial_follows_any_four_channel_stream(fx, tmp_path, capsys):
    a = audio(tmp_path / "Memo.qta", channels=[2, 4])
    code, recs, _ = run(capsys, a, "--format", "sidecars")
    assert " spatial=yes " in diarmeta(tmp_path, "Memo")
    assert recs[0]["input"]["spatial"] == "yes" and recs[0]["input"]["channels"] == [2, 4]


# --------------------------------------------------------------------------- Apple Positional Audio
APAC_DEFAULT = {"channels": [2, 2], "streams": [{"codec": "alac", "default": False},
                                                {"codec": "apple_apac", "default": True}]}
AAC_DEFAULT = {"channels": [2, 4], "streams": [{"codec": "aac", "default": True},
                                               {"codec": "apple_apac", "default": False}]}


@pytest.fixture
def argvs(monkeypatch):
    """Every command line the run starts, in order."""
    from audiointake import proc
    seen: list[list[str]] = []
    real = proc.run

    def run(cmd, *a, **kw):
        seen.append([os.fspath(x) for x in cmd])
        return real(cmd, *a, **kw)
    monkeypatch.setattr(proc, "run", run)
    return seen


def _copies(seen):
    return [c for c in seen if "copy" in c]


@pytest.mark.parametrize("ffprobe", [True, False])
def test_a_default_apac_stream_is_read_from_a_copy(monkeypatch, tmp_path, capsys, argvs, ffprobe):
    stub_steps.CALLS.clear()
    use_fakes(monkeypatch, tmp_path, ffprobe=ffprobe)
    a = audio(tmp_path / "Room 4.mp4", **APAC_DEFAULT)
    code, recs, _ = run(capsys, a, "--format", "md,json,sidecars")
    rec = recs[0]
    assert code == 0 and rec["status"] == "done" and codes(rec) == []
    # what the run writes and says is the recording's own
    assert rec["input"]["path"] == str(a) and rec["input"]["sha256"] == fsutil.sha256_file(a)
    assert rec["input"]["channels"] == [2, 2] and rec["input"]["spatial"] == "yes"
    assert {Path(o["path"]).name for o in rec["outputs"]} >= {"Room 4 (transcript).md", "Room 4.diarmeta.txt"}
    assert " spatial=yes " in diarmeta(tmp_path, "Room 4") and "speakers=2" in diarmeta(tmp_path, "Room 4")
    assert (tmp_path / "Room 4 (transcript).md").read_text().startswith("# Room 4\n")
    # the steps read a copy of the one stream ffmpeg can decode, made once in the work folder
    copies = _copies(argvs)
    assert len(copies) == 1 and copies[0][copies[0].index("-map") + 1] == "0:a:0"
    assert copies[0][copies[0].index("-i") + 1] == str(a)
    copy = copies[0][-1]
    assert Path(copy).name == pipeline.AUDIO_COPY and Path(copy).parent.name == "001"       # this input's folder
    assert Path(copy).is_relative_to(platforms.cache_dir() / "work")
    assert stub_steps.CALLS[-1]["audio"] == copy and stub_steps.CALLS[-1]["template"] == "Room 4"
    diar = [c for c in argvs if c[-1].endswith(".16k.wav")]
    assert diar and all(c[c.index("-i") + 1] == copy for c in diar)
    assert not any(str(a) in c for c in argvs if c is not copies[0] and "-show_entries" not in c
                   and "-hide_banner" not in c)                 # nothing else decodes the recording itself
    log = Path(rec["log"]).read_text(encoding="utf-8")
    assert "reading audio stream 0 instead" in log and CANARY not in log
    assert list((platforms.cache_dir() / "work").iterdir()) == []      # the copy went with the work folder


@pytest.mark.parametrize("desc", [AAC_DEFAULT, {"channels": [2]}, {"channels": [2, 4]}],
                         ids=["aac_default", "plain", "two_streams"])
def test_a_decodable_default_runs_on_the_recording_itself(fx, tmp_path, capsys, argvs, desc):
    a = audio(tmp_path / "Memo.qta", **desc)
    code, recs, _ = run(capsys, a, "--format", "sidecars")
    assert code == 0 and codes(recs[0]) == []
    assert stub_steps.CALLS[-1]["audio"] == str(a)
    assert _copies(argvs) == [] and not any("-map" in c for c in argvs)
    assert not any(x.endswith(".mka") for c in argvs for x in c)
    assert all(c[c.index("-i") + 1] == str(a) for c in argvs if "-i" in c and c[-1].endswith(".16k.wav"))


def test_a_failed_copy_is_decode_failed_for_the_recording(fx, tmp_path, capsys, argvs):
    a = audio(tmp_path / "Room 4.mp4", **APAC_DEFAULT, fail={"stream_copy": 1})
    code, recs, _ = run(capsys, a)
    rec = recs[0]
    assert code == 1 and rec["error"]["code"] == "decode_failed" and rec["outputs"] == []
    assert "Room 4.mp4" in rec["error"]["message"] and pipeline.AUDIO_COPY not in rec["error"]["message"]
    assert len(_copies(argvs)) == 1 and stub_steps.CALLS == []        # nothing was transcribed
    assert "copying audio stream 0 failed (exit 1)" in Path(rec["log"]).read_text(encoding="utf-8")
    assert not (tmp_path / "Room 4 (transcript).md").exists()
    assert list((platforms.cache_dir() / "work").iterdir()) == []


def test_apac_alone_is_decode_failed(fx, tmp_path, capsys, argvs):
    a = audio(tmp_path / "Room 4.mp4", channels=[2], streams=[{"codec": "apple_apac", "default": True}])
    code, recs, _ = run(capsys, a)
    assert code == 1 and recs[0]["error"]["code"] == "decode_failed"
    assert "Room 4.mp4" in recs[0]["error"]["message"] and recs[0]["input"]["spatial"] == "yes"
    assert _copies(argvs) == []                               # no other stream to read
    assert stub_steps.CALLS[-1]["audio"] == str(a)


# --------------------------------------------------------------------------- failures of the first model
@pytest.mark.parametrize("how", ["exit", "partial"])
def test_asr_failed_writes_nothing(fx, tmp_path, capsys, how):
    a = audio(tmp_path / "Bad.m4a", fail={"primary": how})
    code, recs, err = run(capsys, a)
    assert code == 1
    assert recs[0]["error"]["code"] == "asr_failed" and recs[0]["status"] == "failed" and recs[0]["outputs"] == []
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == ["Bad.m4a"]
    assert recs[0]["log"] in recs[0]["error"]["message"]
    assert "fake parakeet:" in Path(recs[0]["log"]).read_text()               # the child's stderr tail is logged


def test_decode_failed(fx, tmp_path, capsys):
    a = audio(tmp_path / "Bad.m4a", fail={"decode": 1})
    code, recs, _ = run(capsys, a)
    assert code == 1 and recs[0]["error"]["code"] == "decode_failed"


def test_human_output(fx, tmp_path, capsys):
    a = audio(tmp_path / "Team sync.m4a")
    b = audio(tmp_path / "Bad.m4a", fail={"primary": "exit"})
    code, out, err = cli(capsys, "transcribe", a, b)
    assert code == 1
    assert "Team sync.m4a: 0:01:00, 2 speakers (0 named). Files: Team sync (transcript).md" in out
    assert "Bad.m4a: Transcribing Bad.m4a failed, so nothing was written for it." in err


# --------------------------------------------------------------------------- warnings from the ensemble
def test_fill_failed(fx, tmp_path, capsys):
    code, recs, _ = run(capsys, audio(tmp_path / "x.m4a", fail={"fill": "exit"}), "--format", "sidecars")
    assert "fill_failed" in codes(recs[0]) and recs[0]["engines"]["asr_tag"] == "parakeet-ultra-mlx"
    assert "asr=parakeet-ultra-mlx named" in diarmeta(tmp_path, "x")


def test_hungarian_vote_failed_and_thai_failed(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a", ensemble={"hu_route": "vote_failed", "thai": {"screened": True, "failed": True}})
    code, recs, _ = run(capsys, a, "--format", "sidecars")
    assert {"hungarian_vote_failed", "thai_failed"} <= set(codes(recs[0]))
    assert "asr=parakeet-ultra-mlx+hu-failed+th-failed named" in diarmeta(tmp_path, "x")


def test_detected_hungarian_without_the_pack(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a", ensemble={"hu_route": "no_pack", "hu_share": 0.31})
    code, recs, _ = run(capsys, a)
    rec = recs[0]
    w = next(x for x in rec["warnings"] if x["code"] == "pack_not_installed")
    assert w["params"]["reason"] == "detected" and w["params"]["code"] == "hu" and w["params"]["size"] == 3.1
    assert w["message"].startswith("About 31 % of the words in this recording look Hungarian.")
    assert f"apply {rec['id']} --lang hu" in w["message"]
    offer = next(o for o in rec["offers"] if o["kind"] == "language")
    assert offer["options"] == ["hu"] and offer["apply_flag"] == "--lang"
    assert offer["summary"][0].startswith("Hungarian is read better with the Hungarian pack")


def test_unsupported_language(fx, tmp_path, capsys):
    wl = [["cy", 0.9]] * 3 + [["is", 0.8]] * 2 + [["en", 0.95]] * 3
    a = audio(tmp_path / "x.m4a", ensemble={"thai": {"screened": True, "windows": 8, "window_langs": wl,
                                                     "lang_names": {"cy": "Welsh", "en": "English", "is": "Icelandic"}}})
    code, recs, _ = run(capsys, a)
    w = next(x for x in recs[0]["warnings"] if x["code"] == "unsupported_language")
    assert code == 0
    assert (w["params"]["code"], w["params"]["language"], w["params"]["share"]) == ("cy", "Welsh", 62.5)
    assert w["message"] == ("Much of x.m4a sounds like Welsh, which audiointake doesn't read, so its transcript "
                            "there is probably wrong.")


def test_unsupported_language_cut_offs():
    from audiointake.contracts import ThaiSummary
    from audiointake.pipeline import LANG_WARN_F, LANG_WARN_K, LANG_WARN_P, unsupported_language as u

    def s(wl, thai_windows=0):
        return ThaiSummary(True, windows=len(wl), thai_windows=thai_windows, window_langs=wl)
    assert (LANG_WARN_K, LANG_WARN_F, LANG_WARN_P) == (4, 0.5, 0.7)            # measured and agreed 2026-12-18
    assert u(s([("ar", 0.7)] * 4)) == ("ar", 100.0)
    assert u(s([("ar", 0.99)] * 3)) is None                                     # fewer than K
    assert u(s([("ar", 0.69)] * 9)) is None                                     # under P_MIN
    assert u(s([("ar", 0.9)] * 4 + [("de", 0.9)] * 5)) is None                  # 44 %: under F
    assert u(s([("ar", 0.9)] * 4 + [("de", 0.9)] * 4)) == ("ar", 50.0)
    assert u(s([("de", 0.99)] * 9)) is None and u(s([])) is None              # read languages, nothing screened
    assert u(s([("vi", 0.99)] * 6 + [("th", 0.9)] * 2, thai_windows=2)) is None  # Thai found: THAI_LIKE don't count
    assert u(s([("vi", 0.99)] * 6 + [("en", 0.9)] * 2)) == ("vi", 75.0)       # no Thai: Vietnamese is Vietnamese
    assert u(s([("is", 0.8)] * 2 + [("cy", 0.9)] * 2 + [("sv", 0.9)])) == ("cy", 80.0)  # a tie goes to the surer one
    assert u(s([("no", 0.99)] * 6 + [("nn", 0.99)] * 6)) is None                # Norwegian is read: norwegian_heard


def test_thai_found_without_the_pack(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a", ensemble={"thai": {"screened": True, "screen_only": True, "thai_windows": 2}})
    code, recs, _ = run(capsys, a, "--format", "sidecars")
    w = next(x for x in recs[0]["warnings"] if x["code"] == "pack_not_installed")
    assert w["params"]["code"] == "th" and w["message"].startswith("Part of this recording is Thai")
    assert f"asr={GAPFILL} named" in diarmeta(tmp_path, "x")                     # screen-only: no tag change
    assert recs[0]["signals"]["thai_windows"] == 2


def test_detected_pack_without_room(monkeypatch, tmp_path, capsys):
    use_fakes(monkeypatch, tmp_path, free_bytes=1e9)
    code, recs, _ = run(capsys, audio(tmp_path / "x.m4a", ensemble={"hu_route": "no_pack", "hu_share": 0.4}))
    w = next(x for x in recs[0]["warnings"] if x["code"] == "pack_not_installed")
    assert w["params"]["reason"] == "no_room"
    assert w["message"] == "Hungarian was detected, but its pack needs 3.8 GB and this Mac has 1 GB free, so the core models read it."
    assert not [o for o in recs[0]["offers"] if o["kind"] == "language"]


# --------------------------------------------------------------------------- --lang
def test_lang_without_its_pack_warns_and_never_downloads(fx, tmp_path, capsys, network_attempts):
    code, recs, _ = run(capsys, audio(tmp_path / "x.m4a"), "--lang", "hu")
    assert code == 0
    w = next(x for x in recs[0]["warnings"] if x["code"] == "pack_not_installed")
    assert w["params"]["reason"] == "asked" and w["params"]["code"] == "hu"
    assert w["message"].startswith("You asked for Hungarian, but its pack isn't installed")
    assert [o["options"] for o in recs[0]["offers"] if o["kind"] == "language"] == [["hu"]]
    assert ("resolve", {"need": {"hu_vote"}, "voices_dir": voices_dir(), "names": True, "speakers": True}) in fx.calls
    assert not [c for c in fx.calls if c[0] == "install"]
    assert network_attempts == []
    assert stub_steps.CALLS[-1]["force_lang"] == "hu"
    assert recs[0]["options"]["lang"] == ["hu"]


def test_lang_hu_forces_the_vote_with_the_pack(monkeypatch, tmp_path, capsys):
    use_fakes(monkeypatch, tmp_path, packs=("core", "hu"))
    stub_steps.CALLS.clear()
    code, recs, _ = run(capsys, audio(tmp_path / "x.m4a"), "--lang", "hu")
    assert recs[0]["engines"]["asr_tag"] == "whisper-large-v3+ultra/v3-vote" and recs[0]["warnings"] == []
    code, recs, _ = run(capsys, audio(tmp_path / "y.m4a"), "--lang", "hu,en")
    assert stub_steps.CALLS[-1]["force_lang"] is None
    code, recs, _ = run(capsys, audio(tmp_path / "z.m4a"), "--lang", "th")
    assert stub_steps.CALLS[-1]["force_lang"] is None


@pytest.mark.parametrize("value", ["xx", "en,zz"])
def test_unknown_language(fx, tmp_path, capsys, value):
    code, obj, _ = cli_json(capsys, "transcribe", audio(tmp_path / "x.m4a"), "--lang", value)
    assert code == 2 and obj["error"]["code"] == "unknown_language" and obj["records"] == []
    assert "It reads bg, cs, da" in obj["error"]["message"]


# --------------------------------------------------------------------------- speakers and names
def test_speaker_count_differs_and_cap(fx, tmp_path, capsys):
    code, recs, _ = run(capsys, audio(tmp_path / "x.m4a"), "--speakers", "3")
    w = next(x for x in recs[0]["warnings"] if x["code"] == "speaker_count_differs")
    assert w["params"]["expected"] == 3 and w["params"]["found"] == 2
    assert f"audiointake relabel {recs[0]['id']} --label speaker_K --name NAME" in w["message"]
    code, recs, _ = run(capsys, audio(tmp_path / "y.m4a", speakers=8, sentences=40, turn=[0.5, 1.5]), "--speakers", "8")
    assert codes(recs[0]) == ["speaker_cap"]


def test_no_names_and_no_speakers(fx, tmp_path, capsys):
    voiceprint(voices_dir(), A)
    a = audio(tmp_path / "x.m4a", match={"speaker_0": A})
    code, recs, _ = run(capsys, a, "--no-names", "--format", "md,sidecars")
    assert not (tmp_path / "x.speakers.json").exists() and recs[0]["speakers"][0].get("name") is None
    assert recs[0]["options"]["names"] is False
    b = audio(tmp_path / "y.m4a")
    code, recs, _ = run(capsys, b, "--no-speakers", "--format", "md,sidecars")
    assert recs[0]["warnings"] == [] and recs[0]["speakers"] == []
    assert diarmeta(tmp_path, "y").startswith("speakers=? runs=- ")
    md = (tmp_path / "y (transcript).md").read_text()
    assert "speaker" not in md.splitlines()[2] and "**" not in md
    assert [c for c in fx.calls if c[0] == "resolve"][-1][1]["speakers"] is False


def test_names_from_a_custom_folder(fx, tmp_path, capsys):
    other = tmp_path / "prints"
    voiceprint(other, A)
    a = audio(tmp_path / "x.m4a", match={"speaker_1": A})
    code, recs, _ = run(capsys, a, "--voices", other)
    rec = recs[0]
    assert rec["options"]["voices"] == "custom"
    assert [s["name"] for s in rec["speakers"] if s.get("name")] == [A]
    doc = json.loads((tmp_path / "x (transcript).json").read_text())
    assert doc["speakers"] == {"speaker_1": {"name": A, "score": 0.71, "speech_s": 13.5, "why": "named"}}
    assert doc["displays"]["speaker_1"] == A
    assert "· 2 speakers (1 named)" in (tmp_path / "x (transcript).md").read_text()


def test_voiceprint_folder_notes(fx, tmp_path, capsys):
    voiceprint(voices_dir(), A)
    voiceprint(voices_dir(), B, model_sha256="f" * 64)
    (voices_dir() / "notes.json").write_text("[1, 2]")
    (voices_dir() / ".hidden.json").write_text("{}")
    code, recs, _ = run(capsys, audio(tmp_path / "x.m4a"))
    notes = {n["code"]: n for n in recs[0]["notes"]}
    assert notes["voices_model_mismatch"]["params"]["count"] == 1
    assert notes["voices_skipped"]["params"]["count"] == 1
    assert notes["voices_skipped"]["message"] == "1 file(s) in the voiceprint folder aren't voiceprints and were skipped."


def test_a_folder_with_nobody_to_match_skips_speaker_id_quietly(fx, tmp_path, capsys):
    """Only prints of another model, or files that aren't prints: speaker ID has nobody to match, so it doesn't
    run (the notes say why nobody was named); it no longer runs, fails and warns on every recording."""
    voiceprint(voices_dir(), B, model_sha256="f" * 64)
    (voices_dir() / "notes.json").write_text("[1, 2]")
    code, recs, _ = run(capsys, audio(tmp_path / "x.m4a"), "--format", "sidecars")
    assert code == 0 and "speakers_failed" not in codes(recs[0])
    assert {"voices_model_mismatch", "voices_skipped"} <= set(codes(recs[0], "notes"))
    assert diarmeta(tmp_path, "x").endswith(" named=-\n") and not (tmp_path / "x.speakers.json").exists()


def test_remember_offer_for_unnamed_labels_with_enough_speech(fx, tmp_path, capsys):
    voiceprint(voices_dir(), A)
    a = audio(tmp_path / "x.m4a", sentences=40, match={"speaker_0": A})
    code, recs, _ = run(capsys, a)
    rec = recs[0]
    offer = next(o for o in rec["offers"] if o["kind"] == "remember")
    assert offer["options"] == ["speaker_1"] and offer["apply_flag"] is None
    assert offer["summary"][0].startswith("speaker_1 has 13.5 s of clear speech.")
    assert f"--from {rec['id']} --label speaker_1" in offer["summary"][0]


# --------------------------------------------------------------------------- speech
def test_no_speech(fx, tmp_path, capsys):
    code, recs, _ = run(capsys, audio(tmp_path / "Quiet.m4a", sentences=0, speakers=0), "--format", "md,json,sidecars")
    rec = recs[0]
    assert code == 0 and codes(rec, "notes")[-1] == "no_speech"
    assert rec["notes"][-1]["message"] == "No speech was found in Quiet.m4a; its transcript is empty."
    assert (tmp_path / "Quiet.txt").read_text() == "\n"
    assert diarmeta(tmp_path, "Quiet").startswith("speakers=0 runs=1 ")


def test_speech_not_transcribed(fx, tmp_path, capsys):
    code, recs, _ = run(capsys, audio(tmp_path / "x.m4a", sentences=2, diar_duration=200))
    w = next(x for x in recs[0]["warnings"] if x["code"] == "speech_not_transcribed")
    assert w["params"]["minutes"] >= 2
    assert " min " in w["message"] and "produced no words" in w["message"]


# --------------------------------------------------------------------------- what Parakeet left out
def steps_run(argvs):
    return [a[a.index("-m") + 1].rsplit(".", 1)[1] for a in argvs if "-m" in a]


HEARD = ("Lorvin", "Embrask", "Tuvane")


def test_a_turn_without_a_word_is_read_again(fx, tmp_path, capsys, argvs):
    """The diarizer hears 12 s after the last word: those are read alone, and every output has the words."""
    quiet = audio(tmp_path / "quiet.m4a", diar_duration=40.0)
    code, recs, _ = run(capsys, quiet, "--format", "md,json,txt,sidecars,vtt")
    before = json.loads((tmp_path / "quiet (transcript).json").read_text())
    assert steps_run(argvs) == ["holes"] and "Lorvin" not in json.dumps(before)
    code, recs, _ = run(capsys, audio(tmp_path / "x.m4a", diar_duration=40.0, holes={"words": HEARD}),
                        "--format", "md,json,txt,sidecars,vtt")
    assert code == 0 and recs[0]["status"] == "done"
    for name in ("x (transcript).md", "x (transcript).json", "x (transcript).txt", "x (transcript).vtt", "x.txt", "x.asr.json"):
        assert "Tuvane" in (tmp_path / name).read_text(), name
    assert "asr=" + GAPFILL in diarmeta(tmp_path, "x")


@pytest.mark.parametrize("how", ["exit", "partial", "garbage", "nofile", "notext"])
def test_a_failed_reading_leaves_the_transcript_as_it_is(fx, tmp_path, capsys, how):
    run(capsys, audio(tmp_path / "x.m4a", diar_duration=40.0), "--format", "txt")
    code, recs, _ = run(capsys, audio(tmp_path / "y.m4a", diar_duration=40.0, holes={"words": HEARD},
                                      fail={"holes": how}), "--format", "txt")
    assert code == 0 and recs[0]["status"] == "done"
    assert (tmp_path / "y (transcript).txt").read_bytes() == (tmp_path / "x (transcript).txt").read_bytes()


def test_a_failed_merge_still_has_the_added_words(fx, tmp_path, capsys, monkeypatch):
    stub = pipeline.engine()

    def broken(*a):
        raise RuntimeError("no merge")
    monkeypatch.setattr(pipeline, "engine", lambda: SimpleNamespace(**{**vars(stub), "merge": broken}))
    code, recs, _ = run(capsys, audio(tmp_path / "x.m4a", diar_duration=40.0, holes={"words": HEARD}), "--format", "txt")
    assert "merge_failed" in codes(recs[0]) and "Tuvane" in (tmp_path / "x (transcript).txt").read_text()


def test_adding_speakers_later_never_reads_again(monkeypatch, tmp_path, capsys, argvs):
    """``apply --choice speakers`` labels the transcript that's there; it promises not to transcribe again."""
    use_fakes(monkeypatch, tmp_path, fluidaudio=False)
    _, recs, _ = run(capsys, audio(tmp_path / "x.m4a", diar_duration=40.0, holes={"words": HEARD}))
    use_fakes(monkeypatch, tmp_path)
    code, obj, _ = cli_json(capsys, "apply", recs[0]["id"], "--choice", "speakers")
    assert code == 0 and steps_run(argvs) == []
    assert any("nemotron3-diarize" in a for a in argvs) and "**Speaker 1**" in (tmp_path / "x (transcript).md").read_text()


def test_an_unsure_reading_changes_nothing_and_the_warning_stays(fx, tmp_path, capsys):
    say = {"words": HEARD, "conf": 0.8}
    code, recs, _ = run(capsys, audio(tmp_path / "x.m4a", diar_duration=600.0, holes=say), "--format", "txt")
    assert "speech_not_transcribed" in codes(recs[0]) and "Lorvin" not in (tmp_path / "x (transcript).txt").read_text()


def test_nothing_is_read_again_without_speakers_or_without_a_hole(fx, tmp_path, capsys, argvs):
    run(capsys, audio(tmp_path / "x.m4a", diar_duration=40.0, holes={"words": HEARD}), "--no-speakers")
    run(capsys, audio(tmp_path / "y.m4a", diar_duration=40.0, holes={"words": HEARD}, fail={"diarize": "empty"}))
    run(capsys, audio(tmp_path / "z.m4a", sentences=1, diar_duration=1.0, holes={"words": HEARD}))
    assert steps_run(argvs) == []


def test_untranscribed_arithmetic():
    segs = [{"start": 0.0, "dur": 100.0, "spk": "speaker_0"}, {"start": 50.0, "dur": 100.0, "spk": "speaker_1"}]
    gone, total = pipeline.untranscribed(segs, [{"start": 0, "end": 40, "text": "x"}, {"start": 60, "end": 70,
                                                                                         "text": ""}])
    assert (gone, total) == (110.0, 150.0)


def test_clean_seconds_matches_the_engines_cut():
    segs = [{"start": 0.0, "dur": 12.0, "spk": "a"}, {"start": 11.0, "dur": 4.0, "spk": "b"},
            {"start": 20.0, "dur": 1.6, "spk": "a"}]
    # a: 0.25..10.75 once b's overlap is cut: one 10 s piece, and the 0.5 s left over is under 1.5 s, as is
    # 20.25..21.35; b: 12.25..14.75 once a's overlap is cut
    assert pipeline.clean_seconds(segs, "a") == 10.0
    assert pipeline.clean_seconds(segs, "b") == pytest.approx(2.5)


# --------------------------------------------------------------------------- inputs
def test_input_problems(fx, tmp_path, capsys, monkeypatch):
    folder = tmp_path / "a folder.m4a"
    folder.mkdir()
    unreadable = audio(tmp_path / "locked.m4a")
    unreadable.chmod(0)
    notaudio = tmp_path / "words.m4a"
    notaudio.write_text("plain words, no sound")
    cloud = audio(tmp_path / "cloud.m4a")
    real = fsutil.is_dataless
    monkeypatch.setattr(fsutil, "is_dataless", lambda p: Path(p).name == "cloud.m4a" or real(p))
    try:
        code, recs, _ = run(capsys, tmp_path / "missing.m4a", folder, unreadable, notaudio, cloud)
    finally:
        unreadable.chmod(0o644)
    assert code == 2
    assert [r["error"]["code"] for r in recs] == ["input_missing", "input_not_file", "input_not_readable",
                                                  "unsupported_input", "input_not_downloaded"]
    assert all(r["status"] == "usage" and r["exit"] == 2 for r in recs)
    assert recs[1]["error"]["message"] == "a folder.m4a isn't a regular file. Pass the audio files themselves, not a folder."


def test_output_not_writable(fx, tmp_path, capsys):
    out = tmp_path / "ro"
    out.mkdir()
    out.chmod(0o500)
    try:
        code, recs, _ = run(capsys, audio(tmp_path / "x.m4a"), "--outdir", out)
    finally:
        out.chmod(0o700)
    assert code == 2 and recs[0]["error"]["code"] == "output_not_writable"
    code, recs, _ = run(capsys, audio(tmp_path / "y.m4a"), "--outdir", tmp_path / "absent")
    assert recs[0]["error"]["code"] == "output_not_writable"


def test_outdir_paths_from_and_duplicate_stems(fx, tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    (tmp_path / "a").mkdir()
    one = audio(tmp_path / "a" / "x.m4a")
    two = audio(tmp_path / "x.mp3")
    lst = tmp_path / "list.txt"
    lst.write_text(f"{two}\n\n", encoding="utf-8")
    code, recs, _ = run(capsys, one, "--paths-from", lst, "--outdir", out)
    assert code == 0
    assert sorted(p.name for p in out.iterdir()) == ["x.m4a (transcript).json", "x.m4a (transcript).md",
                                                     "x.mp3 (transcript).json", "x.mp3 (transcript).md"]


def test_paths_from_missing(fx, tmp_path, capsys):
    code, obj, _ = cli_json(capsys, "transcribe", "--paths-from", tmp_path / "nope.txt")
    assert code == 2 and obj["error"]["code"] == "input_missing"
    code, obj, _ = cli_json(capsys, "transcribe")
    assert code == 2 and obj["error"]["code"] == "bad_arguments"


def test_exit_priority_across_inputs(fx, tmp_path, capsys):
    ok = audio(tmp_path / "ok.m4a")
    bad = audio(tmp_path / "bad.m4a", fail={"primary": "exit"})
    code, recs, _ = run(capsys, ok, bad, tmp_path / "missing.m4a")
    assert [r["exit"] for r in recs] == [0, 1, 2] and code == 2
    code, recs, _ = run(capsys, bad, audio(tmp_path / "ok2.m4a"))
    assert code == 1


def test_recorded_at_sources(fx, tmp_path, capsys):
    code, recs, _ = run(capsys, audio(tmp_path / "20261116 093000 Standup.m4a"),
                        audio(tmp_path / "meta.m4a", creation_time="2026-03-04T05:06:07"), audio(tmp_path / "plain.m4a"))
    srcs = [r["input"]["recorded_at_source"] for r in recs]
    assert srcs == ["filename", "metadata", "file_date"]
    assert recs[0]["input"]["recorded_at"] == "2026-11-16T09:30:00"
    assert "recorded_at_from_file_date" in codes(recs[2], "notes") and not codes(recs[0], "notes")
    assert (tmp_path / "20261116 093000 Standup (transcript).md").read_text().splitlines()[2].startswith("2026-11-16 · ")


def test_input_changed_during_the_run(fx, tmp_path, capsys, monkeypatch):
    a = audio(tmp_path / "x.m4a")
    stub = stub_steps.namespace()

    def changing(*args, **kw):
        res = stub.transcribe(*args, **kw)
        a.write_text(a.read_text() + " ")
        return res
    monkeypatch.setattr(pipeline, "engine", lambda: SimpleNamespace(**{**vars(stub), "transcribe": changing}))
    code, recs, _ = run(capsys, a)
    assert code == 5 and recs[0]["error"]["code"] == "input_changed" and recs[0]["status"] == "stale"
    assert f"since record {recs[0]['id']} was made" in recs[0]["error"]["message"]
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == ["x.m4a"]


# --------------------------------------------------------------------------- existing outputs and resume
def test_output_exists_and_overwrite(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a")
    (tmp_path / "x (transcript).md").write_text("mine")
    code, recs, _ = run(capsys, a)
    assert code == 2 and recs[0]["error"]["code"] == "output_exists"
    assert (tmp_path / "x (transcript).md").read_text() == "mine"
    code, recs, _ = run(capsys, a, "--overwrite")
    assert code == 0 and (tmp_path / "x (transcript).md").read_text().startswith("# x")


@pytest.mark.parametrize("room", [True, False])
@pytest.mark.parametrize("lang,desc", [("hu", {"hu_route": "no_pack", "hu_share": 0.4}),
                                       ("th", {"thai": {"screened": True, "thai_windows": 2, "screen_only": True}})])
def test_a_damaged_pack_that_was_heard_isnt_called_missing(monkeypatch, tmp_path, capsys, lang, desc, room):
    """Its own warning says why it didn't read the recording. The offer repairs it, when there's room."""
    use_fakes(monkeypatch, tmp_path, packs=("core", lang), broken=(lang,), **({} if room else {"free_bytes": 1}))
    _, [rec], _ = run(capsys, audio(tmp_path / "x.m4a", ensemble=desc))
    assert codes(rec) == ["pack_broken"]
    assert [o["options"] for o in rec["offers"] if o["kind"] == "language"] == ([[lang]] if room else [])


@pytest.mark.parametrize("lang", ["hu", "th", "nb"])
def test_a_refused_run_speaks_of_no_transcript(monkeypatch, tmp_path, capsys, lang):
    """It made none, so it doesn't say which models read the recording, and offers nothing that `apply` can't do."""
    use_fakes(monkeypatch, tmp_path, packs=("core",), fluidaudio=False)
    a = audio(tmp_path / "x.m4a")
    (tmp_path / "x (transcript).md").write_text("mine")
    code, recs, _ = run(capsys, a, "--lang", lang)
    assert code == 2 and recs[0]["error"]["code"] == "output_exists"
    assert recs[0]["warnings"] == [] and recs[0]["offers"] == []
    code, recs, _ = run(capsys, a, "--lang", lang, "--overwrite")
    assert code == 0 and codes(recs[0]) == ["pack_not_installed", "no_speaker_labels"]
    assert {"speakers", "language"} <= {o["kind"] for o in recs[0]["offers"]}


def test_a_failed_run_speaks_of_no_transcript(monkeypatch, tmp_path, capsys):
    """But it still says what's wrong with the setup."""
    use_fakes(monkeypatch, tmp_path, packs=("core", "nb"), broken=("nb",))
    a = audio(tmp_path / "x.m4a")
    for exc in (errors.error_for("asr_failed", file="x.m4a"), RuntimeError("no text in here")):
        def fails(*args, exc=exc, **kw):
            raise exc
        monkeypatch.setattr(pipeline, "engine", lambda: SimpleNamespace(**{**vars(stub_steps), "transcribe": fails}))
        code, recs, _ = run(capsys, a, "--lang", "nb")
        assert code == 1 and codes(recs[0]) == ["pack_broken"] and recs[0]["offers"] == []


def test_sidecars_always_need_overwrite(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a")
    assert run(capsys, a, "--format", "sidecars")[0] == 0
    code, recs, _ = run(capsys, a, "--format", "sidecars")
    assert code == 2 and recs[0]["error"]["code"] == "output_exists"
    assert run(capsys, a, "--format", "sidecars", "--overwrite")[0] == 0


def test_resume_already_done_then_voices_changed(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a", match={"speaker_0": A})
    code, recs, _ = run(capsys, a)
    first = recs[0]
    n = len(stub_steps.CALLS)
    code, recs, _ = run(capsys, a)
    assert code == 0 and codes(recs[0], "notes")[-1] == "already_done" and len(stub_steps.CALLS) == n
    assert recs[0]["parent"] == first["id"]
    assert {o["kind"] for o in recs[0]["outputs"]} == {"md", "json"}
    voiceprint(voices_dir(), A)
    code, recs, _ = run(capsys, a)
    assert codes(recs[0], "notes")[-1] == "voices_changed" and len(stub_steps.CALLS) == n
    assert [o["kind"] for o in recs[0]["offers"]] == ["names"]
    assert f"apply {recs[0]['id']} --choice names" in recs[0]["notes"][-1]["message"]
    (tmp_path / "x (transcript).md").write_text("edited")
    code, recs, _ = run(capsys, a)
    assert code == 2 and recs[0]["error"]["code"] == "output_exists"


def test_a_rerun_words_the_remember_offer_with_its_seconds(fx, tmp_path, capsys):
    voiceprint(voices_dir(), A)                       # the speaker worker runs, so labels have their seconds
    a = audio(tmp_path / "x.m4a")
    first = run(capsys, a)[1][0]
    remember = next(o for o in first["offers"] if o["kind"] == "remember")
    code, recs, _ = run(capsys, a)
    assert code == 0 and codes(recs[0], "notes")[-1] == "already_done" and recs[0]["speakers"] == []
    again = next(o for o in recs[0]["offers"] if o["kind"] == "remember")
    assert again["summary"] == [x.replace(first["id"], recs[0]["id"]) for x in remember["summary"]]
    assert " has 0 s " not in " ".join(again["summary"])     # the seconds came along with the offer


def test_other_options_are_not_a_resume(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a")
    run(capsys, a)
    code, recs, _ = run(capsys, a, "--no-names")
    assert code == 2 and recs[0]["error"]["code"] == "output_exists"


def test_plan_writes_only_its_record(fx, tmp_path, capsys):
    run(capsys, audio(tmp_path / "seed.m4a"))
    a = audio(tmp_path / "x.m4a", duration=600.0)
    n = len(stub_steps.CALLS)
    code, recs, _ = run(capsys, a, "--plan", "--lang", "th")
    rec = recs[0]
    assert code == 0 and rec["status"] == "plan" and rec["outputs"] == [] and rec["log"] is None
    assert rec["plan"]["routes"] == ["asr", "diarization"] and rec["plan"]["estimate_s"] > 0
    assert "pack_not_installed" in codes(rec) and len(stub_steps.CALLS) == n
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith("x")) == ["x.m4a"]


# --------------------------------------------------------------------------- subtitles
SUBS = "md,json,vtt,srt"


def _subtitles(folder: Path, stem: str) -> tuple[dict, str, str]:
    """The transcript JSON, and its .vtt and .srt, each checked against the JSON: rendered from its turns and
    listed in its outputs with their SHA-256."""
    doc = json.loads((folder / f"{stem} (transcript).json").read_text(encoding="utf-8"))
    vtt, srt = folder / f"{stem} (transcript).vtt", folder / f"{stem} (transcript).srt"
    listed = {o["kind"]: o for o in doc["outputs"]}
    for kind, path in (("vtt", vtt), ("srt", srt)):
        assert listed[kind] == {"kind": kind, "name": path.name, "sha256": fsutil.sha256_file(path)}
    assert vtt.read_text(encoding="utf-8") == render.vtt_file(doc["turns"], doc["asr"])
    assert srt.read_text(encoding="utf-8") == render.srt_file(doc["turns"], doc["asr"])
    return doc, vtt.read_text(encoding="utf-8"), srt.read_text(encoding="utf-8")


def test_vtt_and_srt_are_written_from_the_turns_and_listed(fx, tmp_path, capsys):
    a = audio(tmp_path / "Team sync.m4a")
    code, recs, _ = run(capsys, a, "--format", SUBS)
    assert code == 0
    rec = recs[0]
    assert [o["kind"] for o in rec["outputs"]] == ["md", "vtt", "srt", "json"]
    for o in rec["outputs"]:
        assert fsutil.sha256_file(o["path"]) == o["sha256"]
    doc, vtt, srt = _subtitles(tmp_path, "Team sync")
    assert doc["options"]["format"] == ["md", "json", "vtt", "srt"] == rec["options"]["format"]
    assert vtt.startswith("WEBVTT\n\n00:00:") and "<v Speaker 1>" in vtt and "</v>" in vtt
    assert srt.startswith("1\n00:00:") and "\nSpeaker 1: " in srt
    # the format never enters the options digest: a run that adds subtitles has the digest one without them has
    assert doc["options_digest"] == rec["options_digest"] == outputs.options_digest(langs=[], names=True,
                                                                                    speakers_off=False)


def test_subtitles_without_speaker_labels_name_nobody(fx, tmp_path, capsys):
    code, recs, _ = run(capsys, audio(tmp_path / "Memo.m4a"), "--no-speakers", "--format", SUBS)
    assert code == 0
    doc, vtt, srt = _subtitles(tmp_path, "Memo")
    assert {t["label"] for t in doc["turns"]} == {None}
    assert "<v " not in vtt and ": " not in srt.replace(" --> ", "")


def test_a_repeat_with_subtitles_is_already_done(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a")
    first = run(capsys, a, "--format", SUBS)[1][0]
    n = len(stub_steps.CALLS)
    code, recs, _ = run(capsys, a, "--format", SUBS)
    assert code == 0 and codes(recs[0], "notes")[-1] == "already_done" and len(stub_steps.CALLS) == n
    assert recs[0]["parent"] == first["id"]
    assert sorted(o["kind"] for o in recs[0]["outputs"]) == ["json", "md", "srt", "vtt"]
    # a subtitle file someone changed is in the way, as a changed .md is
    (tmp_path / "x (transcript).srt").write_text("edited", encoding="utf-8")
    code, recs, _ = run(capsys, a, "--format", SUBS)
    assert code == 2 and recs[0]["error"]["code"] == "output_exists"
    # asking for subtitles a run didn't write takes them from its transcript
    b = audio(tmp_path / "y.m4a")
    run(capsys, b)
    n = len(stub_steps.CALLS)
    code, recs, _ = run(capsys, b, "--format", "md,json,vtt")
    assert code == 0 and codes(recs[0], "notes")[-1] == "from_transcript" and len(stub_steps.CALLS) == n


def test_relabel_and_apply_names_write_the_subtitles_again(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a", speakers=3, sentences=20, match={"speaker_1": B})
    first = run(capsys, a, "--format", SUBS)[1][0]
    code, obj, _ = cli_json(capsys, "relabel", first["id"], "--label", "speaker_0", "--name", C)
    assert code == 0, obj
    assert sorted(o["kind"] for o in obj["record"]["outputs"]) == ["json", "md", "srt", "vtt"]
    doc, vtt, srt = _subtitles(tmp_path, "x")
    assert doc["displays"]["speaker_0"] == C and f"<v {C}>" in vtt and f"\n{C}: " in srt
    voiceprint(voices_dir(), B)
    rec = run(capsys, a, "--format", SUBS)[1][0]
    assert codes(rec, "notes")[-1] == "voices_changed"
    code, obj, _ = cli_json(capsys, "apply", rec["id"], "--choice", "names")
    assert code == 0, obj
    doc, vtt, srt = _subtitles(tmp_path, "x")
    assert doc["displays"]["speaker_1"] == B and f"<v {B}>" in vtt and f"\n{B}: " in srt
    assert doc["displays"]["speaker_0"] == C and f"<v {C}>" in vtt
    code, recs, _ = run(capsys, a, "--format", SUBS)
    assert code == 0 and codes(recs[0], "notes")[-1] == "already_done"


def test_apply_speakers_and_apply_lang_write_the_subtitles_again(monkeypatch, tmp_path, capsys):
    fs = use_fakes(monkeypatch, tmp_path, fluidaudio=False)
    a = audio(tmp_path / "x.m4a", ensemble={"hu_route": "no_pack", "hu_share": 0.4})
    first = run(capsys, a, "--format", SUBS)[1][0]
    doc, vtt, _ = _subtitles(tmp_path, "x")
    assert doc["rttm"] is None and "<v " not in vtt
    fs.fluidaudio = True
    code, obj, _ = cli_json(capsys, "apply", first["id"], "--choice", "speakers")
    assert code == 0, obj
    doc, vtt, srt = _subtitles(tmp_path, "x")
    assert doc["rttm"] and "<v Speaker 1>" in vtt and "\nSpeaker 1: " in srt
    code, obj, _ = cli_json(capsys, "apply", obj["records"][0]["id"], "--lang", "hu")
    assert code == 0, obj
    rec = obj["records"][0]
    assert sorted(o["kind"] for o in rec["outputs"]) == ["json", "md", "srt", "vtt"]
    doc, _, _ = _subtitles(tmp_path, "x")
    assert doc["record_id"] == rec["id"] and doc["options"]["format"] == ["md", "json", "vtt", "srt"]


# --------------------------------------------------------------------------- apply
def test_apply_lang_installs_and_redoes(fx, tmp_path, capsys):
    voiceprint(voices_dir(), A)                       # the speaker worker runs, so labels have their seconds
    a = audio(tmp_path / "x.m4a", ensemble={"hu_route": "no_pack", "hu_share": 0.4})
    first = run(capsys, a)[1][0]
    code, obj, err = cli_json(capsys, "apply", first["id"], "--lang", "hu")
    assert code == 0, obj
    rec = obj["records"][0]
    assert rec["command"] == "apply" and rec["parent"] == first["id"]
    assert ("install", {"pack_ids": ["hu"]}) in fx.calls
    assert ("install_options", {"speakers": False, "canary": False}) in fx.calls   # only the pack asked for
    note = next(n for n in rec["notes"] if n["code"] == "pack_fetched")
    assert note["message"] == "Downloaded the hu pack (3.1 GB)."
    assert stub_steps.CALLS[-1]["force_lang"] == "hu"
    assert rec["engines"]["asr_tag"] == "whisper-large-v3+ultra/v3-vote"
    doc = json.loads((tmp_path / "x (transcript).json").read_text())
    assert doc["record_id"] == rec["id"]
    assert {o["path"] for o in rec["outputs"]} == {o["path"] for o in first["outputs"]}
    remember = [o["options"] for o in first["offers"] if o["kind"] == "remember"]
    assert remember and [o["options"] for o in rec["offers"] if o["kind"] == "remember"] == remember


def test_apply_refusals(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a", ensemble={"hu_route": "no_pack", "hu_share": 0.4})
    first = run(capsys, a)[1][0]
    code, obj, _ = cli_json(capsys, "apply", first["id"], "--lang", "th")
    assert code == 2 and obj["error"]["code"] == "not_an_option" and "hu" in obj["error"]["message"]
    code, obj, _ = cli_json(capsys, "apply", first["id"], "--choice", "speakers")
    assert code == 2 and obj["error"]["code"] == "no_offer"
    assert obj["error"]["message"] == (f"Record {first['id']} has no open speakers offer, so there's nothing for "
                                       "`--choice speakers` to act on.")
    (tmp_path / "x (transcript).md").write_text("my edits")
    code, obj, _ = cli_json(capsys, "apply", first["id"], "--lang", "hu")
    assert code == 5 and obj["records"][0]["error"]["code"] == "output_changed"
    assert (tmp_path / "x (transcript).md").read_text() == "my edits"
    sealed = a.read_bytes()
    a.write_bytes(sealed + b" ")
    code, obj, _ = cli_json(capsys, "apply", first["id"], "--lang", "hu")
    assert code == 5 and obj["error"]["code"] == "input_changed"
    a.write_bytes(sealed)
    code, obj, _ = cli_json(capsys, "apply", first["id"], "--lang", "hu", "--overwrite")
    assert code == 0
    newest = obj["records"][0]["id"]
    for ref in (str(a), first["id"]):                  # acted on: neither the newest nor the first offers it now
        code, obj, _ = cli_json(capsys, "apply", ref, "--lang", "hu")
        assert code == 2 and obj["error"]["code"] == "no_offer"
        assert obj["error"]["message"].startswith(f"Record {newest} has no open language offer")


def test_apply_speakers_adds_labels_without_transcribing_again(monkeypatch, tmp_path, capsys):
    fs = use_fakes(monkeypatch, tmp_path, fluidaudio=False)
    a = audio(tmp_path / "x.m4a")
    first = run(capsys, a)[1][0]
    assert "no_speaker_labels" in codes(first) and [o["kind"] for o in first["offers"]] == ["speakers"]
    assert json.loads((tmp_path / "x (transcript).json").read_text())["rttm"] is None
    fs.fluidaudio = True
    n = len(stub_steps.CALLS)
    code, obj, _ = cli_json(capsys, "apply", tmp_path / "x (transcript).json", "--choice", "speakers")
    assert code == 0, obj
    assert len(stub_steps.CALLS) == n                                     # no second transcription
    doc = json.loads((tmp_path / "x (transcript).json").read_text())
    assert doc["rttm"] and doc["displays"] == {"speaker_0": "Speaker 1", "speaker_1": "Speaker 2"}
    assert "**Speaker 1**" in (tmp_path / "x (transcript).md").read_text()
    assert obj["records"][0]["engines"]["diarizer"] == "fluidaudio-v0.18.0-nemotron3-offline"


def test_apply_names_updates_names_and_keeps_numbers(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a", speakers=3, sentences=20, match={"speaker_1": B})
    run(capsys, a)
    before = json.loads((tmp_path / "x (transcript).json").read_text())["displays"]
    voiceprint(voices_dir(), B)
    rec = run(capsys, a)[1][0]
    assert codes(rec, "notes")[-1] == "voices_changed"
    a.write_text(json.dumps({**json.loads(a.read_text())}))              # same bytes: still the sealed input
    n = len(stub_steps.CALLS)
    code, obj, _ = cli_json(capsys, "apply", rec["id"], "--choice", "names")
    assert code == 0, obj
    assert len(stub_steps.CALLS) == n
    after = json.loads((tmp_path / "x (transcript).json").read_text())["displays"]
    assert after["speaker_1"] == B
    for lab, disp in before.items():
        if lab != "speaker_1":
            assert after[lab] == disp                                     # everyone else keeps their number




def _apply_read_a_copy(argvs, a):
    copies = _copies(argvs)
    assert len(copies) == 1 and copies[0][copies[0].index("-map") + 1] == "0:a:0"
    assert copies[0][copies[0].index("-i") + 1] == str(a)
    diar = [c for c in argvs if c[-1].endswith(".16k.wav")]
    assert diar and all(c[c.index("-i") + 1] == copies[0][-1] for c in diar)   # never the recording itself
    assert list((platforms.cache_dir() / "work").iterdir()) == []


def test_apply_speakers_reads_a_default_apac_stream_from_a_copy(monkeypatch, tmp_path, capsys, argvs):
    fs = use_fakes(monkeypatch, tmp_path, fluidaudio=False)
    a = audio(tmp_path / "Room 4.mp4", **APAC_DEFAULT)
    first = run(capsys, a)[1][0]
    assert [o["kind"] for o in first["offers"]] == ["speakers"]
    fs.fluidaudio = True
    del argvs[:]
    code, obj, _ = cli_json(capsys, "apply", first["id"], "--choice", "speakers")
    assert code == 0, obj
    _apply_read_a_copy(argvs, a)


def test_apply_names_reads_a_default_apac_stream_from_a_copy(fx, tmp_path, capsys, argvs):
    a = audio(tmp_path / "Room 4.mp4", speakers=3, sentences=20, match={"speaker_1": B}, **APAC_DEFAULT)
    run(capsys, a)
    voiceprint(voices_dir(), B)
    rec = run(capsys, a)[1][0]
    assert codes(rec, "notes")[-1] == "voices_changed"
    del argvs[:]
    code, obj, _ = cli_json(capsys, "apply", rec["id"], "--choice", "names")
    assert code == 0, obj
    assert json.loads((tmp_path / "Room 4 (transcript).json").read_text())["displays"]["speaker_1"] == B
    _apply_read_a_copy(argvs, a)

def test_apply_after_the_record_expired(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a", ensemble={"hu_route": "no_pack", "hu_share": 0.4})
    first = run(capsys, a)[1][0]
    record.record_path(first["id"]).unlink()
    code, obj, _ = cli_json(capsys, "apply", tmp_path / "x (transcript).json", "--lang", "hu")
    assert code == 0, obj
    assert obj["records"][0]["parent"] == first["id"]


def test_apply_on_an_edited_transcript(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a", ensemble={"hu_route": "no_pack", "hu_share": 0.4})
    first = run(capsys, a)[1][0]
    jp = tmp_path / "x (transcript).json"
    jp.write_text(jp.read_text().replace('"displays": {', '"displays": {"speaker_9": "x", '))
    code, obj, _ = cli_json(capsys, "apply", first["id"], "--lang", "hu")
    assert code == 5 and obj["error"]["code"] == "transcript_edited"
    assert "audiointake transcribe x.m4a --overwrite" in obj["error"]["message"]


def test_a_transcript_without_a_tool_version_still_works_and_a_rewrite_stamps_one(fx, tmp_path, capsys):
    # A 0.1.0 transcript has no "tool": follow-ups read it as before, and the file they write says who wrote it.
    a = audio(tmp_path / "x.m4a", speakers=2)
    first = run(capsys, a)[1][0]
    jp = tmp_path / "x (transcript).json"
    old = json.loads(jp.read_text())
    del old["tool"]
    jp.write_bytes(outputs.transcript_bytes(old))
    record.record_path(first["id"]).unlink()       # the record listed the stamped file's hash; 0.1.0's never had one
    assert "tool" not in json.loads(jp.read_text()) and outputs.seal_ok(jp.read_bytes())
    code, obj, _ = cli_json(capsys, "relabel", jp, "--label", "speaker_0", "--name", C)
    assert code == 0, obj
    doc = json.loads(jp.read_text())
    assert doc["tool"] == {"version": __version__} and doc["record_id"] == obj["record"]["id"]
    assert doc["displays"]["speaker_0"] == C


# --------------------------------------------------------------------------- relabel
def test_relabel_keeps_every_other_number(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a", speakers=3, sentences=24)
    first = run(capsys, a, "--format", "md,json,txt")[1][0]
    before = json.loads((tmp_path / "x (transcript).json").read_text())["displays"]
    assert sorted(before.values()) == ["Speaker 1", "Speaker 2", "Speaker 3"]
    target = next(lab for lab, d in before.items() if d == "Speaker 1")
    code, obj, _ = cli_json(capsys, "relabel", first["id"], "--label", target, "--name", C)
    assert code == 0, obj
    rec = obj["record"]
    assert rec["command"] == "relabel" and rec["parent"] == first["id"]
    doc = json.loads((tmp_path / "x (transcript).json").read_text())
    assert doc["names_override"] == {target: C} and doc["record_id"] == rec["id"]
    for lab, disp in before.items():
        assert doc["displays"][lab] == (C if lab == target else disp)
    txt = (tmp_path / "x (transcript).txt").read_text()
    assert f"{C}: " in txt and "Speaker 1:" not in txt and "Speaker 2:" in txt and "Speaker 3:" in txt
    remember = [o for o in rec["offers"] if o["kind"] == "remember"]
    # every unnamed or user-named label with 8 s; the newly named one included, and the JSON keeps it
    assert remember and target in remember[0]["options"] and set(remember[0]["options"]) <= set(before)
    assert [o["options"] for o in doc["offers"] if o["kind"] == "remember"] == [remember[0]["options"]]
    second = [lab for lab in before if lab != target][0]
    code, obj, _ = cli_json(capsys, "relabel", str(a), "--label", second, "--name", A)
    doc = json.loads((tmp_path / "x (transcript).json").read_text())
    assert doc["names_override"] == {target: C, second: A}


def test_relabel_refusals(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a")
    first = run(capsys, a)[1][0]
    code, obj, _ = cli_json(capsys, "relabel", first["id"], "--label", "speaker_5", "--name", A)
    assert code == 2 and obj["error"]["code"] == "unknown_label"
    assert obj["error"]["message"] == f"Record {first['id']} has no speaker speaker_5. Its speakers are speaker_0, speaker_1."
    code, obj, _ = cli_json(capsys, "relabel", first["id"], "--label", "speaker_0", "--name", ".hidden")
    assert code == 2 and obj["error"]["code"] == "name_invalid"
    code, obj, _ = cli_json(capsys, "relabel", first["id"], "--label", "speaker_0", "--label", "speaker_1",
                            "--name", A)
    assert code == 2 and obj["error"]["code"] == "bad_arguments"
    code, obj, _ = cli_json(capsys, "relabel", first["id"], "--label", "speaker_9", "--name", A)
    assert code == 2 and obj["error"]["code"] == "bad_arguments"
    (tmp_path / "x (transcript).md").write_text("mine")
    code, obj, _ = cli_json(capsys, "relabel", first["id"], "--label", "speaker_0", "--name", A)
    assert code == 5 and obj["error"]["code"] == "output_changed"
    assert (tmp_path / "x (transcript).md").read_text() == "mine"


# --------------------------------------------------------------------------- offers along a transcript's chain
TJ = "x (transcript).json"


def kinds(rec):
    return [o["kind"] for o in rec["offers"]]


def expire_all():
    for p in record.records_dir().glob("r-*.json"):
        p.unlink()


@pytest.mark.parametrize("kept", [True, False], ids=["kept", "expired"])
@pytest.mark.parametrize("form", ["newest-id", "first-id", "audio", "json"])
def test_the_language_offer_survives_relabel_and_notes(fx, tmp_path, capsys, form, kept):
    a = audio(tmp_path / "x.m4a", ensemble={"hu_route": "no_pack", "hu_share": 0.4})
    first = run(capsys, a)[1][0]
    code, obj, _ = cli_json(capsys, "relabel", str(a), "--label", "speaker_0", "--name", A)
    assert code == 0, obj
    rel = obj["record"]
    assert [o["options"] for o in rel["offers"] if o["kind"] == "language"] == [["hu"]]
    doc = json.loads((tmp_path / TJ).read_text())
    assert [o["options"] for o in doc["offers"] if o["kind"] == "language"] == [["hu"]]    # the JSON keeps it
    notes = tmp_path / "x (notes).md"
    notes.write_text("# x\n\nA meeting.\n")
    code, obj, _ = cli_json(capsys, "notes", str(a), "--into", notes)
    assert code == 0 and "language" in kinds(obj["record"])
    if not kept:
        expire_all()
    ref = {"newest-id": rel["id"], "first-id": first["id"], "audio": str(a), "json": str(tmp_path / TJ)}[form]
    code, obj, _ = cli_json(capsys, "apply", ref, "--lang", "hu")
    if not kept and form.endswith("-id"):
        assert code == 2 and obj["error"]["code"] == "unknown_record"
        return
    assert code == 0, obj
    rec = obj["records"][0]
    assert rec["parent"] == rel["id"] and rec["engines"]["asr_tag"] == "whisper-large-v3+ultra/v3-vote"
    assert "language" not in kinds(rec)                                               # acted on


def test_the_speakers_offer_survives_notes(monkeypatch, tmp_path, capsys):            # no speaker program, then notes
    fs = use_fakes(monkeypatch, tmp_path, fluidaudio=False)
    a = audio(tmp_path / "x.m4a")
    first = run(capsys, a)[1][0]
    assert "speakers" in kinds(first)
    notes = tmp_path / "x (notes).md"
    notes.write_text("# x\n")
    code, obj, _ = cli_json(capsys, "notes", str(a), "--into", notes)
    assert code == 0 and "speakers" in kinds(obj["record"])
    fs.fluidaudio = True
    code, obj, _ = cli_json(capsys, "apply", str(a), "--choice", "speakers")
    assert code == 0, obj
    assert "speakers" not in kinds(obj["records"][0]) and json.loads((tmp_path / TJ).read_text())["rttm"]
    code, obj, _ = cli_json(capsys, "apply", str(a), "--choice", "speakers")           # settled now
    assert code == 2 and obj["error"]["code"] == "no_offer"


def test_the_names_offer_survives_a_relabel_by_the_first_id(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a", speakers=3, sentences=20, match={"speaker_1": B})
    first = run(capsys, a)[1][0]
    voiceprint(voices_dir(), B)
    again = run(capsys, a)[1][0]
    assert codes(again, "notes")[-1] == "voices_changed" and again["parent"] == first["id"]
    code, obj, _ = cli_json(capsys, "relabel", first["id"], "--label", "speaker_2", "--name", C)
    assert code == 0 and "names" in kinds(obj["record"]), obj
    code, obj, _ = cli_json(capsys, "apply", str(a), "--choice", "names")
    assert code == 0, obj
    doc = json.loads((tmp_path / TJ).read_text())
    assert doc["displays"]["speaker_1"] == B and doc["displays"]["speaker_2"] == C       # the user's name stays
    assert "names" not in doc["offers"]


def test_names_applied_then_a_rerun_is_already_done(fx, tmp_path, capsys):            # a names apply settles
    a = audio(tmp_path / "x.m4a", match={"speaker_0": A})
    run(capsys, a)
    voiceprint(voices_dir(), A)
    rec = run(capsys, a)[1][0]
    assert codes(rec, "notes")[-1] == "voices_changed"
    code, obj, _ = cli_json(capsys, "apply", rec["id"], "--choice", "names")
    assert code == 0, obj
    applied = obj["records"][0]
    assert applied["voices_digest"] == voices.digest(voices_dir()) != ""
    doc = json.loads((tmp_path / TJ).read_text())
    assert doc["voices_digest"] == applied["voices_digest"] and doc["displays"]["speaker_0"] == A
    rec = run(capsys, a)[1][0]
    assert codes(rec, "notes")[-1] == "already_done" and "names" not in kinds(rec)


def test_names_are_matched_in_the_folder_the_rerun_named(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a", match={"speaker_0": A})
    run(capsys, a)
    other = tmp_path / "prints"
    voiceprint(other, A)
    rec = run(capsys, a, "--voices", other)[1][0]
    assert codes(rec, "notes")[-1] == "voices_changed"
    code, obj, _ = cli_json(capsys, "apply", str(a), "--choice", "names")
    assert code == 0, obj
    assert [c for c in fx.calls if c[0] == "resolve"][-1][1]["voices_dir"] == other
    assert json.loads((tmp_path / TJ).read_text())["displays"]["speaker_0"] == A


# --------------------------------------------------------------------------- apply --lang and setup's install
HU = {"hu_route": "no_pack", "hu_share": 0.4}


def test_apply_lang_installs_nothing_when_the_pack_is_ready(monkeypatch, tmp_path, capsys):
    fs = use_fakes(monkeypatch, tmp_path)
    first = run(capsys, audio(tmp_path / "x.m4a", ensemble=HU))[1][0]
    fs.packs.add("hu")                                  # installed since, by `setup --pack hu`
    fs._stamp()
    code, obj, _ = cli_json(capsys, "apply", first["id"], "--lang", "hu")
    assert code == 0, obj
    assert not [c for c in fs.calls if c[0] == "install"] and "pack_fetched" not in codes(obj["records"][0], "notes")


def test_apply_lang_goes_on_when_only_the_speaker_program_failed(monkeypatch, tmp_path, capsys):   # no Command Line Tools
    got = {"exit": 3, "errors": [{"code": "clt_missing", "params": {}}], "warnings": [],
           "packs": [{"id": "core", "installed": True, "verified": True, "fetched_bytes": 0},
                     {"id": "hu", "installed": True, "verified": True, "fetched_bytes": int(3.1e9)}]}
    use_fakes(monkeypatch, tmp_path, fluidaudio=False, install_result=got)
    first = run(capsys, audio(tmp_path / "x.m4a", ensemble=HU))[1][0]
    code, obj, _ = cli_json(capsys, "apply", first["id"], "--lang", "hu")
    assert code == 0, obj
    rec = obj["records"][0]
    assert "pack_fetched" in codes(rec, "notes") and "no_speaker_labels" in codes(rec) and "speakers" in kinds(rec)
    assert rec["engines"]["asr_tag"] == "whisper-large-v3+ultra/v3-vote"


def test_a_commit_that_fails_half_way_puts_back_what_it_replaced(fx, tmp_path, capsys, monkeypatch):
    """relabel replaces the .md, then the JSON write fails (a full disk): the .md gets its old bytes back, so the
    JSON still lists what is beside it, and the next follow-up works instead of saying output_changed forever."""
    import errno
    first = run(capsys, audio(tmp_path / "x.m4a"))[1][0]
    md, js = tmp_path / "x (transcript).md", tmp_path / TJ
    was_md, was_js, mode = md.read_bytes(), js.read_bytes(), md.stat().st_mode
    real = fsutil.atomic_write

    def full_disk(path, data, **kw):
        if str(path) == str(js):
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(path, data, **kw)
    monkeypatch.setattr(fsutil, "atomic_write", full_disk)
    with pytest.raises(OSError):
        pipeline.commit_outputs([("md", md, b"new md"), ("json", js, b"{}")], overwrite=False,
                                replace={str(md): fsutil.sha256_bytes(was_md), str(js): fsutil.sha256_bytes(was_js)})
    assert md.read_bytes() == was_md and js.read_bytes() == was_js and md.stat().st_mode == mode
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(fsutil.PARTIAL_PREFIX)]
    monkeypatch.setattr(fsutil, "atomic_write", real)
    code, obj, _ = cli_json(capsys, "relabel", first["id"], "--label", "speaker_0", "--name", A)
    assert code == 0, obj


def test_apply_lang_keeps_the_transcripts_other_codes(fx, tmp_path, capsys):
    """Several codes never force a route: `apply --lang hu` on a `--lang en,hu` transcript re-runs with en,hu."""
    first = run(capsys, audio(tmp_path / "x.m4a"), "--lang", "en,hu")[1][0]
    assert [o["options"] for o in first["offers"] if o["kind"] == "language"] == [["hu"]]
    code, obj, _ = cli_json(capsys, "apply", first["id"], "--lang", "hu")
    assert code == 0, obj
    rec = obj["records"][0]
    assert stub_steps.CALLS[-1]["force_lang"] is None and rec["options"]["lang"] == ["en", "hu"]
    assert rec["options_digest"] == first["options_digest"]
    assert ("resolve", {"need": {"hu_vote"}, "voices_dir": voices_dir(), "names": True, "speakers": True}) in fx.calls
    assert "pack_not_installed" not in codes(rec) and "language" not in kinds(rec)


def test_apply_lang_keeps_another_missing_pack_on_offer(fx, tmp_path, capsys):
    first = run(capsys, audio(tmp_path / "x.m4a"), "--lang", "hu,th")[1][0]
    assert [o["options"] for o in first["offers"] if o["kind"] == "language"] == [["hu", "th"]]
    code, obj, _ = cli_json(capsys, "apply", first["id"], "--lang", "hu")
    assert code == 0, obj
    rec = obj["records"][0]
    assert stub_steps.CALLS[-1]["force_lang"] is None and rec["options"]["lang"] == ["hu", "th"]
    w = [x["params"]["code"] for x in rec["warnings"] if x["code"] == "pack_not_installed"]
    assert w == ["th"] and [o["options"] for o in rec["offers"] if o["kind"] == "language"] == [["th"]]
    doc = json.loads((tmp_path / TJ).read_text())
    assert [o["options"] for o in doc["offers"] if o["kind"] == "language"] == [["th"]]
    assert pipeline.redo_langs([], "hu") == ("hu",) and pipeline.redo_langs(["hu"], "hu") == ("hu",)


def test_apply_lang_that_cannot_install_leaves_a_record(monkeypatch, tmp_path, capsys):
    got = {"exit": 3, "warnings": [],
           "errors": [{"code": "clt_missing", "params": {}},
                      {"code": "download_failed", "params": {"model": "whisper-large-v3", "host": "huggingface.co"}}],
           "packs": [{"id": "core", "installed": True, "verified": True}, {"id": "hu", "installed": False}]}
    use_fakes(monkeypatch, tmp_path, install_result=got)
    first = run(capsys, audio(tmp_path / "x.m4a", ensemble=HU))[1][0]
    code, obj, _ = cli_json(capsys, "apply", first["id"], "--lang", "hu")
    assert code == 3
    rec = obj["records"][0]
    assert rec["command"] == "apply" and rec["parent"] == first["id"] and rec["status"] == "failed"
    assert rec["error"]["code"] == "download_failed" and "huggingface.co" in rec["error"]["message"]
    assert record.load(rec["id"])["error"]["code"] == "download_failed"
    assert "language" in kinds(rec)                                                    # still open
    assert json.loads((tmp_path / TJ).read_text())["record_id"] == first["id"]          # nothing redone


def test_a_detected_pack_quotes_its_own_size(monkeypatch, tmp_path, capsys):
    use_fakes(monkeypatch, tmp_path, fluidaudio=False)            # the speaker program's source isn't the pack's
    rec = run(capsys, audio(tmp_path / "x.m4a", ensemble=HU))[1][0]
    w = next(w for w in rec["warnings"] if w["code"] == "pack_not_installed")
    assert w["params"]["size"] == pytest.approx(3.1) and "(+3.1 GB)" in w["message"]


@pytest.mark.parametrize("there,want", [(("th",), "hu"), (("hu",), "nb"), (("th",), "nb"), (("nb",), "hu")])
def test_a_pack_whose_model_is_there_is_offered_with_nothing_to_download(monkeypatch, tmp_path, capsys, there, want):
    """Hungarian detected, Norwegian asked for: another pack already brought the model both read with."""
    use_fakes(monkeypatch, tmp_path, packs=("core", *there))
    a = audio(tmp_path / "x.m4a", ensemble=HU) if want == "hu" else audio(tmp_path / "x.m4a")
    rec = run(capsys, a, *(("--lang", "nb") if want == "nb" else ()))[1][0]
    [w] = [w for w in rec["warnings"] if w["code"] == "pack_not_installed"]
    [o] = [o for o in rec["offers"] if o["kind"] == "language"]
    assert w["params"]["reason"] == ("detected" if want == "hu" else "asked") and w["params"]["code"] == want
    assert w["params"]["size"] == 0 and o["options"] == [want]
    for words in (w["message"], *o["summary"]):
        assert words.endswith("There's nothing to download.") and " GB" not in words, words


# --------------------------------------------------------------------------- a batch keeps going
def test_a_vanishing_input_fails_alone(fx, tmp_path, capsys):
    a = audio(tmp_path / "a.m4a", fail={"vanish": True})
    b = audio(tmp_path / "b.m4a")
    code, recs, _ = run(capsys, a, b)
    assert code == 5
    assert recs[0]["error"]["code"] == "input_changed" and recs[0]["outputs"] == []
    assert recs[1]["status"] == "done" and (tmp_path / "b (transcript).md").exists()
    assert not (tmp_path / "a (transcript).md").exists()


def test_an_unexpected_exception_fails_that_input_only(fx, tmp_path, capsys, monkeypatch):
    real = pipeline._speaker_problems

    def boom(res, rec, o):
        if res.name == "a.m4a":
            raise RuntimeError("words " + CANARY)
        return real(res, rec, o)
    monkeypatch.setattr(pipeline, "_speaker_problems", boom)
    code, recs, err = run(capsys, audio(tmp_path / "a.m4a"), audio(tmp_path / "b.m4a"))
    assert code == 1
    assert recs[0]["error"]["code"] == "internal_error" and recs[0]["status"] == "failed" and recs[0]["outputs"] == []
    assert recs[0]["error"]["message"].endswith(f"The log at {recs[0]['log']} says where; please report it with "
                                                "that log.")
    log = Path(recs[0]["log"]).read_text()
    assert "unexpected RuntimeError at" in log and CANARY not in log and "words" not in log
    assert recs[1]["status"] == "done" and CANARY not in err


def test_the_same_name_in_two_folders_never_shares_an_output(fx, tmp_path, capsys):
    out = tmp_path / "out"
    for d in ("a", "b", "out"):
        (tmp_path / d).mkdir()
    x1, x2 = audio(tmp_path / "a" / "x.m4a", seed=1), audio(tmp_path / "b" / "x.m4a", seed=2)
    code, recs, _ = run(capsys, x1, x2, "--outdir", out, "--overwrite")
    assert code == 2
    assert recs[0]["status"] == "done" and recs[1]["error"]["code"] == "output_exists"
    assert json.loads((out / "x.m4a (transcript).json").read_text())["record_id"] == recs[0]["id"]


def test_a_folder_moved_with_its_transcript(fx, tmp_path, capsys):
    f1, f2 = tmp_path / "f1", tmp_path / "f2"
    f1.mkdir()
    run(capsys, audio(f1 / "x.m4a"))
    f1.rename(f2)
    code, obj, _ = cli_json(capsys, "relabel", f2 / TJ, "--label", "speaker_0", "--name", A)
    assert code == 0, obj
    assert {Path(o["path"]).parent for o in obj["record"]["outputs"]} == {f2}
    assert obj["record"]["input"]["path"] == str(f2 / "x.m4a")
    code, obj, _ = cli_json(capsys, "enroll", B, "--from", f2 / TJ, "--label", "speaker_1")
    assert code == 0, obj                                         # the recording is found beside it


def test_follow_up_messages_never_keep_a_placeholder(monkeypatch, tmp_path, capsys):
    fs = use_fakes(monkeypatch, tmp_path, fluidaudio=False)
    a = audio(tmp_path / "x.m4a", fail={"diarize": "exit"})
    run(capsys, a)
    fs.fluidaudio = True
    code, obj, _ = cli_json(capsys, "apply", str(a), "--choice", "speakers")
    rec = obj["records"][0]
    assert code == 0 and "speakers_failed" in codes(rec)
    msgs = [w["message"] for k in ("warnings", "notes") for w in rec[k]] + [x for o in rec["offers"] for x in o["summary"]]
    assert msgs and not [m for m in msgs if "{" in m]
    assert Path(rec["log"]).is_file() and "fluidaudiocli:" in Path(rec["log"]).read_text()


def test_merge_failed_keeps_the_ensembles_text_bytes(fx, tmp_path, capsys):
    a = audio(tmp_path / "Call.m4a", fail={"diarize": "malformed"}, txt_end="\r\n")
    code, recs, _ = run(capsys, a, "--format", "txt,sidecars")
    assert code == 0 and "merge_failed" in codes(recs[0])
    assert (tmp_path / "Call.txt").read_bytes().endswith(b"\r\n")                    # moved as it is, no newline change
    assert (tmp_path / "Call (transcript).txt").read_bytes() == (tmp_path / "Call.txt").read_bytes()


def test_the_fluidaudio_tag_comes_from_the_runtime(monkeypatch, tmp_path, capsys):
    use_fakes(monkeypatch, tmp_path, fluidaudio=False, fluidaudio_tag="v9.9.9")
    run(capsys, audio(tmp_path / "Call.m4a"), "--format", "sidecars")
    assert "engine=fluidaudio-v9.9.9-nemotron3-offline " in diarmeta(tmp_path, "Call")


def test_an_unknown_length_gets_the_engines_long_cap():
    from audiointake.steps.ensemble import NO_DURATION_TIMEOUT
    assert pipeline._timeout("fluidaudio", None) == pipeline._timeout("ffmpeg", 0.0) == NO_DURATION_TIMEOUT
    assert pipeline._timeout("fluidaudio", 100.0) == 300.0 and pipeline._timeout("ffmpeg", 4000.0) == 4000.0


def test_a_custom_folder_only_an_expired_record_knew_names_nobody(monkeypatch, tmp_path, capsys):
    fs = use_fakes(monkeypatch, tmp_path, fluidaudio=False)
    other = tmp_path / "prints"
    voiceprint(other, A)
    voiceprint(voices_dir(), A)                                      # the default folder must not be used instead
    a = audio(tmp_path / "x.m4a", match={"speaker_0": A})
    run(capsys, a, "--voices", other)
    expire_all()
    fs.fluidaudio = True
    code, obj, _ = cli_json(capsys, "apply", tmp_path / TJ, "--choice", "speakers")
    assert code == 0, obj
    last = [c for c in fs.calls if c[0] == "resolve"][-1][1]
    assert last["voices_dir"] is None and last["names"] is False
    doc = json.loads((tmp_path / TJ).read_text())
    assert A not in doc["displays"].values() and doc["options"]["voices"] == "custom"


# --------------------------------------------------------------------------- formats added to a transcript
ALL = "md,json,txt,vtt,srt"


def _files(folder: Path, stem: str) -> dict[str, bytes]:
    return {k: p.read_bytes() for k in outputs.NAMED_KINDS if (p := folder / outputs.name_for(stem, k)).is_file()}


def _listed(folder: Path, stem: str) -> dict:
    """The transcript JSON, checked: sealed, in the schema, listing exactly the files beside it, and its record
    listing the same ones and itself."""
    jp = folder / outputs.name_for(stem, "json")
    doc = json.loads(jp.read_text(encoding="utf-8"))
    assert outputs.seal_ok(jp.read_bytes()) and not conftest.transcript_schema_problems(doc)
    beside = {k: fsutil.sha256_bytes(d) for k, d in _files(folder, stem).items()}
    assert {o["kind"]: o["sha256"] for o in doc["outputs"]} == {k: v for k, v in beside.items() if k != "json"}
    rec = record.try_load(doc["record_id"])
    if rec is not None:
        assert {o["kind"]: (o["path"], o["sha256"]) for o in rec["outputs"]} == {
            k: (str(folder / outputs.name_for(stem, k)), v) for k, v in beside.items()}
    return doc


@pytest.mark.parametrize("desc,flags", [
    ({"speakers": 3, "sentences": 20, "match": {"speaker_0": A}}, ()), ({}, ("--no-speakers",)),
    ({"sentences": 0}, ())], ids=["speakers", "no-speakers", "no-speech"])
def test_a_missing_text_format_comes_back_as_it_was(fx, tmp_path, capsys, desc, flags):
    voiceprint(voices_dir(), A)
    a = audio(tmp_path / "x.m4a", **desc)
    assert run(capsys, a, "--format", ALL, *flags)[0] == 0
    before, n = _files(tmp_path, "x"), len(stub_steps.CALLS)
    for kind in ("md", "txt", "vtt", "srt"):
        (tmp_path / outputs.name_for("x", kind)).unlink()
        code, recs, _ = run(capsys, a, "--format", ALL, *flags)
        assert code == 0 and codes(recs[0], "notes")[-1] == "from_transcript"
        assert {k: v for k, v in _files(tmp_path, "x").items() if k != "json"} == {
            k: v for k, v in before.items() if k != "json"}
        _listed(tmp_path, "x")
    assert len(stub_steps.CALLS) == n


@pytest.mark.parametrize("formats", ["md,json,vtt", "vtt"])
def test_subtitles_for_a_transcript_with_a_name_given_by_hand(fx, tmp_path, capsys, formats):
    a = audio(tmp_path / "x.m4a", speakers=3, sentences=20)
    first = run(capsys, a)[1][0]
    named = cli_json(capsys, "relabel", first["id"], "--label", "speaker_0", "--name", C)[1]["record"]
    old, before, n = _listed(tmp_path, "x"), _files(tmp_path, "x"), len(stub_steps.CALLS)
    code, recs, _ = run(capsys, a, "--format", formats)
    rec = recs[0]
    assert code == 0 and codes(rec, "notes")[-1] == "from_transcript" and len(stub_steps.CALLS) == n
    assert rec["notes"][-1]["message"] == ("x.m4a was already transcribed, so x (transcript).vtt came from its "
                                           "transcript; nothing was transcribed again.")
    assert rec["parent"] == named["id"] and rec["log"] is None
    assert next(s for s in rec["speakers"] if s["label"] == "speaker_0")["name"] == C
    vtt = (tmp_path / "x (transcript).vtt").read_text(encoding="utf-8")
    assert f"<v {C}>" in vtt
    assert _files(tmp_path, "x")["md"] == before["md"]
    doc = _listed(tmp_path, "x")
    assert vtt == render.vtt_file(doc["turns"], doc["asr"])
    # the record is the transcript's now, so it lists every format, not only what was asked for (_listed: every file)
    assert doc["record_id"] == rec["id"] and rec["options"]["format"] == ["md", "json", "vtt"]
    # in the JSON only these change
    assert doc["options"] == {**old["options"], "format": ["md", "json", "vtt"]}
    moved = ("seal", "record_id", "options", "outputs", "offers")
    assert {k: v for k, v in doc.items() if k not in moved} == {k: v for k, v in old.items() if k not in moved}
    # the same command again has nothing to do
    written = _files(tmp_path, "x")
    code, recs, _ = run(capsys, a, "--format", formats)
    assert code == 0 and codes(recs[0], "notes")[-1] == "already_done" and _files(tmp_path, "x") == written
    # and a new name reaches every file, from the transcript or from the new record
    for i, ref in enumerate((tmp_path / "x (transcript).json", rec["id"])):
        new = (A, B)[i]
        code, obj, _ = cli_json(capsys, "relabel", ref, "--label", "speaker_1", "--name", new)
        assert code == 0, obj
        assert _listed(tmp_path, "x")["displays"]["speaker_1"] == new
        now = {k: d.decode("utf-8") for k, d in _files(tmp_path, "x").items()}
        assert set(now) == {"md", "json", "vtt"} and new in now["md"] and f"<v {new}>" in now["vtt"]
        assert C in now["md"] and f"<v {C}>" in now["vtt"]
    code, recs, _ = run(capsys, a, "--format", formats)
    assert code == 0 and codes(recs[0], "notes")[-1] == "already_done" and len(stub_steps.CALLS) == n


@pytest.mark.parametrize("formats", ["md,json,vtt", "vtt"])
def test_a_dialogue_edited_by_hand_stays_and_blocks_no_more_than_before(fx, tmp_path, capsys, formats):
    a, twin = audio(tmp_path / "x.m4a", speakers=3, sentences=20), audio(tmp_path / "y.m4a", speakers=3, sentences=20)
    for p in (a, twin):
        run(capsys, p)
        md = tmp_path / outputs.name_for(p.stem, "md")
        md.write_text(md.read_text(encoding="utf-8") + "my note\n", encoding="utf-8")
    edited = _files(tmp_path, "x")["md"]
    code, recs, _ = run(capsys, a, "--format", formats)
    assert code == 0 and codes(recs[0], "notes")[-1] == "from_transcript"
    assert _files(tmp_path, "x")["md"] == edited and (tmp_path / "x (transcript).vtt").is_file()
    # relabel says what it says for the twin, which never got subtitles, and --overwrite settles both
    said = []
    for stem in ("x", "y"):
        ref = tmp_path / outputs.name_for(stem, "json")
        code, obj, _ = cli_json(capsys, "relabel", ref, "--label", "speaker_1", "--name", A)
        said.append((code, obj["error"]["code"], obj["error"]["message"].replace(stem + " (", "(")))
    assert said[0] == said[1] and said[0][1] == "output_changed" and "(transcript).md was changed" in said[0][2]
    assert _files(tmp_path, "x")["md"] == edited
    code, obj, _ = cli_json(capsys, "relabel", tmp_path / "x (transcript).json", "--label", "speaker_1", "--name", A,
                            "--overwrite")
    assert code == 0, obj
    _listed(tmp_path, "x")
    now = {k: d.decode("utf-8") for k, d in _files(tmp_path, "x").items()}
    assert A in now["md"] and "my note" not in now["md"] and f"<v {A}>" in now["vtt"]


@pytest.mark.parametrize("formats", ["srt", "md,json,srt"])
def test_added_formats_take_the_transcripts_own_settings(fx, tmp_path, capsys, formats):
    voiceprint(voices_dir(), A)
    a = audio(tmp_path / "x.m4a", match={"speaker_0": A})
    run(capsys, a, "--lang", "de", "--no-names")
    n = len(stub_steps.CALLS)
    code, recs, _ = run(capsys, a, "--format", formats)
    assert code == 0 and codes(recs[0], "notes")[-1] == "from_transcript" and len(stub_steps.CALLS) == n
    assert recs[0]["options"]["lang"] == ["de"] and recs[0]["options"]["names"] is False    # not voices_changed
    assert A not in (tmp_path / "x (transcript).srt").read_text(encoding="utf-8")
    code, recs, _ = run(capsys, a, "--format", formats)
    assert code == 0 and codes(recs[0], "notes")[-1] == "already_done"
    # a setting named has to be the transcript's, and the plain command still asks for its own
    for flags in (("--format", "md,json,vtt", "--no-speakers"), ("--format", "md,vtt", "--lang", "fr"),
                  ("--format", "md,vtt", "--speakers", "2"), (), ("--format", "json"), ("--format", "md")):
        code, recs, _ = run(capsys, a, *flags)
        assert code == 2 and recs[0]["error"]["code"] == "output_exists"
    assert not (tmp_path / "x (transcript).vtt").exists()


def test_a_file_in_the_way_is_named_and_nothing_is_written(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a")
    run(capsys, a, "--format", SUBS)
    (tmp_path / "x (transcript).srt").write_text("edited", encoding="utf-8")
    (tmp_path / "x (transcript).txt").write_text("mine", encoding="utf-8")
    (tmp_path / "x (transcript).md").unlink()
    before = _files(tmp_path, "x")
    for formats, name in (("json,srt,vtt", "srt"), ("md,txt", "txt")):     # changed, nothing to add; never listed
        for plan in ((), ("--plan",)):
            code, recs, _ = run(capsys, a, "--format", formats, *plan)
            assert code == 2 and recs[0]["error"]["code"] == "output_exists"
            assert recs[0]["error"]["params"]["out"] == f"x (transcript).{name}"
            assert _files(tmp_path, "x") == before


def test_overwrite_and_sidecars_transcribe_again(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a")
    run(capsys, a)
    n = len(stub_steps.CALLS)
    assert run(capsys, a, "--format", "vtt,sidecars")[0] == 0 and len(stub_steps.CALLS) == n + 1
    assert run(capsys, a, "--format", "md,json,vtt", "--overwrite")[0] == 0 and len(stub_steps.CALLS) == n + 2


@pytest.mark.parametrize("change", ["recording", "json", "seal"])
def test_a_transcript_that_does_not_match_gives_nothing(fx, tmp_path, capsys, change):
    a = audio(tmp_path / "x.m4a")
    run(capsys, a)
    jp, n = tmp_path / "x (transcript).json", len(stub_steps.CALLS)
    if change == "recording":
        audio(a, seed=2, sentences=9)
    elif change == "json":
        jp.write_text("{", encoding="utf-8")
    else:                                                   # edited and sealed again: not what its record lists
        jp.write_bytes(outputs.transcript_bytes({**json.loads(jp.read_text()), "displays": {"speaker_0": "x"}}))
    kept = jp.read_bytes()
    code, recs, _ = run(capsys, a, "--format", "md,json,vtt")
    assert code == 2 and recs[0]["error"]["code"] == "output_exists" and len(stub_steps.CALLS) == n
    code, recs, _ = run(capsys, a, "--format", "vtt")       # nothing in the way: transcribed, as in 0.1.6
    assert code == 0 and len(stub_steps.CALLS) == n + 1 and "from_transcript" not in codes(recs[0], "notes")
    assert jp.read_bytes() == kept


def test_subtitles_for_a_transcript_of_an_older_version(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a")
    first = run(capsys, a)[1][0]
    jp = tmp_path / "x (transcript).json"
    old = {**json.loads(jp.read_text()), "later_key": {"kept": True}}
    del old["tool"]                                         # 0.1.0 wrote none
    jp.write_bytes(outputs.transcript_bytes(old))
    record.record_path(first["id"]).unlink()                # expired, and the record knew the file's other hash
    n = len(stub_steps.CALLS)
    code, recs, _ = run(capsys, a, "--format", "md,json,srt")
    assert code == 0 and len(stub_steps.CALLS) == n and recs[0]["parent"] == first["id"]
    doc = _listed(tmp_path, "x")
    assert doc["later_key"] == {"kept": True} and doc["tool"] == {"version": __version__}
    assert list(doc)[:5] == ["format", "version", "seal", "record_id", "tool"]


def test_added_subtitles_carry_the_offers_and_say_the_voices_changed(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a", speakers=3, sentences=20, match={"speaker_1": B},
              ensemble={"hu_route": "no_pack", "hu_share": 0.4})
    first = run(capsys, a)[1][0]
    assert "language" in {o["kind"] for o in first["offers"]}
    voiceprint(voices_dir(), B)
    code, recs, _ = run(capsys, a, "--format", SUBS)
    rec = recs[0]
    assert code == 0 and codes(rec, "notes")[-2:] == ["from_transcript", "voices_changed"]
    assert {o["kind"] for o in rec["offers"]} == {o["kind"] for o in first["offers"]} | {"names"}
    doc = _listed(tmp_path, "x")
    assert {o["kind"] for o in doc["offers"]} == {o["kind"] for o in rec["offers"]}
    code, obj, _ = cli_json(capsys, "apply", rec["id"], "--choice", "names")
    assert code == 0, obj
    assert f"<v {B}>" in (tmp_path / "x (transcript).vtt").read_text(encoding="utf-8")
    _listed(tmp_path, "x")


def test_todays_setup_says_nothing_about_a_transcript_already_made(monkeypatch, tmp_path, capsys):
    fs = use_fakes(monkeypatch, tmp_path)
    a = audio(tmp_path / "x.m4a")
    run(capsys, a)
    fs.fluidaudio = False
    code, recs, _ = run(capsys, a, "--format", "md,json,vtt")
    assert code == 0 and recs[0]["warnings"] == [] and "speakers" not in {o["kind"] for o in recs[0]["offers"]}
    assert "<v Speaker 1>" in (tmp_path / "x (transcript).vtt").read_text(encoding="utf-8")


def test_a_plan_says_what_the_transcript_would_give(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a")
    run(capsys, a)
    before = _files(tmp_path, "x")
    code, recs, _ = run(capsys, a, "--format", "md,json,vtt,srt", "--plan")
    assert code == 0 and recs[0]["status"] == "plan" and recs[0]["outputs"] == []
    assert recs[0]["plan"] == {"routes": [], "estimate_s": 0.0,
                               "from_transcript": ["x (transcript).vtt", "x (transcript).srt"]}
    assert _files(tmp_path, "x") == before
    out = cli(capsys, "transcribe", a, "--format", "md,json,vtt,srt", "--plan")[1]
    assert "already transcribed; would write x (transcript).vtt, x (transcript).srt from its transcript" in out


def test_a_file_the_user_deleted_is_not_listed_any_more(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a")
    run(capsys, a, "--format", "md,json,txt")
    (tmp_path / "x (transcript).txt").unlink()
    assert run(capsys, a, "--format", "vtt")[0] == 0
    assert {o["kind"] for o in _listed(tmp_path, "x")["outputs"]} == {"md", "vtt"}


def test_subtitles_that_could_not_be_written_are_not_announced(fx, tmp_path, capsys, monkeypatch):
    a = audio(tmp_path / "x.m4a")
    run(capsys, a)
    before, write = _files(tmp_path, "x"), fsutil.atomic_write

    def full(path, data, **kw):                             # the disk fills up at the last file
        if Path(path).name == "x (transcript).json":
            raise OSError(28, "No space left on device")
        return write(path, data, **kw)

    monkeypatch.setattr(fsutil, "atomic_write", full)
    code, recs, _ = run(capsys, a, "--format", "md,json,vtt")
    assert code == 1 and "from_transcript" not in codes(recs[0], "notes")
    assert _files(tmp_path, "x") == before


# --------------------------------------------------------------------------- a transcript made with its own --voices
@pytest.mark.parametrize("formats", ["md,json", "md,json,vtt"])
@pytest.mark.parametrize("follow", [("--lang", "hu"), None])
def test_a_repeat_without_voices_keeps_the_folder_the_transcript_was_made_with(fx, tmp_path, capsys, formats, follow):
    prints = tmp_path / "prints"
    voiceprint(prints, A)
    a = audio(tmp_path / "x.m4a", match={"speaker_0": A}, ensemble={"hu_route": "no_pack", "hu_share": 0.6})
    first = run(capsys, a, "--voices", prints)[1][0]
    code, recs, _ = run(capsys, a, "--format", formats)
    rec = recs[0]
    assert code == 0 and "voices_changed" not in codes(rec, "notes")
    assert {o["kind"] for o in rec["offers"]} == {o["kind"] for o in first["offers"]}            # no "names" offer
    assert (rec["options"]["voices"], rec["options"]["voices_dir"]) == ("custom", str(prints))
    assert rec["voices_digest"] == first["voices_digest"]
    if follow is not None:
        for ref in (rec["id"], tmp_path / TJ):
            code, obj, _ = cli_json(capsys, "apply", ref, *follow)
            assert code in (0, 2), obj                          # the second time the language is settled
        assert A in json.loads((tmp_path / TJ).read_text())["displays"].values()


def test_a_print_added_to_that_folder_is_still_noticed(fx, tmp_path, capsys):
    prints = tmp_path / "prints"
    voiceprint(prints, A)
    a = audio(tmp_path / "x.m4a", speakers=2, match={"speaker_0": A, "speaker_1": B})
    run(capsys, a, "--voices", prints)
    voiceprint(prints, B)
    code, recs, _ = run(capsys, a, "--format", "md,json,vtt")
    assert code == 0 and codes(recs[0], "notes")[-2:] == ["from_transcript", "voices_changed"]
    code, obj, _ = cli_json(capsys, "apply", recs[0]["id"], "--choice", "names")
    assert code == 0, obj
    assert {A, B} <= set(json.loads((tmp_path / TJ).read_text())["displays"].values())


@pytest.mark.parametrize("gone", ["record", "folder"])
def test_a_folder_that_cannot_be_compared_is_not_called_changed(fx, tmp_path, capsys, gone):
    prints = tmp_path / "prints"
    voiceprint(prints, A)
    a = audio(tmp_path / "x.m4a", match={"speaker_0": A})
    run(capsys, a, "--voices", prints)
    if gone == "record":
        expire_all()
    else:
        shutil.rmtree(prints)
    code, recs, _ = run(capsys, a, "--format", "md,json,vtt")
    assert code == 0 and "voices_changed" not in codes(recs[0], "notes") and recs[0]["options"]["voices"] == "custom"
    assert f"<v {A}>" in (tmp_path / "x (transcript).vtt").read_text(encoding="utf-8")


def test_a_folder_named_now_is_the_one_compared(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a", match={"speaker_0": A})
    run(capsys, a)
    prints = tmp_path / "prints"
    voiceprint(prints, A)
    code, recs, _ = run(capsys, a, "--voices", prints, "--format", "md,json,vtt")
    assert code == 0 and codes(recs[0], "notes")[-1] == "voices_changed"
    assert (_offered(recs[0]), _own(recs[0])) == (str(prints), "default")


# --------------------------------------------------------------------------- what a repeat says
@pytest.mark.parametrize("formats", ["md,json", "md,json,vtt"])
def test_a_repeat_says_when_the_speaker_count_differs(fx, tmp_path, capsys, formats):
    a = audio(tmp_path / "x.m4a", speakers=2, sentences=20)
    run(capsys, a)
    code, recs, _ = run(capsys, a, "--speakers", "5", "--format", formats)
    assert code == 0 and codes(recs[0]) == ["speaker_count_differs"]
    code, recs, _ = run(capsys, a, "--speakers", "2", "--format", formats)
    assert code == 0 and codes(recs[0]) == []


def test_subtitles_of_a_silent_recording_say_so_again(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a", sentences=0)
    assert "no_speech" in codes(run(capsys, a)[1][0], "notes")
    rec = run(capsys, a, "--format", "md,json,vtt")[1][0]
    assert codes(rec, "notes")[-2:] == ["no_speech", "from_transcript"]


def test_an_already_done_record_holds_the_transcripts_settings(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a")
    first = run(capsys, a, "--lang", "de", "--no-names")[1][0]
    run(capsys, a, "--format", "md,json,vtt")
    rec = run(capsys, a, "--format", "md,json,vtt")[1][0]
    assert codes(rec, "notes")[-1] == "already_done"
    assert (rec["options"]["lang"], rec["options"]["names"]) == (["de"], False)
    assert rec["options_digest"] == first["options_digest"] and rec["options"]["format"] == ["md", "json", "vtt"]


def test_a_transcript_whose_speaker_step_found_nobody_keeps_its_header(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a", speakers=0)
    run(capsys, a)
    md = tmp_path / "x (transcript).md"
    before = md.read_bytes()
    assert b"0 speakers" in before
    md.unlink()
    assert codes(run(capsys, a)[1][0], "notes")[-1] == "from_transcript" and md.read_bytes() == before


# --------------------------------------------------------------------------- a repeat with another --voices folder
BOTH = {"speaker_0": A, "speaker_1": B}


def _shown(folder):
    return set(json.loads((folder / TJ).read_text())["displays"].values())


def test_names_taken_from_a_folder_survive_a_plain_repeat(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a", match=BOTH, ensemble={"hu_route": "no_pack", "hu_share": 0.6})
    run(capsys, a)
    prints = tmp_path / "prints"
    voiceprint(prints, A)
    rec = run(capsys, a, "--voices", prints)[1][0]
    assert cli_json(capsys, "apply", rec["id"], "--choice", "names")[0] == 0 and A in _shown(tmp_path)
    rec = run(capsys, a)[1][0]
    assert codes(rec, "notes")[-1] == "already_done" and "names" not in {o["kind"] for o in rec["offers"]}
    assert cli_json(capsys, "apply", rec["id"], "--lang", "hu")[0] == 0 and A in _shown(tmp_path)


@pytest.mark.parametrize("expired", [False, True])
@pytest.mark.parametrize("formats", ["md,json", "md,json,vtt"])
def test_another_folder_named_once_is_not_the_transcripts_own(fx, tmp_path, capsys, formats, expired):
    voiceprint(voices_dir(), B)
    a = audio(tmp_path / "x.m4a", match=BOTH, ensemble={"hu_route": "no_pack", "hu_share": 0.6})
    run(capsys, a)
    if expired:
        expire_all()
    prints = tmp_path / "prints"
    voiceprint(prints, A)
    other = run(capsys, a, "--voices", prints, "--format", formats)[1][0]
    assert codes(other, "notes")[-1] == "voices_changed"
    rec = run(capsys, a)[1][0]
    assert codes(rec, "notes")[-1] == "already_done" and rec["options"]["voices"] == "default"
    assert cli_json(capsys, "apply", rec["id"], "--lang", "hu")[0] == 0 and B in _shown(tmp_path)


@pytest.mark.parametrize("step", ["repeat", "relabel"])
def test_a_named_folder_stays_the_transcripts_own_when_another_is_named_once(fx, tmp_path, capsys, step):
    own, other = tmp_path / "own", tmp_path / "other"
    voiceprint(own, B)
    voiceprint(other, A)
    a = audio(tmp_path / "x.m4a", match=BOTH, ensemble={"hu_route": "no_pack", "hu_share": 0.6})
    run(capsys, a, "--voices", own)
    rec = run(capsys, a, "--voices", other, "--format", "md,json,vtt")[1][0]
    assert (_offered(rec), _own(rec)) == (str(other), str(own))
    if step == "relabel":
        assert cli_json(capsys, "relabel", rec["id"], "--label", "speaker_0", "--name", "Guest")[0] == 0
    rec = run(capsys, a)[1][0]
    assert codes(rec, "notes")[-1] == "already_done" and rec["options"]["voices_dir"] == str(own)
    assert cli_json(capsys, "apply", rec["id"], "--lang", "hu")[0] == 0 and B in _shown(tmp_path)


def test_the_folder_named_last_is_the_one_its_names_offer_uses(fx, tmp_path, capsys):
    voiceprint(voices_dir(), B)
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a)
    prints = tmp_path / "prints"
    voiceprint(prints, A)
    rec = run(capsys, a, "--voices", prints, "--format", "md,json,vtt")[1][0]
    assert cli_json(capsys, "apply", rec["id"], "--choice", "names")[0] == 0 and A in _shown(tmp_path)
    text = (tmp_path / TJ).read_text()
    assert str(prints) not in text and str(voices_dir()) not in text   # a path never leaves the record
    rec = run(capsys, a)[1][0]                                                     # and it's the transcript's own now
    assert codes(rec, "notes")[-1] == "already_done" and rec["options"]["voices_dir"] == str(prints)


def test_a_voices_folder_without_prints_is_not_called_changed(fx, tmp_path, capsys):
    prints = tmp_path / "prints"
    voiceprint(prints, A)
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a, "--voices", prints)
    for p in prints.iterdir():
        p.unlink()
    assert codes(run(capsys, a)[1][0], "notes")[-1] == "already_done"


def test_a_plain_repeat_of_a_silent_recording_says_so_again(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a", sentences=0)
    run(capsys, a)
    assert codes(run(capsys, a)[1][0], "notes")[-2:] == ["no_speech", "already_done"]


def test_a_repeat_without_names_records_no_voiceprints(fx, tmp_path, capsys):
    prints = tmp_path / "prints"
    voiceprint(prints, A)
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a, "--voices", prints, "--no-names")
    rec = run(capsys, a, "--no-names")[1][0]
    assert rec["voices_digest"] == "" and _offered(rec) is None and codes(rec, "notes")[-1] == "already_done"


def test_a_transcript_without_speakers_never_offers_names(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a", fail={"diarize": "empty"})
    run(capsys, a)
    voiceprint(voices_dir(), A)
    _plain(capsys, a, own="default")


def test_a_label_named_after_such_a_repeat_keeps_the_transcripts_folder(fx, tmp_path, capsys):
    voiceprint(voices_dir(), B)
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a)
    prints = tmp_path / "prints"
    voiceprint(prints, A)
    rec = run(capsys, a, "--voices", prints, "--format", "md,json,vtt")[1][0]
    got = cli_json(capsys, "relabel", rec["id"], "--label", "speaker_0", "--name", "Guest")
    assert got[0] == 0, got
    assert json.loads((tmp_path / TJ).read_text())["options"]["voices"] == "default"
    assert codes(run(capsys, a)[1][0], "notes")[-1] == "already_done"


def test_a_names_offer_outlives_a_label_named_by_hand(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a)
    prints = tmp_path / "prints"
    voiceprint(prints, A)
    rec = run(capsys, a, "--voices", prints, "--format", "md,json,vtt")[1][0]
    child = cli_json(capsys, "relabel", rec["id"], "--label", "speaker_1", "--name", "Guest")[1]["record"]
    assert (_offered(child), _own(child)) == (str(prints), "default")
    assert cli_json(capsys, "apply", child["id"], "--choice", "names")[0] == 0
    assert _shown(tmp_path) == {A, "Guest"}


def test_an_older_versions_repeat_doesnt_lend_its_folder(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a)
    expire_all()
    prints = tmp_path / "prints"
    voiceprint(prints, A)
    rec = run(capsys, a, "--voices", prints)[1][0]
    p = record.records_dir() / f"{rec['id']}.json"
    old = json.loads(p.read_text())
    old["options"].update(voices="custom", voices_dir=str(prints))                 # as 0.1.6 wrote it
    for o in old["offers"]:
        o.pop("voices", None)
    p.write_text(json.dumps(old))
    rec = run(capsys, a)[1][0]
    assert codes(rec, "notes")[-1] == "already_done" and rec["options"]["voices"] == "default"


def test_a_copy_of_the_folder_doesnt_replace_it(fx, tmp_path, capsys):
    own, copy = tmp_path / "own", tmp_path / "copy"
    voiceprint(own, A)
    shutil.copytree(own, copy)
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a, "--voices", own)
    rec = run(capsys, a, "--voices", copy, "--format", "md,json,vtt")[1][0]
    assert codes(rec, "notes")[-1] == "from_transcript" and _own(rec) == str(own)


def test_a_full_run_after_all_keeps_this_commands_own_settings(fx, tmp_path, capsys):
    prints = tmp_path / "prints"
    voiceprint(prints, A)
    a = audio(tmp_path / "x.m4a", match=BOTH)
    first = run(capsys, a, "--voices", prints)[1][0]
    p = record.records_dir() / f"{first['id']}.json"
    old = json.loads(p.read_text())
    for o in old["outputs"]:
        o["sha256"] = "0" * 64 if o["kind"] == "json" else o["sha256"]             # not the JSON its record lists
    p.write_text(json.dumps(old))
    rec = run(capsys, a, "--format", "vtt")[1][0]
    assert "from_transcript" not in codes(rec, "notes")
    assert _own(rec) == "default" and rec["voices_digest"] == ""


@pytest.mark.parametrize("expired", [False, True])
def test_a_moved_voices_folder_is_taken_up_once_it_is_named(fx, tmp_path, capsys, expired):
    prints, moved = tmp_path / "prints", tmp_path / "moved"
    voiceprint(prints, A)
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a, "--voices", prints)
    if expired:
        expire_all()
    prints.rename(moved)
    rec = run(capsys, a, "--voices", moved, "--format", "md,json,vtt")[1][0]
    assert codes(rec, "notes")[-1] != "voices_changed" and _own(rec) == str(moved)
    rec = run(capsys, a)[1][0]
    assert codes(rec, "notes")[-1] == "already_done" and rec["options"]["voices_dir"] == str(moved)


# --------------------------------------------------------------------------- chains of repeats and follow-ups
HU_LATER = {"hu_route": "no_pack", "hu_share": 0.6}


def _offered(rec):
    """The folder of a record's names offer: its path, "default" for the default one; None without an offer."""
    for o in rec["offers"]:
        if o["kind"] == "names":
            return o["voices"]["voices_dir"] if o["voices"]["voices"] == "custom" else "default"
    return None


def _own(rec):
    return rec["options"]["voices_dir"] if rec["options"]["voices"] == "custom" else "default"


def _plain(capsys, a, *args, own, note="already_done", offered=None):
    """A repeat that names no folder: what it says, what it offers and whose folder it gives as the transcript's."""
    rec = run(capsys, a, *args)[1][0]
    assert (codes(rec, "notes")[-1], _offered(rec), _own(rec)) == (note, offered, str(own))
    return rec


def _names(capsys, ref):
    code, obj, _ = cli_json(capsys, "apply", str(ref), "--choice", "names")
    return "no_offer" if code == 2 and obj["error"]["code"] == "no_offer" else obj["records"][0]


def _no_folder_named(folder, *prints):
    """No voiceprint folder's path in any file beside the recording, and the JSON's offers have their four keys."""
    files = [p for p in folder.iterdir() if p.is_file() and "(transcript)" in p.name]
    assert len(files) >= 2
    for p in files:
        assert not [d for d in prints if str(d) in p.read_text(encoding="utf-8")], p.name
    for o in json.loads((folder / TJ).read_text())["offers"]:
        assert list(o) == ["kind", "options", "apply_flag", "params"]


def _folders(tmp_path, own):
    """(the transcript's own folder or None for the default one, another one Y that holds ``A``'s voiceprint)."""
    y = tmp_path / "prints-y"
    voiceprint(y, A)
    if own is None:
        return None, y
    x = tmp_path / "prints-x"
    voiceprint(x, B)
    return x, y


@pytest.mark.parametrize("relabel", [None, "id-first", "json-first", "id-last"])
def test_each_records_names_offer_is_the_one_it_made(fx, tmp_path, capsys, relabel):
    _x, y = _folders(tmp_path, None)
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a)
    vtt = run(capsys, a, "--voices", y, "--format", "md,json,vtt")[1][0]
    assert codes(vtt, "notes")[-2:] == ["from_transcript", "voices_changed"]
    assert (_offered(vtt), _own(vtt)) == (str(y), "default")
    label = ("--label", "speaker_1", "--name", "Guest")
    if relabel in ("id-first", "json-first"):
        ref = vtt["id"] if relabel == "id-first" else tmp_path / TJ
        child = cli_json(capsys, "relabel", ref, *label)[1]["record"]
        assert (_offered(child), _own(child)) == (str(y), "default")
    plain = _plain(capsys, a, own="default")
    assert _names(capsys, plain["id"]) == "no_offer" and _names(capsys, a) == "no_offer"
    if relabel == "id-last":
        child = cli_json(capsys, "relabel", vtt["id"], *label)[1]["record"]
        assert (_offered(child), _own(child)) == (str(y), "default")
    _no_folder_named(tmp_path, y)
    done = _names(capsys, vtt["id"])
    assert (done["exit"], _offered(done), _own(done)) == (0, None, str(y))
    assert _shown(tmp_path) == {A, "Guest" if relabel else "Speaker 2"}
    _no_folder_named(tmp_path, y)
    _plain(capsys, a, own=y)


@pytest.mark.parametrize("formats", ["md,json", "md,json,vtt"])
def test_the_transcripts_own_folder_outlasts_a_chain(fx, tmp_path, capsys, formats):
    x, y = _folders(tmp_path, "x")
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a, "--voices", x)
    other = run(capsys, a, "--voices", y, "--format", formats)[1][0]
    assert (codes(other, "notes")[-1], _offered(other), _own(other)) == ("voices_changed", str(y), str(x))
    _plain(capsys, a, own=x)
    child = cli_json(capsys, "relabel", other["id"], "--label", "speaker_0", "--name", "Guest")[1]["record"]
    assert (_offered(child), _own(child)) == (str(y), str(x))
    rec = _plain(capsys, a, own=x)
    child = cli_json(capsys, "relabel", rec["id"], "--label", "speaker_0", "--name", "Guest two")[1]["record"]
    assert (_offered(child), _own(child)) == (None, str(x))                        # the plain repeat has none to carry
    assert _shown(tmp_path) == {"Guest two", B}
    _plain(capsys, a, own=x)
    _no_folder_named(tmp_path, x, y)


@pytest.mark.parametrize("formats", ["md,json", "md,json,vtt"])
def test_a_folder_gone_before_its_offer_is_applied_changes_nothing(fx, tmp_path, capsys, formats):
    x, y = _folders(tmp_path, "x")
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a, "--voices", x)
    rec = run(capsys, a, "--voices", y, "--format", formats)[1][0]
    aside = y.rename(tmp_path / "aside")
    before = (tmp_path / TJ).read_bytes()
    done = _names(capsys, rec["id"])
    assert (done["exit"], done["choice"], done["outputs"], _offered(done)) == (0, "names", [], str(y))
    assert (tmp_path / TJ).read_bytes() == before and B in _shown(tmp_path)
    assert [n["params"] for n in done["notes"] if n["code"] == "names_unchanged"] == [
        {"file": "x.m4a", "why": "isn't there any more"}]
    _plain(capsys, a, own=x)
    aside.rename(y)
    done = _names(capsys, rec["id"])
    assert _own(done) == str(y) and A in _shown(tmp_path)


@pytest.mark.parametrize("fail", [{"diar_wav": 1}, {"match": "exit"}, {"match": "garbage"}, {"match": "nofile"}])
@pytest.mark.parametrize("own", [None, "x"])
def test_a_match_that_fails_keeps_the_names_and_the_offer(fx, tmp_path, capsys, monkeypatch, own, fail):
    x, y = _folders(tmp_path, own)
    voiceprint(voices_dir(), B)
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a, *(("--voices", x) if x else ()))
    rec = run(capsys, a, "--voices", y)[1][0]
    before, real = (tmp_path / TJ).read_bytes(), pipeline._read_again
    bad = audio(tmp_path / "bad.m4a", match=BOTH, fail=fail)
    monkeypatch.setattr(pipeline, "_read_again", lambda *args: real(*args) and bad)
    done = _names(capsys, rec["id"])
    assert (done["exit"], done["outputs"], _offered(done), _own(done)) == (0, [], str(y), str(x or "default"))
    step = "audio conversion" if "diar_wav" in fail else "speaker ID"
    assert [(w["code"], w["params"]["step"], w["params"]["fallback"]) for w in done["warnings"]] == [
        ("speakers_failed", step, "the same names as before")]
    assert (tmp_path / TJ).read_bytes() == before
    monkeypatch.setattr(pipeline, "_read_again", real)
    done = _names(capsys, rec["id"])                                               # the same offer works again
    assert _own(done) == str(y) and A in _shown(tmp_path)


def test_a_missing_speaker_model_keeps_the_names(fx, tmp_path, capsys, monkeypatch):
    _x, y = _folders(tmp_path, None)
    voiceprint(voices_dir(), B)
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a)
    rec = run(capsys, a, "--voices", y)[1][0]
    before, real = (tmp_path / TJ).read_bytes(), pipeline.setup_api
    def without(**kw):
        rt, probs = real().resolve(**kw)
        return dataclasses.replace(rt, models={k: v for k, v in rt.models.items() if k != "campplus"}), probs
    monkeypatch.setattr(pipeline, "setup_api", lambda: SimpleNamespace(**{**vars(real()), "resolve": without}))
    done = _names(capsys, rec["id"])
    assert (done["exit"], done["outputs"], _offered(done)) == (0, [], str(y))
    assert codes(done, "warnings") == ["speakers_failed"] and (tmp_path / TJ).read_bytes() == before


def test_a_names_offer_never_matches_another_offers_folder(fx, tmp_path, capsys):
    _x, y = _folders(tmp_path, None)
    z = tmp_path / "prints-z"
    voiceprint(z, "Cara Moss")
    voiceprint(voices_dir(), B)
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a)
    first = run(capsys, a, "--voices", y)[1][0]
    second = run(capsys, a, "--voices", z, "--format", "md,json,vtt")[1][0]        # rewrites the JSON with its own offer
    before = (tmp_path / TJ).read_bytes()
    code, obj, _ = cli_json(capsys, "apply", first["id"], "--choice", "names")
    assert code == 2 and obj["error"]["code"] == "no_offer" and (tmp_path / TJ).read_bytes() == before
    assert obj["error"]["message"].startswith(f"Record {first['id']} has no open names offer")
    assert _own(_names(capsys, second["id"])) == str(z)


def _expire():
    for p in record.records_dir().glob("r-*.json"):
        p.unlink()


def _printed(rec, kind):
    """The record id in the command an offer's own sentence tells the reader to run."""
    summary = " ".join(next(o["summary"] for o in rec["offers"] if o["kind"] == kind))
    return summary.split("audiointake apply ")[1].split()[0]


@pytest.mark.parametrize("expired", [False, True])
@pytest.mark.parametrize("why", ["match-failed", "folder-gone", "no-speaker-program"])
def test_a_follow_up_that_changed_nothing_prints_a_command_that_works(monkeypatch, tmp_path, capsys, why, expired):
    fs = use_fakes(monkeypatch, tmp_path, fluidaudio=why != "no-speaker-program")
    voiceprint(voices_dir(), B)
    y = tmp_path / "prints-y"
    voiceprint(y, A)
    a = audio(tmp_path / "x.m4a", match=BOTH)
    first = run(capsys, a)[1][0]
    kind, real = "speakers" if why == "no-speaker-program" else "names", pipeline._read_again
    ref = first["id"] if kind == "speakers" else run(capsys, a, "--voices", y)[1][0]["id"]
    if why == "match-failed":
        bad = audio(tmp_path / "bad.m4a", match=BOTH, fail={"match": "exit"})
        monkeypatch.setattr(pipeline, "_read_again", lambda *args: real(*args) and bad)
    elif why == "folder-gone":
        y.rename(tmp_path / "aside")
    before = (tmp_path / TJ).read_bytes()
    done = cli_json(capsys, "apply", ref, "--choice", kind)[1]["records"][0]
    assert (done["exit"], done["outputs"]) == (0, []) and (tmp_path / TJ).read_bytes() == before
    if expired:                                                        # every record of the chain but this last one
        kept = {p: p.read_bytes() for p in record.records_dir().glob(f"{done['id']}.json")}
        _expire()
        for p, data in kept.items():
            p.write_bytes(data)
    monkeypatch.setattr(pipeline, "_read_again", real)
    fs.fluidaudio = True
    if why == "folder-gone":
        (tmp_path / "aside").rename(y)
    assert _printed(done, kind) == done["id"]
    again = cli_json(capsys, "apply", done["id"], "--choice", kind)[1]["records"][0]
    assert again["exit"] == 0 and again["outputs"] and (tmp_path / TJ).read_bytes() != before
    assert (B if kind == "speakers" else A) in _shown(tmp_path)


def test_an_offer_without_a_folder_isnt_said_to_be_gone(fx, tmp_path, capsys):
    x, y = _folders(tmp_path, "x")
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a, "--voices", x)
    rec = run(capsys, a, "--voices", y)[1][0]
    p = record.records_dir() / f"{rec['id']}.json"
    old = json.loads(p.read_text())
    for o in old["offers"]:
        o.pop("voices", None)                                                      # 0.1.6 didn't write it
    p.write_text(json.dumps(old))
    shutil.rmtree(x)                                                   # the transcript's own folder, not the offer's
    done = _names(capsys, rec["id"])
    assert [n["params"]["why"] for n in done["notes"] if n["code"] == "names_unchanged"] == ["isn't known any more"]


def test_a_name_can_be_given_with_the_id_of_a_follow_up_that_changed_nothing(fx, tmp_path, capsys):
    _x, y = _folders(tmp_path, None)
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a)
    rec = run(capsys, a, "--voices", y)[1][0]
    y.rename(tmp_path / "aside")
    done = _names(capsys, rec["id"])
    code, obj, _ = cli_json(capsys, "relabel", done["id"], "--label", "speaker_1", "--name", "Guest")
    assert code == 0 and "Guest" in _shown(tmp_path)
    assert _names(capsys, obj["record"]["id"])["notes"][-1]["code"] == "names_unchanged"      # Y is still on offer


def test_follow_ups_find_their_transcript_through_each_other(fx, tmp_path, capsys):
    _x, y = _folders(tmp_path, None)
    a = audio(tmp_path / "x.m4a", match=BOTH)
    first = run(capsys, a)[1][0]
    rec = run(capsys, a, "--voices", y)[1][0]
    aside = y.rename(tmp_path / "aside")
    one = _names(capsys, rec["id"])
    for r in (first, rec):
        (record.records_dir() / f"{r['id']}.json").unlink()
    two = _names(capsys, one["id"])
    assert two["parent"] == one["id"] and two["notes"][-1]["code"] == "names_unchanged"
    child = cli_json(capsys, "relabel", two["id"], "--label", "speaker_1", "--name", "Guest")[1]["record"]
    assert child["exit"] == 0 and "Guest" in _shown(tmp_path)
    aside.rename(y)
    assert _names(capsys, one["id"])["exit"] == 0 and _shown(tmp_path) == {A, "Guest"}


def test_a_follow_up_that_failed_stands_for_no_transcript(fx, tmp_path, capsys):
    _x, y = _folders(tmp_path, None)
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a)
    rec = run(capsys, a, "--voices", y)[1][0]
    (tmp_path / "x (transcript).md").write_text("my edits")
    failed = _names(capsys, rec["id"])
    assert failed["status"] != "done" and failed["error"]["code"] == "output_changed"
    code, obj, _ = cli_json(capsys, "apply", failed["id"], "--choice", "names")
    assert code == 2 and obj["error"]["code"] == "no_transcript_json"


@pytest.mark.parametrize("elsewhere", [False, True])
def test_an_expired_transcripts_follow_up_never_takes_another_transcript(fx, tmp_path, capsys, elsewhere):
    _x, y = _folders(tmp_path, None)
    a, out = audio(tmp_path / "x.m4a", match=BOTH), tmp_path / "out"
    out.mkdir()
    first = run(capsys, a, "--outdir", out)[1][0]
    rec = run(capsys, a, "--outdir", out, "--voices", y)[1][0]
    aside = y.rename(tmp_path / "aside")
    done = _names(capsys, rec["id"])
    assert done["parent"] == first["id"]
    aside.rename(y)
    if elsewhere:                                                      # the same recording, transcribed again beside it
        run(capsys, a, "--overwrite")
        before = (tmp_path / TJ).read_bytes()
    for r in (first, rec):
        (record.records_dir() / f"{r['id']}.json").unlink()
    code, obj, _ = cli_json(capsys, "apply", done["id"], "--choice", "names")
    assert code == 2 and obj["error"]["code"] == "no_transcript_json"
    assert not elsewhere or (tmp_path / TJ).read_bytes() == before


def test_a_folder_that_goes_while_its_voices_are_matched_keeps_the_names(fx, tmp_path, capsys, monkeypatch):
    _x, y = _folders(tmp_path, None)
    voiceprint(voices_dir(), B)
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a)
    rec = run(capsys, a, "--voices", y)[1][0]
    before = (tmp_path / TJ).read_bytes()
    monkeypatch.setattr(pipeline, "_match", lambda *args: shutil.rmtree(y) or {})   # the matcher found no voiceprint
    done = _names(capsys, rec["id"])
    assert (done["exit"], done["outputs"], _offered(done), _own(done)) == (0, [], str(y), "default")
    assert codes(done, "warnings") == ["speakers_failed"] and (tmp_path / TJ).read_bytes() == before


@pytest.mark.parametrize("own", [None, "x"])
def test_an_emptied_folder_takes_the_names_but_not_the_place(fx, tmp_path, capsys, own):
    x, y = _folders(tmp_path, own)
    voiceprint(voices_dir(), B)
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a, *(("--voices", x) if x else ()))
    assert B in _shown(tmp_path)
    rec = run(capsys, a, "--voices", y)[1][0]
    for p in y.iterdir():
        p.unlink()
    done = _names(capsys, rec["id"])
    assert (done["exit"], done["voices_digest"], _own(done)) == (0, "", str(x or "default"))
    assert _shown(tmp_path) == {"Speaker 1", "Speaker 2"}
    rec = _plain(capsys, a, own=x or "default", note="voices_changed", offered=str(x or "default"))
    _names(capsys, rec["id"])
    assert B in _shown(tmp_path)
    _plain(capsys, a, own=x or "default")
    _no_folder_named(tmp_path, y, *([x] if x else []))


@pytest.mark.parametrize("formats", ["md,json", "md,json,vtt"])
def test_a_moved_folder_named_again_goes_on_naming(fx, tmp_path, capsys, formats):
    x, _y = _folders(tmp_path, "x")
    a = audio(tmp_path / "x.m4a", match=BOTH, ensemble=HU_LATER)
    run(capsys, a, "--voices", x)
    moved = x.rename(tmp_path / "moved")
    rec = run(capsys, a, "--voices", moved, "--format", formats)[1][0]
    assert "voices_changed" not in codes(rec, "notes") and _own(rec) == str(moved)
    rec = _plain(capsys, a, own=moved)
    done = cli_json(capsys, "apply", rec["id"], "--lang", "hu")[1]["records"][0]
    assert _own(done) == str(moved) and B in _shown(tmp_path)


def test_an_emptied_default_folder_still_takes_the_names(fx, tmp_path, capsys):
    voiceprint(voices_dir(), B)
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a)
    shutil.rmtree(voices_dir())
    rec = _plain(capsys, a, own="default", note="voices_changed", offered="default")
    assert _names(capsys, rec["id"])["outputs"] and _shown(tmp_path) == {"Speaker 1", "Speaker 2"}
    _plain(capsys, a, own="default")


@pytest.mark.parametrize("prints", ["none", "another model's"])
def test_a_folder_without_a_usable_print_is_never_offered(fx, tmp_path, capsys, prints):
    voiceprint(voices_dir(), B)
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a)
    y = tmp_path / "prints-y"
    y.mkdir()
    if prints != "none":
        voiceprint(y, A, model_sha256="0" * 64)
    for formats in ("md,json", "md,json,vtt"):
        rec = run(capsys, a, "--voices", y, "--format", formats)[1][0]
        assert "voices_changed" not in codes(rec, "notes") and _offered(rec) is None and _own(rec) == "default"


def test_the_default_folder_never_counts_as_moved(fx, tmp_path, capsys):
    voiceprint(voices_dir(), B)
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a)
    copy = tmp_path / "copy"
    shutil.copytree(voices_dir(), copy)
    for p in voices_dir().iterdir():
        p.unlink()
    assert _own(run(capsys, a, "--voices", copy, "--format", "md,json,vtt")[1][0]) == "default"
    _plain(capsys, a, own="default", note="voices_changed", offered="default")


def test_two_empty_folders_are_not_one_that_moved(fx, tmp_path, capsys):
    x, z = tmp_path / "prints-x", tmp_path / "prints-z"
    x.mkdir()
    z.mkdir()
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a, "--voices", x)
    assert _own(run(capsys, a, "--voices", z, "--format", "md,json,vtt")[1][0]) == str(x)
    voiceprint(x, B)
    _plain(capsys, a, own=x, note="voices_changed", offered=str(x))


@pytest.mark.parametrize("own", [None, "x"])
def test_a_names_offer_whose_folder_expired_changes_nothing(fx, tmp_path, capsys, own):
    x, y = _folders(tmp_path, own)
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a, *(("--voices", x) if x else ()))
    run(capsys, a, "--voices", y, "--format", "md,json,vtt")
    expire_all()
    before = (tmp_path / TJ).read_bytes()
    done = _names(capsys, tmp_path / TJ)
    assert (done["exit"], done["outputs"]) == (0, [])
    assert sorted(kinds(done)) == sorted(o["kind"] for o in json.loads(before)["offers"])     # they all stay open
    assert "voices" not in next(o for o in done["offers"] if o["kind"] == "names")
    assert (tmp_path / TJ).read_bytes() == before
    if x is None:                                                                  # the default folder is still known
        voiceprint(voices_dir(), C)
        done = _names(capsys, tmp_path / TJ)
        assert _own(done) == "default" and done["voices_digest"] == voices.digest(voices_dir())
        _plain(capsys, a, own="default")


def test_an_older_versions_names_offer_uses_the_transcripts_own_folder(fx, tmp_path, capsys):
    x, _y = _folders(tmp_path, "x")
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a, "--voices", x)
    voiceprint(x, A)
    rec = run(capsys, a)[1][0]
    p = record.records_dir() / f"{rec['id']}.json"
    old = json.loads(p.read_text())
    for o in old["offers"]:
        o.pop("voices", None)                                                      # 0.1.6 didn't write it
    p.write_text(json.dumps(old))
    done = _names(capsys, rec["id"])
    assert _own(done) == str(x) and _shown(tmp_path) == {A, B}


@pytest.mark.parametrize("own", [None, "x"])
def test_another_language_names_from_the_folder_on_offer(fx, tmp_path, capsys, own):
    x, y = _folders(tmp_path, own)
    a = audio(tmp_path / "x.m4a", match=BOTH, ensemble=HU_LATER)
    run(capsys, a, *(("--voices", x) if x else ()))
    rec = run(capsys, a, "--voices", y)[1][0]
    done = cli_json(capsys, "apply", rec["id"], "--lang", "hu")[1]["records"][0]   # 0.1.6 named from it too
    assert (done["exit"], _own(done)) == (0, str(y)) and A in _shown(tmp_path)
    _plain(capsys, a, "--lang", "hu", own=y)
    _no_folder_named(tmp_path, y)


@pytest.mark.parametrize("gone", [None, "deleted", "emptied"])
@pytest.mark.parametrize("ref", ["plain", "other"])
def test_another_language_keeps_the_own_folder_without_an_offer_to_use(fx, tmp_path, capsys, ref, gone):
    x, y = _folders(tmp_path, "x")
    a = audio(tmp_path / "x.m4a", match=BOTH, ensemble=HU_LATER)
    run(capsys, a, "--voices", x)
    rec = run(capsys, a, "--voices", y, "--format", "md,json,vtt")[1][0]
    plain = _plain(capsys, a, own=x)
    if gone:
        shutil.rmtree(y)
        if gone == "emptied":
            y.mkdir()
    expect = (y, A) if ref == "other" and gone is None else (x, B)
    done = cli_json(capsys, "apply", (plain if ref == "plain" else rec)["id"], "--lang", "hu")[1]["records"][0]
    assert (done["exit"], _own(done)) == (0, str(expect[0])) and expect[1] in _shown(tmp_path)
    _plain(capsys, a, "--lang", "hu", own=expect[0])


def test_added_files_settle_the_names_offer_in_the_json_too(fx, tmp_path, capsys):
    x, y = _folders(tmp_path, "x")
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a, "--voices", x)

    def in_json():
        return "names" in {o["kind"] for o in json.loads((tmp_path / TJ).read_text())["offers"]}

    first = run(capsys, a, "--voices", y, "--format", "md,json,vtt")[1][0]
    assert _offered(first) == str(y) and in_json()
    rec = run(capsys, a, "--format", "md,json,srt")[1][0]
    assert codes(rec, "notes")[-1] == "from_transcript" and _offered(rec) is None and not in_json()
    assert _names(capsys, first["id"]) == "no_offer"                               # the JSON has moved on
    rec = run(capsys, a, "--voices", y, "--format", "md,json,txt")[1][0]
    assert _offered(rec) == str(y) and in_json()
    _no_folder_named(tmp_path, x, y)


def test_the_folder_named_last_wins_on_every_path(fx, tmp_path, capsys):
    x, y = _folders(tmp_path, "x")
    z = tmp_path / "prints-z"
    voiceprint(z, C)
    a = audio(tmp_path / "x.m4a", match={"speaker_0": A, "speaker_1": C})
    run(capsys, a, "--voices", x)
    first = run(capsys, a, "--voices", y, "--format", "md,json,vtt")[1][0]
    second = run(capsys, a, "--voices", z)[1][0]
    kept = {str(first["id"]): y, str(second["id"]): z, str(a): z, str(tmp_path / TJ): z}
    for ref, folder in kept.items():
        offers = record.open_offers(record.resolve(ref))
        assert [o["voices"]["voices_dir"] for o in offers if o["kind"] == "names"] == [str(folder)]
    assert _own(_names(capsys, a)) == str(z) and C in _shown(tmp_path)


def test_a_notes_file_carries_the_offers_folder(fx, tmp_path, capsys):
    x, y = _folders(tmp_path, "x")
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a, "--voices", x)
    rec = run(capsys, a, "--voices", y)[1][0]
    into = tmp_path / "notes.md"
    into.write_text("- they talked\n", encoding="utf-8")
    note = cli_json(capsys, "notes", rec["id"], "--into", into)[1]["record"]
    assert _offered(note) == str(y) and str(y) not in into.read_text(encoding="utf-8")
    record.record_path(rec["id"]).unlink()                                         # only the notes record has it now
    assert _own(_names(capsys, a)) == str(y) and A in _shown(tmp_path)


def test_a_repeat_that_fails_still_names_the_own_folder(fx, tmp_path, capsys):
    x, y = _folders(tmp_path, "x")
    a = audio(tmp_path / "x.m4a", match=BOTH)
    run(capsys, a, "--voices", x)
    (tmp_path / "x (transcript).md").write_text("mine now", encoding="utf-8")
    code, recs, _ = run(capsys, a, "--voices", y)
    assert code == 2 and recs[0]["error"]["code"] == "output_exists" and _own(recs[0]) == str(x)
