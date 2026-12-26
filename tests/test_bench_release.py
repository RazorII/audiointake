"""bench/bench_release.py, the release benchmark, on fakes: no model, no network, no GPU.

A fake runner stands in for every program the driver starts (the release's ``--version``, its Python, ``packs
list``, fleurs_routes.py, ``transcribe`` and ami_attrib.py) and writes what each would leave behind, and a fake
recorder for scripts/bench_conditions.py's, so nothing waits for the Mac to cool or samples it. The FLEURS
clip lists and the AMI pins are swapped for small ones made in the test, Thai numbers are left as they are (so
pythainlp isn't needed), and the AMI manual transcripts are a small zip made in the test. The committed history is
checked as it stands.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import wave
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"
VERSION = "0.1.4"
DATE = "2026-12-16"
MAC_ID = "mac-test"
MAC_DESC = "Test Mac, 8 GB"


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


br = _load("bench_release", BENCH / "bench_release.py")
bh = br._bench_history()

# What the fakes say: FLEURS references and the route's transcripts, per language and clip.
FLEURS = {
    "de_de": {"1": ("hallo welt", "hallo welt"), "2": ("eins zwei drei", "eins zwei")},   # 1 edit in 5 words
    "es_419": {"3": ("hola mundo", "hola mundo")},                                        # 0 in 2
    "hu_hu": {"4": ("jó napot", "jo napot")},                                             # 1 in 2
    "th_th": {"5": ("กข", "กค")},                                                         # 1 in 2 characters
}
# AMI: meeting -> (audio seconds, transcribe seconds, words judged [right, all], sentences [right, all],
#                  the manual transcript's words, the transcript's words)
AMI = {
    "M1": (2.0, 0.123456789, [9, 10], [3, 4], "hello world", "hello word"),
    "M2": (3.0, 0.25, [8, 10], [2, 4], "good morning all", "good morning all"),
}
EXPECTED = {"fleurs_de_wer": 20.0, "fleurs_es_wer": 0.0, "fleurs_hu_wer": 50.0, "fleurs_th_cer": 50.0,
            "ami_wer": 20.0, "ami_right_speaker": 85.0, "ami_rtf": round((0.123456789 + 0.25) / 5.0, 4)}
PAGE = ("# Benchmarks\n\n<!-- bench-history:start -->\n<!-- bench-history:end -->\n\n"
        "<!-- bench-conditions:start -->\n<!-- bench-conditions:end -->\n")
FLEURS_CLIP_S = 1.5
# A conditions block as scripts/bench_conditions.py writes one (its check() passes it); the fake recorder fills in
# the work and whether it's clean.
# The clips every committed run read: their hash in the run files.
COMMITTED_CLIPS = "aad25447929de18c314be352951a1d9f369b2347e8706e02cc67ac150ca8e2f4"
# FLEURS Norwegian, for a release set up with that pack: 2 edits in 5 words.
NORWEGIAN = {"7-0000": ("hei på deg", "hei på deg"), "9-0001": ("ha det", "hadde")}
BLOCK = {"schema": 1, "recorder": "bench_conditions.py",
         "machine": {"model": "Mac17,8", "name": "MacBook Pro", "chip": "Apple M5 Pro",
                     "cpu_cores": {"Super": 6, "Performance": 12}, "gpu_cores": 20, "memory_gb": 64,
                     "os": "macOS 27.2 (27C61)", "disk_free_gb": 100.0},
         "setup": {"power": "AC", "battery_pct": 100, "energy_mode": "automatic", "low_power_mode": False,
                   "lid": "open", "nice": 0, "priority": 31, "python": "3.14.2"},
         "start": {"time": "2026-12-16T10:00:00+01:00", "gate": {"met": True, "waited_s": 300}},
         "idle_before": None,
         "run": {"seconds": 3601.0, "cpu_pct": {"avg": 40.0, "max": 90.0, "p95": 80.0},
                 "gpu_pct": {"avg": 50.0, "max": 99.0, "p95": 95.0},
                 "die_max_c": {"avg": 70.0, "max": 88.0, "p95": 85.0}, "fan_rpm": {"avg": 2400, "max": 3900, "p95": 3500},
                 "system_w": {"avg": 38.5, "max": 61.0, "p95": 55.0},
                 "energy": {"total_wh": 38.5, "over_idle_wh": 32.0, "per": {}},
                 "thermal_pressure": {"worst": "nominal", "seconds_above_nominal": 0},
                 "memory": {"tool_peak_rss_gb": 5.3}, "others": {"busy_share": 0.0}},
         "ambient": {"start": {"room": "Room A", "temp_c": 21.1}, "end": {"room": "Room A", "temp_c": 21.4}},
         "sensors": {"source": "the Mac's own sensors", "failed_reads": 0}, "work": {}, "clean": True, "not_clean": []}


class FakeRecorder:
    """Stands in for bench_conditions.Recorder: notes when it gated, started and stopped, against the runner's calls."""

    def __init__(self, runner, clean: bool = True) -> None:
        self.runner, self.clean, self.events = runner, clean, []

    def wait_until_cool(self, max_wait=5400, window=180):
        self.events.append(("gate", max_wait, len(self.runner.calls)))
        return True

    def __enter__(self):
        self.events.append(("start", len(self.runner.calls)))
        return self

    def __exit__(self, *exc):
        self.events.append(("stop", len(self.runner.calls)))
        return False

    def result(self, work=None, extra=None):
        self.events.append(("result", work))
        b = copy.deepcopy(BLOCK)
        b["work"], b["clean"] = dict(work or {}), self.clean
        b["not_clean"] = [] if self.clean else ["didn't start cool and idle"]
        b["run"]["energy"]["per"] = {k: {"total_wh": round(38.5 / v, 3), "over_idle_wh": round(32.0 / v, 3)}
                                     for k, v in b["work"].items()}
        return b


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _wav(path: Path, seconds: float, rate: int = 8000) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\0\0" * int(seconds * rate))


class FakeRunner(br.Runner):
    """Answers each program the driver starts; ``trouble`` changes one answer to test a refusal."""

    def __init__(self, cwd: Path, version: str = VERSION) -> None:
        super().__init__(cwd)
        self.version = version
        self.calls: list[tuple[list[str], dict]] = []
        self.trouble: dict = {}
        self.packs = {pid: {"id": pid, "installed": True, "verified": True, "outdated": False, "version": 1}
                      for pid in ("core", "hu", "th")}

    def call(self, cmd, env, timeout, capture=True):
        argv = [str(c) for c in cmd]
        self.calls.append((argv, dict(env)))
        t = self.trouble
        if argv[1:] == ["--version"]:
            return 0, f"audiointake {t.get('cli_version', self.version)}\n", "", 0.1
        if argv[1:4] == ["-I", "-B", "-c"]:
            where = t.get("import_from", "lib/python3.14/site-packages/audiointake/__init__.py")
            return 0, json.dumps({"version": t.get("py_version", self.version), "file": f"/opt/x/{where}",
                                  "python": "3.14.2"}) + "\n", "", 0.1
        if argv[1:] == ["packs", "list", "--json"]:
            return 0, json.dumps({"exit": 0, "packs": list(self.packs.values())}), "", 0.1
        if Path(argv[3]).name == "fleurs_routes.py":
            return self._fleurs(argv)
        if Path(argv[3]).name == "norwegian_routes.py":
            return self._norwegian(argv)
        if argv[1] == "transcribe":
            return self._transcribe(argv)
        if Path(argv[3]).name == "ami_attrib.py":
            m = Path(argv[4]).name.split(".")[0]
            res = {"sentence": AMI[m][3], "word": AMI[m][2]}
            return 0, f"some table\nRESULT {json.dumps(res)}\n", "", 1.0
        raise AssertionError(f"unexpected call {argv}")

    def _fleurs(self, argv):
        work = Path(argv[5])
        assert argv[4] == "e2e" and argv[6:10] == list(br.LANGS) and argv[10:] == ["--python", argv[10 + 1]]
        tags = {}
        for lang, clips in FLEURS.items():
            (work / "fo" / "e2e" / lang).mkdir(parents=True)
            tags[lang] = {}
            for i, (_, hyp) in clips.items():
                if self.trouble.get("missing_txt") != (lang, i):
                    (work / "fo" / "e2e" / lang / f"{i}.txt").write_text(hyp, encoding="utf-8")
                tags[lang][i] = self.trouble.get("tag", {}).get((lang, i), "core")
        (work / "tags.json").write_text(json.dumps(tags), encoding="utf-8")
        return self.trouble.get("fleurs_rc", 0), "", "", 3600.5

    def _norwegian(self, argv):
        out = Path(argv[5]) / "fo" / "norwegian" / "nb_no"
        out.mkdir(parents=True)
        tag = "core+whisper-large-v3-norwegian"
        for i, (_, hyp) in NORWEGIAN.items():
            if self.trouble.get("missing_nb") != i:
                (out / f"{i}.txt").write_text(hyp, encoding="utf-8")
        (out / "clips.json").write_text(json.dumps({"clips": {
            "7-0000": {"tag": tag, "warnings": [], "notes": []},
            "9-0001": {"tag": "core", "warnings": [], "notes": ["norwegian_none"]}}}), encoding="utf-8")
        return self.trouble.get("norwegian_rc", 0), "", "", 900.25

    def _transcribe(self, argv):
        wav, out = Path(argv[2]), Path(argv[argv.index("--outdir") + 1])
        stem = wav.name[: -len(".wav")]
        m = stem.split(".")[0]
        (out / f"{stem}.asr.json").write_text("{}", encoding="utf-8")
        (out / f"{stem}.diar.rttm").write_text("", encoding="utf-8")
        turns = [{"start": 0.0, "end": 1.0, "label": "Speaker 1", "text": AMI[m][5]}]
        (out / f"{stem} (transcript).json").write_text(json.dumps({"turns": turns}), encoding="utf-8")
        rec = {"exit": 0, "status": "done", "error": None, "warnings": [], "notes": [{"code": "speakers_found"}],
               "offers": []}
        rec.update(self.trouble.get("record", {}).get(m, {}))
        doc = {"exit": rec["exit"], "records": [rec] * self.trouble.get("records", 1)}
        return self.trouble.get("transcribe_rc", {}).get(m, 0), json.dumps(doc), "", AMI[m][1]


@pytest.fixture
def world(tmp_path: Path, monkeypatch):
    """A repo with an empty benchmarks page, a prepared FLEURS folder, a fetched AMI folder and set-up homes."""
    fl, am = br.fleurs(), br.ami()
    monkeypatch.setattr(fl, "IDS", {lang: list(clips) for lang, clips in FLEURS.items()})
    monkeypatch.setattr(fl, "thai_spoken", lambda text: text)
    monkeypatch.setattr(br, "bench_commit", lambda repo=br.ROOT: "0" * 40)
    root = tmp_path / "repo"
    (root / "docs" / "benchmarks").mkdir(parents=True)
    (root / "docs" / "benchmarks.md").write_text(PAGE, encoding="utf-8")
    fleurs_dir = tmp_path / "fleurs"
    for lang, clips in FLEURS.items():
        (fleurs_dir / "fl" / lang).mkdir(parents=True)
        for i, (ref, _) in clips.items():
            _wav(fleurs_dir / "fl" / lang / f"{i}.wav", FLEURS_CLIP_S)
            (fleurs_dir / "fl" / lang / f"{i}.ref").write_text(ref, encoding="utf-8")
    ami_dir = tmp_path / "ami"
    (ami_dir / "ref").mkdir(parents=True)
    wavs, refs = {}, {}
    zip_path = ami_dir / "ami_public_manual_1.6.2.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        for m, (audio_s, _, _, _, words, _) in AMI.items():
            _wav(ami_dir / f"{m}.Array1-01.wav", audio_s)
            wavs[m] = ((ami_dir / f"{m}.Array1-01.wav").stat().st_size, _sha(ami_dir / f"{m}.Array1-01.wav"))
            (ami_dir / "ref" / f"{m}.rttm").write_text(f"reference speakers of {m}\n", encoding="utf-8")
            refs[m] = _sha(ami_dir / "ref" / f"{m}.rttm")
            xml = "".join(f'<w starttime="{n / 10:.1f}">{w}</w>' for n, w in enumerate(words.split()))
            z.writestr(f"words/{m}.A.words.xml", f"<nite:root>{xml}</nite:root>")
    monkeypatch.setattr(am, "A_SESSIONS", tuple(AMI))
    monkeypatch.setattr(am, "WAVS", wavs)
    monkeypatch.setattr(am, "RTTMS", refs)
    monkeypatch.setattr(am, "ANNOTATIONS", ("https://example.org/ami_public_manual_1.6.2.zip",
                                            zip_path.stat().st_size, _sha(zip_path)))
    home, cache, hf = tmp_path / "home", tmp_path / "cache", tmp_path / "hf"
    for d in (home, cache, hf):
        d.mkdir()
    monkeypatch.setenv("HF_TOKEN", "not-a-token")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "elsewhere"))

    class World:
        pass
    w = World()
    w.root, w.fleurs, w.ami, w.home, w.cache, w.hf, w.tmp = root, fleurs_dir, ami_dir, home, cache, hf, tmp_path
    w.scratch = tmp_path / "scratch"
    w.runner = FakeRunner(w.scratch)
    w.recorder = FakeRecorder(w.runner)
    w.recorder_args = []

    def recorder_for(args):
        w.recorder_args.append(args)
        return None if args.no_conditions else w.recorder
    monkeypatch.setattr(br, "recorder_for", recorder_for)

    def run(version=VERSION, date=DATE, flags=(), **over):
        args = {"--version": version, "--python": str(tmp_path / "tool" / "bin" / "python"),
                "--cli": str(tmp_path / "bin" / "audiointake"), "--fleurs": str(fleurs_dir), "--ami": str(ami_dir),
                "--home": str(home), "--cache": str(cache), "--scratch": str(w.scratch), "--mac-id": MAC_ID,
                "--mac-description": MAC_DESC, "--hf-cache": str(hf), "--date": date, "--root": str(root)}
        args.update(over)
        argv = ["run"] + [x for k, v in args.items() if v is not None for x in (k, v)] + list(flags)
        return br.main(argv, runner=w.runner)
    w.run = run
    return w


def _written(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in (root / "docs").rglob("*") if p.is_file())


def _history(root: Path) -> dict:
    return json.loads((root / "docs" / "benchmarks" / "history.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- a run

def test_a_run_writes_the_run_file_and_two_entries_and_redraws(world):
    assert world.run() == 0
    rel = f"docs/benchmarks/run-{VERSION}-{DATE}.json"
    assert _written(world.root) == ["docs/benchmarks.md", "docs/benchmarks/history.json",
                                    "docs/benchmarks/history.svg", rel]
    run = json.loads((world.root / rel).read_text(encoding="utf-8"))
    assert run["metrics"] == EXPECTED
    assert run["mac"] == {"id": MAC_ID, "description": MAC_DESC}
    assert run["install"] == {"cli": f"audiointake {VERSION}", "python": "3.14.2",
                              "packs": {"core": 1, "hu": 1, "th": 1}}
    assert run["ami"]["pooled"]["word"] == [17, 20] and run["ami"]["pooled"]["sentence"] == [5, 8]
    assert run["ami"]["meetings"]["M1"]["notes"] == ["speakers_found"]
    assert run["fleurs"]["langs"]["th_th"]["kind"] == "CER" and run["fleurs"]["langs"]["hu_hu"]["kind"] == "WER"

    entries = _history(world.root)["entries"]
    assert [e["dataset"] for e in entries] == [br.fleurs_dataset(), br.ami_dataset()]
    assert entries[0]["dataset"]["id"] == "google/fleurs" and entries[1]["dataset"]["id"] == "ami"
    for e in entries:
        assert (e["version"], e["date"], e["run"], e["mac"]) == (VERSION, DATE, rel, run["mac"])
    names = [n for e in entries for n in e["metrics"]]
    assert names == [n for n in br.METRICS if n != "fleurs_nb_wer"]
    assert "fleurs_nb" not in run and "Norwegian" not in (world.root / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    for e in entries:
        for name, m in e["metrics"].items():
            label, unit, better, _ = br.METRICS[name]
            assert m == {"label": label, "value": EXPECTED[name], "unit": unit, "better": better}

    assert bh.cmd_render(str(world.root), True) == 0
    page = (world.root / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    assert f"| {VERSION} |" in page and "Words with the right speaker, AMI meetings (%) ↑" in page
    assert "Real-time factor, AMI meetings ↓" in page


def test_every_program_gets_the_release_folders_and_no_stray_settings(world):
    assert world.run() == 0
    assert world.runner.calls
    for argv, env in world.runner.calls:
        assert env["AUDIOINTAKE_HOME"] == str(world.home) and env["AUDIOINTAKE_CACHE"] == str(world.cache), argv
        assert env["HF_HUB_CACHE"] == str(world.hf) and env["HF_HUB_OFFLINE"] == "1", argv
        assert env["HF_HUB_DISABLE_TELEMETRY"] == "1" and env["ORT_DISABLE_TELEMETRY"] == "1", argv
        assert "HF_TOKEN" not in env and "PYTHONPATH" not in env and "VIRTUAL_ENV" not in env, argv


def test_the_runner_starts_programs_in_scratch_with_no_input(tmp_path: Path):
    code = "import os, sys; print(os.getcwd()); print(repr(sys.stdin.read()))"
    rc, out, _, seconds = br.Runner(tmp_path).call([sys.executable, "-I", "-c", code], {"PATH": "/usr/bin"}, 60)
    assert rc == 0 and out.splitlines() == [str(tmp_path.resolve()), "''"] and seconds > 0
    with pytest.raises(br.BenchError, match="ran past 0.5 s"):
        br.Runner(tmp_path).call([sys.executable, "-I", "-c", "import time; time.sleep(5)"], {}, 0.5)


def test_the_transcribe_call_is_ami_pys(world):
    assert world.run() == 0
    calls = [argv for argv, _ in world.runner.calls if argv[1:2] == ["transcribe"]]
    out = world.scratch / "ami"
    assert calls == [br.ami().transcribe_argv([str(world.tmp / "bin" / "audiointake")], world.ami / f"{m}.Array1-01.wav",
                                              out) for m in AMI]
    assert calls[0][1:] == ["transcribe", str(world.ami / "M1.Array1-01.wav"), "--format", "sidecars,json",
                            "--outdir", str(out), "--no-names", "--overwrite", "--json"]


def test_speaker_attribution_runs_on_the_releases_own_python(world):
    assert world.run() == 0
    calls = [argv for argv, _ in world.runner.calls if len(argv) > 3 and Path(argv[3]).name == "ami_attrib.py"]
    assert len(calls) == len(AMI)
    assert all(argv[:3] == [str(world.tmp / "tool" / "bin" / "python"), "-I", "-B"] for argv in calls)


def test_the_run_file_is_rounded_and_holds_no_paths_or_text(world):
    assert world.run() == 0
    text = (world.root / "docs" / "benchmarks" / f"run-{VERSION}-{DATE}.json").read_text(encoding="utf-8")
    assert not re.search(r"\.\d{9,}", text), "a figure wasn't rounded"
    run = json.loads(text)
    assert run["ami"]["meetings"]["M1"]["seconds"] == 0.123
    assert run["ami"]["pooled"]["rtf"] == round((0.123456789 + 0.25) / 5.0, 6)
    assert str(world.tmp) not in text and not re.search(r'"[/~]', text), "a path in the run file"
    for words in ("hello", "morning", "hallo", "hola", "napot"):
        assert words not in text


def test_rounded_rounds_named_figures_at_any_depth():
    got = br.rounded({"seconds": 1.23456789, "x": [{"rate": 2.0000049999, "units": 7}], "label": 1.23456789})
    assert got == {"seconds": 1.235, "x": [{"rate": 2.0, "units": 7}], "label": 1.23456789}


def test_history_values_are_rounded_to_their_places(world):
    assert world.run() == 0
    for e in _history(world.root)["entries"]:
        for name, m in e["metrics"].items():
            assert m["value"] == round(m["value"], br.METRICS[name][3])
            assert not re.search(r"\.\d{5,}", json.dumps(m["value"])), name


# --------------------------------------------------------------------------- refusals: nothing written

def _refused(world, capsys, *needles: str, **over) -> None:
    before = _written(world.root)
    assert world.run(**over) == 1
    err = capsys.readouterr().err
    assert "nothing written" in err
    for n in needles:
        assert n in err, err
    assert _written(world.root) == before


@pytest.mark.parametrize("trouble,needle", [
    ({"fleurs_rc": 1}, "the FLEURS route failed"),
    ({"tag": {("th_th", "5"): "thai_screen_failed"}}, "thai_screen_failed"),
    ({"missing_txt": ("de_de", "2")}, "without a transcript"),
], ids=["exit", "failed-tag", "missing-transcript"])
def test_a_failed_fleurs_route_is_refused(world, capsys, trouble, needle):
    world.runner.trouble = trouble
    _refused(world, capsys, needle)


@pytest.mark.parametrize("trouble,needle", [
    ({"transcribe_rc": {"M2": 3}}, "M2: transcribe exited 3"),
    ({"record": {"M1": {"status": "failed", "error": {"code": "asr_failed"}}}}, "asr_failed"),
    ({"record": {"M1": {"warnings": [{"code": "diarization_failed", "params": {}}]}}}, "diarization_failed"),
    ({"record": {"M2": {"warnings": [{"code": "no_speaker_labels", "params": {}}]}}}, "no_speaker_labels"),
    ({"records": 2}, "2 record(s)"),
], ids=["exit", "record-failed", "step-failed-warning", "no-speakers", "two-records"])
def test_a_failed_meeting_is_refused(world, capsys, trouble, needle):
    world.runner.trouble = trouble
    _refused(world, capsys, needle)


@pytest.mark.parametrize("trouble,needle", [
    ({"cli_version": "0.1.3"}, "not 'audiointake 0.1.4'"),
    ({"py_version": "0.1.3"}, "imports audiointake 0.1.3, not 0.1.4"),
    ({"import_from": "src/audiointake/__init__.py"}, "from a source folder"),
], ids=["cli", "python", "source-folder"])
def test_a_version_mismatch_is_refused_before_any_model_runs(world, capsys, trouble, needle):
    world.runner.trouble = trouble
    _refused(world, capsys, needle)
    started = [argv for argv, _ in world.runner.calls if "transcribe" in argv or "e2e" in argv]
    assert started == []


@pytest.mark.parametrize("pack,state", [("th", {"verified": False}), ("hu", {"outdated": True}),
                                         ("core", {"installed": False})])
def test_packs_that_arent_ready_are_refused(world, capsys, pack, state):
    world.runner.packs[pack].update(state)
    _refused(world, capsys, f"the pack(s) {pack} aren't installed, verified and current")


@pytest.mark.parametrize("flag,which", [("--home", 0), ("--cache", 1)])
def test_audiointakes_default_folders_are_refused(world, capsys, flag, which):
    default = br.default_folders()[which]
    default.mkdir(parents=True, exist_ok=True)
    _refused(world, capsys, f"{flag} is audiointake's default folder", **{flag: str(default)})
    assert world.runner.calls == []


def test_a_bad_version_is_refused(world, capsys):
    _refused(world, capsys, "--version must be X.Y.Z", version="0.1")


def test_a_scratch_folder_in_use_is_refused(world, capsys):
    world.scratch.mkdir()
    (world.scratch / "left over").write_text("x", encoding="utf-8")
    _refused(world, capsys, "must be new or empty")


def test_fleurs_clips_missing_are_refused(world, capsys):
    (world.fleurs / "fl" / "hu_hu" / "4.ref").unlink()
    _refused(world, capsys, "--fleurs lacks 1 clip file(s), hu_hu/4.ref first")


@pytest.mark.parametrize("name", ["M2.Array1-01.wav", "ref/M1.rttm", "ami_public_manual_1.6.2.zip"])
def test_ami_files_off_their_pins_are_refused(world, capsys, name):
    with open(world.ami / name, "ab") as f:
        f.write(b"\0")
    _refused(world, capsys, f"--ami: {name} is missing or doesn't match")


def test_the_same_run_file_twice_is_refused(world, capsys):
    assert world.run() == 0
    shutil.rmtree(world.scratch)
    _refused(world, capsys, "is already there")


def test_a_later_run_on_other_clips_is_refused(world, capsys):
    assert world.run() == 0
    shutil.rmtree(world.scratch)
    (world.fleurs / "fl" / "de_de" / "1.ref").write_text("hallo welt!", encoding="utf-8")
    _refused(world, capsys, "holds other clips than the 0.1.4 run read", version="0.1.5", date="2026-12-20")


def test_a_bad_history_leaves_no_run_file(world, capsys):
    (world.root / "docs" / "benchmarks" / "history.json").write_text(
        json.dumps({"schema": 1, "tool": "audiointake", "entries": [{"version": "0.1.0"}]}), encoding="utf-8")
    _refused(world, capsys, "history.json would be malformed")


def test_uncommitted_bench_changes_are_refused(tmp_path: Path):
    repo = tmp_path / "repo"
    (repo / "bench").mkdir(parents=True)
    (repo / "bench" / "x.py").write_text("x = 1\n", encoding="utf-8")
    git = ["git", "-C", str(repo), "-c", "user.name=Jane Doe", "-c", "user.email=jane@example.com"]
    for args in (["init", "-q"], ["add", "bench/x.py"], ["commit", "-q", "-m", "x"]):
        subprocess.run(git + args, check=True, capture_output=True)
    head = subprocess.run(git + ["rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    assert br.bench_commit(repo) == head
    (repo / "bench" / "x.py").write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(br.BenchError, match="uncommitted changes"):
        br.bench_commit(repo)


# --------------------------------------------------------------------------- Norwegian, with its pack

@pytest.fixture
def norwegian(world, monkeypatch):
    """The same world with the Norwegian pack in the release's folder and its clips beside the four languages'."""
    monkeypatch.setattr(br._sibling("norwegian_routes"), "FLEURS_CLIPS", len(NORWEGIAN))
    world.runner.packs["nb"] = {"id": "nb", "installed": True, "verified": True, "outdated": False, "version": 1}
    d = world.fleurs / "fl" / "nb_no"
    d.mkdir()
    for i, (ref, _) in NORWEGIAN.items():
        _wav(d / f"{i}.wav", FLEURS_CLIP_S)
        (d / f"{i}.ref").write_text(ref, encoding="utf-8")
    return world


def test_norwegian_is_a_part_and_an_entry_of_its_own(norwegian):
    world = norwegian
    assert world.run() == 0
    run = _run_file(world.root)
    assert run["metrics"] == {**EXPECTED, "fleurs_nb_wer": 40.0}
    assert run["install"]["packs"] == {"core": 1, "hu": 1, "th": 1, "nb": 1}
    part = run["fleurs_nb"]
    assert part["langs"]["nb_no"]["routes"] == {"core": 1, "core+whisper-large-v3-norwegian": 1}
    assert part["langs"]["nb_no"]["left_to_core"] == 1 and part["seconds"] == 900.25
    assert set(run["fleurs"]["langs"]) == set(br.LANGS)
    assert part["clips_sha256"] != run["fleurs"]["clips_sha256"]
    entries = _history(world.root)["entries"]
    assert [(e["dataset"], e.get("variant"), list(e["metrics"])) for e in entries] == [
        (br.fleurs_dataset(), None, list(br.FLEURS_METRIC.values())),
        (br.ami_dataset(), None, ["ami_wer", "ami_right_speaker", "ami_rtf"]),
        (br.fleurs_dataset(), "norwegian", ["fleurs_nb_wer"])]
    assert bh.cmd_render(str(world.root), True) == 0
    assert "Word error rate, FLEURS Norwegian" in (world.root / "docs" / "benchmarks.md").read_text(encoding="utf-8")


def test_norwegian_runs_the_whole_command_after_the_recorded_part(norwegian):
    world = norwegian
    assert world.run() == 0
    argv, env = world.runner.calls[-1]
    assert argv[1:] == ["-I", "-B", str(BENCH / "norwegian_routes.py"), "fleurs", str(world.scratch / "fleurs"),
                        "--cli", str(world.tmp / "bin" / "audiointake")]
    assert env["AUDIOINTAKE_HOME"] == str(world.home)
    # the recorder had stopped, and the energy is divided by the same hours as without Norwegian
    hours = round((sum(len(c) for c in FLEURS.values()) * FLEURS_CLIP_S + sum(a[0] for a in AMI.values())) / 3600, 4)
    assert ("stop", len(world.runner.calls) - 1) in world.recorder.events
    assert ("result", {"audio_hour": hours}) in world.recorder.events


def test_the_four_languages_come_out_the_same_with_and_without_norwegian(norwegian):
    world = norwegian
    assert world.run() == 0
    with_nb = _run_file(world.root), _history(world.root)["entries"]
    shutil.rmtree(world.scratch)
    shutil.rmtree(world.root / "docs" / "benchmarks")
    world.runner.packs["nb"]["installed"] = False                        # its clips are still in the folder
    assert world.run() == 0
    without, entries = _run_file(world.root), _history(world.root)["entries"]
    assert entries == [e for e in with_nb[1] if "variant" not in e]
    for key in ("fleurs", "ami", "conditions"):
        assert without[key] == with_nb[0][key], key


@pytest.mark.parametrize("trouble,needle", [
    ({"norwegian_rc": 1}, "the Norwegian route failed"), ({"missing_nb": "9-0001"}, "without a transcript"),
], ids=["exit", "missing-transcript"])
def test_a_failed_norwegian_route_is_refused(norwegian, capsys, trouble, needle):
    norwegian.runner.trouble = trouble
    _refused(norwegian, capsys, needle)


@pytest.mark.parametrize("state", [{"verified": False}, {"outdated": True}])
def test_a_norwegian_pack_that_isnt_ready_is_refused_not_left_out(norwegian, capsys, state):
    norwegian.runner.packs["nb"].update(state)
    _refused(norwegian, capsys, "the pack(s) nb aren't installed, verified and current")


def test_the_norwegian_pack_without_its_clips_is_refused_before_any_model_runs(norwegian, capsys):
    (norwegian.fleurs / "fl" / "nb_no" / "9-0001.ref").unlink()
    _refused(norwegian, capsys, "the nb pack is installed", "--every-recording")
    assert not any(Path(argv[3]).name == "fleurs_routes.py" for argv, _ in norwegian.runner.calls if len(argv) > 3)


def test_a_release_without_the_pack_says_it_has_no_norwegian_figure(world, capsys):
    assert world.run() == 0
    err = capsys.readouterr().err
    assert "no Norwegian figure" in err and "and 2 entries in" in err


def test_a_later_run_reads_the_same_norwegian_clips_or_is_refused(norwegian, capsys):
    world = norwegian
    assert world.run() == 0
    shutil.rmtree(world.scratch)
    world.runner.version = "0.1.5"
    assert world.run(version="0.1.5", date="2026-12-19") == 0
    assert [e["version"] for e in _history(world.root)["entries"] if e.get("variant")] == [VERSION, "0.1.5"]
    shutil.rmtree(world.scratch)
    (world.fleurs / "fl" / "nb_no" / "7-0000.ref").write_text("hei på dere", encoding="utf-8")
    world.runner.version = "0.1.6"
    _refused(world, capsys, "holds other clips than the 0.1.4 run read", version="0.1.6", date="2026-12-20")


def test_the_clip_hash_of_the_four_languages_is_the_one_every_committed_run_has(world, norwegian):
    """The hash is spelled out here a second time: if its make-up changed, no release could be compared again."""
    lines = [f"{lang}/{i}{ext} {_sha(world.fleurs / 'fl' / lang / (i + ext))}\n"
             for lang in ("de_de", "es_419", "hu_hu", "th_th") for i in FLEURS[lang] for ext in (".wav", ".ref")]
    assert br.fleurs_clips(world.fleurs) == hashlib.sha256("".join(lines).encode()).hexdigest()

    runs = [e for e in br._load_history(ROOT / br.HISTORY)["entries"]
            if e.get("dataset") == br.fleurs_dataset() and "variant" not in e]
    digests = {json.loads((ROOT / e["run"]).read_text(encoding="utf-8"))["fleurs"]["clips_sha256"] for e in runs}
    assert len(runs) >= 5 and digests == {COMMITTED_CLIPS}
    br.check_same_clips(ROOT, COMMITTED_CLIPS)
    with pytest.raises(br.BenchError, match="holds other clips"):
        br.check_same_clips(ROOT, "0" * 64)


# --------------------------------------------------------------------------- no runs

def test_no_run_records_the_reason_and_a_run_replaces_it(world, capsys):
    argv = ["no-run", "--version", VERSION, "--date", "2026-12-09", "--reason", "not measured yet",
            "--root", str(world.root)]
    assert br.main(argv) == 0
    assert _history(world.root)["entries"] == [{"version": VERSION, "date": "2026-12-09", "no_run": "not measured yet"}]
    assert "no run: not measured yet" in (world.root / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    assert world.run() == 0
    entries = _history(world.root)["entries"]
    assert len(entries) == 2 and all("no_run" not in e for e in entries)
    assert "replaced 0.1.4's earlier entry (no run: not measured yet)" in capsys.readouterr().err
    assert bh.cmd_render(str(world.root), True) == 0


def test_no_run_is_refused_over_runs(world, capsys):
    assert world.run() == 0
    before = _history(world.root)
    argv = ["no-run", "--version", VERSION, "--date", DATE, "--reason", "x", "--root", str(world.root)]
    assert br.main(argv) == 1
    assert "has runs for 0.1.4" in capsys.readouterr().err
    assert _history(world.root) == before


def test_no_run_needs_a_reason(world, capsys):
    argv = ["no-run", "--version", VERSION, "--date", DATE, "--reason", "  ", "--root", str(world.root)]
    assert br.main(argv) == 1
    assert not (world.root / "docs" / "benchmarks" / "history.json").exists()


# --------------------------------------------------------------------------- datasets and names

def test_the_ami_revision_pins_every_file(monkeypatch):
    am = br.ami()
    first = br.ami_dataset()
    assert first["id"] == "ami" and re.fullmatch(r"[0-9a-f]{16}", first["revision"])
    lines = br.ami_pins()
    assert len(lines) == 2 * len(am.A_SESSIONS) + 1
    assert first["revision"] == hashlib.sha256("".join(x + "\n" for x in lines).encode()).hexdigest()[:16]
    assert br.ami_dataset() == first
    m, commit = am.A_SESSIONS[0], am.BUT_COMMIT
    for attr, value in (("WAVS", {**am.WAVS, m: (am.WAVS[m][0], "0" * 64)}), ("RTTMS", {**am.RTTMS, m: "0" * 64}),
                        ("BUT_COMMIT", "f" * 40),
                        ("ANNOTATIONS", (am.ANNOTATIONS[0], am.ANNOTATIONS[1], "0" * 64))):
        with monkeypatch.context() as mp:
            mp.setattr(am, attr, value)
            if attr == "BUT_COMMIT":
                mp.setattr(am, "RTTM_URL", am.RTTM_URL.replace(commit, value))
            assert br.ami_dataset()["revision"] != first["revision"], attr


def test_fleurs_is_pinned_to_the_dataset_commit():
    assert br.fleurs_dataset() == {"id": "google/fleurs", "revision": br.fleurs().DATASET_COMMIT}


def test_metric_names_units_and_directions():
    assert set(br.METRICS) == {n for names in br.PART_METRICS.values() for n in names}
    for name, (label, unit, better, places) in br.METRICS.items():
        assert bh.METRIC_RE.match(name) and label.strip() == label and label
        assert unit in ("%", "") and better in ("lower", "higher") and places >= 2
    assert br.METRICS["ami_right_speaker"][2] == "higher"
    assert set(br.FLEURS_METRIC) == set(br.LANGS)


def test_the_committed_history_is_valid_current_and_keeps_its_metrics():
    data = bh.load(str(ROOT))
    bh.validate_data(data, str(ROOT))
    assert data["tool"] == "audiointake"
    assert bh.cmd_render(str(ROOT), True) == 0
    for e in data["entries"]:
        for name, m in e.get("metrics", {}).items():
            label, unit, better, _ = br.METRICS[name]
            assert (m["label"], m["unit"], m["better"]) == (label, unit, better), name
        if "dataset" in e:
            assert e["dataset"]["id"] in ("google/fleurs", "ami"), e["version"]


# --------------------------------------------------------------------------- test conditions

def _run_file(root: Path) -> dict:
    return json.loads((root / "docs" / "benchmarks" / f"run-{VERSION}-{DATE}.json").read_text(encoding="utf-8"))


def _bench_conditions():
    return br._bench_conditions()


def test_a_run_records_its_conditions_around_fleurs_and_ami(world):
    assert world.run() == 0
    run = _run_file(world.root)
    assert _bench_conditions().check(run) == []
    hours = round((sum(len(c) for c in FLEURS.values()) * FLEURS_CLIP_S + sum(a[0] for a in AMI.values())) / 3600, 4)
    assert run["conditions"]["work"] == {"audio_hour": hours}
    # the run file is public, so its block is the reduced one: a date, no time of day, nothing about the room
    c = run["conditions"]
    assert c["published"] == "reduced" and c["start"]["date"] == "2026-12-16" and "time" not in c["start"]
    assert "ambient" not in c and "Room A" not in json.dumps(run) and "21.1" not in json.dumps(c)
    assert _bench_conditions().private_fields(c) == []
    # gated after the install checks, then sampling from the first FLEURS call to the last AMI one
    checks = 3                                   # --version, the import probe, packs list
    assert world.recorder.events == [("gate", br.GATE_S, checks), ("start", checks),
                                     ("stop", len(world.runner.calls)), ("result", {"audio_hour": hours})]
    assert Path(world.runner.calls[checks][0][3]).name == "fleurs_routes.py"
    page = (world.root / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    assert "## Test conditions" in page
    assert (f"**audiointake {VERSION}**, {DATE}, {MAC_DESC} ([`run-{VERSION}-{DATE}.json`]"
            f"(benchmarks/run-{VERSION}-{DATE}.json)):") in page
    assert "| Setup | on mains power, Energy Mode automatic, lid open, nice 0, scheduling priority 31 |" in page
    assert "| audiointake's peak memory | 5.3 GiB resident (RSS, which also counts the files it mapped) |" in page and "Wh per hour of audio" in page
    assert "Not clean" not in page
    ami_entry = [e for e in _history(world.root)["entries"] if e["dataset"]["id"] == "ami"][0]
    assert "ami_rtf" in ami_entry["metrics"]
    assert bh.cmd_render(str(world.root), True) == 0
    assert br.main(["conditions", "--check", "--root", str(world.root)]) == 0


def test_the_gate_waits_as_long_as_asked(world):
    assert world.run(flags=["--gate", "60"]) == 0
    assert world.recorder.events[0][:2] == ("gate", 60.0)


def test_a_run_that_isnt_clean_publishes_no_real_time_factor(world, capsys):
    world.recorder.clean = False
    assert world.run() == 0
    run = _run_file(world.root)
    assert run["conditions"]["clean"] is False and run["ami"]["pooled"]["seconds"] == round(0.123456789 + 0.25, 3)
    ami_entry = [e for e in _history(world.root)["entries"] if e["dataset"]["id"] == "ami"][0]
    assert "ami_rtf" not in ami_entry["metrics"] and "ami_wer" in ami_entry["metrics"]
    page = (world.root / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    assert "| Not clean, so its timings, energy and memory aren't published | didn't start cool and idle |" in page
    assert bh.cmd_render(str(world.root), True) == 0
    assert "not clean (didn't start cool and idle)" in capsys.readouterr().err


def test_no_conditions_records_none_and_publishes_no_real_time_factor(world, capsys):
    assert world.run(flags=["--no-conditions"]) == 0
    run = _run_file(world.root)
    assert run["conditions"] == "not recorded" and world.recorder.events == []
    ami_entry = [e for e in _history(world.root)["entries"] if e["dataset"]["id"] == "ami"][0]
    assert "ami_rtf" not in ami_entry["metrics"]
    page = (world.root / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    assert "## Test conditions" not in page
    assert "not clean (no conditions recorded)" in capsys.readouterr().err


def test_preflight_starts_no_recorder(world):
    assert world.run(flags=["--preflight"]) == 0
    assert world.recorder_args == [] and world.recorder.events == []


def test_the_conditions_options_reach_the_recorder(world):
    assert world.run(flags=["--sensors", "reader --once", "--sensors-label", "the Mac's sensors",
                            "--series", str(world.tmp / "s.csv")]) == 0
    a = world.recorder_args[0]
    assert (a.sensors, a.sensors_label, a.series) == ("reader --once", "the Mac's sensors", str(world.tmp / "s.csv"))
    assert not hasattr(a, "ambient")


def test_a_page_with_nowhere_for_the_conditions_is_refused_before_anything_is_written(world, capsys):
    (world.root / "docs" / "benchmarks.md").write_text(PAGE.split("\n\n<!-- bench-conditions")[0] + "\n",
                                                       encoding="utf-8")
    before = _written(world.root)
    assert world.run() == 1
    assert _written(world.root) == before
    assert "bench-conditions" in capsys.readouterr().err


def test_the_conditions_section_is_checked_and_redrawn(world, capsys):
    assert world.run() == 0
    page = world.root / "docs" / "benchmarks.md"
    good = page.read_text(encoding="utf-8")
    page.write_text(good.replace("5.3 GiB", "1 GiB"), encoding="utf-8")
    assert br.main(["conditions", "--check", "--root", str(world.root)]) == 1
    assert "isn't current" in capsys.readouterr().err
    assert br.main(["conditions", "--root", str(world.root)]) == 0
    assert page.read_text(encoding="utf-8") == good


def test_runs_without_conditions_leave_the_section_empty(world):
    assert world.run(flags=["--no-conditions"]) == 0
    page = (world.root / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    assert "<!-- bench-conditions:start -->\n<!-- bench-conditions:end -->" in page


def test_clean_tells_old_runs_from_runs_that_recorded_nothing():
    assert br.clean({"metrics": {}}) is True                     # before the conditions were recorded
    assert br.clean({"conditions": "not recorded"}) is False
    assert br.clean({"conditions": {"clean": False}}) is False
    assert br.clean({"conditions": {"clean": True}}) is True


def test_recorder_for_builds_the_real_recorder_and_refuses_a_broken_reader(tmp_path: Path):
    def ns(**kw):
        base = {"no_conditions": False, "sensors": None, "sensors_label": None, "series": None}
        return argparse.Namespace(**{**base, **kw})
    assert br.recorder_for(ns(no_conditions=True)) is None
    rec = br.recorder_for(ns(series=str(tmp_path / "s.csv")))
    assert type(rec).__name__ == "Recorder" and rec.interval == 2
    with pytest.raises(br.BenchError):
        br.recorder_for(ns(sensors=str(tmp_path / "no-such-reader")))


def test_the_committed_page_shows_every_runs_conditions():
    assert br.write_conditions(ROOT, check=True), "run bench/bench_release.py conditions"


def _wav_header(path, fmt_tag, bits, frames, rate=16000, channels=1, extra=b""):
    import struct
    block = channels * bits // 8
    fmt = struct.pack("<HHIIHH", fmt_tag, channels, rate, rate * block, block, bits)
    data = b"\0" * (frames * block)
    body = b"WAVE" + extra + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path


def test_wav_seconds_reads_float_and_pcm_headers(tmp_path):
    # FLEURS ships 32-bit float (format 3), which the wave module refuses: the 0.1.6 bench died on it.
    assert br.wav_seconds(_wav_header(tmp_path / "f.wav", 3, 32, 24000)) == 1.5
    assert br.wav_seconds(_wav_header(tmp_path / "p.wav", 1, 16, 8000, channels=2)) == 0.5
    odd = b"LIST" + (3).to_bytes(4, "little") + b"abc\0"  # an odd chunk before fmt, padded to even
    assert br.wav_seconds(_wav_header(tmp_path / "l.wav", 3, 32, 16000, extra=odd)) == 1.0


def test_wav_seconds_refuses_what_isnt_a_wav(tmp_path):
    (tmp_path / "x.wav").write_bytes(b"not audio at all")
    with pytest.raises(br.BenchError, match="couldn't read the length of x.wav"):
        br.wav_seconds(tmp_path / "x.wav")
    with pytest.raises(br.BenchError, match="couldn't read the length"):
        br.wav_seconds(tmp_path / "missing.wav")
