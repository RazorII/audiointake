"""bench/bench_release.py, the release benchmark, on fakes: no model, no network, no GPU.

A fake runner stands in for every program the driver starts (the release's ``--version``, its Python, ``packs
list``, fleurs_routes.py, ``transcribe`` and ami_attrib.py) and writes what each would leave behind. The FLEURS
clip lists and the AMI pins are swapped for small ones made in the test, Thai numbers are left as they are (so
pythainlp isn't needed), and the AMI manual transcripts are a small zip made in the test. The committed history is
checked as it stands.
"""
from __future__ import annotations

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
PAGE = "# Benchmarks\n\n<!-- bench-history:start -->\n<!-- bench-history:end -->\n"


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
            (fleurs_dir / "fl" / lang / f"{i}.wav").write_bytes(f"clip {lang} {i}".encode())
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

    def run(version=VERSION, date=DATE, **over):
        args = {"--version": version, "--python": str(tmp_path / "tool" / "bin" / "python"),
                "--cli": str(tmp_path / "bin" / "audiointake"), "--fleurs": str(fleurs_dir), "--ami": str(ami_dir),
                "--home": str(home), "--cache": str(cache), "--scratch": str(w.scratch), "--mac-id": MAC_ID,
                "--mac-description": MAC_DESC, "--hf-cache": str(hf), "--date": date, "--root": str(root)}
        args.update(over)
        argv = ["run"] + [x for k, v in args.items() if v is not None for x in (k, v)]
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
    assert names == list(br.METRICS)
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
