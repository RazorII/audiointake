"""bench/bench_others.py, another tool on the release benchmark's test, on fakes: no tool, no model, no network.

The world is test_bench_release.py's: a repo, a prepared FLEURS folder and a fetched AMI folder, all made in the
test, and an audiointake run recorded in it first, so the other tool has a Mac and dataset revisions to go on. A
fake stands in for every Minutes command and writes what Minutes would: a Markdown transcript under its home's
meetings folder, its path as JSON, and log lines naming the speech model.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import test_bench_release as tbr
from test_bench_release import world  # noqa: F401  (the fixture)

br, bh = tbr.br, tbr.bh
bo = tbr._load("bench_others", tbr.BENCH / "bench_others.py")
VERSION = "0.44.1"
DATE = tbr.DATE
REL = f"docs/benchmarks/run-minutes-{VERSION}-{DATE}.json"
PROFILE = "(version 1)\n(allow default)\n(deny network*)\n(allow network* (local unix))\n"
PARAKEET = "parakeet-tdt-0.6b-v3-int8"
EXPECTED = {"fleurs": {"fleurs_de_wer": 20.0, "fleurs_es_wer": 0.0, "fleurs_hu_wer": 50.0},
            "ami": {"ami_wer": 20.0, "ami_rtf": round((0.123456789 + 0.25) / 5.0, 4)}}
# AMI meeting -> the transcript's lines as Minutes writes them (the second line of M1 carries on the first)
LINES = {"M1": ["[SPEAKER_1 0:00] hello", "word"],
         "M2": ["[UNKNOWN 1:02:03] good morning", "[SPEAKER_2 1:02:05] all"]}


class FakeMinutes(bo.release().Runner):
    """Answers each Minutes command; ``trouble`` changes one answer to test a refusal."""

    def __init__(self, cwd: Path, outside: Path) -> None:
        super().__init__(cwd)
        self.outside = outside
        self.calls: list[tuple[list[str], dict]] = []
        self.trouble: dict = {}

    def call(self, cmd, env, timeout, capture=True):
        argv = [str(c) for c in cmd]
        self.calls.append((argv, dict(env)))
        assert argv[:2] == [bo.SANDBOX_EXEC, "-f"] and Path(argv[2]).read_text(encoding="utf-8") == PROFILE
        argv = argv[3:]
        t = self.trouble
        if argv[1:] == ["--version"]:
            return t.get("version_rc", 0), f"minutes {t.get('version', VERSION)}\n", "", 0.01
        assert argv[1] == "process"
        meeting = argv[2:4] == ["-t", "meeting"]
        title = argv[argv.index("--title") + 1]
        wav = Path(argv[-1])
        home = Path(env["HOME"])
        if meeting:
            lines = LINES.get(title, ["[SPEAKER_1 0:00] warm"])
            seconds = tbr.AMI[title][1] if title in tbr.AMI else 9.0
        else:
            lang, i = title.rsplit("-", 1)
            lines = ["[0:00] " + tbr.FLEURS[lang][i][1]]
            seconds = 0.5
        out = (self.outside if t.get("outside") == title else
               home / "meetings" / ("" if meeting else "memos"))
        out.mkdir(parents=True, exist_ok=True)
        f = out / f"{DATE}-{title.lower()}.md"
        section = "" if t.get("no_section") == title else "## Transcript\n\n"
        f.write_text(f"---\ntitle: {title}\ntype: {'meeting' if meeting else 'memo'}\n---\n\n{section}"
                     + "\n".join(lines) + "\n\n## Notes\n\n[SPEAKER_9 0:00] not the transcript\n", encoding="utf-8")
        speech = t.get("speech", {}).get(title, t.get("speech_all", "sherpa"))
        log = []
        if speech == "sherpa":
            log.append(f"2026-12-16T08:29:43.395356Z \x1b[32m INFO\x1b[0m loading sherpa-onnx transducer recognizer "
                       f"through the isolated plugin model_dir={home}/.minutes/models/sherpa/{PARAKEET}")
        elif speech == "whisper":
            log.append(f"2026-12-16T08:29:43.395356Z  INFO loading whisper model model={home}/.minutes/models/"
                       "ggml-small.bin")
        log += ["2026-12-16T08:29:44.535079Z ERROR ggml_metal_library_init_from_source: error compiling source",
                "2026-12-16T08:29:44.535112Z  WARN ggml_metal_device_init: - the tensor API is not supported in this "
                "environment - disabling"]
        if meeting:
            log.append(f"2026-12-16T08:29:44.805225Z  INFO running diarization engine=pyannote-rs file={wav}")
        log.append(f"Saved: {f}")
        doc = {"file": str(f), "status": t.get("status", {}).get(title, "done"), "title": title, "words": 3}
        return t.get("rc", {}).get(title, 0), json.dumps(doc, indent=2), "\n".join(log) + "\n", seconds


@pytest.fixture
def other(world, tmp_path):  # noqa: F811
    """The world with audiointake 0.1.4 recorded, a sandbox profile, a models folder and a fake Minutes."""
    assert world.run() == 0
    profile = tmp_path / "sandbox.sb"
    profile.write_text(PROFILE, encoding="utf-8")
    models = tmp_path / "minutes-models"
    (models / "sherpa" / PARAKEET).mkdir(parents=True)
    pathbin = tmp_path / "pathbin"
    pathbin.mkdir()
    for name in ("ffmpeg", "ffprobe"):
        (pathbin / name).write_text("#!/bin/sh\n", encoding="utf-8")
        (pathbin / name).chmod(0o755)
    world.minutes = FakeMinutes(tmp_path / "scratch-minutes", tmp_path / "elsewhere-out")
    world.before = tbr._written(world.root)

    def run(**over):
        args = {"--tool": "minutes", "--version": VERSION, "--cli": str(tmp_path / "bin" / "minutes"),
                "--models": str(models), "--sandbox": str(profile), "--ami": str(world.ami),
                "--fleurs": str(world.fleurs), "--scratch": str(tmp_path / "scratch-minutes"),
                "--mac-id": tbr.MAC_ID, "--mac-description": tbr.MAC_DESC, "--path": str(pathbin),
                "--build": "minutes-macos-arm64-sherpa-shared.tar.gz", "--date": DATE, "--root": str(world.root)}
        args.update(over)
        argv = ["run"] + [x for k, v in args.items() if v is not None for x in ((k,) if v is True else (k, v))]
        return bo.main(argv, runner=world.minutes)
    world.run_other = run
    world.models, world.profile = models, profile
    return world


def _others(root: Path) -> list[dict]:
    return tbr._history(root).get("others", [])


def _refused(other, capsys, *needles: str, **over) -> None:
    assert other.run_other(**over) == 1
    err = capsys.readouterr().err
    for n in needles:
        assert n in err, err
    assert "nothing written" in err
    assert tbr._written(other.root) == other.before and "others" not in tbr._history(other.root)


# --------------------------------------------------------------------------- a run

def test_a_run_writes_the_run_file_and_two_entries_and_redraws(other):
    assert other.run_other() == 0
    assert tbr._written(other.root) == sorted(other.before + [REL])
    run = json.loads((other.root / REL).read_text(encoding="utf-8"))
    assert run["metrics"] == EXPECTED
    assert run["tool"] == {"id": "minutes", "name": "Minutes", "version": VERSION,
                           "url": "https://github.com/silverstein/minutes"}
    assert run["install"] == {"cli": f"minutes {VERSION}", "build": "minutes-macos-arm64-sherpa-shared.tar.gz",
                              "speech": f"sherpa-onnx:{PARAKEET}", "speakers": "pyannote-rs",
                              "on_path": ["ffmpeg", "ffprobe"]}
    assert run["fleurs"]["not_run"] == {"th_th": "Parakeet v3 is made for 25 European languages, and Thai isn't one"}
    assert sorted(run["fleurs"]["langs"]) == ["de_de", "es_419", "hu_hu"]
    assert run["ami"]["meetings"]["M1"]["carried_lines"] == 1 and run["ami"]["meetings"]["M2"]["speaker_labels"] == 2
    assert run["warnings"] == {
        "ERROR ggml_metal_library_init_from_source: error compiling source": 7,
        "WARN ggml_metal_device_init: - the tensor API is not supported in this environment - disabling": 7}

    others = _others(other.root)
    assert [o["dataset"] for o in others] == [br.fleurs_dataset(), br.ami_dataset()]
    for o, part in zip(others, ("fleurs", "ami")):
        assert (o["tool"], o["date"], o["run"], o["mac"]) == (run["tool"], DATE, REL, run["mac"])
        assert o["how"] == run["how"][part] and "\n" not in o["how"]
        assert {n: m["value"] for n, m in o["metrics"].items()} == EXPECTED[part]
        for n, m in o["metrics"].items():
            label, unit, better, _ = br.METRICS[n]
            assert m == {"label": label, "value": EXPECTED[part][n], "unit": unit, "better": better}
    assert "ami_right_speaker" not in others[1]["metrics"] and "fleurs_th_cer" not in others[0]["metrics"]
    assert others[1]["how"] == (
        "`minutes process -t meeting`, its meeting route, with its default settings, which ran Parakeet v3 "
        f"({PARAKEET}, through sherpa-onnx) for speech and pyannote-rs for speakers; summaries off, network blocked, "
        "one warm-up file first; each meeting timed from start to exit, model loading included")
    assert others[0]["how"].endswith("no language named, network blocked; Thai not run: Parakeet v3 is made for 25 "
                                     "European languages, and Thai isn't one")

    assert bh.cmd_render(str(other.root), True) == 0
    page = (other.root / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    assert "## Other tools on the same test" in page
    assert f"| [Minutes](https://github.com/silverstein/minutes) {VERSION} | {DATE} |" in page
    svg = (other.root / "docs" / "benchmarks" / "history.svg").read_text(encoding="utf-8")
    assert '<a href="https://github.com/silverstein/minutes">' in svg and f"Minutes {VERSION}: 20%" in svg


def test_the_run_file_holds_no_paths_and_no_transcript_text(other):
    assert other.run_other() == 0
    text = (other.root / REL).read_text(encoding="utf-8")
    assert str(other.tmp) not in text and str(Path.home()) not in text and "\\" not in text
    for words in ("hallo", "morning", "eins", "napot", "transcript"):
        assert words not in text


def test_every_call_runs_in_the_sandbox_with_only_what_it_needs(other, monkeypatch):
    monkeypatch.setenv("USER", "jane-doe")
    assert other.run_other() == 0
    home = other.tmp / "scratch-minutes" / "home"
    assert len(other.minutes.calls) == 1 + 1 + 4 + 2   # --version, the warm-up, four clips (no Thai), two meetings
    for argv, env in other.minutes.calls:
        assert argv[:3] == [bo.SANDBOX_EXEC, "-f", str(other.profile)]
        assert env == {"HOME": str(home), "PATH": f"{other.tmp / 'pathbin'}:/usr/bin:/bin:/usr/sbin:/sbin",
                       "LANG": "en_US.UTF-8", "TMPDIR": f"{other.tmp / 'scratch-minutes' / 'tmp'}/",
                       "USER": "jane-doe"}
    titles = [a[a.index("--title") + 1] for a, _ in other.minutes.calls[1:]]
    assert titles[0] == "warm-up" and titles[-2:] == ["M1", "M2"]
    assert not any(t.startswith("th_th") for t in titles)
    meeting = [a[3:] for a, _ in other.minutes.calls if "-t" in a]
    assert all(m[:4] == [str(other.tmp / "bin" / "minutes"), "process", "-t", "meeting"] for m in meeting)


def test_the_tools_home_holds_its_settings_and_its_models(other):
    assert other.run_other() == 0
    home = other.tmp / "scratch-minutes" / "home"
    assert (home / ".config" / "minutes" / "config.toml").read_text(encoding="utf-8") == (
        '[summarization]\nengine = "none"\nagent_command = "/usr/bin/false"\n\n[calendar]\nenabled = false\n\n'
        "[call_detection]\nenabled = false\n\n[knowledge]\nenabled = false\n")
    assert (home / ".minutes" / "models").resolve() == other.models.resolve()


def test_with_whisper_every_language_runs(other):
    other.minutes.trouble["speech_all"] = "whisper"
    assert other.run_other() == 0
    run = json.loads((other.root / REL).read_text(encoding="utf-8"))
    assert run["fleurs"]["not_run"] == {} and run["install"]["speech"] == "whisper:ggml-small.bin"
    assert run["metrics"]["fleurs"]["fleurs_th_cer"] == 50.0
    assert "Whisper (ggml-small.bin)" in run["how"]["ami"] and "not run" not in run["how"]["fleurs"]


def test_without_fleurs_only_ami_is_recorded(other, tmp_path):
    wav = tmp_path / "warm.wav"
    tbr._wav(wav, 1.0)
    assert other.run_other(**{"--fleurs": None, "--warm-up": str(wav)}) == 0
    others = _others(other.root)
    assert [o["dataset"]["id"] for o in others] == ["ami"]
    assert "fleurs" not in json.loads((other.root / REL).read_text(encoding="utf-8"))


def test_preflight_checks_and_writes_nothing(other, capsys):
    assert other.run_other(**{"--preflight": True}) == 0
    assert "every check passed" in capsys.readouterr().err
    assert [a[3:][1:] for a, _ in other.minutes.calls] == [["--version"]]
    assert tbr._written(other.root) == other.before


def test_a_second_run_of_the_same_version_replaces_its_entries(other, capsys):
    assert other.run_other() == 0
    other.minutes.calls.clear()
    assert other.run_other(**{"--date": "2026-12-17", "--scratch": str(other.tmp / "scratch-2")}) == 0
    others = _others(other.root)
    assert len(others) == 2 and {o["date"] for o in others} == {"2026-12-17"}
    err = capsys.readouterr().err
    assert f"replaced the earlier Minutes {VERSION} result on ami ({REL})" in err
    assert f"{REL} is no longer named in history.json" in err


# --------------------------------------------------------------------------- refusals

@pytest.mark.parametrize("trouble,needle", [
    ({"rc": {"M2": 3}}, "M2: Minutes exited 3"),
    ({"status": {"de_de-1": "failed"}}, "de_de/1: Minutes exited 0 with status 'failed'"),
    ({"outside": "M1"}, "M1: Minutes named a transcript outside its output folder"),
    ({"no_section": "hu_hu-4"}, "hu_hu/4: the transcript file has no '## Transcript' section"),
    ({"speech": {"M2": "whisper"}}, "names more than one speech model"),
    ({"speech_all": "none"}, "doesn't name its speech model"),
    ({"version": "0.44.0"}, "not minutes 0.44.1"),
])
def test_a_failed_call_is_refused(other, capsys, trouble, needle):
    other.minutes.trouble.update(trouble)
    _refused(other, capsys, needle)


@pytest.mark.parametrize("rules,why", [
    ("(allow default)\n; (deny network*)\n", "it has no (deny network*)"),
    ("(allow default)\n(allow network-outbound)\n(deny network*)\n", "it allows network-outbound beyond local unix"),
    ("(allow default)\n(deny network*)\n(allow network* (local unix) (remote ip \"*:443\"))\n",
     "it allows network* beyond local unix"),
    ("(allow default)\n(deny network*)\n(allow network-outbound\n  (remote tcp \"*:*\"))\n",
     "it allows network-outbound beyond local unix"),
    ('(import "system.sb")\n(deny network*)\n', "it imports another profile"),
])
def test_a_sandbox_that_may_allow_the_network_is_refused(other, capsys, tmp_path, rules, why):
    open_profile = tmp_path / "open.sb"
    open_profile.write_text("(version 1)\n" + rules, encoding="utf-8")
    _refused(other, capsys, f"--sandbox must deny the network, and {why}", **{"--sandbox": str(open_profile)})
    assert other.minutes.calls == []


def test_the_profile_the_tests_use_passes_the_network_check():
    assert bo.network_problem(PROFILE) is None
    assert bo.network_problem("(version 1)\n(allow default)\n(deny network*)\n") is None


@pytest.mark.parametrize("over,needle", [
    ({"--mac-id": "mac-other"}, "no run in history.json was made on it"),
    ({"--mac-description": "Another Mac, 8 GB"}, "the runs describe 'mac-test' as 'Test Mac, 8 GB'"),
    ({"--version": "v0.44.1"}, "without a leading v"),
    ({"--build": "/Users/example/minutes.tar.gz"}, "--build must be one line naming the tool's build"),
    ({"--date": "16.12.2026"}, "--date must be YYYY-MM-DD"),
])
def test_bad_arguments_are_refused_before_the_tool_runs(other, capsys, over, needle):
    _refused(other, capsys, needle, **over)
    assert other.minutes.calls == []


def test_a_scratch_folder_inside_the_checkout_is_refused(other, capsys):
    _refused(other, capsys, "--scratch is inside the checkout", **{"--scratch": str(other.root / "scratch")})


def test_a_scratch_folder_in_use_is_refused(other, capsys):
    (other.tmp / "scratch-minutes").mkdir()
    (other.tmp / "scratch-minutes" / "left").write_text("x", encoding="utf-8")
    _refused(other, capsys, "must be new or empty")


def test_other_clips_than_the_runs_read_are_refused(other, capsys):
    (other.fleurs / "fl" / "de_de" / "1.ref").write_text("hallo welt!", encoding="utf-8")
    _refused(other, capsys, "--fleurs holds other clips than the 0.1.4 run read")


def test_the_same_run_file_twice_is_refused(other, capsys):
    assert other.run_other() == 0
    other.before = tbr._written(other.root)
    history = (other.root / "docs" / "benchmarks" / "history.json").read_text(encoding="utf-8")
    assert other.run_other(**{"--scratch": str(other.tmp / "scratch-2")}) == 1
    assert "is already there" in capsys.readouterr().err
    assert (other.root / "docs" / "benchmarks" / "history.json").read_text(encoding="utf-8") == history


def test_with_no_run_in_history_another_tool_is_refused(world, capsys, tmp_path):  # noqa: F811
    profile = tmp_path / "sandbox.sb"
    profile.write_text(PROFILE, encoding="utf-8")
    (tmp_path / "models").mkdir()
    argv = ["run", "--tool", "minutes", "--version", VERSION, "--cli", "minutes", "--models", str(tmp_path / "models"),
            "--sandbox", str(profile), "--ami", str(world.ami), "--fleurs", str(world.fleurs),
            "--scratch", str(tmp_path / "s"), "--mac-id", tbr.MAC_ID, "--mac-description", tbr.MAC_DESC,
            "--root", str(world.root)]
    assert bo.main(argv, runner=FakeMinutes(tmp_path / "s", tmp_path / "x")) == 1
    assert "no run in history.json was made on it (runs: none yet)" in capsys.readouterr().err


# --------------------------------------------------------------------------- reading Minutes' output

def test_a_transcript_is_read_line_by_line_and_stops_at_the_next_section(tmp_path):
    home = tmp_path / "home"
    (home / "meetings").mkdir(parents=True)
    f = home / "meetings" / "m.md"
    f.write_text("---\ntitle: m\n---\n\n## Transcript\n\n[Jane Doe 0:05] one two\nthree\n\n"
                 "[UNKNOWN 1:00:01] four\n[0:07] five\n## Action items\n\n[SPEAKER_1 0:09] six\n", encoding="utf-8")
    items, carried = bo.Minutes().transcript("m", 0, json.dumps({"file": str(f), "status": "done"}), "", home)
    assert items == [[5, None, "Jane Doe", "one two three"], [3601, None, "UNKNOWN", "four"], [7, None, "none", "five"]]
    assert carried == 1


@pytest.mark.parametrize("out", ["", "not json", json.dumps({"status": "done"}), json.dumps(["x"])])
def test_an_unreadable_result_is_refused(tmp_path, out):
    with pytest.raises(bo.BenchError, match="Minutes printed no result"):
        bo.Minutes().transcript("m", 0, out, "\x1b[31mERROR\x1b[0m at /Users/example/x", tmp_path)


def test_log_lines_lose_time_colour_and_paths():
    err = ("2026-12-16T08:29:44Z \x1b[33m WARN\x1b[0m could not open /Users/example/.minutes/x.db\n"
           "2026-12-16T08:29:44Z  INFO fine\nERROR bare at ~/meetings/y.md\n")
    assert bo.Minutes().warnings(err) == ["WARN could not open <path>", "ERROR bare at <path>"]


def test_the_speech_model_is_named_from_the_log():
    m = bo.Minutes()
    assert m.ran(f"INFO loading sherpa-onnx transducer recognizer x model_dir=/a/b/{PARAKEET}") == {
        "speech": f"sherpa-onnx:{PARAKEET}"}
    assert m.ran("INFO whisper model_path=/a/ggml-large-v3.bin\nINFO running diarization engine=pyannote-rs f=1") == {
        "speech": "whisper:ggml-large-v3.bin", "speakers": "pyannote-rs"}
    assert m.speech_name(f"sherpa-onnx:{PARAKEET}") == f"Parakeet v3 ({PARAKEET}, through sherpa-onnx)"
    assert m.left_out("whisper:ggml-small.bin") == {}


def test_tools_lists_minutes_with_its_routes(capsys):
    assert bo.main(["tools"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("minutes: Minutes, https://github.com/silverstein/minutes\n")
    assert "  meetings: minutes process -t meeting --title MEETING FILE\n" in out


# --------------------------------------------------------------------------- test conditions

def test_another_tools_run_records_its_conditions_after_the_warm_up(other):
    other.recorder.runner, other.recorder.events = other.minutes, []
    assert other.run_other() == 0
    run = json.loads((other.root / REL).read_text(encoding="utf-8"))
    assert br._bench_conditions().check(run) == []
    hours = round((4 * tbr.FLEURS_CLIP_S + sum(a[0] for a in tbr.AMI.values())) / 3600, 4)   # no Thai
    assert run["conditions"]["work"] == {"audio_hour": hours}
    # --version and the warm-up first, then the gate, then sampling over the four clips and two meetings
    assert other.recorder.events == [("gate", br.GATE_S, 2), ("start", 2), ("stop", 8), ("result", {"audio_hour": hours})]
    page = (other.root / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    assert (f"**Minutes {VERSION}**, {DATE}, {tbr.MAC_DESC} ([`run-minutes-{VERSION}-{DATE}.json`]"
            f"(benchmarks/run-minutes-{VERSION}-{DATE}.json)):") in page
    assert "| Minutes' peak memory | 5.3 GiB resident (RSS, which also counts the files it mapped) |" in page
    assert page.index(f"**audiointake {tbr.VERSION}**") < page.index(f"**Minutes {VERSION}**")
    assert [o["metrics"].get("ami_rtf") for o in _others(other.root) if o["dataset"]["id"] == "ami"] == \
        [{"label": "Real-time factor, AMI meetings", "value": EXPECTED["ami"]["ami_rtf"], "unit": "", "better": "lower"}]


def test_another_tools_run_that_isnt_clean_publishes_no_real_time_factor(other):
    other.recorder.clean = False
    assert other.run_other() == 0
    ami = [o for o in _others(other.root) if o["dataset"]["id"] == "ami"][0]
    assert "ami_rtf" not in ami["metrics"] and "ami_wer" in ami["metrics"]
    assert bh.cmd_render(str(other.root), True) == 0
    assert br.main(["conditions", "--check", "--root", str(other.root)]) == 0


def test_another_tools_run_without_conditions(other):
    assert other.run_other(**{"--no-conditions": True}) == 0
    run = json.loads((other.root / REL).read_text(encoding="utf-8"))
    assert run["conditions"] == "not recorded"
    ami = [o for o in _others(other.root) if o["dataset"]["id"] == "ami"][0]
    assert "ami_rtf" not in ami["metrics"]
