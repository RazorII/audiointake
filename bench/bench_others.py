#!/usr/bin/env python3
"""Another tool on the release benchmark's test: its transcripts of the same clips and meetings, scored the same way.

    python bench/bench_others.py run --tool minutes --version X.Y.Z --cli CLI --models DIR --sandbox PROFILE
                                     --ami DIR --scratch DIR --mac-id ID --mac-description TEXT
                                     [--fleurs WORKDIR] [--path DIR] [--warm-up WAV] [--build TEXT]
                                     [--date YYYY-MM-DD] [--root DIR] [--preflight]
                                     [--sensors CMD] [--sensors-label TEXT] [--ambient CMD] [--gate S]
                                     [--series CSV] [--no-conditions]
    python bench/bench_others.py tools

**run** measures one installed version of another tool, with its own default settings, on the data
bench_release.py measures audiointake on, and scores it with the same code:

1. Checks, before the tool transcribes anything: PROFILE is a sandbox-exec profile that denies the network
   ((deny network*), no allow for the network beyond local unix sockets, no import), and every program of the tool
   starts inside it; CLI's ``--version`` names the tool and X.Y.Z; --mac-id is a Mac the
   runs in history.json were made on, described the same way; DIR holds the four AMI meetings, their reference
   speakers and the AMI manual transcripts, each matching ami.py's pins (``ami.py fetch DIR --annotations``);
   WORKDIR, when given, holds the same FLEURS clips the runs read; bench/ has no uncommitted change.
2. Gives the tool a home of its own in SCRATCH: its settings file, which changes no transcription setting (for
   Minutes: summaries, calendar, call detection and the knowledge base off), and its models, --models, as the
   tool's own setup command left them. Every program gets only HOME, PATH (--path, then the system folders),
   LANG, TMPDIR and USER.
3. One warm-up file through the tool's meeting route, not timed or scored: --warm-up, or the first German FLEURS
   clip. The tool's log names the speech model it ran; every later call must run the same one.
4. FLEURS, when WORKDIR is given: the tool's route for a single recording on every clip of German, Spanish,
   Hungarian and Thai, no language named, and each transcript's lines joined by spaces, scored by fleurs.py as
   audiointake's are. A language the speech model isn't made for isn't run, and the run file says why.
5. AMI: the tool's meeting route on each meeting, one at a time, each timed from start to exit. Word error rate:
   ami_wer.py on the transcript's lines against the AMI manual transcripts. Real-time factor: the four calls'
   seconds over the meetings' audio seconds, model loading included. Words with the right speaker needs a speaker
   and a time for every word; a tool whose transcript doesn't give them has no such figure.
6. The conditions, as bench_release.py records them: after the warm-up it waits until the Mac is cool and idle
   (``--gate`` seconds at most), then samples it through FLEURS and AMI and writes the ``conditions`` block. A run
   that isn't clean, or that recorded none (``--no-conditions``), has no real-time factor in history.json.
7. Writes docs/benchmarks/run-TOOL-X.Y.Z-DATE.json (figures rounded; no paths, no transcript text), puts one entry
   per dataset in history.json's "others" (an earlier result of the same version on the same Mac gives way), and
   redraws the chart and the tables (scripts/bench_history.py render) and the page's *Test conditions* section.
   Nothing is written to docs/ before every step has passed.

**tools** lists the tools this script can run, with their routes and settings.

Run it with the development Python (it needs pythainlp, from ``audiointake[bench]``); otherwise stdlib only.
Exit codes: 0 done, 1 refused (the message says why; nothing written), 2 usage.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import importlib
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.dont_write_bytecode = True   # no __pycache__ beside the bench scripts

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
SANDBOX_EXEC = "/usr/bin/sandbox-exec"
SYSTEM_PATH = ("/usr/bin", "/bin", "/usr/sbin", "/sbin")
VERSION_RE = re.compile(r"^(?!v\d)[0-9A-Za-z][0-9A-Za-z.+_-]*$")
DENY_NETWORK = re.compile(r"\(\s*deny\s+network\*\s*\)")
ALLOW_NETWORK = re.compile(r"\(\s*allow\s+(network[^\s()]*)([^()]*(?:\([^()]*\)[^()]*)*)\)")
LOCAL_UNIX = re.compile(r"\s*\(\s*local\s+unix\s*\)\s*")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
PATHS = re.compile(r"(?<![\w.])(?:~|/(?:Users|private|var|tmp|Volumes|home|opt|Library))/\S*")
LANG_NAMES = {"de_de": "German", "es_419": "Spanish", "hu_hu": "Hungarian", "th_th": "Thai"}


class BenchError(Exception):
    """A stop: the message says why. Exit 1."""


def log(msg: str) -> None:
    print(f"bench_others: {msg}", file=sys.stderr, flush=True)


def _sibling(name: str):
    """bench/<name>.py, imported once, as bench_release.py imports its siblings."""
    mod = sys.modules.get(name)
    if mod is None:
        saved = list(sys.path)
        sys.path.insert(0, str(BENCH))
        try:
            mod = importlib.import_module(name)
        finally:
            sys.path[:] = saved
    if Path(getattr(mod, "__file__", "") or "").resolve() != BENCH / f"{name}.py":
        raise BenchError(f"the module {name!r} already loaded isn't bench/{name}.py")
    return mod


def release():
    """bench_release.py: its datasets, checks, metrics and history writing are used as they are."""
    return _sibling("bench_release")


def network_problem(profile: str) -> str | None:
    """Why a sandbox-exec profile might let the tool reach the network, or None. It must deny network*, allow no
    network operation beyond local unix sockets (on macOS such an allow wins over the deny, wherever it stands), and
    import no other profile, which this check couldn't read."""
    text = re.sub(r";[^\n]*", "", profile)
    if not DENY_NETWORK.search(text):
        return "it has no (deny network*)"
    if re.search(r"\(\s*import\b", text):
        return "it imports another profile"
    for m in ALLOW_NETWORK.finditer(text):
        if not LOCAL_UNIX.fullmatch(m.group(2)):
            return f"it allows {m.group(1)} beyond local unix sockets"
    return None


def scrub(text: str) -> str:
    """A log line fit for a public run file: no colour codes, no paths."""
    return PATHS.sub("<path>", ANSI.sub("", text)).strip()


# --------------------------------------------------------------------------- the tools

class Minutes:
    """Minutes (github.com/silverstein/minutes), as its README and ``--help`` describe it: ``minutes process -t
    meeting`` for a meeting recording, ``minutes process`` (a memo, its default) for any other, each transcript
    written as Markdown under ~/meetings, its path printed as JSON."""

    id = "minutes"
    name = "Minutes"
    url = "https://github.com/silverstein/minutes"
    # Settings that change no transcription: summaries off (with no agent to call), and nothing that reaches
    # outside the home folder. Everything else, the speech engine and speaker separation included, stays default.
    settings = {"summarization.engine": "none", "summarization.agent_command": "/usr/bin/false",
                "calendar.enabled": False, "call_detection.enabled": False, "knowledge.enabled": False}
    config_path = Path(".config") / "minutes" / "config.toml"
    models_path = Path(".minutes") / "models"
    output_path = Path("meetings")
    meeting_route = "minutes process -t meeting"
    clip_route = "minutes process"
    LINE = re.compile(r"^\[(?:(.+?) )?(\d+(?::\d{2}){1,2})\] ?(.*)$")
    SHERPA = re.compile(r"loading sherpa-onnx \w+ recognizer\b.*?\bmodel_dir=(\S+)")
    WHISPER = re.compile(r"\bmodel(?:_path)?=(\S*ggml-[\w.-]+\.bin)")
    SPEAKERS = re.compile(r"running diarization engine=(\S+)")
    PARAKEET_V3 = re.compile(r"^parakeet-tdt-0\.6b-v3\b")

    def config_text(self) -> str:
        sections: dict[str, list[str]] = {}
        for key, value in self.settings.items():
            section, name = key.split(".", 1)
            sections.setdefault(section, []).append(f"{name} = {json.dumps(value)}")
        return "\n\n".join(f"[{s}]\n" + "\n".join(lines) for s, lines in sections.items()) + "\n"

    def version_argv(self, cli: str) -> list[str]:
        return [cli, "--version"]

    def version_of(self, out: str) -> str | None:
        lines = out.strip().splitlines()
        m = re.match(r"^minutes (\S+)$", lines[0].strip()) if lines else None
        return m.group(1) if m else None

    def meeting_argv(self, cli: str, wav: Path, title: str) -> list[str]:
        return [cli, "process", "-t", "meeting", "--title", title, str(wav)]

    def clip_argv(self, cli: str, wav: Path, title: str) -> list[str]:
        return [cli, "process", "--title", title, str(wav)]

    def transcript(self, what: str, rc: int, out: str, err: str, home: Path) -> tuple[list[list[Any]], int]:
        """The transcript's lines as [start seconds, None, speaker or "none", text], in file order, and how many
        lines carried on the line before them. Refuses a failed call, a result it can't read, or a file outside
        the tool's output folder."""
        try:
            doc = json.loads(out)
            path, status = Path(doc["file"]), doc["status"]
        except (ValueError, KeyError, TypeError):
            raise BenchError(f"{what}: Minutes printed no result (exit {rc}): {scrub(err)[-300:]}") from None
        if rc != 0 or status != "done":
            raise BenchError(f"{what}: Minutes exited {rc} with status {status!r}")
        out_dir = Path(os.path.realpath(home / self.output_path))
        real = Path(os.path.realpath(path))
        if out_dir not in real.parents or not real.is_file():
            raise BenchError(f"{what}: Minutes named a transcript outside its output folder, or none")
        lines = real.read_text(encoding="utf-8").splitlines()
        try:
            start = lines.index("## Transcript")
        except ValueError:
            raise BenchError(f"{what}: the transcript file has no '## Transcript' section") from None
        items: list[list[Any]] = []
        carried = 0
        for line in lines[start + 1:]:
            if line.startswith("## "):
                break
            if not line.strip():
                continue
            m = self.LINE.match(line)
            if m:
                parts = [int(x) for x in m.group(2).split(":")]
                secs = sum(p * 60 ** i for i, p in enumerate(reversed(parts)))
                items.append([secs, None, m.group(1) or "none", m.group(3).strip()])
            elif items:
                items[-1][3] = (items[-1][3] + " " + line.strip()).strip()
                carried += 1
            else:
                raise BenchError(f"{what}: the transcript's first line isn't a [time] line")
        return items, carried

    def ran(self, err: str) -> dict[str, str]:
        """What the tool's own log says ran: the speech model (as "backend:model") and the speaker engine."""
        clean = ANSI.sub("", err)
        facts: dict[str, str] = {}
        m = self.SHERPA.search(clean)
        if m:
            facts["speech"] = "sherpa-onnx:" + Path(m.group(1)).name
        else:
            w = self.WHISPER.search(clean)
            if w:
                facts["speech"] = "whisper:" + Path(w.group(1)).name
        s = self.SPEAKERS.search(clean)
        if s:
            facts["speakers"] = s.group(1)
        return facts

    def warnings(self, err: str) -> list[str]:
        """Its log's WARN and ERROR lines, without time, colour or paths."""
        found = []
        for line in ANSI.sub("", err).splitlines():
            m = re.match(r"^\S*\s*(WARN|ERROR)\s+(.*)$", line.strip())
            if m:
                found.append(f"{m.group(1)} {scrub(m.group(2))}")
        return found

    def speech_name(self, speech: str) -> str:
        backend, model = speech.split(":", 1)
        if self.PARAKEET_V3.match(model):
            return f"Parakeet v3 ({model}, through {backend})"
        if backend == "whisper":
            return f"Whisper ({model})"
        return f"{model}, through {backend}"

    def left_out(self, speech: str) -> dict[str, str]:
        """FLEURS languages the speech model isn't made for, with the reason. Parakeet v3's model card lists 25
        European languages, German, Spanish and Hungarian among them."""
        if self.PARAKEET_V3.match(speech.split(":", 1)[1]):
            return {"th_th": "Parakeet v3 is made for 25 European languages, and Thai isn't one"}
        return {}

    def how(self, part: str, speech: str, speakers: str | None, left_out: Mapping[str, str]) -> str:
        if part == "ami":
            return (f"`{self.meeting_route}`, its meeting route, with its default settings, which ran "
                    f"{self.speech_name(speech)} for speech" + (f" and {speakers} for speakers" if speakers else "")
                    + "; summaries off, network blocked, one warm-up file first; each meeting timed from start to "
                    "exit, model loading included")
        line = (f"`{self.clip_route}`, its route for a single recording, with its default settings, which ran "
                f"{self.speech_name(speech)}; no language named, network blocked")
        for lang, why in left_out.items():
            line += f"; {LANG_NAMES[lang]} not run: {why}"
        return line


TOOLS = {t.id: t for t in (Minutes(),)}


# --------------------------------------------------------------------------- one run

@dataclass
class Config:
    tool: Any
    version: str
    cli: Path
    models: Path
    sandbox: Path
    path: Path | None
    fleurs: Path | None
    ami: Path
    warm_up: Path | None
    build: str | None
    scratch: Path
    root: Path
    date: str
    mac_id: str
    mac_description: str
    gate: float = 5400.0


def run_path(tool: str, version: str, date: str) -> str:
    return f"docs/benchmarks/run-{tool}-{version}-{date}.json"


def check_arguments(cfg: Config) -> None:
    br = release()
    if not VERSION_RE.match(cfg.version):
        raise BenchError(f"--version must be the version as the tool names it, without a leading v; got "
                         f"{cfg.version!r}")
    if not br.DATE_RE.match(cfg.date):
        raise BenchError(f"--date must be YYYY-MM-DD, got {cfg.date!r}")
    if not br.MAC_ID_RE.match(cfg.mac_id):
        raise BenchError(f"--mac-id must be a short lowercase id, got {cfg.mac_id!r}")
    if not cfg.mac_description.strip() or cfg.mac_description != cfg.mac_description.strip():
        raise BenchError("--mac-description must be text without leading or trailing spaces")
    if cfg.build is not None and (not cfg.build.strip() or "\n" in cfg.build or scrub(cfg.build) != cfg.build):
        raise BenchError("--build must be one line naming the tool's build, without paths")
    try:
        profile = cfg.sandbox.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        raise BenchError(f"--sandbox {cfg.sandbox} isn't a readable sandbox profile") from None
    why = network_problem(profile)
    if why:
        raise BenchError(f"--sandbox must deny the network, and {why}: another tool runs offline")
    if not cfg.models.is_dir():
        raise BenchError(f"--models {cfg.models} isn't a folder: set the tool up there first")
    if cfg.path is not None and not cfg.path.is_dir():
        raise BenchError(f"--path {cfg.path} isn't a folder")
    if br._under(cfg.scratch, ROOT) or br._under(cfg.scratch, cfg.root):
        raise BenchError("--scratch is inside the checkout: transcripts are written there, so keep it outside")
    if cfg.scratch.exists() and (not cfg.scratch.is_dir() or any(cfg.scratch.iterdir())):
        raise BenchError(f"--scratch {cfg.scratch} must be new or empty")
    for flag, folder in (("--fleurs", cfg.fleurs), ("--ami", cfg.ami)):
        if folder is not None and not folder.is_dir():
            raise BenchError(f"{flag} {folder} isn't a folder")
    if cfg.warm_up is None and cfg.fleurs is None:
        raise BenchError("give --warm-up WAV, or --fleurs, whose first German clip is the warm-up")
    if cfg.warm_up is not None and not cfg.warm_up.is_file():
        raise BenchError(f"--warm-up {cfg.warm_up} isn't a file")


def check_history(cfg: Config) -> None:
    """The other tool goes on a Mac and a dataset revision the runs used, or the chart couldn't place it."""
    br = release()
    runs = [e for e in br._load_history(cfg.root / br.HISTORY)["entries"] if "metrics" in e]
    macs = {e["mac"]["id"]: e["mac"]["description"] for e in runs}
    if cfg.mac_id not in macs:
        raise BenchError(f"--mac-id {cfg.mac_id!r}: no run in history.json was made on it (runs: "
                         f"{', '.join(sorted(macs)) or 'none yet'}); measure another tool on a Mac the runs used")
    if macs[cfg.mac_id] != cfg.mac_description:
        raise BenchError(f"--mac-description: the runs describe {cfg.mac_id!r} as {macs[cfg.mac_id]!r}")
    used = {(e["dataset"]["id"], e["dataset"]["revision"]) for e in runs}
    for ds in [br.ami_dataset()] + ([br.fleurs_dataset()] if cfg.fleurs is not None else []):
        if (ds["id"], ds["revision"]) not in used:
            raise BenchError(f"no run in history.json measured {ds['id']} at {ds['revision']}")


def tool_env(cfg: Config, home: Path, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """All a program of the other tool gets: nothing of this shell's settings, tokens or Python."""
    base = os.environ if base is None else base
    path = ([str(cfg.path)] if cfg.path is not None else []) + list(SYSTEM_PATH)
    env = {"HOME": str(home), "PATH": ":".join(path), "LANG": "en_US.UTF-8",
           "TMPDIR": str(cfg.scratch / "tmp") + "/"}
    if base.get("USER"):
        env["USER"] = base["USER"]
    return env


def make_home(cfg: Config) -> Path:
    home = cfg.scratch / "home"
    conf = home / cfg.tool.config_path
    conf.parent.mkdir(parents=True)
    conf.write_text(cfg.tool.config_text(), encoding="utf-8")
    models = home / cfg.tool.models_path
    models.parent.mkdir(parents=True, exist_ok=True)
    models.symlink_to(os.path.realpath(cfg.models), target_is_directory=True)
    (cfg.scratch / "tmp").mkdir()
    return home


class Session:
    """The other tool's calls, each inside the sandbox, with what its log said along the way."""

    def __init__(self, cfg: Config, runner, env: Mapping[str, str], home: Path) -> None:
        self.cfg, self.runner, self.env, self.home = cfg, runner, env, home
        self.ran: dict[str, dict[str, int]] = {}
        self.warned: dict[str, int] = {}

    def call(self, argv: Sequence[str], timeout: float) -> tuple[int, str, str, float]:
        cmd = [SANDBOX_EXEC, "-f", str(self.cfg.sandbox), *argv]
        rc, out, err, seconds = self.runner.call(cmd, self.env, timeout)
        for key, value in self.cfg.tool.ran(err).items():
            self.ran.setdefault(key, {})
            self.ran[key][value] = self.ran[key].get(value, 0) + 1
        for w in self.cfg.tool.warnings(err):
            self.warned[w] = self.warned.get(w, 0) + 1
        return rc, out, err, seconds

    def one(self, key: str, required: bool) -> str | None:
        """The one speech model (or speaker engine) every call so far ran; refuses two, or none when required."""
        seen = sorted(self.ran.get(key, {}))
        if len(seen) > 1:
            raise BenchError(f"the tool's log names more than one {key} model across the calls ({', '.join(seen)})")
        if not seen and required:
            raise BenchError(f"the tool's log doesn't name its {key} model, so the page couldn't say what ran")
        return seen[0] if seen else None


def check_version(cfg: Config, s: Session) -> str:
    br = release()
    rc, out, err, _ = s.call(cfg.tool.version_argv(str(cfg.cli)), br.PROBE_TIMEOUT_S)
    said = cfg.tool.version_of(out)
    if rc != 0 or said != cfg.version:
        raise BenchError(f"{cfg.cli} --version says {said!r} (exit {rc}), not {cfg.tool.id} {cfg.version}")
    return f"{cfg.tool.id} {said}"


def warm_up(cfg: Config, s: Session) -> str:
    br = release()
    wav = cfg.warm_up or (cfg.fleurs / "fl" / "de_de" / f"{br.fleurs().IDS['de_de'][0]}.wav")
    log(f"warm-up: {cfg.tool.name}'s meeting route on one file, not timed or scored")
    rc, out, err, _ = s.call(cfg.tool.meeting_argv(str(cfg.cli), wav, "warm-up"), br.TRANSCRIBE_TIMEOUT_S)
    cfg.tool.transcript("the warm-up", rc, out, err, s.home)
    return "the first German FLEURS clip" if cfg.warm_up is None else "a recording given with --warm-up"


def run_fleurs(cfg: Config, s: Session, digest: str, left_out: Mapping[str, str]) -> dict[str, Any]:
    br = release()
    fl = br.fleurs()
    langs = [x for x in br.LANGS if x not in left_out]
    work = cfg.scratch / "fleurs"
    work.mkdir()
    (work / "fl").symlink_to(os.path.realpath(cfg.fleurs / "fl"), target_is_directory=True)
    log(f"FLEURS: {cfg.tool.name}'s route for a single recording on {', '.join(langs)} "
        f"({sum(len(fl.IDS[x]) for x in langs)} clips), no language named")
    seconds = 0.0
    carried = 0
    for lang in langs:
        d = work / "fo" / cfg.tool.id / lang
        d.mkdir(parents=True)
        for i in fl.IDS[lang]:
            rc, out, err, secs = s.call(cfg.tool.clip_argv(str(cfg.cli), work / "fl" / lang / f"{i}.wav",
                                                           f"{lang}-{i}"), br.TRANSCRIBE_TIMEOUT_S)
            items, more = cfg.tool.transcript(f"{lang}/{i}", rc, out, err, s.home)
            (d / f"{i}.txt").write_text(" ".join(x[3] for x in items), encoding="utf-8")
            seconds += secs
            carried += more
    scored = cfg.scratch / "fleurs-score.json"
    fl.score(work, [cfg.tool.id], scored)
    report = json.loads(scored.read_text(encoding="utf-8"))
    out_langs: dict[str, Any] = {}
    for lang in langs:
        sc = report.get(lang, {}).get(cfg.tool.id)
        if sc is None:
            raise BenchError(f"fleurs.py scored no {lang}")
        units = sum(c[0] for c in sc["clips"].values())
        edits = sum(c[1] for c in sc["clips"].values())
        if units == 0:
            raise BenchError(f"the {lang} references have no words")
        out_langs[lang] = {"kind": sc["kind"], "rate": 100.0 * edits / units, "units": units, "edits": edits,
                           "no_digit_rate": sc["no_digit_rate"],
                           **({"folded_rate": sc["folded_rate"]} if "folded_rate" in sc else {}),
                           "clips": sc["clips"], "no_digit_ids": sc["no_digit_ids"]}
    return {"dataset": br.fleurs_dataset(), "route": cfg.tool.clip_route, "clips_sha256": digest,
            "seconds": seconds, "carried_lines": carried, "langs": out_langs, "not_run": dict(left_out)}


def run_ami(cfg: Config, s: Session) -> dict[str, Any]:
    br = release()
    a, wer = br.ami(), br._sibling("ami_wer")
    out = cfg.scratch / "ami"
    out.mkdir()
    zip_path = cfg.ami / br.annotations_name()
    meetings: dict[str, Any] = {}
    for m in a.A_SESSIONS:
        wav = cfg.ami / f"{m}.Array1-01.wav"
        audio_s = br.wav_seconds(wav)
        log(f"AMI: {cfg.tool.name}'s meeting route on {m} ({audio_s / 60:.1f} min)")
        rc, so, se, seconds = s.call(cfg.tool.meeting_argv(str(cfg.cli), wav, m), br.TRANSCRIBE_TIMEOUT_S)
        items, carried = cfg.tool.transcript(m, rc, so, se, s.home)
        (out / f"{m}.items.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
        _, n_ref, n_hyp, dist = wer.job((str(zip_path), str(out), m))
        if n_ref == 0:
            raise BenchError(f"{m}: the AMI manual transcript has no words")
        meetings[m] = {"audio_s": audio_s, "seconds": seconds, "rtf": seconds / audio_s, "lines": len(items),
                       "carried_lines": carried, "speaker_labels": len({x[2] for x in items}),
                       "wer": {"ref": n_ref, "hyp": n_hyp, "edits": dist, "wer": 100.0 * dist / n_ref}}
    n_ref = sum(x["wer"]["ref"] for x in meetings.values())
    edits = sum(x["wer"]["edits"] for x in meetings.values())
    audio_s = sum(x["audio_s"] for x in meetings.values())
    seconds = sum(x["seconds"] for x in meetings.values())
    pooled = {"ref": n_ref, "edits": edits, "wer": 100.0 * edits / n_ref, "audio_s": audio_s, "seconds": seconds,
              "rtf": seconds / audio_s}
    return {"dataset": br.ami_dataset(), "route": cfg.tool.meeting_route, "meetings": meetings, "pooled": pooled}


def metrics_of(fleurs_part: Mapping[str, Any] | None, ami_part: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """The figures history.json gets, by dataset: the runs' metrics the tool has, rounded as the runs' are."""
    br = release()
    out: dict[str, dict[str, float]] = {}
    if fleurs_part is not None and fleurs_part["langs"]:
        out["fleurs"] = {br.FLEURS_METRIC[lang]: round(part["rate"], br.METRICS[br.FLEURS_METRIC[lang]][3])
                         for lang, part in fleurs_part["langs"].items()}
    p = ami_part["pooled"]
    out["ami"] = {"ami_wer": round(p["wer"], br.METRICS["ami_wer"][3]),
                  "ami_rtf": round(p["rtf"], br.METRICS["ami_rtf"][3])}
    return out


def measure(cfg: Config, runner=None, *, preflight: bool = False, recorder: Any = None) -> dict[str, Any] | None:
    """Every check, then (unless ``preflight``) the run; returns the run, rounded, having written nothing to docs/.
    ``recorder`` (bench_release.recorder_for) records the conditions; None writes "not recorded" in their place."""
    br = release()
    check_arguments(cfg)
    check_history(cfg)
    commit = br.bench_commit()
    br.check_ami(cfg.ami)
    digest = None
    if cfg.fleurs is not None:
        br.check_scorer()
        digest = br.fleurs_clips(cfg.fleurs)
        br.check_same_clips(cfg.root, digest)
    rel = run_path(cfg.tool.id, cfg.version, cfg.date)
    if (cfg.root / rel).exists():
        raise BenchError(f"{rel} is already there; remove it first if this run replaces it")
    cfg.scratch.mkdir(parents=True, exist_ok=True)
    home = make_home(cfg)
    s = Session(cfg, runner or br.Runner(cfg.scratch), tool_env(cfg, home), home)
    cli = check_version(cfg, s)
    if preflight:
        log(f"preflight: {cli}; every check passed")
        return None
    warm = warm_up(cfg, s)
    left_out = cfg.tool.left_out(s.one("speech", required=True))
    if recorder is not None:
        log("waiting for the Mac to be cool and idle")
        recorder.wait_until_cool(max_wait=cfg.gate)
    with recorder if recorder is not None else contextlib.nullcontext():
        f = run_fleurs(cfg, s, digest, left_out) if cfg.fleurs is not None else None
        a = run_ami(cfg, s)
    speech, speakers = s.one("speech", required=True), s.one("speakers", required=False)
    on_path = sorted(p.name for p in cfg.path.iterdir() if os.access(p, os.X_OK)) if cfg.path is not None else []
    install: dict[str, Any] = {"cli": cli, **({"build": cfg.build} if cfg.build else {}), "speech": speech,
                               **({"speakers": speakers} if speakers else {}), "on_path": on_path}
    run = {"tool": {"id": cfg.tool.id, "name": cfg.tool.name, "version": cfg.version, "url": cfg.tool.url},
           "date": cfg.date, "mac": {"id": cfg.mac_id, "description": cfg.mac_description},
           "bench": {"commit": commit}, "install": install, "settings": dict(cfg.tool.settings),
           "sandbox": "sandbox-exec, network denied", "warm_up": warm,
           "warnings": dict(sorted(s.warned.items())),
           **({"fleurs": f} if f is not None else {}), "ami": a, "metrics": metrics_of(f, a)}
    run["how"] = {part: cfg.tool.how(part, speech, speakers, left_out) for part in run["metrics"]}
    out = br.rounded(run)
    out["conditions"] = br.conditions_of(recorder, lambda: (br.fleurs_audio_s(cfg.fleurs, list(f["langs"])) if f else 0.0)
                                         + a["pooled"]["audio_s"])
    return out


# --------------------------------------------------------------------------- history.json

def other_entries(run: Mapping[str, Any], rel: str) -> list[dict[str, Any]]:
    br = release()
    out = []
    for part, figures in run["metrics"].items():
        metrics = {}
        for name, value in figures.items():
            if name == "ami_rtf" and not br.clean(run):
                continue                          # a run that isn't clean publishes no real-time factor
            label, unit, better, _ = br.METRICS[name]
            metrics[name] = {"label": label, "value": value, "unit": unit, "better": better}
        out.append({"tool": dict(run["tool"]), "date": run["date"], "mac": dict(run["mac"]),
                    "dataset": dict(run[part]["dataset"]), "run": rel, "how": run["how"][part], "metrics": metrics})
    return out


def record(root: Path, run: Mapping[str, Any]) -> str:
    """Write the run file and its entries in "others", then redraw. An earlier result of the same tool version on
    the same Mac and dataset revision gives way."""
    br = release()
    br.need_markers(root, run)
    rel = run_path(run["tool"]["id"], run["tool"]["version"], run["date"])
    data = br._load_history(root / br.HISTORY)
    new = other_entries(run, rel)

    def key(o):
        return (o["tool"]["id"], o["tool"]["version"], o["mac"]["id"], o["dataset"]["id"], o["dataset"]["revision"])
    keys = {key(o) for o in new}
    others = data.get("others", [])
    gone = [o for o in others if key(o) in keys]
    order = {br.FLEURS_ID: 0, br.AMI_ID: 1}
    data["others"] = sorted([o for o in others if key(o) not in keys] + new,
                            key=lambda o: (o["tool"]["id"], o["date"], o["tool"]["version"], o["mac"]["id"],
                                           order.get(o["dataset"]["id"], 9)))
    run_file = root / rel
    br._write_json(run_file, run, 1)
    try:
        br._save_history(root, data)
    except BaseException:
        run_file.unlink()
        raise
    for o in gone:
        log(f"replaced the earlier {o['tool']['name']} {o['tool']['version']} result on {o['dataset']['id']} "
            f"({o['run']})")
        if o["run"] != rel and not any(x.get("run") == o["run"] for x in data["others"] + data["entries"]):
            log(f"{o['run']} is no longer named in history.json: delete it if it isn't wanted")
    br.render(root)
    br.write_conditions(root)
    return rel


# --------------------------------------------------------------------------- command line

def cmd_run(args: argparse.Namespace, runner=None) -> int:
    tool = TOOLS[args.tool]
    cfg = Config(tool=tool, version=args.version, cli=Path(args.cli), models=Path(args.models),
                 sandbox=Path(args.sandbox), path=Path(args.path) if args.path else None,
                 fleurs=Path(args.fleurs) if args.fleurs else None, ami=Path(args.ami),
                 warm_up=Path(args.warm_up) if args.warm_up else None, build=args.build,
                 scratch=Path(args.scratch), root=Path(args.root), date=args.date or _dt.date.today().isoformat(),
                 mac_id=args.mac_id, mac_description=args.mac_description, gate=args.gate)
    br = release()
    run = measure(cfg, runner, preflight=args.preflight, recorder=None if args.preflight else br.recorder_for(args))
    if run is None:
        return 0
    rel = record(cfg.root, run)
    figures = ", ".join(f"{k} {v}" for part in run["metrics"].values() for k, v in part.items())
    log(f"wrote {rel} and {len(run['metrics'])} entries in history.json's others: {figures}")
    if not br.clean(run):
        c = run["conditions"]
        why = "; ".join(c["not_clean"]) if isinstance(c, Mapping) else "no conditions recorded"
        log(f"not clean ({why}), so history.json has no real-time factor from this run")
    for w, n in run["warnings"].items():
        log(f"{tool.name}'s log said, {n} time(s): {w}")
    return 0


def cmd_tools() -> int:
    for t in TOOLS.values():
        print(f"{t.id}: {t.name}, {t.url}")
        print(f"  meetings: {t.meeting_route} --title MEETING FILE")
        print(f"  a single recording: {t.clip_route} --title CLIP FILE")
        print("  settings: " + ", ".join(f"{k} = {json.dumps(v)}" for k, v in t.settings.items()))
    return 0


def main(argv: list[str] | None = None, runner=None) -> int:
    ap = argparse.ArgumentParser(prog="bench_others.py", description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run", help="measure another tool on the same test and record it")
    r.add_argument("--tool", required=True, choices=sorted(TOOLS), help="the tool")
    r.add_argument("--version", required=True, help="its version, as it names it")
    r.add_argument("--cli", required=True, help="its command")
    r.add_argument("--models", required=True, help="the folder its own setup put its models in")
    r.add_argument("--sandbox", required=True, help="a sandbox-exec profile that denies the network")
    r.add_argument("--ami", required=True, help="the folder ami.py fetch --annotations wrote")
    r.add_argument("--scratch", required=True, help="a new or empty folder outside this checkout")
    r.add_argument("--mac-id", required=True, help="the id the runs on this Mac use")
    r.add_argument("--mac-description", required=True, help="this Mac, as the runs describe it")
    r.add_argument("--fleurs", help="the folder fleurs.py prep wrote; without it, FLEURS isn't run")
    r.add_argument("--path", help="a folder of programs the tool may use (ffmpeg, say), put first on its PATH")
    r.add_argument("--warm-up", help="a recording for the untimed warm-up (default: the first German FLEURS clip)")
    r.add_argument("--build", help="one line naming the tool's build, such as its release file")
    r.add_argument("--date", help="the run's date, YYYY-MM-DD (default: today)")
    r.add_argument("--root", default=str(ROOT), help="the repo whose docs/benchmarks/ gets the run")
    r.add_argument("--preflight", action="store_true", help="run the checks only; transcribe nothing, write nothing")
    release().add_condition_args(r)
    sp.add_parser("tools", help="list the tools this script can run")
    args = ap.parse_args(argv)
    errors = (BenchError, release().BenchError)
    try:
        if args.cmd == "run":
            return cmd_run(args, runner)
        return cmd_tools()
    except errors as exc:
        print(f"bench_others: {exc}; nothing written", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
