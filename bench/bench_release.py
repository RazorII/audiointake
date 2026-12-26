#!/usr/bin/env python3
"""The release benchmark: one installed audiointake release, measured on FLEURS and AMI, into docs/benchmarks/.

    python bench/bench_release.py run --version X.Y.Z --python PY --cli CLI --fleurs WORKDIR --ami DIR
                                      --home DIR --cache DIR --scratch DIR --mac-id ID --mac-description TEXT
                                      [--hf-cache DIR] [--date YYYY-MM-DD] [--root DIR] [--preflight]
                                      [--sensors CMD] [--sensors-label TEXT] [--gate S]
                                      [--series CSV] [--no-conditions]
    python bench/bench_release.py no-run --version X.Y.Z --date YYYY-MM-DD --reason TEXT [--root DIR]
    python bench/bench_release.py conditions [--check] [--root DIR]
    python bench/bench_release.py datasets

**run** measures one release as a user installs it: its wheel installed with ``uv tool install`` into a folder of
its own (PY is that install's Python, CLI its ``audiointake`` command) and set up with the packs
(``audiointake setup --pack hu --pack th --pack nb``) in a data folder and cache of its own, --home and --cache.
The nb pack may be left out: the run then has no Norwegian figure and is otherwise the same.

1. Checks, before any model runs: CLI's ``--version`` and the version PY imports are both X.Y.Z, and PY imports an
   installed audiointake, not a source folder; --home and --cache aren't audiointake's default folders; ``packs
   list`` shows core, hu and th installed, verified and current, and nb too if it's there at all; WORKDIR
   (``fleurs.py prep``) holds every clip and reference, the same bytes as any earlier run on this FLEURS revision,
   the 357 Norwegian ones included when nb is installed; DIR (``ami.py fetch DIR
   --annotations``) holds the four meetings, their reference speakers and the AMI manual transcripts, each
   matching ami.py's pins; this Python can score Thai (pythainlp, ``audiointake[bench]``); bench/ has no
   uncommitted change. ``--preflight`` stops here.
2. FLEURS: ``fleurs_routes.py e2e`` with PY on de_de, es_419, hu_hu and th_th: the whole ``ensemble transcribe``
   per clip, Thai screen included, the route a whole transcription takes. A clip that fails, or a route tag that
   says a route failed, stops the run. Scored by fleurs.py's scorer: word error rate, by character for Thai.
3. AMI: ``audiointake transcribe --format sidecars,json --no-names`` on each meeting, one at a time, each timed
   from start to exit. A nonzero exit, a record that isn't done, or a warning that a step failed stops the run.
   Speaker attribution: ami_attrib.py run by PY, so the word rule measured is that release's own. Word error
   rate: ami_wer.py on the transcript's turns against the AMI manual transcripts. Real-time factor: the four
   transcribe calls' seconds over the meetings' audio seconds, model loading included.
4. Norwegian, with the nb pack: norwegian_routes.py runs CLI's ``transcribe --lang nb`` on all 357 clips of nb_no's
   test set, since e2e never reaches the Norwegian step. It comes after the recorded part, so its Whisper calls
   change neither the conditions nor the energy per hour, and earlier releases stay comparable.
5. The conditions it ran under (``scripts/bench_conditions.py``, vendored byte for byte): before FLEURS it waits
   until the Mac is cool and idle (``--gate`` seconds at most), then samples it every 2 s through FLEURS and AMI and
   writes a ``conditions`` block into the run file: the Mac, its power and energy settings and scheduling priority,
   whether it started cool and idle, temperatures, fans and power from ``--sensors`` (a
   command; "not recorded" without one), energy per hour of audio, the tool's peak memory, and every reason the
   run isn't clean. A run that isn't clean, or that recorded no conditions (``--no-conditions``), keeps its seconds
   in the run file but has no real-time factor in history.json.
6. Writes docs/benchmarks/run-X.Y.Z-DATE.json (figures rounded; no paths, no transcript text), adds two entries to
   docs/benchmarks/history.json (one series for FLEURS, one for AMI) and with Norwegian a third (FLEURS again, its
   variant ``norwegian``), and redraws the chart and the table
   (scripts/bench_history.py render) and the page's *Test conditions* section. Nothing is written to docs/ before
   every step has passed.

Every program it starts gets AUDIOINTAKE_HOME and AUDIOINTAKE_CACHE set to --home and --cache, HF_HUB_CACHE set
to --hf-cache (default: found as huggingface_hub finds it), HF_HUB_OFFLINE=1, telemetry off, and none of the
PYTHON*, PARAKEET_*, WHISPER_*, SPEAKER_ID_*, THAI* or Hugging Face token and endpoint variables; it runs in
SCRATCH, which must be new or empty and outside this checkout. audiointake still writes its log to
~/Library/Logs/audiointake.

**no-run** records a release that has no run, with the reason, and redraws. **conditions** redraws the page's
*Test conditions* section from the run files history.json names (``--check``: exit 1 if it isn't current).
**datasets** prints both datasets' ids and revisions, and the pinned files the AMI revision is made from.

Run it with the development Python (it needs pythainlp, from ``audiointake[bench]``); otherwise stdlib only.
Exit codes: 0 done, 1 refused (the message says why; nothing written), 2 usage.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import hashlib
import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

sys.dont_write_bytecode = True   # no __pycache__ beside the bench scripts
BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
TOOL = "audiointake"
HISTORY = Path("docs") / "benchmarks" / "history.json"
PAGE = Path("docs") / "benchmarks.md"
CONDITIONS_START = "<!-- bench-conditions:start -->"
CONDITIONS_END = "<!-- bench-conditions:end -->"
GATE_S = 5400.0
LANGS = ("de_de", "es_419", "hu_hu", "th_th")
PACKS = ("core", "hu", "th")
OPTIONAL_PACK = "nb"                   # measured when --home has it; without it there's no Norwegian figure
FLEURS_ID = "google/fleurs"
AMI_ID = "ami"
VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
DATE_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$")
MAC_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
PROBE_TIMEOUT_S = 600.0
FLEURS_TIMEOUT_S = 8 * 3600.0
TRANSCRIBE_TIMEOUT_S = 3600.0
SCORE_TIMEOUT_S = 1800.0
# history.json's metrics: name -> (label, unit, better, decimal places). A metric keeps its name, unit, direction
# and label for life; a changed measure gets a new name.
METRICS: Mapping[str, tuple[str, str, str, int]] = {
    "fleurs_de_wer": ("Word error rate, FLEURS German", "%", "lower", 2),
    "fleurs_es_wer": ("Word error rate, FLEURS Spanish", "%", "lower", 2),
    "fleurs_hu_wer": ("Word error rate, FLEURS Hungarian", "%", "lower", 2),
    "fleurs_th_cer": ("Character error rate, FLEURS Thai", "%", "lower", 2),
    "ami_wer": ("Word error rate, AMI meetings", "%", "lower", 2),
    "ami_right_speaker": ("Words with the right speaker, AMI meetings", "%", "higher", 2),
    "ami_rtf": ("Real-time factor, AMI meetings", "", "lower", 4),
    "fleurs_nb_wer": ("Word error rate, FLEURS Norwegian", "%", "lower", 2),
}
FLEURS_METRIC = {"de_de": "fleurs_de_wer", "es_419": "fleurs_es_wer", "hu_hu": "fleurs_hu_wer", "th_th": "fleurs_th_cer"}
PART_METRICS = {"fleurs": tuple(FLEURS_METRIC.values()), "ami": ("ami_wer", "ami_right_speaker", "ami_rtf"),
                "fleurs_nb": ("fleurs_nb_wer",)}
# A part whose dataset another part has too is a series of its own by its variant. These clips aren't among the
# four languages' and have their own hash, so the figures and the clip check of every earlier run stay as they were.
PART_VARIANT = {"fleurs_nb": "norwegian"}
# Figures in the run file, rounded so a rerun of the same numbers writes the same bytes.
RUN_PLACES = {"rate": 4, "no_digit_rate": 4, "folded_rate": 4, "wer": 4, "right_speaker": 4, "sentence_rule": 4,
              "seconds": 3, "audio_s": 3, "rtf": 6}
# A transcribe warning that says a step didn't run as built: the figures would measure a fallback.
STOP_WARNINGS = {"no_speaker_labels", "pack_not_installed"}
PROBE = ("import json, platform, audiointake\n"
         "print(json.dumps({'version': audiointake.__version__, 'file': audiointake.__file__,"
         " 'python': platform.python_version()}))\n")


class BenchError(Exception):
    """A stop: the message says why. Exit 1."""


def log(msg: str) -> None:
    print(f"bench_release: {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- the bench scripts beside this one

def _sibling(name: str):
    """bench/<name>.py, imported once. bench/ is on sys.path only while it loads (fleurs_routes.py and ami.py put
    it there themselves), so a module of the same name elsewhere (tests/fixtures) isn't shadowed afterwards."""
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


def fleurs():
    return _sibling("fleurs")


def ami():
    return _sibling("ami")


# --------------------------------------------------------------------------- datasets

def fleurs_dataset() -> dict[str, str]:
    return {"id": FLEURS_ID, "revision": fleurs().DATASET_COMMIT}


def annotations_name() -> str:
    return ami().ANNOTATIONS[0].rsplit("/", 1)[1]


def ami_pins() -> list[str]:
    """The pinned files the AMI revision is made from: the four meetings' audio, their reference speakers at the
    BUTSpeechFIT commit, and the AMI manual transcripts, each by SHA-256."""
    a = ami()
    lines = [f"audio {m}.Array1-01.wav sha256 {a.WAVS[m][1]}" for m in a.A_SESSIONS]
    repo, rel = a.RTTM_URL.split("/" + a.BUT_COMMIT + "/", 1)
    repo = "/".join(repo.rstrip("/").split("/")[-2:])
    lines += [f"speakers {repo}@{a.BUT_COMMIT} {rel.format(m=m)} sha256 {a.RTTMS[m]}" for m in a.A_SESSIONS]
    lines.append(f"words {annotations_name()} sha256 {a.ANNOTATIONS[2]}")
    return lines


def ami_dataset() -> dict[str, str]:
    """``ami`` at the first 16 hex digits of the SHA-256 of ami_pins(), one line each, each ending in a newline."""
    digest = hashlib.sha256("".join(line + "\n" for line in ami_pins()).encode("utf-8")).hexdigest()
    return {"id": AMI_ID, "revision": digest[:16]}


# --------------------------------------------------------------------------- running things

class Runner:
    """Starts the programs, in SCRATCH; tests replace ``call`` to start nothing."""

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd

    def call(self, cmd: Sequence[Any], env: Mapping[str, str], timeout: float,
             capture: bool = True) -> tuple[int, str, str, float]:
        """(exit code, stdout, stderr, wall seconds). Without ``capture`` the output goes straight through."""
        argv = [str(c) for c in cmd]
        t0 = time.perf_counter()
        try:
            p = subprocess.run(argv, env=dict(env), cwd=str(self.cwd), stdin=subprocess.DEVNULL, timeout=timeout,
                               capture_output=capture, text=True, encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired:
            raise BenchError(f"{Path(argv[0]).name} ran past {timeout:g} s and was stopped") from None
        except OSError as exc:
            raise BenchError(f"couldn't start {argv[0]}: {exc}") from None
        return p.returncode, p.stdout or "", p.stderr or "", time.perf_counter() - t0


def tool_env(home: Path, cache: Path, hf_cache: Path, base: Mapping[str, str] | None = None) -> dict[str, str]:
    dropped = (*_sibling("fleurs_routes").DROPPED, "AUDIOINTAKE_", "PYTHON", "VIRTUAL_ENV", "__PYVENV_LAUNCHER__")
    env = {k: v for k, v in (os.environ if base is None else base).items() if not k.startswith(dropped)}
    env.update(AUDIOINTAKE_HOME=str(home), AUDIOINTAKE_CACHE=str(cache), HF_HUB_CACHE=str(hf_cache),
               HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", ORT_DISABLE_TELEMETRY="1", PYTHONUTF8="1",
               PYTHONDONTWRITEBYTECODE="1")
    return env


def _real(p: Path) -> Path:
    return Path(os.path.realpath(os.path.expanduser(str(p))))


def _under(p: Path, root: Path) -> bool:
    try:
        _real(p).relative_to(_real(root))
        return True
    except ValueError:
        return False


def _tail(text: str, n: int = 400) -> str:
    return text.strip()[-n:]


# --------------------------------------------------------------------------- one run

@dataclass
class Config:
    version: str
    python: Path
    cli: Path
    fleurs: Path
    ami: Path
    home: Path
    cache: Path
    hf_cache: Path
    scratch: Path
    root: Path
    date: str
    mac_id: str
    mac_description: str
    gate: float = GATE_S


def default_folders() -> tuple[Path, Path]:
    """audiointake's own data folder and cache when AUDIOINTAKE_HOME and AUDIOINTAKE_CACHE aren't set."""
    lib = Path.home() / "Library"
    return lib / "Application Support" / TOOL, lib / "Caches" / TOOL


def check_arguments(cfg: Config) -> None:
    if not VERSION_RE.match(cfg.version):
        raise BenchError(f"--version must be X.Y.Z, got {cfg.version!r}")
    if not DATE_RE.match(cfg.date):
        raise BenchError(f"--date must be YYYY-MM-DD, got {cfg.date!r}")
    if not MAC_ID_RE.match(cfg.mac_id):
        raise BenchError(f"--mac-id must be a short lowercase id (mac17-8, say), got {cfg.mac_id!r}")
    if not cfg.mac_description.strip() or cfg.mac_description != cfg.mac_description.strip():
        raise BenchError("--mac-description must be text without leading or trailing spaces")
    data_default, cache_default = default_folders()
    for flag, folder, default in (("--home", cfg.home, data_default), ("--cache", cfg.cache, cache_default)):
        if _real(folder) == _real(default):
            raise BenchError(f"{flag} is audiointake's default folder; give the folder that version was set up in "
                             "with AUDIOINTAKE_HOME and AUDIOINTAKE_CACHE, so no release touches the one in use")
        if _under(folder, ROOT):
            raise BenchError(f"{flag} is inside this checkout; keep it outside")
    if not cfg.home.is_dir():
        raise BenchError(f"--home {cfg.home} isn't a folder: set that version up there first")
    if _under(cfg.scratch, ROOT):
        raise BenchError("--scratch is inside this checkout: transcripts are written there, so keep it outside")
    if cfg.scratch.exists() and (not cfg.scratch.is_dir() or any(cfg.scratch.iterdir())):
        raise BenchError(f"--scratch {cfg.scratch} must be new or empty")
    for flag, folder in (("--fleurs", cfg.fleurs), ("--ami", cfg.ami)):
        if not folder.is_dir():
            raise BenchError(f"{flag} {folder} isn't a folder")


def check_install(cfg: Config, r: Runner, env: Mapping[str, str]) -> dict[str, Any]:
    """The release's own command and Python both say X.Y.Z, and every pack is installed, verified and current. The
    Norwegian one may be missing, but not half there: that would leave its figure out without anybody asking."""
    want = f"{TOOL} {cfg.version}"
    rc, out, err, _ = r.call([cfg.cli, "--version"], env, PROBE_TIMEOUT_S)
    said = (out.strip() or err.strip()).splitlines()
    said = said[-1].strip() if said else ""
    if rc != 0 or said != want:
        raise BenchError(f"{cfg.cli} --version says {said!r} (exit {rc}), not {want!r}")
    rc, out, err, _ = r.call([cfg.python, "-I", "-B", "-c", PROBE], env, PROBE_TIMEOUT_S)
    try:
        info = json.loads(out.strip().splitlines()[-1])
    except (IndexError, ValueError):
        raise BenchError(f"{cfg.python} couldn't import audiointake (exit {rc}): {_tail(err)}") from None
    if info.get("version") != cfg.version:
        raise BenchError(f"{cfg.python} imports audiointake {info.get('version')}, not {cfg.version}")
    if "site-packages" not in Path(str(info.get("file", ""))).parts:
        raise BenchError(f"{cfg.python} imports audiointake from a source folder, not an installed release")
    rc, out, err, _ = r.call([cfg.cli, "packs", "list", "--json"], env, PROBE_TIMEOUT_S)
    try:
        packs = {p["id"]: p for p in json.loads(out)["packs"]}
    except (ValueError, KeyError, TypeError):
        raise BenchError(f"`packs list --json` printed no pack list (exit {rc}): {_tail(err)}") from None
    wanted = PACKS + ((OPTIONAL_PACK,) if packs.get(OPTIONAL_PACK, {}).get("installed") else ())
    bad = [pid for pid in wanted
           if not (packs.get(pid, {}).get("installed") and packs[pid].get("verified") and not packs[pid].get("outdated"))]
    if bad:
        raise BenchError(f"in --home, the pack(s) {', '.join(bad)} aren't installed, verified and current: run that "
                         f"version's `audiointake setup --pack hu --pack th` (with `--pack nb` to measure Norwegian "
                         f"too) with AUDIOINTAKE_HOME and AUDIOINTAKE_CACHE set to --home and --cache")
    return {"cli": want, "python": info.get("python"), "packs": {pid: packs[pid].get("version") for pid in wanted}}


def fleurs_clips(folder: Path) -> str:
    """The SHA-256 of every clip and reference of the four languages (refuses when one is missing)."""
    fl = fleurs()
    h = hashlib.sha256()
    missing = []
    for lang in LANGS:
        for i in fl.IDS[lang]:
            for ext in (".wav", ".ref"):
                p = folder / "fl" / lang / f"{i}{ext}"
                if p.is_file():
                    h.update(f"{lang}/{i}{ext} {fl.sha256_file(p)}\n".encode("utf-8"))
                else:
                    missing.append(f"{lang}/{i}{ext}")
    if missing:
        raise BenchError(f"--fleurs lacks {len(missing)} clip file(s), {missing[0]} first: run "
                         f"`fleurs.py prep WORKDIR {' '.join(LANGS)}`")
    return h.hexdigest()


def norwegian_clips(folder: Path) -> str:
    """The SHA-256 of every Norwegian clip and reference, made as fleurs_clips makes the four languages'."""
    nr = _sibling("norwegian_routes")
    try:
        clips = nr.fleurs_clips(folder)
    except SystemExit as exc:
        raise BenchError(f"the nb pack is installed in --home, so Norwegian is measured: {exc}") from None
    h = hashlib.sha256()
    for i, wav in clips.items():
        for p in (wav, wav.with_suffix(".ref")):
            h.update(f"{nr.FLEURS_LANG}/{p.name} {fleurs().sha256_file(p)}\n".encode("utf-8"))
    return h.hexdigest()


def check_same_clips(root: Path, digest: str, part: str = "fleurs") -> None:
    """Every run on this FLEURS revision read the same clips: ``fleurs.py prep`` is deterministic, so a
    difference means a different preparation, and the figures wouldn't compare."""
    ds = fleurs_dataset()
    for e in _load_history(root / HISTORY)["entries"]:
        if e.get("dataset") != ds or "run" not in e:
            continue
        try:
            prev = json.loads((root / e["run"]).read_text(encoding="utf-8"))[part]["clips_sha256"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if prev != digest:
            raise BenchError(f"--fleurs holds other clips than the {e['version']} run read ({e['run']}): "
                             "prepare the folder again with fleurs.py prep")


def check_ami(folder: Path) -> None:
    a = ami()
    files = [(folder / f"{m}.Array1-01.wav", a.WAVS[m][0], a.WAVS[m][1]) for m in a.A_SESSIONS]
    files += [(folder / "ref" / f"{m}.rttm", None, a.RTTMS[m]) for m in a.A_SESSIONS]
    files.append((folder / annotations_name(), a.ANNOTATIONS[1], a.ANNOTATIONS[2]))
    for path, size, sha in files:
        if not path.is_file() or (size is not None and path.stat().st_size != size) or a.sha256_file(path) != sha:
            raise BenchError(f"--ami: {path.relative_to(folder)} is missing or doesn't match ami.py's pin: run "
                             "`ami.py fetch DIR --annotations`")


def check_scorer() -> None:
    try:
        fleurs().units("๑๒ ๆ", "th_th")
    except ImportError:
        raise BenchError("Thai is scored with pythainlp, which this Python lacks: run this with the development "
                         "Python, installed with audiointake[bench]") from None


def bench_commit(repo: Path = ROOT) -> str | None:
    """This checkout's commit (None outside git). Refuses when bench/ or scripts/bench_history.py has changes not
    committed, since the run file names the commit whose scorers it used."""
    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=60)
    try:
        head = git("rev-parse", "HEAD")
        if head.returncode:
            return None
        status = git("status", "--porcelain", "--", "bench", "scripts/bench_history.py")
    except (OSError, subprocess.TimeoutExpired):
        return None
    if status.returncode or status.stdout.strip():
        raise BenchError("bench/ or scripts/bench_history.py has uncommitted changes; commit them first, so the run "
                         "file's commit names the scorers that ran")
    return head.stdout.strip()


def fleurs_audio_s(folder: Path, langs: Sequence[str]) -> float:
    """The seconds of audio in the FLEURS clips of ``langs``: with the meetings', what energy per hour divides by."""
    fl = fleurs()
    return sum(wav_seconds(folder / "fl" / lang / f"{i}.wav") for lang in langs for i in fl.IDS[lang])


def wav_seconds(path: Path) -> float:
    """The length of a WAV file in seconds, read from its header.

    The ``wave`` module reads only integer PCM, and FLEURS ships 32-bit float
    (format 3), so the header's ``fmt`` and ``data`` chunks are read directly:
    any format with a fixed block size works (PCM, float, extensible).
    """
    try:
        with open(path, "rb") as f:
            head = f.read(12)
            if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
                raise ValueError("not a RIFF WAVE file")
            rate = block = 0
            while True:
                chunk = f.read(8)
                if len(chunk) < 8:
                    raise ValueError("no data chunk")
                cid, size = chunk[:4], int.from_bytes(chunk[4:], "little")
                if cid == b"fmt ":
                    fmt = f.read(size)
                    if len(fmt) < 16:
                        raise ValueError("short fmt chunk")
                    rate = int.from_bytes(fmt[4:8], "little")
                    block = int.from_bytes(fmt[12:14], "little")
                    f.seek(size & 1, 1)
                elif cid == b"data":
                    if not rate or not block:
                        raise ValueError("data before fmt, or a zero rate or block size")
                    if size == 0xFFFFFFFF:  # a streamed file that never filled in its size
                        size = path.stat().st_size - f.tell()
                    return (size // block) / float(rate)
                else:
                    f.seek(size + (size & 1), 1)
    except (OSError, ValueError) as exc:
        raise BenchError(f"couldn't read the length of {path.name}: {exc}") from None


def run_fleurs(cfg: Config, r: Runner, env: Mapping[str, str], digest: str) -> dict[str, Any]:
    fl = fleurs()
    work = cfg.scratch / "fleurs"
    work.mkdir()
    (work / "fl").symlink_to(_real(cfg.fleurs / "fl"), target_is_directory=True)
    log(f"FLEURS: the whole-transcription route on {', '.join(LANGS)} ({sum(len(fl.IDS[x]) for x in LANGS)} clips)")
    rc, _, _, seconds = r.call([sys.executable, "-I", "-B", BENCH / "fleurs_routes.py", "e2e", work, *LANGS,
                                "--python", cfg.python], env, FLEURS_TIMEOUT_S, capture=False)
    if rc:
        raise BenchError(f"the FLEURS route failed (fleurs_routes.py exited {rc})")
    try:
        tags = json.loads((work / "tags.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise BenchError("fleurs_routes.py wrote no tags.json") from None
    for lang in LANGS:
        got = tags.get(lang, {})
        failed = sorted({t for t in got.values() if "failed" in t})
        if failed:
            raise BenchError(f"the FLEURS route failed on {lang} ({', '.join(failed)})")
        missing = [i for i in fl.IDS[lang] if i not in got or not (work / "fo" / "e2e" / lang / f"{i}.txt").is_file()]
        if missing:
            raise BenchError(f"the FLEURS route left {len(missing)} {lang} clip(s) without a transcript")
    scored = cfg.scratch / "fleurs-score.json"
    fl.score(work, ["e2e"], scored)
    report = json.loads(scored.read_text(encoding="utf-8"))
    langs: dict[str, Any] = {}
    for lang in LANGS:
        s = report.get(lang, {}).get("e2e")
        if s is None:
            raise BenchError(f"fleurs.py scored no {lang}")
        units = sum(c[0] for c in s["clips"].values())
        edits = sum(c[1] for c in s["clips"].values())
        if units == 0:
            raise BenchError(f"the {lang} references have no words")
        routes: dict[str, int] = {}
        for t in tags[lang].values():
            routes[t] = routes.get(t, 0) + 1
        langs[lang] = {"kind": s["kind"], "rate": 100.0 * edits / units, "units": units, "edits": edits,
                       "no_digit_rate": s["no_digit_rate"], **({"folded_rate": s["folded_rate"]} if "folded_rate" in s else {}),
                       "routes": dict(sorted(routes.items())), "clips": s["clips"], "no_digit_ids": s["no_digit_ids"]}
    return {"dataset": fleurs_dataset(), "route": "e2e", "clips_sha256": digest, "seconds": seconds, "langs": langs}


def run_norwegian(cfg: Config, r: Runner, env: Mapping[str, str], digest: str) -> dict[str, Any]:
    """The whole command with ``--lang nb`` on FLEURS nb_no; norwegian_routes.py refuses a clip whose record doesn't
    show that the Norwegian step ran. Scored by fleurs.py, as the four languages are. Uses run_fleurs' folder."""
    nr = _sibling("norwegian_routes")
    lang, system, work = nr.FLEURS_LANG, "norwegian", cfg.scratch / "fleurs"
    log(f"FLEURS Norwegian: transcribe --lang nb ({nr.FLEURS_CLIPS} clips)")
    rc, _, _, seconds = r.call([sys.executable, "-I", "-B", BENCH / "norwegian_routes.py", "fleurs", work,
                                "--cli", cfg.cli], env, FLEURS_TIMEOUT_S, capture=False)
    if rc:
        raise BenchError(f"the Norwegian route failed (norwegian_routes.py exited {rc})")
    out = work / "fo" / system / lang
    try:
        clips = json.loads((out / "clips.json").read_text(encoding="utf-8"))["clips"]
    except (OSError, ValueError, KeyError, TypeError):
        raise BenchError("norwegian_routes.py wrote no clips.json") from None
    missing = [i for i in fleurs().every_ids(work / "fl" / lang) if i not in clips or not (out / f"{i}.txt").is_file()]
    if missing:
        raise BenchError(f"the Norwegian route left {len(missing)} clip(s) without a transcript")
    scored = cfg.scratch / "fleurs-nb-score.json"
    fleurs().score(work, [system], scored, every=True)
    s = json.loads(scored.read_text(encoding="utf-8"))[lang][system]
    units, edits = (sum(c[k] for c in s["clips"].values()) for k in (0, 1))
    if units == 0:
        raise BenchError(f"the {lang} references have no words")
    routes: dict[str, int] = {}
    for x in clips.values():
        routes[x["tag"]] = routes.get(x["tag"], 0) + 1
    return {"dataset": fleurs_dataset(), "route": "transcribe --lang nb", "clips_sha256": digest, "seconds": seconds,
            "langs": {lang: {"kind": s["kind"], "rate": 100.0 * edits / units, "units": units, "edits": edits,
                             "no_digit_rate": s["no_digit_rate"], "folded_rate": s["folded_rate"],
                             "routes": dict(sorted(routes.items())), "left_to_core": len(nr.left_alone(clips)),
                             "clips": s["clips"], "no_digit_ids": s["no_digit_ids"]}}}


def check_record(meeting: str, rc: int, out: str, err: str) -> dict[str, list[str]]:
    """The one record of a transcribe call: done, no error, no warning that a step failed."""
    try:
        doc = json.loads(out)
        recs = doc["records"]
    except (ValueError, KeyError, TypeError):
        raise BenchError(f"{meeting}: transcribe printed no records (exit {rc}): {_tail(err)}") from None
    if rc != 0 or doc.get("exit") != 0 or len(recs) != 1:
        raise BenchError(f"{meeting}: transcribe exited {rc} with {len(recs)} record(s)")
    rec = recs[0]
    if rec.get("error") or rec.get("status") != "done":
        code = (rec.get("error") or {}).get("code")
        raise BenchError(f"{meeting}: the record says {rec.get('status')!r}" + (f" ({code})" if code else ""))
    warnings = sorted({str(w.get("code")) for w in rec.get("warnings") or []})
    stop = [c for c in warnings if c.endswith("_failed") or c in STOP_WARNINGS]
    if stop:
        raise BenchError(f"{meeting}: a step didn't run as built ({', '.join(stop)})")
    return {"warnings": warnings, "notes": sorted({str(n.get("code")) for n in rec.get("notes") or []})}


def _result_line(meeting: str, rc: int, out: str, err: str) -> dict[str, list[int]]:
    for line in reversed(out.splitlines()):
        if line.startswith("RESULT "):
            try:
                res = json.loads(line[len("RESULT "):])
                return {k: [int(res[k][0]), int(res[k][1])] for k in ("word", "sentence")}
            except (ValueError, KeyError, TypeError, IndexError):
                break
    raise BenchError(f"{meeting}: ami_attrib.py gave no result (exit {rc}): {_tail(err)}")


def run_ami(cfg: Config, r: Runner, env: Mapping[str, str]) -> dict[str, Any]:
    a = ami()
    wer = _sibling("ami_wer")
    out = cfg.scratch / "ami"
    out.mkdir()
    zip_path = cfg.ami / annotations_name()
    meetings: dict[str, Any] = {}
    for m in a.A_SESSIONS:
        wav = cfg.ami / f"{m}.Array1-01.wav"
        stem = f"{m}.Array1-01"
        audio_s = wav_seconds(wav)
        log(f"AMI: transcribing {m} ({audio_s / 60:.1f} min)")
        rc, so, se, seconds = r.call(a.transcribe_argv([str(cfg.cli)], wav, out), env, TRANSCRIBE_TIMEOUT_S)
        codes = check_record(m, rc, so, se)
        files = {k: out / f"{stem}{suffix}" for k, suffix in
                 (("asr", ".asr.json"), ("rttm", ".diar.rttm"), ("transcript", " (transcript).json"))}
        lacking = [p.name for p in files.values() if not p.is_file()]
        if lacking:
            raise BenchError(f"{m}: transcribe wrote no {', '.join(lacking)}")
        rc, so, se, _ = r.call([cfg.python, "-I", "-B", BENCH / "ami_attrib.py", files["asr"], files["rttm"],
                                cfg.ami / "ref" / f"{m}.rttm"], env, SCORE_TIMEOUT_S)
        attrib = _result_line(m, rc, so, se)
        transcript = json.loads(files["transcript"].read_text(encoding="utf-8"))
        (out / f"{m}.items.json").write_text(json.dumps(a.turn_items(transcript), ensure_ascii=False), encoding="utf-8")
        _, n_ref, n_hyp, dist = wer.job((str(zip_path), str(out), m))
        if n_ref == 0:
            raise BenchError(f"{m}: the AMI manual transcript has no words")
        meetings[m] = {"audio_s": audio_s, "seconds": seconds, "rtf": seconds / audio_s,
                       "word": attrib["word"], "sentence": attrib["sentence"],
                       "wer": {"ref": n_ref, "hyp": n_hyp, "edits": dist, "wer": 100.0 * dist / n_ref}, **codes}
    word = [sum(x["word"][i] for x in meetings.values()) for i in (0, 1)]
    sentence = [sum(x["sentence"][i] for x in meetings.values()) for i in (0, 1)]
    if word[1] == 0 or sentence[1] == 0:
        raise BenchError("AMI: no word could be judged against the reference speakers")
    n_ref = sum(x["wer"]["ref"] for x in meetings.values())
    edits = sum(x["wer"]["edits"] for x in meetings.values())
    audio_s = sum(x["audio_s"] for x in meetings.values())
    seconds = sum(x["seconds"] for x in meetings.values())
    pooled = {"word": word, "sentence": sentence, "right_speaker": 100.0 * word[0] / word[1],
              "sentence_rule": 100.0 * sentence[0] / sentence[1], "ref": n_ref, "edits": edits,
              "wer": 100.0 * edits / n_ref, "audio_s": audio_s, "seconds": seconds, "rtf": seconds / audio_s}
    return {"dataset": ami_dataset(), "meetings": meetings, "pooled": pooled}


def rounded(obj: Any) -> Any:
    """``obj`` with every figure named in RUN_PLACES rounded, at any depth; everything else as it is."""
    if isinstance(obj, Mapping):
        return {k: round(v, RUN_PLACES[k]) if k in RUN_PLACES and isinstance(v, float) else rounded(v)
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    return obj


def metrics_of(fleurs_part: Mapping[str, Any], ami_part: Mapping[str, Any],
               norwegian_part: Mapping[str, Any] | None = None) -> dict[str, float]:
    raw = {FLEURS_METRIC[lang]: fleurs_part["langs"][lang]["rate"] for lang in LANGS}
    p = ami_part["pooled"]
    raw.update(ami_wer=p["wer"], ami_right_speaker=p["right_speaker"], ami_rtf=p["rtf"])
    if norwegian_part is not None:
        raw["fleurs_nb_wer"] = norwegian_part["langs"][_sibling("norwegian_routes").FLEURS_LANG]["rate"]
    return {name: round(raw[name], METRICS[name][3]) for name in METRICS if name in raw}


def measure(cfg: Config, runner: Runner | None = None, *, preflight: bool = False,
            recorder: Any = None) -> dict[str, Any] | None:
    """Every check, then (unless ``preflight``) the run; returns the run, rounded, having written nothing to docs/.
    ``recorder`` (``recorder_for``) records the conditions; None writes "not recorded" in their place."""
    check_arguments(cfg)
    r = runner or Runner(cfg.scratch)
    commit = bench_commit()
    check_scorer()
    check_ami(cfg.ami)
    digest = fleurs_clips(cfg.fleurs)
    check_same_clips(cfg.root, digest)
    run_file = cfg.root / run_path(cfg.version, cfg.date)
    if run_file.exists():
        raise BenchError(f"{run_path(cfg.version, cfg.date)} is already there; remove it first if this run replaces it")
    cfg.scratch.mkdir(parents=True, exist_ok=True)
    env = tool_env(cfg.home, cfg.cache, cfg.hf_cache)
    install = check_install(cfg, r, env)
    nb_digest = None
    if OPTIONAL_PACK in install["packs"]:
        nb_digest = norwegian_clips(cfg.fleurs)
        check_same_clips(cfg.root, nb_digest, "fleurs_nb")
    else:
        log("the nb pack isn't installed in --home, so this run has no Norwegian figure")
    if preflight:
        log(f"preflight: {install['cli']} on Python {install['python']}, packs {install['packs']}; every check passed")
        return None
    if recorder is not None:
        log("waiting for the Mac to be cool and idle")
        recorder.wait_until_cool(max_wait=cfg.gate)
    with recorder if recorder is not None else contextlib.nullcontext():
        f = run_fleurs(cfg, r, env, digest)
        a = run_ami(cfg, r, env)
    n = run_norwegian(cfg, r, env, nb_digest) if nb_digest is not None else None
    run = {"tool": TOOL, "version": cfg.version, "date": cfg.date,
           "mac": {"id": cfg.mac_id, "description": cfg.mac_description},
           "bench": {"commit": commit}, "install": install, "fleurs": f, "ami": a,
           **({"fleurs_nb": n} if n is not None else {}), "metrics": metrics_of(f, a, n)}
    out = rounded(run)
    out["conditions"] = conditions_of(recorder, lambda: fleurs_audio_s(cfg.fleurs, LANGS) + a["pooled"]["audio_s"])
    return out


# --------------------------------------------------------------------------- test conditions

def _bench_conditions():
    spec = importlib.util.spec_from_file_location("bench_conditions", ROOT / "scripts" / "bench_conditions.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def add_condition_args(p: argparse.ArgumentParser) -> None:
    """The conditions options ``run`` takes here and in bench_others.py."""
    p.add_argument("--sensors", help="a command printing the Mac's temperatures, fans and power "
                                     "(scripts/bench_conditions.py's reader format); without it they're not recorded")
    p.add_argument("--sensors-label", help="where the sensor readings come from, in words, for the run file")
    p.add_argument("--gate", type=float, default=GATE_S, metavar="S",
                   help=f"wait at most this long for a cool, idle Mac before the timed part (default {GATE_S:g})")
    p.add_argument("--series", metavar="CSV", help="also write every sample to this file")
    p.add_argument("--no-conditions", action="store_true",
                   help="record no conditions: a trial run, whose real-time factor isn't published")


def recorder_for(args: argparse.Namespace) -> Any:
    """The conditions recorder ``run`` uses, or None with ``--no-conditions``. Refuses a reader that can't run."""
    if args.no_conditions:
        return None
    rec = _bench_conditions().Recorder(interval=2, sensors=args.sensors, sensors_label=args.sensors_label,
                                       series=args.series)
    problems = rec.probe()
    if problems:
        raise BenchError("; ".join(problems))
    return rec


def conditions_of(recorder: Any, audio_s: Callable[[], float]) -> Any:
    """The run file's conditions block, its energy divided by the hours of audio transcribed, reduced to what a
    published run file may show (bench_conditions.public: the date with no time of day, a count of other busy
    processes, nothing about the room); "not recorded" when nothing was."""
    if recorder is None:
        return "not recorded"
    return _bench_conditions().public(recorder.result(work={"audio_hour": round(audio_s() / 3600.0, 4)}))


def clean(run: Mapping[str, Any]) -> bool:
    """Whether a run's timed figures may be published. A run file with no conditions key predates them (0.1.5 and
    before); one that recorded none, or whose conditions say it isn't clean, publishes no real-time factor."""
    if "conditions" not in run:
        return True
    c = run["conditions"]
    return isinstance(c, Mapping) and bool(c.get("clean"))


def _who(run: Mapping[str, Any]) -> tuple[str, str]:
    """(the run's title, the tool's name) for the page: audiointake's runs and other tools' runs."""
    t = run["tool"]
    if isinstance(t, Mapping):
        return f"{t['name']} {t['version']}", t["name"]
    return f"{TOOL} {run['version']}", TOOL


def conditions_section(root: Path) -> str:
    """The page's *Test conditions* section: a table for every run history.json names that recorded its
    conditions, in history.json's order; empty while none has."""
    data = _load_history(root / HISTORY)
    bc, seen, parts = None, set(), []
    for e in list(data["entries"]) + list(data.get("others", [])):
        rel = e.get("run")
        if not rel or rel in seen:
            continue
        seen.add(rel)
        try:
            run = json.loads((root / rel).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise BenchError(f"{rel} is named in history.json but can't be read: {exc}") from None
        c = run.get("conditions")
        if not isinstance(c, Mapping):
            continue
        bc = bc or _bench_conditions()
        title, name = _who(run)
        link = Path(rel).relative_to("docs").as_posix()
        parts.append(f"**{title}**, {run['date']}, {run['mac']['description']} ([`{Path(rel).name}`]({link})):\n\n"
                     + bc.table(c, name, ("audio_hour", 1, "hour of audio")))
    if not parts:
        return ""
    return ("## Test conditions\n\nWhat each run ran under, recorded while it ran by `scripts/bench_conditions.py`: the "
            "Mac and its settings, whether it started cool and idle, and its temperatures, fans and power. "
            "A run that isn't clean has no real-time factor in the tables above.\n\n" + "\n\n".join(parts))


def need_markers(root: Path, run: Mapping[str, Any]) -> None:
    """Refuse, before anything is written, a run with conditions for a page that has nowhere to show them."""
    text = (root / PAGE).read_text(encoding="utf-8") if (root / PAGE).is_file() else ""
    if isinstance(run.get("conditions"), Mapping) and not (CONDITIONS_START in text and CONDITIONS_END in text):
        raise BenchError(f"{PAGE.as_posix()} has no {CONDITIONS_START} and {CONDITIONS_END} for the test conditions")


def write_conditions(root: Path, check: bool = False) -> bool:
    """Draw the *Test conditions* section between its markers in docs/benchmarks.md. With ``check``, write nothing
    and say whether it's current. A page without the markers is fine only while no run has conditions."""
    page = root / PAGE
    text = page.read_text(encoding="utf-8")
    body = conditions_section(root)
    if CONDITIONS_START not in text or CONDITIONS_END not in text:
        if not body:
            return True
        raise BenchError(f"{PAGE.as_posix()} has no {CONDITIONS_START} and {CONDITIONS_END} for the test conditions")
    head, rest = text.split(CONDITIONS_START, 1)
    tail = rest.split(CONDITIONS_END, 1)[1]
    new = head + CONDITIONS_START + ("\n" + body + "\n" if body else "\n") + CONDITIONS_END + tail
    if check:
        return new == text
    if new != text:
        tmp = page.with_name(page.name + ".part")
        tmp.write_text(new, encoding="utf-8")
        os.replace(tmp, page)
    return True


# --------------------------------------------------------------------------- history.json

def run_path(version: str, date: str) -> str:
    return f"docs/benchmarks/run-{version}-{date}.json"


def _bench_history():
    spec = importlib.util.spec_from_file_location("bench_history", ROOT / "scripts" / "bench_history.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _load_history(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"schema": 1, "tool": TOOL, "entries": []}


def _write_json(path: Path, data: Any, indent: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(data, indent=indent, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _save_history(root: Path, data: dict[str, Any]) -> None:
    bh = _bench_history()
    order = {FLEURS_ID: 0, AMI_ID: 1}           # an entry with a variant comes after them
    data["entries"].sort(key=lambda e: (bh.version_key(e["version"]), e.get("variant", ""),
                                        e.get("mac", {}).get("id", ""), order.get(e.get("dataset", {}).get("id"), 9)))
    try:
        bh.validate_data(data, str(root))
    except bh.HistoryError as exc:
        raise BenchError("history.json would be malformed: " + "; ".join(exc.problems)) from None
    _write_json(root / HISTORY, data, 2)


def render(root: Path) -> None:
    bh = _bench_history()
    try:
        bh.cmd_render(str(root), False)
    except bh.HistoryError as exc:
        raise BenchError("couldn't draw the history: " + "; ".join(exc.problems)) from None


def history_entry(run: Mapping[str, Any], rel: str, part: str) -> dict[str, Any]:
    metrics = {}
    for name in PART_METRICS[part]:
        if name == "ami_rtf" and not clean(run):
            continue                              # a run that isn't clean publishes no real-time factor
        label, unit, better, places = METRICS[name]
        metrics[name] = {"label": label, "value": round(run["metrics"][name], places), "unit": unit, "better": better}
    return {"version": run["version"], "date": run["date"], "mac": dict(run["mac"]), "dataset": dict(run[part]["dataset"]),
            "run": rel, "metrics": metrics, **({"variant": PART_VARIANT[part]} if part in PART_VARIANT else {})}


def _same_series(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    return ("metrics" in a and "metrics" in b and a["version"] == b["version"]
            and (a["mac"]["id"], a["dataset"], a.get("variant")) == (b["mac"]["id"], b["dataset"], b.get("variant")))


def record(root: Path, run: Mapping[str, Any]) -> str:
    """Write the run file and its history entries, one for each part it has, then redraw. A no-run entry for
    the version gives way."""
    need_markers(root, run)
    rel = run_path(run["version"], run["date"])
    data = _load_history(root / HISTORY)
    new = [history_entry(run, rel, part) for part in PART_METRICS if part in run]
    gone = [e for e in data["entries"] if e["version"] == run["version"]
            and ("metrics" not in e or any(_same_series(e, n) for n in new))]
    data["entries"] = [e for e in data["entries"] if not any(e is g for g in gone)] + new
    run_file = root / rel
    _write_json(run_file, run, 1)
    try:
        _save_history(root, data)
    except BaseException:
        run_file.unlink()
        raise
    for e in gone:
        what = e["run"] if "run" in e else "no run: " + str(e.get("no_run") or e.get("no_benchmark"))
        log(f"replaced {e['version']}'s earlier entry ({what})")
        if "run" in e and e["run"] != rel and not any(x.get("run") == e["run"] for x in data["entries"]):
            log(f"{e['run']} is no longer named in history.json: delete it if it isn't wanted")
    render(root)
    write_conditions(root)
    return rel


def no_run(root: Path, version: str, date: str, reason: str) -> None:
    version = version[1:] if version.startswith("v") else version
    if not VERSION_RE.match(version):
        raise BenchError(f"--version must be X.Y.Z, got {version!r}")
    if not DATE_RE.match(date):
        raise BenchError(f"--date must be YYYY-MM-DD, got {date!r}")
    if not reason.strip():
        raise BenchError("--reason must say why the release has no run")
    data = _load_history(root / HISTORY)
    if any(e["version"] == version and "metrics" in e for e in data["entries"]):
        raise BenchError(f"history.json has runs for {version}; take them out by hand first if no run should stand")
    data["entries"] = [e for e in data["entries"] if e["version"] != version]
    data["entries"].append({"version": version, "date": date, "no_run": reason.strip()})
    _save_history(root, data)
    render(root)


# --------------------------------------------------------------------------- command line

def cmd_run(args: argparse.Namespace, runner: Runner | None = None) -> int:
    hf = args.hf_cache or _sibling("fleurs_routes").hf_cache()
    cfg = Config(version=args.version[1:] if args.version.startswith("v") else args.version,
                 python=Path(args.python), cli=Path(args.cli), fleurs=Path(args.fleurs), ami=Path(args.ami),
                 home=Path(args.home), cache=Path(args.cache), hf_cache=Path(hf), scratch=Path(args.scratch),
                 root=Path(args.root), date=args.date or _dt.date.today().isoformat(), mac_id=args.mac_id,
                 mac_description=args.mac_description, gate=args.gate)
    run = measure(cfg, runner, preflight=args.preflight,
                  recorder=None if args.preflight else recorder_for(args))
    if run is None:
        return 0
    rel = record(cfg.root, run)
    m = run["metrics"]
    log(f"wrote {rel} and {sum(p in run for p in PART_METRICS)} entries in {HISTORY.as_posix()}: "
        + ", ".join(f"{k} {v}{METRICS[k][1]}" for k, v in m.items()))
    if not clean(run):
        c = run["conditions"]
        why = "; ".join(c["not_clean"]) if isinstance(c, Mapping) else "no conditions recorded"
        log(f"not clean ({why}), so history.json has no real-time factor from this run")
    return 0


def cmd_datasets() -> int:
    f, a = fleurs_dataset(), ami_dataset()
    print(f"{f['id']} @ {f['revision']}")
    print(f"{a['id']} @ {a['revision']}: the first 16 hex digits of the SHA-256 of these lines, each ending in a newline:")
    for line in ami_pins():
        print("  " + line)
    return 0


def main(argv: list[str] | None = None, runner: Runner | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bench_release.py", description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run", help="measure one installed release and record it")
    r.add_argument("--version", required=True, help="the release, X.Y.Z")
    r.add_argument("--python", required=True, help="the Python of that release's install")
    r.add_argument("--cli", required=True, help="the audiointake command of that release's install")
    r.add_argument("--fleurs", required=True, help="the folder fleurs.py prep wrote")
    r.add_argument("--ami", required=True, help="the folder ami.py fetch --annotations wrote")
    r.add_argument("--home", required=True, help="the data folder that release was set up in (AUDIOINTAKE_HOME)")
    r.add_argument("--cache", required=True, help="its cache folder (AUDIOINTAKE_CACHE)")
    r.add_argument("--scratch", required=True, help="a new or empty folder outside this checkout")
    r.add_argument("--mac-id", required=True, help="a short id for this Mac, the same for every run on it")
    r.add_argument("--mac-description", required=True, help='this Mac, as "MacBook Pro, Apple M5 Pro, 64 GB"')
    r.add_argument("--hf-cache", help="the Hugging Face cache that release was set up with")
    r.add_argument("--date", help="the run's date, YYYY-MM-DD (default: today)")
    r.add_argument("--root", default=str(ROOT), help="the repo whose docs/benchmarks/ gets the run")
    r.add_argument("--preflight", action="store_true", help="run the checks only; start no model, write nothing")
    add_condition_args(r)
    n = sp.add_parser("no-run", help="record a release that has no run, with the reason")
    n.add_argument("--version", required=True)
    n.add_argument("--date", required=True, help="the release's date, YYYY-MM-DD")
    n.add_argument("--reason", required=True)
    n.add_argument("--root", default=str(ROOT))
    c = sp.add_parser("conditions", help="redraw the page's Test conditions section from the run files")
    c.add_argument("--check", action="store_true", help="write nothing; exit 1 if the section isn't current")
    c.add_argument("--root", default=str(ROOT))
    sp.add_parser("datasets", help="print the datasets' ids and revisions")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "run":
            return cmd_run(args, runner)
        if args.cmd == "no-run":
            no_run(Path(args.root), args.version, args.date, args.reason)
            log(f"recorded {args.version} as having no run, and redrew the history")
            return 0
        if args.cmd == "conditions":
            ok = write_conditions(Path(args.root), check=args.check)
            if not ok:
                print(f"bench_release: {PAGE.as_posix()}'s Test conditions section isn't current: run "
                      "bench/bench_release.py conditions", file=sys.stderr)
            return 0 if ok else 1
        return cmd_datasets()
    except BenchError as exc:
        print(f"bench_release: {exc}; nothing written", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
