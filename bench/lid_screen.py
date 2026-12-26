#!/usr/bin/env python3
"""What the language screen hears in each recording, and which warning rule that would support.

  lid_screen.py tally OUT.json --lid-model DIR --label read|unread WAV_OR_FOLDER...
      Run the Thai worker's own language screen (steps/thai.py: the same 30-second windows, the same voiced test,
      the same Whisper language ID) on each WAV, the folders searched recursively, and write each file's windows as
      [top language, its probability, P(th)] in window order. --label says whether the speech is in a language
      audiointake reads (read) or not (unread); the rule step needs it. Load the model once: run it under the GPU
      lock like any bench (gpu_hold), on a quiet Mac.
  lid_screen.py rule TALLY.json... [--json OUT]
      For every combination of the three cut-offs the warning would use (K windows, a share F of the windows, each
      at probability P_MIN or more, pointing to a language audiointake doesn't read), count the read files it would
      warn on (false alarms) and the unread files it would catch (hits), and name the cut-offs with no false alarm
      that catch the most. A screen that found Thai (a window at P(th) >= 0.5) doesn't count windows read as a
      THAI_LIKE language, as the planned rule doesn't. Also prints each language's per-window rate of being heard as
      a language that isn't read, which is what single-sentence clips such as FLEURS measure.

The tally holds file names relative to the folder given and no transcript text. The cut-offs it suggests are
thresholds: they need measurements on the owner's recordings too and the maintainer's OK before they ship.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.fspath(ROOT / "src"))

from audiointake.contracts import LANGS, WHISPER_LANG  # noqa: E402

SCHEMA = 1
SCREEN_TH = 0.5                                    # steps/thai.py SCREEN: the screen found Thai at this P(th)
KS = (1, 2, 3, 4, 5, 6, 8, 10)
FS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
P_MINS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
SAMPLE, EVERY = re.compile(r"\d+"), re.compile(r"\d+-\d{4,}")    # bench/fleurs.py's names: the sample's clips, and
                                                                 # every recording of the same sentences


class BenchError(Exception):
    pass


def wavs(paths: Iterable[str]) -> list[tuple[Path, str]]:
    """Each WAV with the name the tally keeps: relative to the folder it was found in, or its own name. A folder that
    holds both FLEURS's fixed sample and every recording (``fleurs.py fetch --every-recording``) gives the sample only,
    as every other language's does: the rest are the same sentences again."""
    out: list[tuple[Path, str]] = []
    for p in map(Path, paths):
        if p.is_dir():
            found = sorted(p.rglob("*.wav"))
            sampled = {f.parent for f in found if SAMPLE.fullmatch(f.stem)}
            again = {f for f in found if f.parent in sampled and EVERY.fullmatch(f.stem)}
            if again:
                print(f"{p}: left out {len(again)} recordings of sentences the sample has", file=sys.stderr)
            out += [(f, f.relative_to(p).as_posix()) for f in found if f not in again]
        elif p.is_file() and p.suffix.lower() == ".wav":
            out.append((p, p.name))
        else:
            raise BenchError(f"{p} is neither a folder nor a .wav file")
    if not out:
        raise BenchError("no .wav files found")
    names = [n for _, n in out]
    if len(set(names)) != len(names):
        raise BenchError("two files would have the same name in the tally: give their folders separately")
    return out


def windows(au: Any, lid: Callable, screen: Callable) -> list[list[Any]]:
    """screen()'s windows, with the full language distribution the screen itself throws away. screen() is called
    as it is, so its window choice can never drift from what a run does."""
    seen: list[dict[str, float]] = []

    def keep(a: Any, spans: Sequence[tuple[float, float]]) -> list[dict[str, float]]:
        probs = lid(a, spans)
        seen.extend(probs)
        return probs

    screen(au, keep)
    rows = []
    for p in seen:
        top = max(p, key=p.get)
        rows.append([top, round(float(p[top]), 3), round(float(p.get("th", 0.0)), 3)])
    return rows


def tally(out: Path, files: list[tuple[Path, str]], label: str, lid_model: str,
          audio: Callable[[str], Any] | None = None, lid: Callable | None = None,
          screen: Callable | None = None) -> dict[str, Any]:
    if label not in ("read", "unread"):
        raise BenchError("--label is read or unread")
    if audio is None or lid is None or screen is None:
        from audiointake.steps import thai
        audio, screen = thai.Audio, thai.screen
        lid = thai.LID(lid_model)
    data: dict[str, Any] = {"schema": SCHEMA, "label": label, "lid_model": Path(lid_model).name, "files": {}}
    for path, name in files:
        au = audio(os.fspath(path))
        data["files"][name] = {"seconds": round(float(au.dur), 1), "windows": windows(au, lid, screen)}
        print(f"{name}: {len(data['files'][name]['windows'])} windows", file=sys.stderr)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, out)
    return data


def load(paths: Iterable[str]) -> list[dict[str, Any]]:
    tallies = []
    for p in paths:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        if d.get("schema") != SCHEMA or d.get("label") not in ("read", "unread"):
            raise BenchError(f"{p} isn't a lid_screen tally")
        tallies.append(d)
    return tallies


def counted(wins: list[list[Any]], thai_like: Sequence[str]) -> list[list[Any]]:
    """The windows the rule counts: all of them, less those read as a THAI_LIKE language when the screen found Thai."""
    if any(w[2] >= SCREEN_TH for w in wins):
        return [w for w in wins if w[0] == "th" or w[0] not in thai_like]
    return list(wins)


def is_read(heard: str, read: Sequence[str] = LANGS) -> bool:
    """Whether audiointake reads the language Whisper heard; Whisper's codes for Norwegian aren't ours."""
    return WHISPER_LANG.get(heard, heard) in read


def warns(wins: list[list[Any]], k: int, f: float, p_min: float, thai_like: Sequence[str],
          read: Sequence[str] = LANGS) -> bool:
    c = counted(wins, thai_like)
    n = sum(1 for w in c if not is_read(w[0], read) and w[1] >= p_min)
    return bool(c) and n >= k and n / len(c) >= f


def rule(tallies: list[dict[str, Any]], thai_like: Sequence[str]) -> dict[str, Any]:
    files = [(t["label"], name, v["windows"]) for t in tallies for name, v in t["files"].items()]
    n_read = sum(1 for lab, _, _ in files if lab == "read")
    n_unread = len(files) - n_read
    grid = []
    for k, f, p in itertools.product(KS, FS, P_MINS):
        fa = sum(1 for lab, _, w in files if lab == "read" and warns(w, k, f, p, thai_like))
        hit = sum(1 for lab, _, w in files if lab == "unread" and warns(w, k, f, p, thai_like))
        grid.append({"k": k, "f": f, "p_min": p, "false_alarms": fa, "hits": hit})
    clean = [g for g in grid if g["false_alarms"] == 0]
    best = max(clean, key=lambda g: (g["hits"], -g["k"], -g["f"], -g["p_min"])) if clean else None
    per_lang: dict[str, list[int]] = {}
    for t in tallies:
        for name, v in t["files"].items():
            lang = name.split("/", 1)[0] if "/" in name else "(top level)"
            acc = per_lang.setdefault(f"{t['label']}:{lang}", [0, 0])
            acc[0] += sum(1 for w in v["windows"] if not is_read(w[0]))
            acc[1] += len(v["windows"])
    return {"read_files": n_read, "unread_files": n_unread, "best": best, "grid": grid,
            "per_language": {k: {"not_read_windows": a, "windows": b} for k, (a, b) in sorted(per_lang.items())}}


def report(r: dict[str, Any]) -> str:
    lines = [f"{r['read_files']} files in read languages, {r['unread_files']} in languages audiointake doesn't read"]
    b = r["best"]
    if b is None:
        lines.append("no cut-offs in the grid avoid every false alarm")
    else:
        lines.append(f"no false alarm and the most hits: K {b['k']}, F {b['f']}, P_MIN {b['p_min']}: "
                     f"{b['hits']} of {r['unread_files']} caught")
    lines.append("windows heard as a language that isn't read, per label and folder:")
    for k, v in r["per_language"].items():
        share = v["not_read_windows"] / v["windows"] if v["windows"] else 0.0
        lines.append(f"  {k}: {v['not_read_windows']} of {v['windows']} ({share:.0%})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lid_screen.py", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tally")
    t.add_argument("out")
    t.add_argument("--lid-model", required=True)
    t.add_argument("--label", required=True, choices=("read", "unread"))
    t.add_argument("paths", nargs="+")
    r = sub.add_parser("rule")
    r.add_argument("tallies", nargs="+")
    r.add_argument("--json")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "tally":
            tally(Path(a.out), wavs(a.paths), a.label, a.lid_model)
        else:
            from audiointake.steps.thai import THAI_LIKE
            res = rule(load(a.tallies), THAI_LIKE)
            print(report(res))
            if a.json:
                Path(a.json).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    except BenchError as e:
        print(f"lid_screen.py: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
