"""Fake tool interpreter for the workers. The speaker worker: ``-I -B -m audiointake.steps.speaker_id match WAV RTTM --out OUT
--voices DIR --model ONNX`` (``-B`` is required: under ``-I`` only it keeps bytecode out of the source tree).

Writes the speaker file in the engine's shape: ``labels`` for every RTTM label (named as the description's
``match`` says, when that name has a voiceprint in DIR), and ``enrolled`` with every voiceprint's name, heard or
not (the roster that must never reach a transcript or a record). Prints the names to stdout, as the real worker
does. ``fail.match``: ``exit``, ``partial`` (a file, then exit 1), ``garbage`` (not JSON, exit 0), ``nofile``.

And ``-I -B -X utf8 -m audiointake.steps.holes WAV --model DIR --holes LIST --out OUT``: every hole gets the
description's ``holes`` (``{"words": [...], "conf": 0.95}``; without it nothing is heard), its words spread evenly
over the hole. ``fail.holes``: as ``fail.match``, and ``notext`` (tokens without text, exit 0).

And ``-I -B -X utf8 -m audiointake.steps.norwegian run WAV ULTRA V3 OUT --model DIR --state S ...``: the
description's ``norwegian`` is what is Norwegian in the recording: ``turns`` (``[[start, end, "words"], ...]``),
``forced`` (more of them, written only with ``--state forced``) and any of the worker's ``stats``. Without it nothing
is found. OUT has the worker's shape, and its ``debug`` holds what the worker was given: ``args``, and what
``--reread`` and ``--exclude`` listed. ``fail.norwegian``: as ``fail.match``, and ``hang``.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from fakes import STDOUT_MARK, read_desc


def _labels(rttm: Path) -> list[str]:
    out = set()
    for line in rttm.read_text(encoding="utf-8").splitlines():
        x = line.split()
        if len(x) >= 10 and x[0] == "SPEAKER":
            out.add(x[-3])
    return sorted(out)


def _names(folder: Path) -> list[str]:
    names = []
    for p in sorted(folder.glob("*.json")):
        if p.name.startswith("."):
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if isinstance(d, dict) and "name" in d:
            names.append(d["name"])
    return sorted(names)


def holes(args: list[str]) -> int:
    d = read_desc(args[0]) or {}
    how = (d.get("fail") or {}).get("holes")
    out = Path(args[args.index("--out") + 1])
    if "--model" not in args:
        return 2
    if how == "nofile":
        return 0
    if how == "garbage":
        out.write_text("not json", encoding="utf-8")
        return 0
    say = d.get("holes") or {}
    got = []
    for a, b in json.loads(Path(args[args.index("--holes") + 1]).read_text(encoding="utf-8")):
        ws = say.get("words") or []
        step = (b - a) / max(1, len(ws))
        got.append({"start": a, "end": b, "tokens": [
            {"text": " " + w, "start": a + i * step, "end": a + (i + 0.9) * step, "confidence": say.get("conf", 0.95)}
            for i, w in enumerate(ws)]})
    if how == "notext":                              # a shape no version writes today
        got = [{**g, "tokens": [{**t, "text": None} for t in g["tokens"]]} for g in got]
    if how != "exit":
        out.write_text(json.dumps(got), encoding="utf-8")
    print(f"{STDOUT_MARK} {say.get('words')}")
    print("fake holes: done", file=sys.stderr)
    return 1 if how in ("exit", "partial") else 0


def _speaker(rttm: str | None, start: float, end: float) -> str | None:
    best, most = None, 0.0
    for line in Path(rttm).read_text(encoding="utf-8").splitlines() if rttm else ():
        x = line.split()
        a, b = float(x[-7]), float(x[-7]) + float(x[-6])
        if min(b, end) - max(a, start) > most:
            best, most = x[-3], min(b, end) - max(a, start)
    return best


def norwegian(args: list[str]) -> int:
    wav, ultra, v3, out = args[1:5]
    more = dict(zip(args[5::2], args[6::2]))
    d = read_desc(wav) or {}
    how = (d.get("fail") or {}).get("norwegian")
    if args[0] != "run" or not {"--model", "--state"} <= set(more) or ("--fluidaudio" in more) != ("--nemotron" in more):
        print("fake norwegian: usage", file=sys.stderr)
        return 2
    for p in filter(None, (ultra, v3)):                  # both are what the recogniser wrote, before any merging
        assert json.loads(Path(p).read_text(encoding="utf-8"))["sentences"], p
    if how == "hang":
        time.sleep(120)
    if how == "exit":
        print("fake norwegian: failed", file=sys.stderr)
        return 1
    if how == "nofile":
        return 0
    if how == "garbage":
        Path(out).write_text("not json", encoding="utf-8")
        return 0
    say = d.get("norwegian") or {}
    heard = [*(say.get("turns") or []), *((say.get("forced") or []) if more["--state"] == "forced" else [])]
    turns = []
    for a, b, text in sorted(heard):
        ws = text.split()
        step = (b - a) / max(1, len(ws))
        spk = _speaker(more.get("--rttm"), a, b) or ("speaker_0" if "--fluidaudio" in more else None)
        turns.append({"start": a, "end": b, "spk": spk, "text": text, "words": [
            {"text": w, "start": round(a + i * step, 3), "end": round(a + (i + 0.9) * step, 3)} for i, w in enumerate(ws)]})
    stats = {"turns": len(turns), "seconds": sum(t["end"] - t["start"] for t in turns), "checked": 5, "looped": 0,
             "repaired": 0, "given_up": 0, "all_turns": 7, "norwegian": len(turns), "clips": len(turns), "empty": 0,
             "made_up": 0, "untimed": 0}
    stats["unread"] = 0.0
    stats.update({k: v for k, v in say.items() if k in stats and k != "turns"})
    read = [{"start": t["start"], "end": t["end"], "outcome": "written"} for t in turns]
    for a, b, outcome in say.get("lost") or []:          # clips that gave no text
        read.append({"start": a, "end": b, "outcome": outcome})
        stats[outcome] += 1
        stats["unread"] += b - a if b - a >= 3.0 else 0.0           # as the worker counts: no short ones
        stats["norwegian"] += 1
    listed = {k: json.loads(Path(more[f"--{k}"]).read_text(encoding="utf-8")) for k in ("reread", "exclude")
              if f"--{k}" in more}
    obj = {"norwegian": bool(turns), "state": more["--state"], "model": "whisper-large-v3",
           "turns_from": "nemotron" if "--rttm" in more or "--fluidaudio" in more else "energy", "turns": turns,
           "clips": [[t["start"], t["end"]] for t in turns], "stats": stats, "debug": {"args": args, "clips": read, **listed}}
    print(f"{STDOUT_MARK} {[t['text'] for t in turns]}")
    print(f"norwegian: {len(turns)} turns", file=sys.stderr)
    data = json.dumps(obj, ensure_ascii=False)
    Path(out).write_text(data[: len(data) // 2] if how == "partial" else data, encoding="utf-8")
    return 1 if how == "partial" else 0


def main(argv: list[str]) -> int:
    if argv[:2] != ["-I", "-B"]:
        print(f"fake python: started without -I -B: {argv[:2]}", file=sys.stderr)
        return 2
    args = argv[2:]
    if args[:4] == ["-X", "utf8", "-m", "audiointake.steps.holes"]:
        return holes(args[4:])
    if args[:4] == ["-X", "utf8", "-m", "audiointake.steps.norwegian"]:
        return norwegian(args[4:])
    if args[:2] != ["-m", "audiointake.steps.speaker_id"] or args[2] != "match":
        print(f"fake python: unexpected {args[:3]}", file=sys.stderr)
        return 2
    wav, rttm = Path(args[3]), Path(args[4])
    out = Path(args[args.index("--out") + 1])
    folder = Path(args[args.index("--voices") + 1])
    if "--model" not in args:
        return 2
    d = read_desc(wav) or {}
    how = (d.get("fail") or {}).get("match")
    if how == "exit":
        print("fake speaker ID: failed", file=sys.stderr)
        return 1
    if how == "nofile":
        return 0
    if how == "garbage":
        out.write_text("not json", encoding="utf-8")
        return 0
    enrolled = _names(folder)
    want = d.get("match") or {}
    labels = {}
    for i, lab in enumerate(_labels(rttm)):
        name = want.get(lab) if want.get(lab) in enrolled else None
        labels[lab] = {"name": name, "score": 0.71 if name else 0.21, "best_guess": enrolled[0] if enrolled else None,
                       "runner_up": [enrolled[-1], 0.12] if enrolled else None, "speech_s": 12.5 + i,
                       "why": "named" if name else "below threshold"}
        print(f"{STDOUT_MARK}\t{lab}\t{name or '-'}")
    obj = {"engine": "sherpa-onnx campplus-zh_en-advanced aa3cfc16", "threshold": 0.58, "margin": 0.08,
           "min_speech_s": 8.0, "enrolled": enrolled, "labels": labels}
    out.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    if how == "partial":
        return 1
    return 0
