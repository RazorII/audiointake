"""Read again what Parakeet left out: the parts of a speaker's turn that came out without a single word.

Parakeet reads a recording in chunks of two minutes, and where the language changes inside one it can leave whole
turns out, in both of its models: nothing in the transcript shows it. The same turn read on its own comes out fine.
So once the transcript and the speaker turns are both there, ``find`` lists every hole (a stretch of LEAST seconds or
more inside a turn with no word in it), this module runs as a child that has Parakeet Ultra read each hole by itself,
and ``put`` adds what it heard.

Nothing already in the transcript changes: ``put`` only adds sentences (``fill`` true, as gap fill marks its own),
splitting a sentence that spans a hole at the hole. A hole never crosses a turn's edge, so two speakers' languages
never share a clip. A word the transcript already has right beside the hole isn't written again.

A language Parakeet doesn't know has to stay a hole. Parakeet does write words for one (Thai, mostly as
pseudo-English), but isn't sure of them: a reading goes in only at a mean word confidence of SURE or more. Set on
2026-12-23 with public recordings: at 0.87, words were made up in 5 of 150 Thai clips (108 without a limit), while 217
of 267 English turns that had come out empty got their words.

Shorter stretches hold speech too, but Parakeet reads them badly. In four AMI meetings, 18 of the 35 words it wrote
for stretches of 1 to 1.5 seconds were really said. On the practice recordings, stretches of 2 seconds or more held
94 % of the words that could be won back, hence LEAST. Both numbers belong to the pinned models: measure them again
when a speech model or the diarizer changes.

As the pipeline runs it, after diarization::

    python -I -B -X utf8 -m audiointake.steps.holes WAV --model DIR --holes HOLES.json --out OUT.json

``WAV`` is 16 kHz mono; ``HOLES.json`` is ``find``'s list as ``[[start, end], ...]``; ``OUT.json`` gets one entry per
hole, ``{"start", "end", "tokens": [{"text", "start", "end", "confidence"}, ...]}`` with times on the recording's own
clock. The mlx and numpy imports are inside the functions, so the module imports without a Metal device.
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import sys
import time
import wave
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .ensemble import finish, norm, piece, run_program, words

LEAST = 2.0          # seconds: from a shorter stretch, what Parakeet writes is wrong too often
SURE = 0.87          # the mean confidence of a reading's words, at least
MARGIN = 0.1         # seconds of sound before and after a hole that Parakeet hears too
LONGEST = 60.0       # seconds: a longer hole is read in parts (half of Parakeet's own chunk, so never more memory)
LOOSE = 1.0          # seconds: how far Whisper's sentence times can be off, so a hole beside one starts that much later
NEAR = 0.3           # seconds between two times for one and the same word, at most
RATE = 16000


# --- finding the holes -------------------------------------------------------------------

def _covered(doc: Mapping[str, Any]) -> list[tuple[float, float]]:
    """Where the transcript has text: each word, or, where a sentence has no word times (Whisper, Thai), the whole
    sentence and LOOSE seconds on either side."""
    timed = [s for s in doc["sentences"] if s.get("tokens")]
    out = [(w["start"], w["end"]) for w in words({"sentences": timed})]
    out += [(float(s["start"]) - LOOSE, float(s["end"]) + LOOSE) for s in doc["sentences"]
            if not s.get("tokens") and str(s.get("text") or "").strip()]
    return sorted(out)


def _free(a: float, b: float, taken: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """The parts of ``a``-``b`` of LEAST seconds or more that no ``taken`` stretch (sorted by start) touches."""
    out, at = [], a
    for s, e in taken:
        if e <= at:
            continue
        if s >= b:
            break
        if s - at >= LEAST:
            out.append((at, s))
        at = max(at, e)
    if b - at >= LEAST:
        out.append((at, b))
    return out


def find(doc: Mapping[str, Any], turns: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    """The holes in time order. Where two speakers' holes overlap, the longer one is taken whole and the other
    keeps what's left of it, so no moment is read twice."""
    text = _covered(doc)
    holes: list[tuple[float, float]] = []
    for a, b in sorted((h for t in turns for h in _free(t[0], t[1], text)), key=lambda h: (h[0] - h[1], h[0])):
        holes += _free(a, b, sorted(holes))
    return sorted((round(a, 3), round(b, 3)) for a, b in holes)


# --- putting the readings in -------------------------------------------------------------

def heard(reading: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The reading's words (``ensemble.words``' shape, each with its own ``tokens``), if they're sure enough; else
    none. A word counts when its middle is in the hole: the margin can bring in a neighbour the transcript has."""
    a, b = float(reading["start"]), float(reading["end"])
    toks = reading["tokens"]
    ws = [w for w in words({"sentences": [{"tokens": toks}]})
          if a <= (w["start"] + w["end"]) / 2 < b and "<unk>" not in w["surface"]]
    if not ws or not sum(w["conf"] for w in ws) / len(ws) >= SURE:          # "not >=": a NaN isn't sure either
        return []
    at = lambda t: min(max(t, a), b)
    return [dict(w, tokens=[dict(toks[i], start=at(toks[i]["start"]), end=at(toks[i]["end"]), fill=True)
                            for i in w["toks"]]) for w in ws]


def _beside(doc: Mapping[str, Any]) -> list[tuple[float, float, list[str], bool]]:
    """What a reading may repeat: ``(start, end, words, timed)`` for each word, and for each sentence without word
    times, by start."""
    out = [(w["start"], w["end"], [w["norm"]], True)
           for w in words({"sentences": [s for s in doc["sentences"] if s.get("tokens")]})]
    out += [(float(s["start"]), float(s["end"]), [n for n in map(norm, str(s["text"]).split()) if n], False)
            for s in doc["sentences"] if not s.get("tokens") and str(s.get("text") or "").strip()]
    return sorted(out, key=lambda x: x[0])


def _new(ws: list[dict[str, Any]], before: Any, after: Any) -> list[dict[str, Any]]:
    """The reading without what its neighbours already say: the same word timed a little differently, or, beside a
    sentence without word times, its last (or first) words again."""
    if before is not None and ws:
        _, end, said, timed = before
        if ws[0]["start"] - end <= (NEAR if timed else 2 * LOOSE):
            ks = [k for k in range(1, len(ws) + 1) if said[-k:] == [w["norm"] for w in ws[:k]]]
            ws = ws[max(ks, default=0):]
    if after is not None and ws:
        start, _, said, timed = after
        if start - ws[-1]["end"] <= (NEAR if timed else 2 * LOOSE):
            ks = [k for k in range(1, len(ws) + 1) if said[:k] == [w["norm"] for w in ws[-k:]]]
            ws = ws[:len(ws) - max(ks, default=0)]
    return ws


def put(doc: Mapping[str, Any], readings: Iterable[Mapping[str, Any]]) -> tuple[Mapping[str, Any], int, int]:
    """``(the transcript with the readings in it, holes filled, words added)``; the same object when nothing was."""
    there = _beside(doc)
    starts = [x[0] for x in there]
    left: list[tuple[float, dict[str, Any]]] = []                           # (the hole's start, its sentence)
    last, added = None, 0
    for r in sorted(readings, key=lambda r: float(r["start"])):
        i = bisect.bisect_left(starts, float(r["end"]) - 1e-6)              # the first word after the hole
        before = max((x for x in (there[i - 1] if i else None, last) if x), key=lambda x: x[1], default=None)
        ws = _new(heard(r), before, there[i] if i < len(there) else None)
        if ws:
            left.append((float(r["start"]), piece([t for w in ws for t in w["tokens"]], fill=True)))
            last = (ws[-1]["start"], ws[-1]["end"], [ws[-1]["norm"]], True)
            added += len(ws)
    if not left:
        return doc, 0, 0
    filled, out = len(left), []
    for s in doc["sentences"]:
        while left and left[0][0] < s["start"]:
            out.append(left.pop(0)[1])
        toks, cut = s.get("tokens") or [], 0
        keep = {k: v for k, v in s.items() if k in ("fill", "lang", "source")}
        for w in words({"sentences": [s]}):
            while left and left[0][0] < w["start"]:
                if w["toks"][0] > cut:
                    out.append(piece(toks[cut:w["toks"][0]], **keep))
                    cut = w["toks"][0]
                out.append(left.pop(0)[1])
        out.append(piece(toks[cut:], **keep) if cut else dict(s))
    return finish(out + [x for _, x in left], keep_order=True), filled, added


# --- reading them (the child) ------------------------------------------------------------

def parts(sound: Any, a: float, b: float) -> list[tuple[float, float]]:
    """``a``-``b`` in stretches of at most LONGEST seconds, each cut at the quietest moment of its last ten.
    ``sound(a, b)`` gives the samples between two times."""
    out = []
    while b - a > LONGEST:
        seg = sound(a + LONGEST - 10, a + LONGEST)
        n = len(seg) // 3200                                            # 0.2 s each
        cut = a + LONGEST - 10 + (int((seg[:n * 3200].reshape(n, 3200) ** 2).mean(1).argmin()) + 0.5) * 0.2
        out.append((a, cut))
        a = cut
    return [*out, (a, b)]


def read(wav: str, model: str, holes: Sequence[Sequence[float]]) -> list[dict[str, Any]]:
    import mlx.core as mx
    import numpy as np
    import parakeet_mlx.audio as audio
    from parakeet_mlx import from_pretrained

    from . import parakeet_guard
    parakeet_guard.guard(audio)
    out = []
    with wave.open(wav, "rb") as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("the wav must be 16 kHz mono, 16 bit")
        total = f.getnframes()

        def sound(a: float, b: float) -> Any:                           # only this stretch, never the whole recording
            i, j = (min(max(0, int(t * RATE)), total) for t in (a, b))
            f.setpos(i)
            return np.frombuffer(f.readframes(j - i), dtype="<i2").astype(np.float32) / 32768

        m = from_pretrained(model)
        for a, b in ((float(a), float(b)) for a, b in holes):
            toks = []
            end = min(b, total / RATE)                                  # a turn can run past the recording's end
            for s, e in parts(sound, a, end) if end - a >= LEAST / 2 else []:
                t0 = max(0.0, s - MARGIN)
                r = m.generate(audio.get_logmel(mx.array(sound(t0, e + MARGIN)), m.preprocessor_config))[0]
                mine = [{"text": t.text, "start": round(t0 + t.start, 3), "end": round(t0 + t.end, 3),
                         "confidence": float(t.confidence)} for u in r.sentences for t in u.tokens]
                for w in words({"sentences": [{"tokens": mine}]}):      # at a cut, each side keeps its own words
                    mid = (w["start"] + w["end"]) / 2
                    if (s == a or mid >= s) and (e == end or mid < e):
                        toks += [mine[i] for i in w["toks"]]
                mx.clear_cache()
            out.append({"start": a, "end": b, "tokens": toks})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -I -B -X utf8 -m audiointake.steps.holes",
                                 description="Read the parts of a recording that came out without a word.")
    ap.add_argument("wav")
    ap.add_argument("--model", required=True)
    ap.add_argument("--holes", required=True)
    ap.add_argument("--out", required=True)
    o = ap.parse_args(sys.argv[1:] if argv is None else argv)

    def body() -> int:
        t0 = time.monotonic()
        with open(o.holes, encoding="utf-8") as f:
            holes = json.load(f)
        got = read(o.wav, o.model, holes)
        with open(o.out + ".part", "w", encoding="utf-8") as f:
            json.dump(got, f, ensure_ascii=False)
        os.replace(o.out + ".part", o.out)
        print(f"holes: read {len(got)} ({sum(b - a for a, b in holes):.0f} s) in {time.monotonic() - t0:.0f} s",
              file=sys.stderr)
        return 0
    return run_program(body)


if __name__ == "__main__":
    sys.exit(main())
