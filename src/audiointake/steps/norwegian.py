"""Norwegian: find the Norwegian turns in a recording and read them with Whisper large-v3.

Parakeet has no Norwegian. It writes it as if it were Swedish, and is often sure of it, so nothing in its own output
shows where the Norwegian is. This worker asks Whisper for each turn's language, decides which turns are Norwegian
and reads those; ``merge`` then puts what it read in the place of Parakeet's words. It runs as a child process::

    python -I -B -m audiointake.steps.norwegian run WAV ULTRA_JSON V3_JSON|"" OUT --model DIR --state asked|forced
        [--reread JSON] [--exclude JSON] [--rttm R] [--fluidaudio BIN --nemotron DIR]

WAV is 16 kHz mono; ULTRA_JSON and V3_JSON are the two Parakeet outputs as Parakeet wrote them, before any merging
(V3_JSON may be ""). ``--model`` is Whisper large-v3 (MLX), for the language check and the reading; it is loaded once.
``--state`` is ``asked`` when Norwegian was one of several languages asked for (a Swedish turn stays as it is) and
``forced`` when it was the only one (whatever isn't clearly English is Norwegian). ``--reread`` holds the words the
gap repair (``steps/holes.py``) added, as ``added()`` lists them. ``--exclude`` holds the stretches another step has
already written (the Thai turns), ``[[start, end], ...]``. ``--rttm`` gives the speaker turns; ``--fluidaudio`` (an
absolute path) and ``--nemotron`` (its model folder, both or neither) make them here when there are none. Without
either, or when the diarizer fails or finds nobody, the turns come from pauses in the sound.

1. Turns, as the Thai worker makes them (``thai.turns``: flattened, the same speaker's joined at under 0.3 s, at most
   15 s). The excluded stretches are cut out of them first.
2. Each turn of FLOOR seconds or more is checked. In this order, the first that holds decides it:

   =====================  =====================================================================================
   ``english-words``      English: both Parakeets heard the same clear English words, and Whisper finds English
                          the likeliest language that isn't Norwegian, at VETO or more. Four words when Whisper
                          says Norwegian, two when it doesn't (without a v3 output, Ultra has to be surer)
   ``norwegian``          Norwegian: P(no) + P(nn) is NUMBER or more
   ``english``            English: it's on top at SURE or more
   ``other-language``     another language (it stays): on top at SURE or more, in a turn of NO_FROM seconds or more.
                          In a shorter one Whisper misses Norwegian too often for its no to count
   ``english-reread``     English: as ``english-words``, by two words only the gap repair heard. v3 never heard
                          those, so they have to be surer, and they only settle a turn nothing else has decided
   =====================  =====================================================================================

   A turn that none decides, or that is too short to check, follows its neighbours, in this order:

   =====================  =====================================================================================
   ``english-ahead``      it stays: its own check puts English before Norwegian, and at least ENGLISH_SHARE of the
                          recording's decided turns are English
   ``neighbour``          Norwegian: the nearest decided turn before or after it is, within NEAR seconds
   ``undecided``          it stays: no Norwegian turn is near
   =====================  =====================================================================================

   With ``--state forced`` a turn is Norwegian unless ``english-words``, ``english``, ``english-reread`` or
   ``english-ahead`` holds; the ones only that makes Norwegian are marked ``forced``.
3. One speaker's Norwegian turns less than JOIN_TURN seconds apart are joined, up to MAX_CLIP seconds, and read as one
   clip, with up to MARGIN seconds of sound on each side but never any of a neighbouring turn or an excluded stretch.
4. A reading that repeats itself is read again in halves, and a half that still does at RETRY's temperatures, with a
   fixed seed, so two runs give the same text. If nothing helps, the turn is given up: Parakeet's words stay.
5. Whisper's made-up subtitle credits are dropped (``made_up``).

"No Norwegian here" is exit 0 with ``"norwegian": false``; every failure is a non-zero exit without an OUT. Stopped by
SIGTERM, SIGHUP or SIGINT, it stops the diarizer it started (``ensemble.run_program``). OUT::

    {"norwegian": true,             # false: no turn was written, and the transcript stays as it is
     "state": "asked",              # --state
     "model": "whisper-large-v3",   # the name for tags and sidecars, never the folder's
     "turns_from": "nemotron",      # or "energy": from pauses, so no turn has a speaker
     "turns": [{"start", "end", "spk", "text", "words": [{"text", "start", "end"}, ...]}, ...],
     "clips": [[start, end], ...],  # the sound that was read; Parakeet's words with their middle in here go
     "stats": {...}, "debug": {...}}

``turns`` holds what was written, in time order. ``words`` rejoin to ``text`` with single spaces and lie inside the
turn; it is ``[]`` when Whisper's own word times don't fit its text. ``clips`` leaves out what was given up, and
keeps what was heard but gave no text: Whisper found nothing to write there, and Parakeet has no Norwegian.
``stats``: ``turns``, ``seconds``, ``checked``, ``looped``, ``repaired`` and ``given_up`` as in
``contracts.NorwegianSummary``, and ``all_turns`` (the recording's), ``norwegian`` (the ones called Norwegian),
``clips`` (read), ``empty`` and ``made_up`` (clips that gave no text) and ``untimed`` (written without word times).
``debug`` is for measuring, never for a user's file::

    {"turns": [{"start", "end", "spk", "p": {no, nn, sv, da, en}, "top", "p_top", "other", "p_other",  # its check
                "kind": "no|en|sure|other|", "verdict": "no|en|stays", "why": <a name from the tables>}, ...],
     "clips": [{"start", "end", "spk", "clip": [start, end], "turns": [index, ...], "text", "ratio", "outcome":
                "written|empty|made_up|given_up", "loops": ["ratio"|"collapse", ...], "calls": [...]}, ...],
     "dropped": [{"surface", "start", "end", "conf"}, ...]}   # the words of Ultra and the gap repair that go

A turn too short to check has no ``p`` to ``p_other``; ``other`` is the likeliest language that isn't Norwegian;
``kind`` is what the check alone says, ``sure`` being English by Whisper alone and "" undecided. ``calls`` lists every
reading of a clip that repeated itself.

The numbers were set and judged on public recordings; measure them again when Whisper or Parakeet changes. A known
limit: a turn under FLOOR seconds can't be checked, so a short English answer between Norwegian turns comes out in
Norwegian. The mlx and numpy imports are inside the functions that use them, so the module imports on a machine
without a Metal device.
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import re
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from . import thai as T  # the sound, the language check, the turns and the English test are the Thai worker's
from .ensemble import finish, piece, run_program, words

MODEL = "whisper-large-v3"                     # the reader's name in tags and sidecars
STATES = ("asked", "forced")

# Which turns are Norwegian
FLOOR = 1.0          # seconds: a shorter turn has too little sound to check, and follows its neighbours
NO_FROM = 2.0        # seconds: from here on a sure check for another language counts against Norwegian
NUMBER = 0.5         # P(no) + P(nn) from which a turn is Norwegian; no other language can be ahead then
SURE = 0.8           # the probability at which English or another language on top decides a turn
VETO = 0.15          # P(en) from which clear English words may overrule the check
NEAR = 10.0          # seconds: how far away the Norwegian turn an undecided one follows may be
ENGLISH_SHARE = 0.1  # of the decided turns: from here on English is one of the recording's languages

# Reading them
JOIN_TURN = 1.0      # seconds: one speaker's Norwegian turns closer than this are read together
MAX_CLIP = 28.0      # seconds: joined turns at most; with both margins still inside Whisper's 30 s window
MARGIN = 0.4         # seconds of sound past a turn's edges, where Parakeet's words for the turn can lie
MAX_RATIO = 2.4      # Whisper's own limit: text that compresses better than this repeats itself
RETRY, SEED = (0.2, 0.4), 42                   # the temperatures a repeating half is read at again, and their seed
MAX_TOKENS = 440     # Whisper's default of 224 cuts a dense clip off; its window takes 448 with the start marks
SLIVER = 0.05        # seconds: what cutting out another step's stretch may leave of a turn (thai.py's own limit)
LANGS = ("no", "nn", "sv", "da", "en")         # the probabilities debug keeps of each check
# large-v3's cross-attention heads that follow the words, from openai's generation_config; the converted model has
# none set, and mlx_whisper then takes every head of the decoder's upper half.
HEADS = ((7, 0), (10, 17), (12, 18), (13, 12), (16, 1), (17, 14), (19, 11), (21, 4), (24, 1), (25, 6))

# What Whisper writes for sound it can't make out, learnt from subtitled video. Collected from its readings of public
# recordings: 103 of 188 English turns it was told to read as Norwegian came out as a credit, and 4 of 987 others.
CREDIT = re.compile(r"\W*(?i:norske tekster|teksting|tekstet|undertekst(?:er|ing|et)?) av"
                    r"(?: [A-ZÆØÅ][^\s!?]*){1,4}\W*")
# These two people do say. In the same readings all 18 that were a whole turn were made up, and neither Parakeet had
# heard any thanks there; where a guest really was thanked, inside a longer turn, Parakeet wrote "tack".
THANKS = re.compile(r"\W*takk for at (?:du|dere) (?:så på|var med)\W*", re.I)


class NoModel(Exception):
    """The Whisper folder isn't there or holds no weights. mlx_whisper would try to download it by its path."""


class Whisper(T.LID):
    """Whisper large-v3 for both jobs: the language check (as ``thai.LID``) and the reading. The model is
    mlx_whisper's own cached one, which ``transcribe`` finds again by its path: loaded any other way, the reading
    would put a second copy in memory."""

    def __init__(self, model_dir):
        import mlx.core as mx
        import numpy as np
        from mlx_whisper.tokenizer import get_tokenizer
        from mlx_whisper.transcribe import ModelHolder
        self.dir = os.fspath(model_dir)
        mx.set_cache_limit(1 << 30)     # as thai.LID: MLX keeps freed buffers, by default more than the GPU should hold
        self.m = ModelHolder.get_model(self.dir, mx.float16)
        if max(layer for layer, _ in HEADS) < self.m.dims.n_text_layer:
            self.m.set_alignment_heads(np.array(HEADS))
        self.tok = get_tokenizer(self.m.is_multilingual, num_languages=self.m.num_languages, language="no",
                                 task="transcribe")

    def read(self, clip, temperature: float) -> tuple[str, float]:
        """(text, the highest compression ratio of its windows)."""
        import mlx.core as mx
        import mlx_whisper
        if temperature:
            mx.random.seed(SEED)
        r = mlx_whisper.transcribe(clip, path_or_hf_repo=self.dir, language="no", temperature=temperature,
                                   sample_len=MAX_TOKENS, condition_on_previous_text=False, without_timestamps=True,
                                   verbose=None)
        return r["text"].strip(), max((float(s["compression_ratio"]) for s in r["segments"]), default=0.0)

    def times(self, clip, text: str) -> list[tuple[str, float, float]]:
        """Whisper's pieces of ``text`` with their times in the clip, from the model's attention. Called directly:
        with ``word_timestamps`` transcribe() reads the rest of a clip again after its last word, and on a short clip
        padded with silence that invites made-up text."""
        import mlx.core as mx
        from mlx_whisper.audio import HOP_LENGTH, N_FRAMES, log_mel_spectrogram, pad_or_trim
        from mlx_whisper.timing import find_alignment
        toks = self.tok.encode(" " + text)
        if len(toks) > MAX_TOKENS:
            return []
        mel = pad_or_trim(log_mel_spectrogram(clip, n_mels=self.m.dims.n_mels), N_FRAMES, axis=-2).astype(mx.float16)
        ws = find_alignment(self.m, self.tok, toks, mel, min(N_FRAMES, len(clip) // HOP_LENGTH))
        return [(w.word, float(w.start), float(w.end)) for w in ws]


# --- the turns ---------------------------------------------------------------------------

def turns(au, rttm_path, tmp, fluidaudio=None, nemotron=None, log=lambda line: None) -> tuple[list[list], str]:
    """``thai.turns``, and from pauses when the diarizer finds nobody or its output can't be used."""
    try:
        ts, src = T.turns(au, rttm_path, tmp, fluidaudio, nemotron)
    except (OSError, ValueError) as e:
        log(f"norwegian: no speaker turns ({type(e).__name__}), taking pauses")
        ts = []
    return (ts, src) if ts else T.turns(au, None, tmp)


def cut_out(ts: Iterable[Sequence], spans: Iterable[Sequence[float]]) -> list[list]:
    """The turns without ``spans``; a turn that one lies in becomes two."""
    out = [list(t) for t in ts]
    for a, b in spans:
        left = []
        for s, e, spk in out:
            if e <= a or b <= s:
                left.append([s, e, spk])
            else:
                left += [[x, y, spk] for x, y in ((s, a), (b, e)) if y - x > SLIVER]
        out = left
    return out


def checked(p: Mapping[str, float]) -> dict[str, Any]:
    """What is kept of a turn's language check. The rules read these rounded numbers, so whoever has OUT can go
    through them again."""
    top, other = max(p, key=p.get), max((k for k in p if k not in ("no", "nn")), key=p.get)
    return dict(p={k: round(float(p.get(k, 0.0)), 5) for k in LANGS}, top=top, p_top=round(float(p[top]), 5),
                other=other, p_other=round(float(p[other]), 5))


# --- which of them are Norwegian ----------------------------------------------------------

def kind(t: Mapping[str, Any], u: list[dict], v: list[dict] | None) -> tuple[str, str]:
    """``(kind, why)``: what the turn's own check says, by the first table above; ("", "") when it says nothing.
    ``u`` is Ultra's words with the gap repair's (marked ``again``), ``v`` is v3's or None."""
    secs = round(t["end"] - t["start"], 3)
    if "p" not in t or secs < FLOOR:
        return "", ""
    yes = round(t["p"]["no"] + t["p"]["nn"], 5) >= NUMBER
    near = t["other"] == "en" and t["p_other"] >= VETO
    mine = T.in_turn(u, t["start"], t["end"]) if near else []
    if near and T.english([w for w in mine if not w.get("again")],
                          T.in_turn(v, t["start"], t["end"]) if v is not None else None,
                          T.EN_WORDS if yes else T.EN_WORDS_MID):
        return "en", "english-words"
    if yes:
        return "no", "norwegian"
    if t["top"] == "en" and t["p_top"] >= SURE:
        return "sure", "english"
    if secs >= NO_FROM and t["top"] not in ("no", "nn") and t["p_top"] >= SURE:
        return "other", "other-language"
    if near and T.english([w for w in mine if w.get("again")], None, T.EN_WORDS_MID):
        return "en", "english-reread"
    return "", ""


def verdicts(ts: Sequence[Mapping[str, Any]], u: list[dict], v: list[dict] | None, state: str) -> list[dict[str, str]]:
    """For each turn ``{"kind", "verdict", "why"}``; the verdict is ``no``, ``en`` or ``stays``. An undecided turn
    follows its neighbours and never decides for another."""
    kinds = [kind(t, u, v) for t in ts]
    decided = [i for i, (k, _) in enumerate(kinds) if k]
    english = bool(decided) and sum(kinds[i][0] in ("en", "sure") for i in decided) >= ENGLISH_SHARE * len(decided)
    out = []
    for i, (t, (k, why)) in enumerate(zip(ts, kinds)):
        ahead = "p" in t and t["p"]["en"] > t["p"]["no"] + t["p"]["nn"]
        if k in ("en", "sure"):
            verdict = "en"
        elif k == "no":
            verdict = "no"
        elif not k and english and ahead:
            verdict, why = "stays", "english-ahead"
        elif state == "forced":
            verdict, why = "no", "forced"
        elif k:
            verdict = "stays"
        else:
            j = bisect.bisect_left(decided, i)
            near = [x for x in decided[max(0, j - 1):j + 1] if kinds[x][0] == "no"
                    and (t["start"] - ts[x]["end"] if x < i else ts[x]["start"] - t["end"]) <= NEAR]
            verdict, why = ("no", "neighbour") if near else ("stays", "undecided")
        out.append(dict(kind=k, verdict=verdict, why=why))
    return out


# --- reading them -------------------------------------------------------------------------

def clips(ts: Sequence[Mapping[str, Any]], says: Sequence[str], dur: float,
          walls: Sequence[Sequence[float]] = ()) -> list[dict[str, Any]]:
    """What is read together: ``start`` and ``end`` are the turns', ``clip`` the sound with its margins. ``walls`` are
    the excluded stretches. No turn is longer than ``thai.MAX_TURN``, so nothing has to be cut."""
    runs: list[dict[str, Any]] = []
    for i, (t, w) in enumerate(zip(ts, says)):
        if w != "no":
            continue
        r = runs[-1] if runs else None
        if r and r["turns"][-1] == i - 1 and r["spk"] == t["spk"] and t["start"] - r["end"] < JOIN_TURN \
                and t["end"] - r["start"] <= MAX_CLIP and not any(a < t["start"] and r["end"] < b for a, b in walls):
            r["end"] = t["end"]
            r["turns"].append(i)
        else:
            runs.append(dict(start=t["start"], end=t["end"], spk=t["spk"], turns=[i]))
    for r in runs:
        s, e, first, last = r["start"], r["end"], r["turns"][0], r["turns"][-1]
        lo = max(s - MARGIN, *(t["end"] for t in ts[:first][-1:]), *(b for a, b in walls if a < s), 0.0)
        hi = min(e + MARGIN, *(t["start"] for t in ts[last + 1:last + 2]), *(a for a, b in walls if b > e), dur)
        r["clip"] = [round(min(lo, s), 4), round(max(hi, e), 4)]
    return runs


def loops(text: str, ratio: float) -> list[str]:
    """Why a text counts as repeating itself; [] when it doesn't."""
    return ["ratio"] * (ratio > MAX_RATIO) + ["collapse"] * (T.collapse(text) != text.strip())


def read_clip(whisper, au, s: float, e: float) -> dict[str, Any]:
    """Read ``s``-``e``. ``parts`` is ``[(start, end, text), ...]``: one, or two when it had to be read in halves; it
    is None when nothing stopped the repeating. The halves meet at the quietest moment of the clip's middle half."""
    import numpy as np
    calls: list[dict[str, Any]] = []

    def call(a: float, b: float, temperature: float) -> tuple[str, bool]:
        text, ratio = whisper.read(au.clip(a, b), temperature)
        calls.append(dict(start=round(a, 2), end=round(b, 2), temperature=temperature, text=text,
                          ratio=round(ratio, 3), loops=loops(text, ratio)))
        return text, bool(calls[-1]["loops"])

    def half(a: float, b: float) -> tuple[float, float, str] | None:
        for temperature in (0.0, *RETRY):
            text, bad = call(a, b, temperature)
            if not bad:
                return a, b, text
        return None

    text, looped = call(s, e, 0.0)
    parts: list | None = [(s, e, text)]
    if looped:
        parts = None
        lo, hi = round((s + (e - s) / 4) * 50), min(round((e - (e - s) / 4) * 50), len(au.db))
        mid = (lo + int(np.argmin(au.db[lo:hi]))) / 50 if hi > lo else s
        if s < mid < e:                                                  # else there are no two halves to read
            one = half(s, mid)
            two = half(mid, e) if one else None                          # one half is no use: both or neither
            parts = [one, two] if one and two else None
    return dict(parts=parts, ratio=calls[0]["ratio"], loops=calls[0]["loops"], calls=calls if looped else [])


def timed(whisper, au, parts: Sequence[tuple[float, float, str]], start: float, end: float) -> list[dict[str, Any]]:
    """The words of a reading, each with its times held inside the turn ``start``-``end``, so a word in the margin
    keeps the turn's speaker. [] when the pieces don't join up to exactly the text."""
    out: list[dict[str, Any]] = []
    held = lambda t: round(min(max(t, start), end), 3)
    for a, b, text in parts:
        if not text:
            continue
        for n, (p, s, e) in enumerate(whisper.times(au.clip(a, b), text)):
            if n and not p.startswith(" "):                              # a comma, or the rest of a hyphenated word
                out[-1].update(text=out[-1]["text"] + p, end=max(out[-1]["end"], held(a + e)))
            else:
                out.append(dict(text=p, start=held(a + s), end=held(a + e)))
    out = [dict(w, text=t) for w in out if (t := w["text"].strip())]
    return out if [w["text"] for w in out] == " ".join(t for _, _, t in parts).split() else []


def made_up(text: str, heard: Iterable[Mapping[str, Any]]) -> bool:
    """The whole text is one of Whisper's subtitle endings. ``heard`` is what the Parakeets wrote there: a thanks for
    watching or for joining in is real when one of them heard thanks too."""
    if CREDIT.fullmatch(text):
        return True
    return bool(THANKS.fullmatch(text)) and not any(
        w["norm"] == "tak" or w["norm"].startswith(("tack", "takk", "thank")) for w in heard)


def inside(m: float, spans: Iterable[Sequence[float]]) -> bool:
    return any(a <= m < b for a, b in spans)


def _load(path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run(wav, ultra, v3, out, *, model, state, reread=None, exclude=None, rttm_path=None, fluidaudio=None,
        nemotron=None, log=None):
    if state not in STATES:
        raise ValueError(f"state must be one of {STATES}, not {state!r}")
    if not any(os.path.exists(os.path.join(model, n)) for n in ("weights.safetensors", "weights.npz")):
        raise NoModel(f"norwegian: no Whisper model in {os.path.basename(os.path.normpath(model))!r} (--model)")
    log = log or (lambda line: print(line, file=sys.stderr))
    t0 = time.time()
    U = words(_load(ultra)) + [dict(w, again=True) for w in (_load(reread) if reread else [])]
    U.sort(key=lambda w: (w["start"], w["end"]))
    V = words(_load(v3)) if v3 and os.path.exists(v3) else None
    walls = sorted((float(a), float(b)) for a, b in (_load(exclude) if exclude else []) if b > a)
    au = T.Audio(wav); au.wav = os.path.abspath(wav)
    with tempfile.TemporaryDirectory(prefix="norwegian.") as tmp:
        spoken, src = turns(au, rttm_path, tmp, fluidaudio, nemotron, log)
    spoken = cut_out(spoken, walls)
    whisper = Whisper(model) if spoken else None
    asked = [i for i, (s, e, _) in enumerate(spoken) if round(e - s, 3) >= FLOOR]
    probs = dict(zip(asked, whisper(au, [tuple(spoken[i][:2]) for i in asked]))) if asked else {}
    ts = [dict(start=round(float(s), 4), end=round(float(e), 4), spk=spk, **(checked(probs[i]) if i in probs else {}))
          for i, (s, e, spk) in enumerate(spoken)]
    says = verdicts(ts, U, V, state)

    st = dict(turns=0, seconds=0.0, checked=len(asked), looped=0, repaired=0, given_up=0, all_turns=len(ts),
              norwegian=sum(x["verdict"] == "no" for x in says), clips=0, empty=0, made_up=0, untimed=0)
    written, read = [], []
    for c in clips(ts, [x["verdict"] for x in says], au.dur, walls):
        r = read_clip(whisper, au, *c["clip"])
        parts = r.pop("parts")
        text = " ".join(" ".join(t for _, _, t in parts or ()).split())
        st["clips"] += 1
        st["looped"] += bool(r["loops"])
        if parts is None:
            outcome = "given_up"
        elif not any(ch.isalnum() for ch in text):
            outcome = "empty"
        elif made_up(text, T.in_turn(U + (V or []), *c["clip"])):
            outcome = "made_up"
        else:
            outcome = "written"
            ws = timed(whisper, au, parts, c["start"], c["end"])
            st["untimed"] += not ws
            written.append(dict(start=c["start"], end=c["end"], spk=c["spk"], text=text, words=ws))
        if outcome != "written":
            st[outcome] += 1
        read.append(dict(c, text=text, outcome=outcome, **r))
    st["repaired"] = st["looped"] - st["given_up"]
    st["turns"] = len(written)
    st["seconds"] = round(sum(t["end"] - t["start"] for t in written), 3)
    heard = [c["clip"] for c in read if c["outcome"] != "given_up"]
    gone = [{k: w[k] for k in ("surface", "start", "end", "conf")} for w in U
            if written and inside((w["start"] + w["end"]) / 2, heard)]
    doc = dict(norwegian=bool(written), state=state, model=MODEL, turns_from=src, turns=written, clips=heard, stats=st,
               debug=dict(turns=[dict(t, **x) for t, x in zip(ts, says)], clips=read, dropped=gone))
    part = f"{os.fspath(out)}.part"                                      # a stopped run leaves no half-written OUT
    with open(part, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False)
    os.replace(part, out)
    log(f"norwegian: {len(written) or 'no'} turns written ({st['seconds'] / 60:.1f} min), {st['norwegian']} of "
        f"{len(ts)} {src} turns Norwegian; " + " ".join(f"{k}={st[k]}" for k in (
            "checked", "clips", "looped", "repaired", "given_up", "empty", "made_up", "untimed"))
        + f"; {MODEL}, {state}, {time.time() - t0:.0f}s")


# --- what the pipeline does with it: no model, no files ------------------------------------

def added(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The words ``after`` has and ``before`` hasn't, in ``ensemble.words``' shape: for ``--reread``, from the
    transcript before and after ``holes.put``. In the transcript itself nothing tells them from the words v3 filled
    in, and the rules treat the two differently."""
    mark = lambda w: (w["surface"], w["start"], w["end"])
    had, new = Counter(map(mark, words(before))), []
    for w in words(after):
        if had[mark(w)]:
            had[mark(w)] -= 1
        else:
            new.append({k: w[k] for k in ("surface", "norm", "start", "end", "conf")})
    return new


def merge(doc: Mapping[str, Any], result: Mapping[str, Any]) -> tuple[Mapping[str, Any], int]:
    """``(the transcript with the Norwegian turns in it, the words that went for them)``; the same object when no turn
    was written. ``doc`` is the ensemble's (parakeet-mlx's shape), ``result`` this worker's OUT.

    A word goes when its middle lies in one of ``clips``, however sure Parakeet was: beside Norwegian a confident word
    is Norwegian heard as Swedish. Every other word stays. A sentence with a hole in it, or with Norwegian between two
    of its words, is split there. A sentence without word times goes only when all of it lies in a clip, and one that
    has a ``lang`` belongs to another language's step and isn't touched. Each turn becomes one sentence: lang ``nb``,
    a token a word where there are word times, and ``spk``, the diarizer's label, when the turns have speakers."""
    if not result["turns"]:
        return doc, 0
    spans = [(float(a), float(b)) for a, b in result["clips"]]
    sents, gone = [], 0
    for s in doc["sentences"]:
        toks = s.get("tokens") or []
        if s.get("lang"):
            sents.append(dict(s))
            continue
        if not toks:
            if any(a <= s["start"] and s["end"] <= b for a, b in spans):
                gone += len(s["text"].split())
            else:
                sents.append(dict(s))
            continue
        ws: list[list[dict]] = []
        for t in toks:
            if ws and not t["text"].startswith(" "):
                ws[-1].append(t)
            else:
                ws.append([t])
        runs: list[list[dict]] = [[]]
        before = None                                                    # the middle of the last word that stays
        for w in ws:
            m = (w[0]["start"] + w[-1]["end"]) / 2
            if inside(m, spans):
                gone += any(ch.isalnum() for t in w for ch in t["text"])
                continue
            if before is not None and any(before < a and b <= m for a, b in spans):
                runs.append([])
            runs[-1] += w
            before = m
        if len(runs) == 1 and len(runs[0]) == len(toks):
            sents.append(dict(s))
            continue
        more = {k: x for k, x in s.items() if k not in ("start", "end", "text", "tokens", "duration")}
        cut = [piece(r, **more) for r in runs if r]
        sents += [x for x in cut if any(ch.isalnum() for ch in x["text"])]       # not a full stop left by itself
    left, out = [], []
    for t in sorted(result["turns"], key=lambda t: t["start"]):
        x = dict(start=t["start"], end=t["end"], text=" " + t["text"], lang="nb")
        if t["words"]:
            x["tokens"] = [dict(w, text=" " + w["text"]) for w in t["words"]]
        if result["turns_from"] != "energy":
            x["spk"] = t["spk"]
        left.append(x)
    for s in sents:                                                      # the order of what stays is the ensemble's
        while left and left[0]["start"] < s["start"]:
            out.append(left.pop(0))
        out.append(s)
    return {**doc, **finish(out + left, keep_order=True)}, gone


# --- the command line -----------------------------------------------------------------------

def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -I -B -m audiointake.steps.norwegian",
                                 description="Find and transcribe the Norwegian turns in a recording.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("wav"); r.add_argument("ultra"); r.add_argument("v3"); r.add_argument("out")
    r.add_argument("--model", required=True)
    r.add_argument("--state", required=True, choices=STATES)
    r.add_argument("--reread"); r.add_argument("--exclude")
    r.add_argument("--rttm")
    r.add_argument("--fluidaudio"); r.add_argument("--nemotron")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _parser()
    o = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if bool(o.fluidaudio) != bool(o.nemotron):
        ap.error("--fluidaudio and --nemotron go together")
    if o.fluidaudio and not os.path.isabs(o.fluidaudio):
        ap.error("--fluidaudio must be an absolute path")

    def body() -> int:
        try:
            run(o.wav, o.ultra, o.v3, o.out, model=o.model, state=o.state, reread=o.reread, exclude=o.exclude,
                rttm_path=o.rttm, fluidaudio=o.fluidaudio, nemotron=o.nemotron)
        except NoModel as e:
            print(str(e), file=sys.stderr)
            return 1
        return 0
    return run_program(body)


if __name__ == "__main__":
    sys.exit(main())
