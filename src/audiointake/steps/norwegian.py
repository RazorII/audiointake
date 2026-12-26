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
   fixed seed, so two runs give the same text. A half that never stops keeps what is left without the runaway repeat
   (``settled``); a few copies are speech ("ja, ja, ja") and stay. A half can also be a credit (6).
5. Whisper sometimes stops before the speech does, or skips some. HOLE seconds of voice without a word, inside a turn
   or at its ends, are read once more by themselves, and the words go in where they belong. REST seconds that still
   have none end the sentence.
6. A clip that gives no text, or one of Whisper's made-up subtitle credits (``made_up``), is left alone: Parakeet's
   words stay there.

"No Norwegian here" is exit 0 with ``"norwegian": false``; every failure is a non-zero exit without an OUT. Stopped by
SIGTERM, SIGHUP or SIGINT, it stops the diarizer it started (``ensemble.run_program``). OUT::

    {"norwegian": true,             # false: no turn was written, and the transcript stays as it is
     "state": "asked",              # --state
     "model": "whisper-large-v3",   # the name for tags and sidecars, never the folder's
     "turns_from": "nemotron",      # or "energy": from pauses, so no turn has a speaker
     "turns": [{"start", "end", "spk", "text", "words": [{"text", "start", "end"}, ...]}, ...],
     "clips": [[start, end], ...],  # the sound they stand for; Parakeet's words with their middle in here go
     "stats": {...}, "debug": {...}}

``turns`` holds what was written, in time order; a clip with a rest that has no words gives two. ``words`` rejoin to
``text`` with single spaces and lie inside the turn; it is ``[]`` when Whisper's own word times don't fit its text.
``clips`` has only sound that a turn was written for, without what somebody said in English meanwhile. A rest without
words stays in it, so that what Parakeet made of it goes, and the gap shows.

``stats`` counts: ``turns`` and ``seconds`` written; ``checked`` turns; ``all_turns``, the recording's; ``norwegian``,
the ones called that; and of the ``clips`` read

- ``looped``: the first reading repeated itself. Such a clip is then ``repaired`` (the halves read well, or repeat only
  as people do), ``shortened`` (written without a runaway repeat; what else was said there may be missing),
  ``given_up`` (nothing else was left, so Parakeet's words stay), or ``empty`` or ``made_up`` like any other
- ``empty``, ``made_up``: no text, or a credit. Parakeet's words stay
- ``untimed``: written without word times, so nothing is known of its holes
- ``holes``, ``filled``: the stretches read once more, and how many of them gave words
- ``unread``: seconds of voice in the written clips that still have no word of Whisper's, in stretches of HOLE or more;
  without those that were found to be English. The clips that weren't written at all aren't in it: ``debug`` has them

``debug`` is for measuring, never for a user's file::

    {"turns": [{"start", "end", "spk", "p": {no, nn, sv, da, en}, "top", "p_top", "other", "p_other",  # its check
                "kind": "no|en|sure|other|", "verdict": "no|en|stays", "why": <a name from the tables>}, ...],
     "clips": [{"start", "end", "spk", "clip": [start, end], "turns": [index, ...], "text", "ratio", "outcome":
                "written|empty|made_up|given_up", "loops": ["ratio"|"collapse", ...], "calls": [...],
                "holes": [{"start", "end", "seconds", "english", "text"}, ...]}, ...],
     "dropped": [{"surface", "start", "end", "conf"}, ...]}   # the words of Ultra and the gap repair that go

A turn too short to check has no ``p`` to ``p_other``; ``other`` is the likeliest language that isn't Norwegian;
``kind`` is what the check alone says, ``sure`` being English by Whisper alone and "" undecided. ``calls`` lists every
reading of a clip that repeated itself; ``holes`` is there for a written clip.

The numbers were set and judged on public recordings; measure them again when Whisper or Parakeet changes. A known
limit: a turn under FLOOR seconds can't be checked, so a short English answer between Norwegian turns is read as
Norwegian, and stays only when Whisper finds none in it. The mlx and numpy imports are inside the functions that use
them, so the module imports on a machine without a Metal device.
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
import zlib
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
COPIES = 4           # a repeat of so many copies is speech; the known texts have no word more often in a row
HOLE = 1.0           # seconds of voice without a word from which a stretch of a turn is read once more
REST = 3.0           # seconds of it that end the sentence when there's still no word
MAX_TOKENS = 440     # Whisper's default of 224 cuts a dense clip off; its window takes 448 with the start marks
SLIVER = 0.05        # seconds: what cutting out another step's stretch may leave of a turn (thai.py's own limit)
LANGS = ("no", "nn", "sv", "da", "en")         # the probabilities debug keeps of each check
# large-v3's cross-attention heads that follow the words, from openai's generation_config; the converted model has
# none set, and mlx_whisper then takes every head of the decoder's upper half.
HEADS = ((7, 0), (10, 17), (12, 18), (13, 12), (16, 1), (17, 14), (19, 11), (21, 4), (24, 1), (25, 6))

# What Whisper writes for sound it can't make out, learnt from subtitled video. Collected from its readings of public
# recordings: 103 of 188 English turns it was told to read as Norwegian came out as a credit, and 4 of 987 others.
_CREDIT = r"(?i:norske tekster|teksting|tekstet|undertekst(?:er|ing|et)?) av(?: [A-ZÆØÅ][^\s!?]*){1,4}"
CREDIT = re.compile(rf"\W*(?:{_CREDIT}\W*)+")
# The same one after a finished sentence, at the end of a turn that is otherwise speech.
LAST_CREDIT = re.compile(rf"(?<=[.!?…])\s+(?:{_CREDIT}\W*)+$")
# One cut short, without its "av", or the first word alone. A user met these in his own Norwegian recordings, "Teksting"
# most of all. "Textning" is the Swedish one.
SHORT_CREDIT = re.compile(rf"\W*(?:(?:{_CREDIT}|(?i:teksting|undertekster|textning)(?:[ -]av\b)?"
                          r"(?:[ -][A-ZÆØÅ][^\s!?]*){0,4})\W*)+")
# These people do say. In the same readings all 18 that were a whole turn were made up, and neither Parakeet had
# heard any thanks there; where a guest really was thanked, inside a longer turn, Parakeet wrote "tack".
THANKS = re.compile(r"\W*takk for at (?:du|dere) (?:så på|så med|var med)\W*", re.I)
# A text that is nothing but one phrase again and again, the last copy perhaps cut off; and collapse()'s mark for one.
ONLY_REPEATS = re.compile(r"((\S.{0,79}?).{0,79}?)(?:\s*\1)+\s*\2?", re.I | re.S)
FOLDED = re.compile(r"\s*\[×(\d+)\]")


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


# --- words and sound ---------------------------------------------------------------------

def has_words(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


def lies(toks: Sequence[Mapping[str, Any]]) -> tuple[float, float]:
    """Where a word is, by those of its tokens that carry a letter or a digit. A full stop can be timed seconds behind
    its word: the middle of the two together may be in somebody else's turn, and what was said between them unheard."""
    own = [t for t in toks if has_words(t["text"])] or toks
    return own[0]["start"], own[-1]["end"]


def heard_words(doc: Mapping[str, Any]) -> list[dict[str, Any]]:
    """``ensemble.words``, each with the time ``lies`` gives it."""
    out = words(doc)
    for w in out:
        toks = doc["sentences"][w["sent"]]["tokens"]
        w["start"], w["end"] = lies([toks[i] for i in w["toks"]])
    return out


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


def settled(text: str, ratio: float) -> tuple[str, bool]:
    """``(what is kept of a reading that repeats itself, whether anything was cut)``.

    A few copies are kept as they were read: people do say "ja, ja, ja". A run of more (Whisper's own go on for dozens
    until its tokens are used up) is folded to one copy by ``thai.collapse``, without its count, which says how often
    the model wrote it and not how often it was said. Nothing is kept when the repeat was all there was, or when
    folding leaves text that still repeats itself in a way ``collapse`` doesn't see ("hahahaha...", inside a word)."""
    folded = T.collapse(text)
    if ratio <= MAX_RATIO and all(int(n) <= COPIES for n in FOLDED.findall(folded)):
        return text, False
    left = " ".join(FOLDED.sub(" ", folded).split())
    raw = left.encode()
    if ONLY_REPEATS.fullmatch(text) or len(raw) / len(zlib.compress(raw)) > MAX_RATIO:
        return "", True
    return left, True


def read_clip(whisper, au, s: float, e: float) -> dict[str, Any]:
    """Read ``s``-``e``. ``parts`` is ``[(start, end, text), ...]``: one, or two when it had to be read in halves,
    which meet at the quietest moment of the clip's middle half. ``cut`` says that a repeat was cut out of the text;
    a half that was nothing else has "" for its text."""
    import numpy as np
    calls: list[dict[str, Any]] = []

    def call(a: float, b: float, temperature: float) -> tuple[str, float, bool]:
        text, ratio = whisper.read(au.clip(a, b), temperature)
        calls.append(dict(start=round(a, 2), end=round(b, 2), temperature=temperature, text=text,
                          ratio=round(ratio, 3), loops=loops(text, ratio)))
        return text, ratio, bool(calls[-1]["loops"])

    def half(a: float, b: float) -> tuple[str, bool]:
        tried = []
        for temperature in (0.0, *RETRY):
            text, ratio, bad = call(a, b, temperature)
            if not bad:
                return text, False
            tried.append(settled(text, ratio))
        return min(tried, key=lambda x: (x[1], not x[0]))                # a whole text first, then one with words left

    text, _, looped = call(s, e, 0.0)
    if not looped:
        return dict(parts=[(s, e, text)], cut=False, ratio=calls[0]["ratio"], loops=[], calls=[])
    lo, hi = round((s + (e - s) / 4) * 50), min(round((e - (e - s) / 4) * 50), len(au.db))
    mid = (lo + int(np.argmin(au.db[lo:hi]))) / 50 if hi > lo else s
    spans = [(s, mid), (mid, e)] if s < mid < e else [(s, e)]            # too short to have two halves
    got = [half(a, b) for a, b in spans]
    return dict(parts=[(a, b, t) for (a, b), (t, _) in zip(spans, got)], cut=any(c for _, c in got),
                ratio=calls[0]["ratio"], loops=calls[0]["loops"], calls=calls)


def timed(whisper, au, parts: Sequence[tuple[float, float, str]], start: float, end: float) -> list[dict[str, Any]]:
    """The words of a reading, each with its times held inside the turn ``start``-``end``, so a word in the margin
    keeps the turn's speaker. [] when the pieces don't join up to exactly the text."""
    out: list[list[dict[str, Any]]] = []
    held = lambda t: min(max(round(t, 3), start), end)
    for a, b, text in parts:
        if not text:
            continue
        for n, (p, s, e) in enumerate(whisper.times(au.clip(a, b), text)):
            if not n or p.startswith(" "):                              # else a comma, or the rest of a hyphenated word
                out.append([])
            out[-1].append(dict(text=p, start=held(a + s), end=held(a + e)))
    ws = [dict(text=t, start=x[0], end=x[1]) for w in out if (t := "".join(p["text"] for p in w).strip())
          for x in [lies(w)]]
    return ws if [w["text"] for w in ws] == " ".join(t for _, _, t in parts).split() else []


def made_up(text: str, heard: Iterable[Mapping[str, Any]]) -> bool:
    """The whole text is one of Whisper's subtitle endings. ``heard`` is what the Parakeets wrote there: a thanks for
    watching or for joining in is real when one of them heard thanks too, and "Teksting" or a credit cut short when
    one of them heard a word about text."""
    if CREDIT.fullmatch(text):
        return True
    heard = [w["norm"] for w in heard]
    if SHORT_CREDIT.fullmatch(text):
        return not _about_text(heard)
    return bool(THANKS.fullmatch(text)) and not any(
        w == "tak" or w.startswith(("tack", "takk", "thank")) for w in heard)


def _about_text(heard: Iterable[str]) -> bool:
    return any("tekst" in w or "text" in w for w in heard)


def spoken_part(text: str, heard: Iterable[Mapping[str, Any]]) -> str:
    """``text`` without what Whisper made up: "" when that is all of it, and without a full credit after its last
    sentence unless a Parakeet heard a word about text. The sound under a credit that goes is a hole like any other:
    it's read again, and counted as unread when it still has no word. Everything else that could be an ending stays
    after speech, because people say it."""
    heard = list(heard)
    if made_up(text, heard):
        return ""
    return text if _about_text(w["norm"] for w in heard) else LAST_CREDIT.sub("", text)


def holes(au, said: Iterable[Mapping[str, Any]], start: float, end: float,
          least: float) -> list[tuple[float, float, float]]:
    """Where between ``start`` and ``end`` there are ``least`` seconds of voice or more and no word of ``said``, which
    are in order: ``[(from, to, seconds of voice), ...]``."""
    out, at = [], start
    for s, e in (*((w["start"], w["end"]) for w in said if has_words(w["text"])), (end, end)):
        voice = round(au.voiced(at, s) * (s - at), 2) if s > at else 0.0
        if voice >= least:
            out.append((at, s, voice))
        at = max(at, e)
    return out


def ask_again(whisper, au, s: float, e: float, u: list[dict], v: list[dict] | None) -> tuple[str, bool]:
    """``(what Whisper reads in a hole by itself, whether the hole is English)``; "" when the reading is no use. The
    hole is checked as a turn is, because the sound in it can be somebody else's English, which the turns don't show
    when two people speak at once. The check for another language doesn't count here: the turn was Norwegian, and on
    a few words of it Whisper has been sure of Estonian."""
    t = dict(start=s, end=e, **checked(whisper(au, [(s, e)])[0]))
    if kind(t, u, v)[0] in ("en", "sure"):
        return "", True
    text, ratio = whisper.read(au.clip(s, e), 0.0)
    if loops(text, ratio) or not has_words(text):
        return "", False
    return spoken_part(text, T.in_turn(u + (v or []), s, e)), False


def put_down(whisper, au, c: Mapping[str, Any], parts: Sequence[tuple[float, float, str]],
             u: list[dict], v: list[dict] | None) -> dict[str, Any]:
    """What becomes of a clip's reading: ``turns``, ``clips`` (the sound they stand for), ``holes`` (what was asked
    again) and ``unread`` (seconds of voice, in every hole that still has no word and isn't English).

    Each hole is read once more and its words go in where they belong. One of REST seconds that still has none divides
    the turn: the text ends with the last word before it, so whatever looks for speech without a transcript finds it.
    Parakeet's words stay in a hole that is English and in a half without text. In any other hole they go: they're
    Norwegian or noise heard as Swedish. Dots by themselves never make a turn."""
    said = [p for p in parts if has_words(p[2])]
    lo = c["start"] if said[0] is parts[0] else max(said[0][0], c["start"])
    hi = c["end"] if said[-1] is parts[-1] else min(said[-1][1], c["end"])
    unread = sum(x for a, b in ((c["start"], lo), (hi, c["end"])) for _, _, x in holes(au, (), a, b, HOLE))
    asked: list[dict] = []
    still: list[tuple[float, float, float]] = []
    ws = timed(whisper, au, said, lo, hi)
    if ws:
        for a, b, x in holes(au, ws, lo, hi, HOLE):
            text, english = ask_again(whisper, au, a, b, u, v)
            new = timed(whisper, au, [(a, b, text)], a, b) if text else []
            ws = [w for w in ws if has_words(w["text"]) or not a <= w["start"] < b]            # dots by themselves
            i = bisect.bisect_left(ws, b, key=lambda w: w["start"])
            ws[i:i] = new
            asked.append(dict(start=a, end=b, seconds=x, english=english, text=" ".join(w["text"] for w in new)))
        still = holes(au, ws, lo, hi, HOLE)
    foreign = {h["start"] for h in asked if h["english"]}
    unread += sum(x for a, _, x in still if a not in foreign)            # English has Parakeet's words
    rests = [(a, b) for a, b, x in still if x >= REST]
    left = ws or [dict(text=" ".join(" ".join(t for _, _, t in said).split()), start=lo, end=hi)]
    turns, at = [], lo
    for a, b in (*rests, (hi, None)):
        n = len(left) if b is None else bisect.bisect_left(left, b, key=lambda w: w["start"])
        ours = [dict(w, end=min(w["end"], a)) for w in left[:n]          # not the dots of a rest, nor what runs into it
                if b is None or has_words(w["text"]) or w["start"] < a]
        if any(has_words(w["text"]) for w in ours):
            s, e = at, a
            if rests and e - s < SLIVER:                                 # one word without a length, held at an edge
                s, e = (s, s + SLIVER) if b is not None else (e - SLIVER, e)
            turns.append(dict(start=round(s, 4), end=round(e, 4), spk=c["spk"],
                              text=" ".join(w["text"] for w in ours), words=ours if ws else []))
        left, at = left[n:], b
    # the margins go with the turn's own ends
    whole = [c["clip"][0] if said[0] is parts[0] else lo, c["clip"][1] if said[-1] is parts[-1] else hi]
    theirs = [[whole[0] if h["start"] == c["start"] else h["start"], whole[1] if h["end"] == c["end"] else h["end"]]
              for h in asked if h["english"]]
    return dict(turns=turns, clips=[x[:2] for x in cut_out([[*whole, None]], theirs)], holes=asked, unread=unread)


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
    U = heard_words(_load(ultra)) + [dict(w, again=True) for w in (_load(reread) if reread else [])]
    U.sort(key=lambda w: (w["start"], w["end"]))
    V = heard_words(_load(v3)) if v3 and os.path.exists(v3) else None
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

    st = dict(turns=0, seconds=0.0, checked=len(asked), looped=0, repaired=0, shortened=0, given_up=0, unread=0.0,
              all_turns=len(ts), norwegian=sum(x["verdict"] == "no" for x in says), clips=0, empty=0, made_up=0,
              untimed=0, holes=0, filled=0)
    written, heard, read = [], [], []
    for c in clips(ts, [x["verdict"] for x in says], au.dur, walls):
        r = read_clip(whisper, au, *c["clip"])
        cut, credit, parts = r.pop("cut"), False, []
        for a, b, text in r.pop("parts"):                                # each half by itself: two credits aren't one
            kept = spoken_part(text, T.in_turn(U + (V or []), a, b))
            credit |= kept != text
            parts.append((a, b, kept))
        text = " ".join(" ".join(t for _, _, t in parts).split())
        st["clips"] += 1
        st["looped"] += bool(r["loops"])
        if not has_words(text):
            outcome = "given_up" if cut else "made_up" if credit else "empty"
        else:
            outcome = "written"
            st["shortened"] += cut
            st["repaired"] += bool(r["loops"]) and not cut
            x = put_down(whisper, au, c, parts, U, V)
            text = " ".join(t["text"] for t in x["turns"])
            st["untimed"] += not x["turns"][0]["words"]
            st["holes"] += len(x["holes"])
            st["filled"] += sum(bool(h["text"]) for h in x["holes"])
            st["unread"] += x["unread"]
            written += x["turns"]
            heard += x["clips"]
            r["holes"] = x["holes"]
        if outcome != "written":
            st[outcome] += 1
        read.append(dict(c, text=text, outcome=outcome, **r))
    st["turns"] = len(written)
    st["seconds"], st["unread"] = round(sum(t["end"] - t["start"] for t in written), 3), round(st["unread"], 3)
    gone = [{k: w[k] for k in ("surface", "start", "end", "conf")} for w in U
            if inside((w["start"] + w["end"]) / 2, heard)]
    doc = dict(norwegian=bool(written), state=state, model=MODEL, turns_from=src, turns=written, clips=heard, stats=st,
               debug=dict(turns=[dict(t, **x) for t, x in zip(ts, says)], clips=read, dropped=gone))
    part = f"{os.fspath(out)}.part"                                      # a stopped run leaves no half-written OUT
    with open(part, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False)
    os.replace(part, out)
    log(f"norwegian: {len(written) or 'no'} turns written ({st['seconds'] / 60:.1f} min), {st['norwegian']} of "
        f"{len(ts)} {src} turns Norwegian; " + " ".join(f"{k}={st[k]}" for k in (
            "checked", "clips", "looped", "repaired", "shortened", "given_up", "empty", "made_up", "untimed", "holes",
            "filled", "unread"))
        + f"; {MODEL}, {state}, {time.time() - t0:.0f}s")


# --- what the pipeline does with it: no model, no files ------------------------------------

def added(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The words ``after`` has and ``before`` hasn't, in ``ensemble.words``' shape: for ``--reread``, from the
    transcript before and after ``holes.put``. In the transcript itself nothing tells them from the words v3 filled
    in, and the rules treat the two differently."""
    mark = lambda w: (w["surface"], w["start"], w["end"])
    had, new = Counter(map(mark, heard_words(before))), []
    for w in heard_words(after):
        if had[mark(w)]:
            had[mark(w)] -= 1
        else:
            new.append({k: w[k] for k in ("surface", "norm", "start", "end", "conf")})
    return new


def merge(doc: Mapping[str, Any], result: Mapping[str, Any]) -> tuple[Mapping[str, Any], int]:
    """``(the transcript with the Norwegian turns in it, the words that went for them)``; the same object when no turn
    was written. ``doc`` is the ensemble's (parakeet-mlx's shape), ``result`` this worker's OUT.

    A word goes when the middle of its letters (``lies``) is in one of ``clips``, however sure Parakeet was: beside
    Norwegian a confident word is Norwegian heard as Swedish. Every other word stays. A sentence with a hole in it, or
    with Norwegian between two of its words, is split there. A sentence without word times goes only when all of it
    lies in a clip, and one that has a ``lang`` belongs to another language's step and isn't touched. Each turn becomes
    one sentence: lang ``nb``, a token a word where there are word times, and ``spk``, the diarizer's label, when the
    turns have speakers."""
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
            m = sum(lies(w)) / 2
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
