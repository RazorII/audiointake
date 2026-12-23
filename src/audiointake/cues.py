"""Subtitle cues: a transcript's turns cut into pieces a person can read on a screen.

``cues(asr, turns)`` needs only what the transcript JSON keeps (``asr`` and ``turns``), so ``transcribe``,
``relabel`` and ``apply`` all make the same cues, and a speaker's name never moves a cut.

* A cue is at most 2 lines of 42 characters and lasts at most 7 seconds. It lasts at least 1 second unless the next
  cue starts sooner.
* A pause of a second or more always ends a cue. Otherwise a cut falls at a sentence's end where it can: whole
  sentences of one turn share a cue while they fit, and one that doesn't fit is cut into the fewest cues, after
  punctuation if possible, else between words.
* Times come from the words. A sentence without word times is cut in proportion to its characters. Words whose times
  run against the order of the text (a mistimed word, two people at once) take their place from their neighbours;
  the ones that open a sentence are said right before the rest of it.
* One cue is on the screen at a time. When people interrupt each other, each cue gets half a second by starting the
  next one late, by a second at most; where they go on for long, the cues get shorter instead.
* A word is only broken when it is longer than a line (Thai writes a phrase without spaces), and then never inside
  a character with its marks.

Pure functions: nothing here reads or writes a file.
"""
from __future__ import annotations

import bisect
import math
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from .contracts import Turn
from .steps import merge_speakers

LINE = 42                   # characters in a line
MAX_MS = 7000               # the longest a cue stays
MIN_MS = 1000               # the shortest, when the next cue leaves room
SHOWN_MS = 500              # what a cue gets by starting the next one late
LATE_MS = 1000              # the most a cue starts late for that
PAUSE_MS = 1000             # a pause this long ends a cue
WORD_MS = 1000              # the longest a word out of its place counts: its length can be as wrong as its start
SLOW = 21                   # characters: an untimed sentence longer than MAX_MS is cut no finer than this
STOPS = ".?!\u2026,;:\u2013\u2014)"           # a cut right after one of these costs nothing
# Never the first character of a line: Thai vowels and signs written after their consonant, and the joiners.
FOLLOWS = frozenset("\u0e30\u0e32\u0e33\u0e45\u0e46\u0e2f\u200c\u200d")


@dataclass(frozen=True)
class Cue:
    start: int              # ms
    end: int                # ms
    turn: int               # its turn's place in the turns given
    first: bool             # the first cue of its turn
    lines: tuple[str, ...]  # one or two


@dataclass(frozen=True)
class _Atom:
    """Text no cut may go through: a word, or a piece of one longer than a line."""

    text: str
    start: int
    end: int
    space: bool             # a space comes before it


def _ms(seconds: Any) -> int:
    return max(0, int(round(float(seconds) * 1000)))


def _flat(text: str) -> str:
    return " ".join(text.split())


def _stays(before: str, ch: str) -> bool:
    """Whether ``ch`` belongs to the character before it: a mark, a Thai vowel's other half, or a joiner."""
    return (unicodedata.category(ch) in ("Mn", "Mc", "Me")
            or ch in FOLLOWS
            or "\u0e40" <= before <= "\u0e44"
            or before == "\u200d")


def _closes(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return cat[0] == "P" and cat not in ("Ps", "Pi")


def _clusters(word: str) -> list[str]:
    """A word longer than a line, in the smallest pieces a line may start with: a character keeps its marks, a Thai
    vowel stays with its consonant, closing punctuation stays behind, and ASCII runs up to a line's length."""
    out: list[str] = []
    for ch in word:
        before = out[-1][-1] if out else ""
        if before and (_stays(before, ch) or _closes(ch)
                       or (ch.isascii() and before.isascii() and len(out[-1]) < LINE)):
            out[-1] += ch
            if len(out[-1]) > LINE:                     # a full line, then punctuation: some of it moves along
                full = out[-1]
                cuts = [i for i in range(1, len(full)) if not _stays(full[i - 1], full[i])]
                cut = max((i for i in cuts if not _closes(full[i])), default=max(cuts, default=0))
                if cut:
                    out[-1:] = [full[:cut], full[cut:]]
        else:
            out.append(ch)
    return out


def _atoms(text: str, start: int, end: int) -> list[_Atom]:
    """The atoms of one unit; several share its time in proportion to their characters."""
    pieces = [(p, i == 0) for word in text.split()
              for i, p in enumerate([word] if len(word) <= LINE else _clusters(word))]
    total, seen, out = sum(len(p) for p, _ in pieces), 0, []
    for piece, space in pieces:
        a = start + (end - start) * seen // total
        seen += len(piece)
        out.append(_Atom(piece, a, start + (end - start) * seen // total, space))
    return out


def _join(atoms: Sequence[_Atom]) -> str:
    return "".join((" " if a.space and i else "") + a.text for i, a in enumerate(atoms))


def _wrap(atoms: Sequence[_Atom]) -> tuple[str, ...] | None:
    """The atoms on one line, or on two of about the same length broken at a space if possible; None if they
    don't fit."""
    text = _join(atoms)
    if len(text) <= LINE:
        return (text,)
    best: tuple[tuple[bool, int, int], int] | None = None
    top = len(atoms[0].text)
    for i in range(1, len(atoms)):
        space = 1 if atoms[i].space else 0
        bottom = len(text) - top - space
        if top <= LINE and bottom <= LINE:
            key = (not atoms[i].space, max(top, bottom), top)
            if best is None or key < best[0]:
                best = (key, i)
        top += len(atoms[i].text) + space
    return (_join(atoms[:best[1]]), _join(atoms[best[1]:])) if best else None


def _length(atoms: Sequence[_Atom]) -> int:
    return atoms[-1].end - atoms[0].start


def _split(atoms: list[_Atom], timed: bool) -> list[list[_Atom]]:
    """One sentence without a pause in it, whole when it fits, else in the fewest cues, placed as well as they can
    be: about even, after punctuation, never through a long word if a space will do, none under ``MIN_MS``."""
    longest = MAX_MS
    if not timed:           # its times are a guess: cut a slow one to a readable size, not to a word every 7 s
        parts = max(1, min(math.ceil(_length(atoms) / MAX_MS), math.ceil(len(_join(atoms)) / SLOW)))
        longest = max(MAX_MS, math.ceil(_length(atoms) / parts * 1.25))
    if _wrap(atoms) and _length(atoms) <= longest:
        return [atoms]
    n = len(atoms)
    best: list[tuple[int, float]] = [(0, 0.0)] + [(n + 1, 0.0)] * n     # (cues, cost) for the first j atoms
    back = [0] * (n + 1)
    for j in range(1, n + 1):
        size = 0
        for i in range(j - 1, -1, -1):
            size += len(atoms[i].text)
            if size > 2 * LINE and i < j - 1:
                break
            group = atoms[i:j]
            if i < j - 1 and (_wrap(group) is None or _length(group) > longest):
                continue
            cost = ((2 * LINE - len(_join(group))) / (2 * LINE)) ** 2
            if j < n and atoms[j - 1].text[-1] not in STOPS:
                cost += 0.15 if atoms[j].space else 1.0
            if _length(group) < MIN_MS:
                cost += 0.5
            value = (best[i][0] + 1, best[i][1] + cost)
            if value < best[j]:
                best[j], back[j] = value, i
    out, j = [], n
    while j:
        out.append(atoms[back[j]:j])
        j = back[j]
    return out[::-1]


@dataclass(frozen=True)
class _Unit:
    """What the merge gives a speaker: a word with its times, or a whole sentence without them."""

    sentence: int
    timed: bool
    text: str
    start: int
    end: int


def _room(text: str, start: int, end: int, following: int | None) -> int:
    """The end of an untimed text: at least a second for each cue it fills, but not past what comes after it."""
    want = start + MIN_MS * math.ceil(len(text) / (2 * LINE))
    return max(end, want if following is None else min(want, following))


def _in_order(units: list[_Unit]) -> list[_Unit]:
    """The units with starts that never go back. The fewest that contradict the order of the text (all but a longest
    run of rising starts) follow the one before them, for as long as they last but not past the one after them. The
    ones that open a sentence whose rest is in its place end where that rest starts, for as long as there is room
    after the sentence before."""
    if all(a.start <= b.start for a, b in zip(units, units[1:])):
        return units
    tops: list[int] = []                                # the lowest start a rising run of each length can end on
    ends: list[int] = []                                # and the unit it belongs to
    before = [-1] * len(units)
    for i, u in enumerate(units):
        n = bisect.bisect_right(tops, u.start)
        before[i] = ends[n - 1] if n else -1
        tops[n:n + 1], ends[n:n + 1] = [u.start], [i]
    kept: list[int] = []
    i = ends[-1]
    while i >= 0:
        kept.append(i)
        i = before[i]
    good = set(kept)
    following = [0] * len(units)                        # the start of the next kept unit
    opens = [False] * len(units)                        # whether that unit is in the same sentence
    lasts = [0] * len(units)                            # how long the units from here to that one last together
    nxt, sentence, spoken = max(u.end for u in units), -1, 0
    for i in range(len(units) - 1, -1, -1):
        following[i], opens[i] = nxt, units[i].sentence == sentence
        if i in good:
            nxt, sentence, spoken = units[i].start, units[i].sentence, 0
        else:
            spoken += min(units[i].end - units[i].start, WORD_MS)
            lasts[i] = spoken
    out: list[_Unit] = []
    for i, u in enumerate(units):
        if i not in good:
            start = min(out[-1].end if out else 0, following[i])
            if opens[i] and (not out or out[-1].sentence != u.sentence):
                start = max(start, following[i] - lasts[i])
            u = replace(u, start=start, end=min(start + u.end - u.start, following[i]))
        out.append(u)
    return out


def _units(asr: Mapping[str, Any] | None) -> list[_Unit]:
    rows: list[_Unit] = []
    last = 0.0
    for i, seg in enumerate(merge_speakers.asr_segments(asr) or []):
        # one sentence a call: timed_units returns a flat list, and a cue has to know where a sentence ends
        for _, text, start, end in merge_speakers.timed_units([seg], [], True):
            start = last if start is None else start
            end = start if end is None else max(start, end)
            rows.append(_Unit(i, bool(seg["words"]), _flat(text), _ms(start), _ms(end)))
            last = end
    rows = _in_order(rows)
    return [r if r.timed else _Unit(r.sentence, False, r.text, r.start, _room(
        r.text, r.start, r.end, rows[k + 1].start if k + 1 < len(rows) else None)) for k, r in enumerate(rows)]


def _take(units: Sequence[_Unit], at: int, text: str) -> int | None:
    """Where the units of a turn with this text end, or None when they don't spell it."""
    got: list[str] = []
    size = -1
    while at < len(units) and size < len(text):
        got.append(units[at].text)
        size += 1 + len(units[at].text)
        at += 1
    return at if " ".join(got) == text else None


def _groups(units: Sequence[_Unit]) -> list[list[_Atom]]:
    """One turn's units as cues, each a list of atoms."""
    runs: list[tuple[list[_Atom], bool]] = []           # a sentence, or the part of one between two pauses
    before: int | None = None
    for u in units:
        atoms = _atoms(u.text, u.start, u.end)
        if u.sentence == before and atoms[0].start - runs[-1][0][-1].end < PAUSE_MS:
            runs[-1][0].extend(atoms)
        else:
            runs.append((atoms, u.timed))
        before = u.sentence
    out: list[list[_Atom]] = []
    open_ = False                                       # the last cue holds whole runs only, so one may join it
    for atoms, timed in runs:
        parts = _split(atoms, timed)
        whole = len(parts) == 1
        if whole and open_ and atoms[0].start - out[-1][-1].end < PAUSE_MS:
            both = out[-1] + atoms
            if _wrap(both) and _length(both) <= MAX_MS:
                out[-1] = both
                continue
        out += parts
        open_ = whole
    return out


def cues(asr: Mapping[str, Any] | None, turns: Sequence[Turn]) -> list[Cue]:
    """The cues of a transcript, in order; every word of every turn once, inside its own turn.

    ``turns`` are walked beside the words ``asr`` holds. From the first turn whose text those words don't spell
    (or without an ``asr``), a turn is cut in proportion between its own start and end."""
    units: list[_Unit] | None = _units(asr)
    at = 0
    raw: list[tuple[int, int, int, bool, tuple[str, ...]]] = []
    for k, t in enumerate(turns):
        text = _flat(t.text)
        if not text:
            continue
        upto = _take(units, at, text) if units is not None else None
        if units is not None and upto is not None:
            mine: Sequence[_Unit] = units[at:upto]
            at = upto
        else:
            units = None
            start = _ms(t.start)
            following = _ms(turns[k + 1].start) if k + 1 < len(turns) else None
            mine = [_Unit(0, False, text, start, _room(text, start, max(start, _ms(t.end)), following))]
        for i, g in enumerate(_groups(mine)):
            raw.append((g[0].start, g[-1].end, k, i == 0, _wrap(g) or (_join(g),)))
    starts: list[int] = []
    for at_ms, *_ in raw:
        if starts:
            at_ms = max(at_ms, min(starts[-1] + SHOWN_MS, at_ms + LATE_MS), starts[-1] + 1)
        starts.append(at_ms)
    out = []
    for i, (_, end, k, first, lines) in enumerate(raw):
        start = starts[i]
        end = min(max(end, start + MIN_MS), start + MAX_MS)
        out.append(Cue(start, min(end, starts[i + 1]) if i + 1 < len(starts) else end, k, first, lines))
    return out
