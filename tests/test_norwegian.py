"""The Norwegian worker: which turns it calls Norwegian, what it reads together, how it gets a repeating reading right,
what it writes, and how its result goes into the transcript. The sound, the language check and the reading are stood
in for, so these run without a Metal device; one test checks the installed mlx_whisper for the thing the stand-in for
loading takes for granted."""
from __future__ import annotations

import ast
import copy
import importlib.util
import json
import signal
import sys
import types
from pathlib import Path

import pytest

from audiointake import argv
from audiointake.contracts import NorwegianSummary
from audiointake.steps import merge_speakers, norwegian, thai
from audiointake.steps.ensemble import finish, words
from test_steps_signals import _sleeper, _stop_and_check

np = pytest.importorskip("numpy")
FIX = Path(__file__).parent / "fixtures" / "steps"
CREDIT = "Teksting av Nicolai Winther"


# --- which turns are Norwegian ------------------------------------------------------------

def _turn(start, end, spk="A", **p):
    """A turn as the worker keeps it; without probabilities it's one that wasn't checked."""
    t = dict(start=start, end=end, spk=spk)
    return dict(t, **norwegian.checked(dict(dict(no=0.0, nn=0.0, sv=0.0, da=0.0, en=0.0, xx=0.0), **p))) if p else t


def _w(text, start=1.0, conf=0.99, **more):
    """One word every 0.2 s from ``start``."""
    return [dict(surface=w, norm=w.lower(), start=round(start + 0.2 * i, 2), end=round(start + 0.2 * i + 0.1, 2),
                 conf=conf, **more) for i, w in enumerate(text.split())]


def _kind(t, u=(), v=()):
    return norwegian.kind(t, list(u), None if v is None else list(v))


@pytest.mark.parametrize("p, secs, want", [
    (dict(no=0.5, sv=0.5), 1.0, ("no", "norwegian")),
    (dict(no=0.3, nn=0.2, sv=0.5), 5.0, ("no", "norwegian")),                 # bokmål and nynorsk count together
    (dict(no=0.4999, sv=0.5), 5.0, ("", "")),
    (dict(no=0.9), 0.99, ("", "")),                                           # too short to go by
    (dict(en=0.8, no=0.2), 1.0, ("sure", "english")),
    (dict(en=0.7999, no=0.2), 5.0, ("", "")),
    (dict(sv=0.8, no=0.2), 2.0, ("other", "other-language")),
    (dict(sv=0.8, no=0.2), 1.99, ("", "")),                                   # Whisper misses Norwegian in short ones
    (dict(sv=0.7999, no=0.2), 5.0, ("", "")),
    (dict(xx=0.8), 5.0, ("other", "other-language")),                         # any language, not only the ones kept
])
def test_the_check_alone(p, secs, want):
    assert _kind(_turn(0.0, secs, **p)) == want


def test_a_turn_that_was_not_checked_says_nothing():
    assert _kind(_turn(0.0, 9.0), _w("we heard this in english")) == ("", "")


FOUR, TWO = "you know what happened", "you know"


@pytest.mark.parametrize("p, u, v, want", [
    (dict(no=0.8, en=0.15), FOUR, FOUR, "en"),                # both heard English: the check is overruled
    (dict(no=0.8, en=0.1499), FOUR, FOUR, "no"),              # Whisper has to find some English too
    (dict(no=0.7, sv=0.2, en=0.1), FOUR, FOUR, "no"),
    (dict(no=0.6, sv=0.21, en=0.19), FOUR, FOUR, "no"),       # and English has to be the next likeliest
    (dict(no=0.8, en=0.15), "you know what", "you know what", "no"),          # four words against a Norwegian check
    (dict(no=0.4, en=0.3, sv=0.2), TWO, TWO, "en"),           # two are enough when it doesn't say Norwegian
    (dict(no=0.4, en=0.3, sv=0.2), "you", "you", ""),
    (dict(no=0.8, en=0.15), FOUR, "du vet hva skjedde", "no"),                # v3 heard something else
    (dict(sv=0.1, no=0.0, en=0.85), TWO, TWO, "en"),          # before `english`: the words decide, not the check
])
def test_english_words_overrule_the_check(p, u, v, want):
    k, why = _kind(_turn(0.0, 5.0, **p), _w(u), _w(v))
    assert k == want and (why == "english-words") == (want == "en")


def test_words_of_low_confidence_are_no_english():
    t = _turn(0.0, 5.0, no=0.8, en=0.15)
    assert _kind(t, _w(FOUR, conf=0.89), _w(FOUR))[0] == "no"
    assert _kind(t, _w(FOUR, conf=0.91), _w(FOUR))[0] == "en"


def test_without_v3_ultra_has_to_be_surer():
    t = _turn(0.0, 5.0, no=0.8, en=0.15)
    assert _kind(t, _w(FOUR, conf=0.94), None)[0] == "no"
    assert _kind(t, _w(FOUR, conf=0.96), None)[0] == "en"
    assert _kind(t, _w(FOUR, conf=0.96), [])[0] == "no"                       # v3 ran and heard nothing there


def test_words_outside_the_turn_do_not_count():
    assert _kind(_turn(0.0, 5.0, no=0.8, en=0.15), _w(FOUR, 5.0), _w(FOUR, 5.0))[0] == "no"


def test_reread_words_only_settle_what_nothing_else_does():
    again = _w(TWO, conf=0.96, again=True)
    open_, no = dict(no=0.4, en=0.3, sv=0.2), dict(no=0.8, en=0.15)
    assert _kind(_turn(0.0, 5.0, **open_), again) == ("en", "english-reread")
    assert _kind(_turn(0.0, 5.0, **open_), _w(TWO, conf=0.94, again=True)) == ("", "")
    assert _kind(_turn(0.0, 5.0, **open_), _w(TWO)) == ("", "")                  # the others need v3, which heard nothing
    assert _kind(_turn(0.0, 5.0, **no), _w(FOUR, conf=0.99, again=True)) == ("no", "norwegian")
    assert _kind(_turn(0.0, 5.0, sv=0.8, en=0.2), again) == ("other", "other-language")
    # v3 never heard them, so they mustn't stand against the words both did hear
    both = sorted(_w(TWO) + _w("something else entirely here", 2.0, again=True), key=lambda w: w["start"])
    assert _kind(_turn(0.0, 5.0, **open_), both, _w(TWO)) == ("en", "english-words")


NO, EN, SV = dict(no=0.9), dict(en=0.9), dict(sv=0.9)
AHEAD = dict(en=0.3, no=0.2, sv=0.5)                         # undecided, English before Norwegian
OPEN = dict(en=0.2, no=0.3, sv=0.5)                          # undecided


def _says(ts, state="asked"):
    return [(x["verdict"], x["why"]) for x in norwegian.verdicts(ts, [], [], state)]


def test_an_undecided_turn_follows_a_norwegian_neighbour_within_ten_seconds():
    ts = [_turn(0, 5, **NO), _turn(15.0, 15.5), _turn(25.6, 30, **OPEN)]
    assert _says(ts) == [("no", "norwegian"), ("no", "neighbour"), ("stays", "undecided")]
    ts = [_turn(0, 5, **OPEN), _turn(15.0, 20, **NO)]
    assert _says(ts)[0] == ("no", "neighbour")
    assert _says([_turn(0, 4.9, **OPEN), _turn(15.0, 20, **NO)])[0] == ("stays", "undecided")


def test_only_the_nearest_decided_turn_on_each_side_counts():
    ts = [_turn(0, 2, **NO), _turn(2, 5, **SV), _turn(5, 5.5), _turn(5.5, 8, **SV), _turn(8, 10, **NO)]
    assert _says(ts)[2] == ("stays", "undecided")
    ts = [_turn(0, 2, **SV), _turn(2, 2.5), _turn(2.5, 3), _turn(3, 5, **NO)]
    assert [v for v, _ in _says(ts)] == ["stays", "no", "no", "no"]           # one side is enough, over another one


def test_undecided_turns_do_not_hand_it_on():
    ts = [_turn(0, 5, **NO), _turn(14, 14.5), _turn(20, 20.5)]
    assert [v for v, _ in _says(ts)] == ["no", "no", "stays"]


def test_english_ahead_needs_a_recording_with_english_in_it():
    ahead = [_turn(100, 105, **NO), _turn(105, 108, **AHEAD)]
    nine = [_turn(i, i + 1, **NO) for i in range(8)]
    en = _turn(50, 55, **EN)
    assert _says(ahead)[1] == ("no", "neighbour")
    assert _says([*nine, en, *ahead])[-1] == ("stays", "english-ahead")       # 1 of 10 decided turns
    assert _says([*nine, _turn(9, 10, **NO), en, *ahead])[-1] == ("no", "neighbour")               # 1 of 11
    assert _says([en, ahead[0], _turn(105, 108, **OPEN)])[-1] == ("no", "neighbour")


def test_asked_keeps_other_languages_and_forced_only_english():
    ts = [_turn(0, 5, **SV), _turn(5, 10, **EN), _turn(10, 15, **OPEN), _turn(15, 20, **AHEAD), _turn(20, 20.5),
          _turn(20.5, 25, **NO)]
    assert _says(ts) == [("stays", "other-language"), ("en", "english"), ("no", "neighbour"),
                         ("stays", "english-ahead"), ("no", "neighbour"), ("no", "norwegian")]
    assert _says(ts, "forced") == [("no", "forced"), ("en", "english"), ("no", "forced"), ("stays", "english-ahead"),
                                   ("no", "forced"), ("no", "norwegian")]
    assert _says(ts[:1] + ts[4:5], "forced") == [("no", "forced")] * 2        # with no Norwegian turn at all
    assert _says(ts[:1] + ts[4:5]) == [("stays", "other-language"), ("stays", "undecided")]


def test_no_turns_no_verdicts():
    assert norwegian.verdicts([], [], None, "asked") == [] == norwegian.verdicts([], [], None, "forced")


def test_the_rules_go_by_the_numbers_that_are_kept():
    """A run's debug part has to give the same verdicts again."""
    assert _kind(_turn(0, 5, no=0.4999951, sv=0.5)) == ("no", "norwegian")
    t = _turn(0, 5, no=0.4999951, sv=0.5)
    assert json.loads(json.dumps(t)) == t and t["p"]["no"] == 0.5


# --- the turns ----------------------------------------------------------------------------

def test_excluded_stretches_are_cut_out_of_the_turns():
    ts = [[0.0, 4.0, "A"], [4.0, 10.0, "B"], [10.0, 12.0, "A"]]
    assert norwegian.cut_out(ts, []) == ts
    assert norwegian.cut_out(ts, [(3.0, 5.0)]) == [[0.0, 3.0, "A"], [5.0, 10.0, "B"], [10.0, 12.0, "A"]]
    assert norwegian.cut_out(ts, [(6.0, 7.0), (8.0, 9.0)])[1:4] == [[4.0, 6.0, "B"], [7.0, 8.0, "B"], [9.0, 10.0, "B"]]
    assert norwegian.cut_out(ts, [(4.0, 10.0)]) == [ts[0], ts[2]]                # the ones beside it stay whole
    assert norwegian.cut_out(ts, [(0.04, 11.96)]) == []                          # no slivers


def _clips(ts, says=None, dur=100.0, walls=()):
    return norwegian.clips(ts, says or ["no"] * len(ts), dur, walls)


def test_one_speakers_norwegian_turns_are_read_together():
    ts = [_turn(10, 14), _turn(14.99, 18), _turn(19, 22), _turn(22, 25, "B"), _turn(25, 28, "B")]
    got = _clips(ts)
    assert [(c["start"], c["end"], c["spk"], c["turns"]) for c in got] == [
        (10, 18, "A", [0, 1]), (19, 22, "A", [2]), (22, 28, "B", [3, 4])]        # 1.0 s apart is too far
    got = _clips(ts, ["no", "stays", "no", "no", "en"])
    assert [c["turns"] for c in got] == [[0], [2], [3]]
    between = [_turn(0, 1), _turn(1, 1.2, "B"), _turn(1.2, 2)]
    assert [c["turns"] for c in _clips(between, ["no", "en", "no"])] == [[0], [2]]


def test_joined_turns_stay_inside_whispers_window():
    ts = [_turn(0, 14), _turn(14, 28), _turn(28, 29)]
    assert [c["turns"] for c in _clips(ts)] == [[0, 1], [2]]
    assert [c["turns"] for c in _clips([_turn(0, 14), _turn(14, 28.01)])] == [[0], [1]]
    assert max(c["clip"][1] - c["clip"][0] for c in _clips(ts, dur=99)) <= 30


def test_the_margins_never_reach_into_a_neighbouring_turn():
    ts = [_turn(0.2, 5, "A"), _turn(5.1, 9, "B"), _turn(12, 15, "A"), _turn(15.3, 19.9, "B")]
    assert [c["clip"] for c in _clips(ts, dur=20.0)] == [[0.0, 5.1], [5.0, 9.4], [11.6, 15.3], [15.0, 20.0]]
    # whatever the neighbour was found to be
    assert [c["clip"] for c in _clips(ts, ["en", "no", "stays", "stays"], 20.0)] == [[5.0, 9.4]]


def test_excluded_stretches_are_walls():
    ts = [_turn(0, 5), _turn(5.5, 9)]
    assert [c["clip"] for c in _clips(ts, walls=[(5.1, 5.4)])] == [[0.0, 5.1], [5.4, 9.4]]
    assert [c["clip"] for c in _clips(ts)] == [[0.0, 9.4]]


# --- reading ------------------------------------------------------------------------------

class Sound:
    """``dur`` seconds of speech; ``quiet`` are the (start, end) of its pauses. A clip is its own span."""
    dur, quiet = 60.0, ()

    def __init__(self, wav=None):
        self.db = np.full(round(self.dur * 50), -20.0)
        for a, b in self.quiet:
            self.db[round(a * 50):round(b * 50)] = -90.0
        self.thr = -30.0

    def clip(self, s, e):
        return s, e

    voiced = thai.Audio.voiced


class Reader:
    """Whisper: ``says(start, end, temperature)`` gives a text, or (text, ratio); ``langs(start, end)`` the check."""

    def __init__(self, says="hei på deg", langs=None):
        self.says = says if callable(says) else lambda s, e, t: says
        self.langs = langs or (lambda s, e: dict(NO))
        self.calls, self.spans, self.loads = [], [], []

    def __call__(self, au, spans):
        self.spans += spans
        return [dict(dict(no=0.0, nn=0.0, sv=0.0, da=0.0, en=0.0), **self.langs(s, e)) for s, e in spans]

    def read(self, clip, temperature):
        self.calls.append((*clip, temperature))
        r = self.says(*clip, temperature)
        return r if isinstance(r, tuple) else (r, 1.0)

    def times(self, clip, text):
        ws, step = text.split(), (clip[1] - clip[0]) / max(1, len(text.split()))
        return [(" " + w, i * step, (i + 1) * step) for i, w in enumerate(ws)]


LOOP = ("ja " * 30).strip()


def _read(says, s=10.0, e=20.0, quiet=()):
    au = type("S", (Sound,), dict(quiet=quiet))()
    r = Reader(says)
    return norwegian.read_clip(r, au, s, e), r.calls


def test_a_good_reading_is_read_once():
    got, calls = _read("hei på deg")
    assert got == dict(parts=[(10.0, 20.0, "hei på deg")], cut=False, ratio=1.0, loops=[], calls=[])
    assert calls == [(10.0, 20.0, 0.0)]


def test_a_repeating_text_is_read_again_in_halves_that_meet_in_the_quiet():
    got, calls = _read(lambda s, e, t: LOOP if e - s > 9 else f"fra {s}", quiet=[(11, 11.2), (16, 16.2)])
    assert calls == [(10.0, 20.0, 0.0), (10.0, 16.0, 0.0), (16.0, 20.0, 0.0)]    # 11 s isn't in the middle half
    assert got["parts"] == [(10.0, 16.0, "fra 10.0"), (16.0, 20.0, "fra 16.0")] and not got["cut"]
    assert got["loops"] == ["collapse"] and len(got["calls"]) == 3


def test_whispers_own_measure_of_repetition_counts_too():
    ratio = lambda r: lambda s, e, t: ("hei på deg", r) if e - s > 9 else "hei"
    assert _read(ratio(2.4))[0]["loops"] == []
    assert _read(ratio(2.41))[0]["loops"] == ["ratio"]


def test_a_half_that_repeats_goes_up_in_temperature():
    got, calls = _read(lambda s, e, t: LOOP if e - s > 9 or (s > 12 and t < 0.4) else f"ved {t}", quiet=[(15, 15.1)])
    assert [c[2] for c in calls] == [0.0, 0.0, 0.0, 0.2, 0.4]
    assert [p[2] for p in got["parts"]] == ["ved 0.0", "ved 0.4"]


@pytest.mark.parametrize("bad, texts", [("first", ["", "fint"]), ("second", ["fint", ""]), ("both", ["", ""])])
def test_a_half_that_reads_well_is_kept_beside_one_that_does_not(bad, texts):
    half = lambda s: "first" if s < 12 else "second"
    got, calls = _read(lambda s, e, t: LOOP if e - s > 9 or bad in (half(s), "both") else "fint", quiet=[(15, 15.1)])
    assert [p[2] for p in got["parts"]] == texts and got["cut"] and got["loops"] == ["collapse"]
    assert len(calls) == (7 if bad == "both" else 5)


@pytest.mark.parametrize("text", ["Ja. Ja. Ja. Ja.", "Nei. Nei. Nei. Nei. Det er sant.",
                                  "Ikke sant. Ikke sant. Ikke sant. Nei."])
def test_a_few_repeats_are_speech(text):
    assert norwegian.loops(text, 1.0) and norwegian.settled(text, 1.0) == (text, False)
    got, calls = _read(text)
    assert [p[2] for p in got["parts"]] == [text, text] and not got["cut"] and len(calls) == 7   # looked at once more


@pytest.mark.parametrize("text, ratio, want", [
    ("ja " * 5, 1.0, ""),                                                     # a fifth copy, and nothing else
    ("Ja. " * 60, 9.0, ""),
    ("nei, " * 40 + "ne", 9.0, ""),                                           # cut off at the last token
    ("Ja vel, ba" + "ha" * 60, 9.0, ""),                                      # a repeat collapse() doesn't see
    ("Vi " + "snakker om det vi gjorde den gangen " * 4 + "nå", 3.0,          # four copies, but too many for Whisper
     "Vi snakker om det vi gjorde den gangen nå"),
    ("Det er bra. " + "Ja. " * 60, 9.0, "Det er bra. Ja."),               # what was said before it stays
    ("så er " + "jeg er statisk " * 7 + "nå", 2.0, "så er jeg er statisk nå"),
    ("Hei på deg.", 1.0, "Hei på deg."),
])
def test_what_is_kept_of_a_reading_that_repeats(text, ratio, want):
    got, cut = norwegian.settled(text.strip(), ratio)
    assert got == want and "×" not in got and cut == (got != text.strip())


def test_of_several_repeating_readings_the_whole_one_counts():
    runaway = "så fint " + "og " * 50
    at = lambda **by: lambda s, e, t: runaway if e - s > 9 else by.get(f"t{t * 10:.0f}", runaway) if s < 12 else "hei"
    first = lambda f: (lambda g: (g["parts"][0][2], g["cut"]))(_read(f, quiet=[(15, 15.1)])[0])
    few = "Ja. Ja. Ja. Ja."
    assert first(at(t2=few)) == first(at(t4=few)) == (few, False)                # before a cut one
    assert first(at(t0=LOOP, t2=LOOP)) == ("så fint og", True)                # and a cut one before none
    assert first(at(t0=LOOP, t2=LOOP, t4=LOOP)) == ("", True)


def test_a_clip_too_short_to_halve_is_read_whole_again():
    got, calls = _read(LOOP, 10.0, 10.02)
    assert got["parts"] == [(10.0, 10.02, "")] and got["cut"] and [c[2] for c in calls] == [0.0, 0.0, 0.2, 0.4]


def test_a_clip_at_the_very_end_of_the_sound_can_be_halved():
    got, _ = _read(lambda s, e, t: LOOP if e - s > 5 else "hei", 54.0, 60.3)
    assert [p[2] for p in got["parts"]] == ["hei", "hei"]
    assert _read(LOOP, 59.9, 62.0)[0]["parts"] == [(59.9, 62.0, "")]             # a turn can run past it


class Pieces:
    def __init__(self, *ps):
        self.ps = list(ps)

    def times(self, clip, text):
        return self.ps


def _timed(ps, text, start=10.0, end=20.0, clip=(9.6, 20.4)):
    return norwegian.timed(Pieces(*ps), Sound(), [(*clip, text)], start, end)


def test_word_times_are_the_recordings_and_stay_inside_the_turn():
    got = _timed([(" Hei", 0.0, 0.3), (" på", 0.5, 1.0), (" deg", 10.5, 10.7), (".", 10.7, 10.8)], "Hei på deg.")
    assert got == [dict(text="Hei", start=10.0, end=10.0), dict(text="på", start=10.1, end=10.6),
                   dict(text="deg.", start=20.0, end=20.0)]


def test_a_full_stop_timed_far_behind_its_word_does_not_stretch_it():
    got = _timed([(" Hei", 1.0, 1.4), (".", 1.4, 7.0), (" «", 7.0, 8.0), ("Nå", 8.0, 8.2), ("»", 8.2, 9.0)], "Hei. «Nå»")
    assert got == [dict(text="Hei.", start=10.6, end=11.0), dict(text="«Nå»", start=17.6, end=17.8)]
    assert _timed([(" ...", 1.0, 1.4)], "...") == [dict(text="...", start=10.6, end=11.0)]


def test_pieces_of_one_word_are_put_together():
    got = _timed([(" E", 1.0, 1.2), ("-post", 1.2, 1.6), (" nå", 2.0, 2.2)], "E-post nå")
    assert got == [dict(text="E-post", start=10.6, end=11.2), dict(text="nå", start=11.6, end=11.8)]


def test_word_times_that_do_not_fit_the_text_are_left_out():
    assert _timed([(" Hei", 0.5, 0.8)], "Hei på deg") == []
    assert _timed([], "Hei") == []


def test_halves_are_timed_each_in_its_own_place():
    got = norwegian.timed(Reader(), Sound(), [(10.0, 12.0, "en to"), (12.0, 16.0, "tre fire")], 10.0, 16.0)
    assert [(w["text"], w["start"], w["end"]) for w in got] == [
        ("en", 10.0, 11.0), ("to", 11.0, 12.0), ("tre", 12.0, 14.0), ("fire", 14.0, 16.0)]
    got = norwegian.timed(Reader(), Sound(), [(10.0, 12.0, ""), (12.0, 16.0, "tre fire")], 10.0, 16.0)
    assert [w["text"] for w in got] == ["tre", "fire"]


@pytest.mark.parametrize("text", [CREDIT, CREDIT + ".", "Undertekster av Ai-Media", "Norske tekster av Nicolai Winther",
                                  "Tekstet av Kari Nordmann", "Teksting av Nicolai", f"{CREDIT} {CREDIT}",
                                  f"{CREDIT}. {CREDIT}."])
def test_a_subtitle_credit_is_made_up(text):
    assert norwegian.made_up(text, []) and norwegian.made_up(text, _w("tack"))


@pytest.mark.parametrize("text", ["Teksting", "Teksting.", "Undertekster", "Textning", "Teksting av", "Undertekster av",
                                  "Teksting Nicolai Winther", "Teksting Winther", "Undertekster AI",
                                  "Undertekster av-Media", "Undertekster-Media", "Teksting Teksting",
                                  f"Teksting. {CREDIT}"])
def test_a_credit_cut_short_is_made_up_unless_parakeet_heard_about_text(text):
    assert norwegian.made_up(text, []) and norwegian.made_up(text, _w("so what happened then"))
    for heard in ("textning", "undertexter", "tekst", "text"):
        assert not norwegian.made_up(text, _w(heard))


@pytest.mark.parametrize("credit", [CREDIT, CREDIT + ".", f"{CREDIT} {CREDIT}", "Undertekster av Ai-Media"])
def test_a_full_credit_after_speech_is_cut(credit):
    assert norwegian.spoken_part(f"Tross omreis. {credit}", _w("Dräv som reis")) == "Tross omreis."
    assert norwegian.spoken_part(credit, []) == ""
    said = f"Hva gjør du? {credit}"
    assert norwegian.spoken_part(said, _w("vad gör du textning av")) == said


@pytest.mark.parametrize("text", ["Tross omreis. Teksting", "Ha det. Takk for at du så på!", f"Hun nevnte {CREDIT}",
                                  f"Han leste: {CREDIT} og resten.", "Hva? Teksting av filmer.",
                                  f"{CREDIT} Så begynte vi."])
def test_anything_less_certain_stays_after_speech(text):
    assert norwegian.spoken_part(text, []) == text


@pytest.mark.parametrize("text", ["Takk for at du så på!", "Takk for at du så med!", "Takk for at du var med.", "takk for at dere så på"])
def test_a_thanks_is_made_up_unless_parakeet_heard_one(text):
    assert norwegian.made_up(text, [])
    assert norwegian.made_up(text, _w("so what happened then"))
    for heard in ("tack för att du", "Takk", "thanks for", "tak"):
        assert not norwegian.made_up(text, _w(heard))


@pytest.mark.parametrize("text", ["Takk.", "Tusen takk for at du kom hit.", f"Tross omreis. {CREDIT}", "Tekstet",
                                  "Teksting av filmer er dyrt", "Hun hadde ansvar for teksting av Nicolai Winther",
                                  "Takk for at du så på meg", CREDIT + " og resten av laget"])
def test_real_speech_is_not(text):
    assert not norwegian.made_up(text, [])


# --- sound without words ------------------------------------------------------------------

def test_a_hole_is_voice_without_a_word():
    ws = lambda *ts: [dict(text=t, start=s, end=e) for t, s, e in ts]
    find = lambda said, quiet=(), least=3.0: norwegian.holes(
        type("S", (Sound,), dict(quiet=quiet))(), said, 10.0, 20.0, least)
    assert find(ws(("ja", 10, 11), ("nei", 14, 17.1))) == [(11, 14, 3.0)]        # between two words, not the 2.9 s after them
    assert find(ws(("ja", 13, 17))) == [(10.0, 13, 3.0), (17, 20.0, 3.0)]        # and before the first and after the last
    assert find(ws(("ja", 13, 17)), quiet=[(11, 11.5)]) == [(17, 20.0, 3.0)]     # a pause doesn't count
    assert find(ws(("ja", 10, 11), ("...", 13, 15), ("nei", 17, 20))) == [(11, 17, 6.0)]     # nor do dots
    assert find(ws(("ja", 10, 18), ("a", 11, 12), ("nei", 19, 20))) == []        # words may overlap
    assert find([]) == [(10.0, 20.0, 10.0)]


def _put(said, again="så går vi", parts=None, quiet=(), langs=None, u=(), v=()):
    """``put_down`` for a turn from 10 to 30 s whose reading gave the words ``said`` as (text, start, end) by the
    recording's time; ``again`` is what a hole's reading gives. The words found there are spread over the hole."""
    r = Reader(lambda s, e, t: again, langs)
    even, clip = r.times, [9.6, 30.4]
    parts = parts or [(*clip, " ".join(t for t, _, _ in said))]
    spans = [p[:2] for p in parts]
    r.times = lambda c, text: even(c, text) if c not in spans else [
        (" " + t, s - c[0], e - c[0]) for t, s, e in said if c[0] <= s < c[1]]
    c = dict(start=10.0, end=30.0, spk="s0", clip=clip)
    return norwegian.put_down(r, type("S", (Sound,), dict(quiet=quiet))(), c, parts, list(u), list(v)), r


def test_a_hole_is_read_once_more_and_its_words_go_where_they_belong():
    got, r = _put([("hei", 10, 14), ("deg", 17, 30)])
    assert r.spans == [(14, 17)] and r.calls == [(14, 17, 0.0)]                  # checked and read, by itself, once
    assert [(t["start"], t["end"], t["spk"], t["text"]) for t in got["turns"]] == [
        (10.0, 30.0, "s0", "hei så går vi deg")]
    ws = got["turns"][0]["words"]
    assert [(w["text"], w["start"]) for w in ws] == [("hei", 10), ("så", 14), ("går", 15), ("vi", 16), ("deg", 17)]
    assert got["holes"] == [dict(start=14, end=17, seconds=3.0, english=False, text="så går vi")]
    assert got["clips"] == [[9.6, 30.4]] and got["unread"] == 0
    got, _ = _put([("hei", 10, 14), ("...", 15, 15.2), ("deg", 17, 30)])
    assert got["turns"][0]["text"] == "hei så går vi deg"                        # in the place of the dots


def test_two_holes_each_get_their_own_words():
    got, r = _put([("hei", 13, 14), ("deg", 17, 27)], "nå da")
    assert r.spans == [(10.0, 13), (14, 17), (27, 30.0)]
    assert got["turns"][0]["text"] == "nå da hei nå da deg nå da" and len(got["turns"]) == 1


def test_a_short_rest_is_a_breath():
    assert _put([("hei", 10, 29.1)])[0]["holes"] == [] and len(_put([("hei", 10, 29.0)])[0]["holes"]) == 1


@pytest.mark.parametrize("again", ["", "...", LOOP, "ikke sant ikke sant ikke sant", ("så går vi", 2.5), CREDIT,
                                   "Takk for at du så på!"])
def test_a_hole_whose_reading_is_no_use_ends_the_sentence(again):
    got, r = _put([("hei", 10, 14), ("deg", 19, 30)], again)
    assert len(r.calls) == 1                                                     # no second try
    assert [(t["start"], t["end"], t["text"]) for t in got["turns"]] == [(10.0, 14.0, "hei"), (19.0, 30.0, "deg")]
    assert [[w["text"] for w in t["words"]] for t in got["turns"]] == [["hei"], ["deg"]]
    assert got["unread"] == 5.0 and got["holes"][0]["text"] == ""
    assert got["clips"] == [[9.6, 30.4]]                                         # what Parakeet made of it still goes
    got, _ = _put([("hei", 10, 14), ("deg", 17, 30)], again)
    assert len(got["turns"]) == 2 and got["unread"] == 3.0
    got, _ = _put([("hei", 10, 14), ("deg", 16.9, 30)], again)
    assert len(got["turns"]) == 1 and got["unread"] == 2.9 and got["holes"]      # under REST the sentence goes on


def test_every_hole_that_stays_without_words_is_unread():
    said = [("hei", 10, 12), ("deg", 14, 20), ("og", 24, 28.5)]                  # two, four and one and a half seconds
    got, _ = _put(said, "")
    assert [h["seconds"] for h in got["holes"]] == [2.0, 4.0, 1.5] and got["unread"] == 7.5
    assert len(got["turns"]) == 2                                                # only the long one divides them
    got, r = _put(said)
    assert got["unread"] == 0.0
    whole, r.times = r.times, lambda c, text: whole(c, text) if text != "så går vi" else [(" noe", 0.0, 0.5)]
    c = dict(start=10.0, end=30.0, spk="s0", clip=[9.6, 30.4])                   # a reading its word times don't fit
    got = norwegian.put_down(r, Sound(), c, [(9.6, 30.4, "hei deg og")], [], [])
    assert [h["text"] for h in got["holes"]] == [""] * 3 and got["unread"] == 7.5
    got, _ = _put([("hei", 10, 29.5)], parts=[(9.6, 28.0, "hei"), (28.0, 30.4, "")])
    assert got["unread"] == 2.0                                                  # a half without text


def test_dots_by_themselves_never_make_a_turn():
    got, _ = _put([("hei", 10, 14), ("...", 30, 30)], "")
    assert [(t["start"], t["end"], t["text"]) for t in got["turns"]] == [(10.0, 14, "hei")] and got["unread"] == 16.0
    got, r = _put([("hei", 10, 14), ("...", 13.8, 25), ("deg", 25, 30)], "")
    assert [(t["end"], t["text"]) for t in got["turns"]] == [(14, "hei ..."), (30.0, "deg")]
    assert [w["end"] for w in got["turns"][0]["words"]] == [14, 14]              # its end isn't past the turn's
    r.times = lambda c, text: [(" så", 0.0, 1.0), (" –", 5.0, 5.0)] if text == "så –" else [
        (" hei", 0.4, 4.4), (" deg", 15.4, 20.4)]
    r.says = lambda s, e, t: "så –"
    c = dict(start=10.0, end=30.0, spk="s0", clip=[9.6, 30.4])
    got = norwegian.put_down(r, Sound(), c, [(9.6, 30.4, "hei deg")], [], [])
    assert [(t["start"], t["end"], t["text"]) for t in got["turns"]] == [(10.0, 15.0, "hei så"), (25.0, 30.0, "deg")]


def test_words_stay_inside_a_turn_that_isnt_on_a_millisecond():
    ws = norwegian.timed(Reader(), Sound(), [(0.0, 5.0, "hei")], 0.1234, 4.5678)
    assert [(w["start"], w["end"]) for w in ws] == [(0.1234, 4.5678)]


def test_a_hole_after_the_last_word_ends_the_turn_there():
    got, _ = _put([("hei", 10, 14), ("deg", 14, 20)], "")
    assert [(t["start"], t["end"], t["text"]) for t in got["turns"]] == [(10.0, 20.0, "hei deg")] and got["unread"] == 10.0
    got, _ = _put([("hei", 24, 25), ("deg", 25, 30)], "")
    assert [(t["start"], t["end"], t["text"]) for t in got["turns"]] == [(24.0, 30.0, "hei deg")]


def test_a_hole_keeps_a_thanks_that_parakeet_heard():
    thanks = "Takk for at du så på!"
    assert _put([("hei", 10, 14), ("deg", 19, 30)], thanks, v=_w("tack för att", 15.0))[0]["holes"][0]["text"] == thanks
    assert _put([("hei", 10, 14), ("deg", 19, 30)], thanks, v=_w("tack för att", 20.0))[0]["holes"][0]["text"] == ""


def test_somebody_elses_english_in_a_hole_stays_theirs():
    said = [("hei", 10, 14), ("deg", 19, 28)]
    got, r = _put(said, langs=lambda s, e: dict(EN))
    assert r.calls == [] and len(got["turns"]) == 2 and got["unread"] == 0.0     # not read as Norwegian, nor missed
    assert got["clips"] == [[9.6, 14], [19, 28]]                                 # and Parakeet's words stay, to the margin
    got, _ = _put([("hei", 12, 30)], langs=lambda s, e: dict(EN))
    assert got["clips"] == [[12, 30.4]]
    mixed = lambda s, e: dict(no=0.8, en=0.15)
    assert _put(said, langs=mixed)[0]["holes"][0]["english"] is False
    got, _ = _put(said, langs=mixed, u=_w(FOUR, 15.0), v=_w(FOUR, 15.0))         # both Parakeets heard it
    assert [h["english"] for h in got["holes"]] == [True, False] and got["clips"] == [[9.6, 14], [19, 30.4]]


def test_another_language_in_a_hole_does_not_count():
    got, _ = _put([("hei", 10, 14), ("deg", 19, 30)], langs=lambda s, e: dict(xx=0.98))
    assert got["holes"][0]["text"] == "så går vi"


def test_a_half_without_text_keeps_parakeets_words():
    got, r = _put([("hei", 10, 20)], parts=[(9.6, 20.0, "hei"), (20.0, 30.4, "")])
    assert [(t["start"], t["end"], t["text"]) for t in got["turns"]] == [(10.0, 20.0, "hei")]
    assert got["clips"] == [[9.6, 20.0]] and got["unread"] == 10.0 and r.calls == []
    got, _ = _put([("hei", 20, 30)], parts=[(9.6, 20.0, "..."), (20.0, 30.4, "hei")])
    assert [(t["start"], t["end"]) for t in got["turns"]] == [(20.0, 30.0)] and got["clips"] == [[20.0, 30.4]]


def test_a_word_without_a_length_still_makes_a_turn():
    got, _ = _put([("hei", 10, 10), ("deg", 30, 30)], "")
    assert [(t["start"], t["end"], t["text"]) for t in got["turns"]] == [(10.0, 10.05, "hei"), (29.95, 30.0, "deg")]
    assert got["unread"] == 20.0


def test_without_word_times_no_hole_is_looked_for():
    r = Reader()
    r.times = lambda clip, text: []
    c = dict(start=10.0, end=30.0, spk="s0", clip=[9.6, 30.4])
    got = norwegian.put_down(r, Sound(), c, [(9.6, 30.4, "hei på deg")], [], [])
    assert r.calls == r.spans == [] and got["holes"] == []
    assert got["turns"] == [dict(start=10.0, end=30.0, spk="s0", text="hei på deg", words=[])]


# --- the whole worker ---------------------------------------------------------------------

def _doc(*sents):
    """parakeet-mlx's shape from (start, text[, conf]): a word every 0.5 s, 0.4 s long."""
    out = []
    for start, text, *c in sents:
        toks = [dict(text=" " + w, start=round(start + i * 0.5, 2), end=round(start + i * 0.5 + 0.4, 2),
                     confidence=c[0] if c else 0.99) for i, w in enumerate(text.split())]
        out.append(dict(start=toks[0]["start"], end=toks[-1]["end"], text=" " + text, tokens=toks))
    return finish(out)


RTTM = "SPEAKER a.16k 1 {:.3f} {:.3f} <NA> <NA> {} <NA> <NA>\n"


@pytest.fixture
def job(monkeypatch, tmp_path):
    """``job(turns, reader, doc, *arguments)`` -> (exit status, OUT); ``turns`` go in as an RTTM."""
    monkeypatch.setattr(thai, "Audio", Sound)
    model = tmp_path / "whisper"
    model.mkdir()
    (model / "weights.safetensors").write_bytes(b"x")

    def go(turns, reader, doc=None, *more, v3=None, state="asked"):
        (tmp_path / "u.json").write_text(json.dumps(doc or _doc()), encoding="utf-8")
        if v3:
            (tmp_path / "v.json").write_text(json.dumps(v3), encoding="utf-8")
        args = [str(tmp_path / "a.wav"), str(tmp_path / "u.json"), str(tmp_path / "v.json") if v3 else "",
                str(tmp_path / "out.json"), "--model", str(model), "--state", state]
        if turns is not None:
            r = tmp_path / "a.rttm"
            r.write_text("".join(RTTM.format(s, e - s, spk) for s, e, spk in turns), encoding="utf-8")
            args += ["--rttm", str(r)]
        monkeypatch.setattr(norwegian, "Whisper", lambda d: reader.loads.append(d) or reader)
        out = tmp_path / "out.json"
        out.unlink(missing_ok=True)
        rc = norwegian.main(["run", *args, *map(str, more)])
        return rc, json.loads(out.read_text(encoding="utf-8")) if out.exists() else None
    go.dir = tmp_path
    return go


def test_a_run_writes_the_norwegian_turns_and_says_why(job, capsys):
    langs = lambda s, e: dict(EN) if 5 <= s < 10 else dict(NO)
    r = Reader(lambda s, e, t: "hei på deg" if s < 5 else "ha det bra", langs)
    rc, d = job([(0, 5, "s0"), (5, 10, "s1"), (10, 15, "s0"), (15.4, 15.9, "s0")], r,
                _doc((1.0, "hej på dig"), (6.0, "this is english", 0.9), (11.0, "ha det bra", 0.2)))
    assert rc == 0
    assert list(d) == ["norwegian", "state", "model", "turns_from", "turns", "clips", "stats", "debug"]
    assert (d["norwegian"], d["state"], d["model"], d["turns_from"]) == (True, "asked", "whisper-large-v3", "nemotron")
    assert [(t["start"], t["end"], t["spk"], t["text"]) for t in d["turns"]] == [
        (0.0, 5.0, "s0", "hei på deg"), (10.0, 15.9, "s0", "ha det bra")]
    assert [w["text"] for w in d["turns"][0]["words"]] == ["hei", "på", "deg"]
    assert d["clips"] == [[0.0, 5.0], [10.0, 16.3]]
    assert d["stats"] == dict(turns=2, seconds=10.9, checked=3, looped=0, repaired=0, shortened=0, given_up=0,
                              unread=0.0, all_turns=4, norwegian=3, clips=2, empty=0, made_up=0, untimed=0, holes=0,
                              filled=0)
    g = d["debug"]
    assert [(t["kind"], t["verdict"], t["why"]) for t in g["turns"]] == [
        ("no", "no", "norwegian"), ("sure", "en", "english"), ("no", "no", "norwegian"), ("", "no", "neighbour")]
    assert "p" in g["turns"][0] and "p" not in g["turns"][3]
    assert [(c["turns"], c["outcome"], c["text"]) for c in g["clips"]] == [
        ([0], "written", "hei på deg"), ([2, 3], "written", "ha det bra")]
    assert [w["surface"] for w in g["dropped"]] == ["hej", "på", "dig", "ha", "det", "bra"]
    assert r.spans == [(0.0, 5.0), (5.0, 10.0), (10.0, 15.0)]                    # the half second isn't checked
    assert capsys.readouterr().err.startswith("norwegian: 2 turns written (0.2 min), 3 of 4 nemotron turns Norwegian")


def test_the_stats_fill_the_summary(job):
    d = job([(0, 5, "s0")], Reader())[1]
    fields = ("turns", "seconds", "checked", "looped", "repaired", "given_up")
    s = NorwegianSummary(ran=True, state=d["state"], **{k: d["stats"][k] for k in fields})
    assert (s.turns, s.seconds, s.checked) == (1, 5.0, 1)


def test_no_norwegian_is_no_failure(job, capsys):
    r = Reader(langs=lambda s, e: dict(EN))
    rc, d = job([(0, 5, "s0")], r, _doc((1.0, "hello there")))
    assert rc == 0 and d["norwegian"] is False and d["turns"] == d["clips"] == d["debug"]["dropped"] == []
    assert d["stats"]["checked"] == 1 and r.calls == []
    assert capsys.readouterr().err.startswith("norwegian: no turns written")


def test_a_recording_without_speech_loads_no_model(job, monkeypatch):
    monkeypatch.setattr(thai, "Audio", type("S", (Sound,), dict(quiet=[(0, 60)])))
    r = Reader()
    rc, d = job(None, r)
    assert rc == 0 and d["norwegian"] is False and d["stats"]["all_turns"] == 0 and r.loads == []


def test_a_missing_model_is_a_failure_that_says_so(job, capsys):
    (job.dir / "whisper" / "weights.safetensors").unlink()
    r = Reader()
    rc, d = job([(0, 5, "s0")], r)
    assert rc == 1 and d is None and r.loads == []
    err = capsys.readouterr().err
    assert err == "norwegian: no Whisper model in 'whisper' (--model)\n"
    (job.dir / "whisper" / "weights.npz").write_bytes(b"x")                      # the older name for them
    assert job([(0, 5, "s0")], r)[0] == 0


def test_a_failure_leaves_no_result(job):
    def broken(s, e, t):
        raise RuntimeError("no memory")
    with pytest.raises(RuntimeError):
        job([(0, 5, "s0")], Reader(broken))
    assert not (job.dir / "out.json").exists()


def test_the_result_appears_whole_or_not_at_all(job, monkeypatch):
    seen = []
    real = norwegian.os.replace
    monkeypatch.setattr(norwegian.os, "replace", lambda a, b: seen.append(
        (Path(b).exists(), json.loads(Path(a).read_text(encoding="utf-8"))["norwegian"])) or real(a, b))
    assert job([(0, 5, "s0")], Reader())[0] == 0
    assert seen == [(False, True)] and not list(job.dir.glob("*.part"))


def test_the_same_recording_gives_the_same_result_twice(job):
    says = lambda s, e, t: LOOP if e - s > 5 else "hei"
    a, b = (job([(0, 5, "s0"), (6, 9, "s1")], Reader(says), _doc((1.0, "hej")))[1] for _ in range(2))
    assert a == b and a["stats"]["repaired"] == 1


def test_a_turn_that_is_given_up_keeps_parakeets_words(job):
    r = Reader(lambda s, e, t: LOOP if s < 5 else "ha det")
    doc = _doc((1.0, "hej på dig"), (11.0, "ha det bra"))
    d = job([(0, 5, "s0"), (10, 15, "s0")], r, doc)[1]
    assert [t["text"] for t in d["turns"]] == ["ha det"] and d["clips"] == [[9.6, 15.4]]
    assert {k: d["stats"][k] for k in ("looped", "repaired", "given_up", "turns", "clips")} == dict(
        looped=1, repaired=0, given_up=1, turns=1, clips=2)
    c = d["debug"]["clips"][0]
    assert c["outcome"] == "given_up" and c["text"] == ""
    assert [x["temperature"] for x in c["calls"]] == [0.0] + [0.0, 0.2, 0.4] * 2
    assert d["stats"]["unread"] == 0.0                                           # that's for the clips that were written
    assert [w["surface"] for w in d["debug"]["dropped"]] == ["ha", "det", "bra"]
    assert [s["text"] for s in norwegian.merge(doc, d)[0]["sentences"]] == [" hej på dig", " ha det"]


@pytest.mark.parametrize("text, outcome", [("", "empty"), ("...", "empty"), (CREDIT, "made_up"),
                                           ("Takk for at du så på!", "made_up")])
def test_parakeets_words_stay_where_whisper_wrote_nothing(job, text, outcome):
    """A short English answer between Norwegian turns is called Norwegian; when Whisper then finds none, it stays."""
    doc = _doc((1.0, "hej på dig"), (5.1, "sure"), (6.0, "ha det bra"))
    says = lambda s, e, t: text if s == 5 else "ha det"
    d = job([(0, 5, "s0"), (5, 5.8, "s1"), (6, 9, "s0")], Reader(says), doc)[1]
    assert [t["text"] for t in d["turns"]] == ["ha det"] * 2 and d["stats"][outcome] == 1
    assert d["debug"]["clips"][1]["outcome"] == outcome and d["clips"] == [[0.0, 5.0], [5.8, 9.4]]
    assert [s["text"] for s in norwegian.merge(doc, d)[0]["sentences"]] == [" ha det", " sure", " ha det"]
    d = job([(0, 5, "s0")], Reader(text), _doc((1.0, "så var")))[1]
    assert d["norwegian"] is False and d["clips"] == d["debug"]["dropped"] == [] and d["stats"]["unread"] == 0.0


def test_a_reading_with_a_runaway_repeat_is_written_without_it(job):
    r = Reader(lambda s, e, t: "Det er fint. " + "Ja. " * 40)
    d = job([(0, 5, "s0"), (10, 15, "s0")], r)[1]
    assert [t["text"] for t in d["turns"]] == ["Det er fint. Ja. Det er fint. Ja."] * 2
    assert {k: d["stats"][k] for k in ("looped", "repaired", "shortened", "given_up")} == dict(
        looped=2, repaired=0, shortened=2, given_up=0)
    d = job([(0, 5, "s0")], Reader(lambda s, e, t: LOOP if e - s > 5 else CREDIT))[1]    # its halves give nothing
    assert {k: d["stats"][k] for k in ("looped", "repaired", "shortened", "given_up", "made_up")} == dict(
        looped=1, repaired=0, shortened=0, given_up=0, made_up=1)
    assert d["turns"] == d["clips"] == []


def test_the_sound_under_a_cut_credit_is_read_again(job):
    class Early(Reader):                             # the words that are left end where they were said, at 2 s
        def times(self, clip, text):
            return super().times((clip[0], clip[0] + 2.0) if clip[0] == 0 else clip, text)
    says = lambda again: Early(lambda s, e, t: again if s else f"hei på deg. {CREDIT}")
    d = job([(0, 5, "s0")], says("ha det bra"), _doc((0.2, "hej")))[1]
    assert [t["text"] for t in d["turns"]] == ["hei på deg. ha det bra"] and d["stats"]["filled"] == 1
    assert d["stats"]["unread"] == 0.0
    d = job([(0, 5, "s0")], says(CREDIT), _doc((0.2, "hej")))[1]                 # nothing there but the credit again
    assert [t["text"] for t in d["turns"]] == ["hei på deg."] and d["stats"]["unread"] == 3.0


def test_a_half_that_is_a_credit_isnt_written(job):
    r = Reader(lambda s, e, t: LOOP if e - s > 5 else CREDIT if s else "hei på deg")
    d = job([(0, 5, "s0")], r, _doc((0.2, "hej"), (4.0, "sure")))[1]
    assert [t["text"] for t in d["turns"]] == ["hei på deg"] and d["stats"]["repaired"] == 1
    assert [w["surface"] for w in d["debug"]["dropped"]] == ["hej"]
    r = Reader(lambda s, e, t: LOOP if e - s > 5 else "Takk for at du så på!" if s else "takk skal du ha")
    d = job([(0, 5, "s0")], r, _doc((0.2, "tack")))[1]                           # thanked in the first half only
    assert [t["text"] for t in d["turns"]] == ["takk skal du ha"]


def test_a_run_counts_its_holes(job):
    def early(clip, text):                                                       # the words end with the turn's fifth second
        return [(" " + w, i, i + 1.0) for i, w in enumerate(text.split())]
    r = Reader(lambda s, e, t: "en to tre fire fem" if s in (0, 20) else "" if s > 20 else "seks sju")
    r.times = early
    d = job([(0, 9, "s0"), (20.4, 29, "s1")], r, _doc((1.0, "ett två"), (27.0, "sätters sätters")))[1]
    assert [(t["start"], t["end"], t["text"]) for t in d["turns"]] == [
        (0.0, 9.0, "en to tre fire fem seks sju"), (20.4, 25.0, "en to tre fire fem")]
    assert {k: d["stats"][k] for k in ("turns", "clips", "holes", "filled", "unread")} == dict(
        turns=2, clips=2, holes=2, filled=1, unread=6.0)
    assert d["debug"]["clips"][0]["text"] == "en to tre fire fem seks sju"
    assert [h["text"] for c in d["debug"]["clips"] for h in c["holes"]] == ["seks sju", ""]
    assert [w["surface"] for w in d["debug"]["dropped"]] == ["ett", "två", "sätters", "sätters"]


def test_a_thanks_that_v3_heard_too_is_written(job):
    r = Reader("Takk for at du så på!")
    assert job([(0, 5, "s0")], r, _doc((1.0, "så")), v3=_doc((1.0, "tack för att du")))[1]["norwegian"] is True
    assert job([(0, 5, "s0")], r, _doc((1.0, "så")), v3=_doc((9.0, "tack för att du")))[1]["norwegian"] is False


def test_words_without_times_are_counted(job):
    r = Reader()
    r.times = lambda clip, text: []
    d = job([(0, 5, "s0")], r)[1]
    assert d["turns"][0]["words"] == [] and d["turns"][0]["text"] == "hei på deg" and d["stats"]["untimed"] == 1


def test_the_gap_repairs_words_come_in_apart(job):
    langs = lambda s, e: dict(no=0.4, en=0.3, sv=0.2)
    before = _doc((20.0, "hello"))
    after = _doc((1.0, "you know", 0.96), (20.0, "hello"))
    f = job.dir / "reread.json"
    f.write_text(json.dumps(norwegian.added(before, after)), encoding="utf-8")
    d = job([(0, 5, "s0")], Reader(langs=langs), before, "--reread", f, v3=before, state="forced")[1]
    assert d["debug"]["turns"][0]["why"] == "english-reread" and d["norwegian"] is False
    assert job([(0, 5, "s0")], Reader(langs=langs), before, v3=before, state="forced")[1]["norwegian"] is True


def test_excluded_stretches_are_neither_checked_nor_read(job):
    f = job.dir / "thai.json"
    f.write_text("[[3.0, 6.0]]", encoding="utf-8")
    r = Reader()
    d = job([(0, 10, "s0")], r, _doc((4.0, "sawasdee")), "--exclude", f)[1]
    assert r.spans == [(0.0, 3.0), (6.0, 10.0)] and [c[:2] for c in r.calls] == [(0.0, 3.0), (6.0, 10.4)]
    assert d["debug"]["dropped"] == []


def test_without_speaker_turns_they_come_from_pauses(job, monkeypatch):
    monkeypatch.setattr(thai, "Audio", type("S", (Sound,), dict(dur=10.0, quiet=[(4.0, 6.0)])))
    d = job(None, Reader())[1]
    assert d["turns_from"] == "energy" and [(t["start"], t["end"], t["spk"]) for t in d["turns"]] == [
        (0.0, 4.0, "vad"), (6.0, 10.0, "vad")]


@pytest.mark.parametrize("trouble", ["fails", "nobody", "broken", "refused"])
def test_a_diarizer_in_trouble_means_pauses_too(job, monkeypatch, capsys, trouble):
    from audiointake import proc
    monkeypatch.setattr(thai, "Audio", type("S", (Sound,), dict(dur=10.0)))
    seen = []

    def run(cmd, **kw):
        seen.append(cmd)
        if trouble == "refused":
            raise proc.NotAllowed("no")
        Path(cmd[cmd.index("--output") + 1]).write_text("SPEAKER nonsense\n" if trouble == "broken" else "",
                                                        encoding="utf-8")
        return proc.Completed(1 if trouble == "fails" else 0, b"", [])
    monkeypatch.setattr(proc, "run", run)
    fa = job.dir / "fluidaudiocli"
    fa.write_text("#!/bin/sh\n", encoding="utf-8")
    fa.chmod(0o755)
    rc, d = job(None, Reader(), None, "--fluidaudio", fa, "--nemotron", job.dir)
    assert rc == 0 and len(seen) == 1 and d["turns_from"] == "energy" and d["norwegian"] is True


def test_the_diarizers_turns_are_used(job, monkeypatch):
    from audiointake import proc

    def run(cmd, **kw):
        assert kw["allowed"] == {fa}
        Path(cmd[cmd.index("--output") + 1]).write_text((FIX / "diar-2.rttm.txt").read_text(encoding="utf-8"),
                                                        encoding="utf-8")
        return proc.Completed(0, b"", [])
    monkeypatch.setattr(proc, "run", run)
    fa = job.dir / "fluidaudiocli"
    fa.write_text("#!/bin/sh\n", encoding="utf-8")
    fa.chmod(0o755)
    d = job(None, Reader(), None, "--fluidaudio", fa, "--nemotron", job.dir)[1]
    assert d["turns_from"] == "nemotron" and "vad" not in {t["spk"] for t in d["turns"]}


@pytest.mark.parametrize("more, says", [
    (["--fluidaudio", "/x/fa"], "go together"), (["--nemotron", "/x"], "go together"),
    (["--fluidaudio", "fa", "--nemotron", "/x"], "absolute path")])
def test_the_diarizers_arguments(capsys, more, says):
    with pytest.raises(SystemExit) as e:
        norwegian.main(["run", "a", "b", "", "c", "--model", "m", "--state", "asked", *more])
    assert e.value.code == 2 and says in capsys.readouterr().err


def test_the_state_is_one_of_two(capsys):
    with pytest.raises(SystemExit):
        norwegian.main(["run", "a", "b", "", "c", "--model", "m", "--state", "auto"])
    with pytest.raises(ValueError, match="state"):
        norwegian.run("a", "b", "", "c", model="m", state="auto")


# --- the model ----------------------------------------------------------------------------

@pytest.fixture
def mlx(monkeypatch):
    """Stand-ins for mlx and mlx_whisper with the real one's cached model; ``done`` is what happened, in order."""
    done = []
    names = ("mlx", "mlx.core", "mlx_whisper", "mlx_whisper.load_models", "mlx_whisper.tokenizer",
             "mlx_whisper.transcribe", "mlx_whisper.audio", "mlx_whisper.decoding", "mlx_whisper.timing")
    m = {n: types.ModuleType(n) for n in names}
    core = m["mlx.core"]
    core.float16, core.set_cache_limit = "float16", lambda n: done.append(("limit", n))
    core.stack = lambda xs: types.SimpleNamespace(astype=lambda d: xs)
    core.random = types.SimpleNamespace(seed=lambda n: done.append(("seed", n)))
    m["mlx"].core = core

    class Model:
        is_multilingual, num_languages, dims = True, 100, types.SimpleNamespace(n_text_layer=32, n_mels=128)

        def set_alignment_heads(self, heads):
            done.append(("heads", np.asarray(heads).tolist()))

    def load_model(path, dtype):
        done.append(("load", path, dtype))
        return Model()
    m["mlx_whisper.load_models"].load_model = load_model

    class ModelHolder:
        model = model_path = None

        @classmethod
        def get_model(cls, path, dtype):
            if cls.model is None or path != cls.model_path:
                cls.model, cls.model_path = load_model(path, dtype), path
            return cls.model
    m["mlx_whisper.transcribe"].ModelHolder = ModelHolder

    def transcribe(clip, *, path_or_hf_repo, **kw):
        ModelHolder.get_model(path_or_hf_repo, core.float16)
        done.append(("read", clip, kw))
        return dict(text=" hei på deg ", segments=[dict(compression_ratio=0.9), dict(compression_ratio=1.5)])
    m["mlx_whisper"].transcribe = transcribe
    m["mlx_whisper.tokenizer"].get_tokenizer = lambda multilingual, **kw: done.append(("tokenizer", kw)) or \
        types.SimpleNamespace(encode=lambda t: t.split())
    mel = types.SimpleNamespace(astype=lambda d: "mel")
    m["mlx_whisper.audio"].log_mel_spectrogram = lambda clip, n_mels: mel
    m["mlx_whisper.audio"].pad_or_trim = lambda x, n, axis: x
    m["mlx_whisper.audio"].HOP_LENGTH, m["mlx_whisper.audio"].N_FRAMES = 160, 3000
    m["mlx_whisper.decoding"].detect_language = lambda model, mels, tok: (None, [dict(NO) | dict(en=0.1, nn=0.0, sv=0.0,
                                                                                               da=0.0) for _ in mels])
    m["mlx_whisper.timing"].find_alignment = lambda model, tok, toks, mel, frames: done.append(("times", frames)) or [
        types.SimpleNamespace(word=" " + w, start=np.float32(i), end=np.float32(i + 0.5)) for i, w in enumerate(toks)]
    for n, x in m.items():
        monkeypatch.setitem(sys.modules, n, x)
    return done


def test_whisper_is_loaded_once_for_the_check_and_the_reading(mlx, monkeypatch, tmp_path):
    monkeypatch.setattr(thai, "Audio", type("S", (Sound,), dict(quiet=[(2.5, 5), (9, 12)])))    # silent after the words
    (tmp_path / "weights.safetensors").write_bytes(b"x")
    (tmp_path / "u.json").write_text(json.dumps(_doc()), encoding="utf-8")
    (tmp_path / "a.rttm").write_text(RTTM.format(0, 5, "a") + RTTM.format(7, 5, "b"), encoding="utf-8")
    assert norwegian.main(["run", str(tmp_path / "a.wav"), str(tmp_path / "u.json"), "", str(tmp_path / "out.json"),
                           "--model", str(tmp_path), "--state", "asked", "--rttm", str(tmp_path / "a.rttm")]) == 0
    assert [x[0] for x in mlx if x[0] in ("load", "read")] == ["load", "read", "read"]
    assert mlx[:2] == [("limit", 1 << 30), ("load", str(tmp_path), "float16")]                # the cap comes first
    assert ("heads", [list(h) for h in norwegian.HEADS]) in mlx
    assert ("tokenizer", dict(num_languages=100, language="no", task="transcribe")) in mlx
    d = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert d["turns"][0]["words"][1] == dict(text="på", start=1.0, end=1.5)


def test_the_installed_whisper_reads_with_the_model_its_holder_has():
    """What the test above takes for granted. Read from the source, so it needs no Metal device."""
    spec = importlib.util.find_spec("mlx_whisper")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("mlx_whisper isn't installed here")
    src = (Path(list(spec.submodule_search_locations)[0]) / "transcribe.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "transcribe")
    calls = [ast.unparse(n) for n in ast.walk(fn) if isinstance(n, ast.Call)]
    assert "ModelHolder.get_model(path_or_hf_repo, dtype)" in calls
    assert not any("load_model" in c for c in calls)
    assert "mx.float16 if decode_options.get('fp16', True) else mx.float32" in ast.unparse(fn)


def test_how_whisper_is_asked(mlx):
    w = norwegian.Whisper(Path("/m/whisper"))
    assert w.read("clip", 0.0) == ("hei på deg", 1.5) and ("seed", 42) not in mlx
    assert mlx[-1] == ("read", "clip", dict(language="no", temperature=0.0, sample_len=440, verbose=None,
                                            condition_on_previous_text=False, without_timestamps=True))
    w.read("clip", 0.2)
    w.read("clip", 0.4)
    assert [x[0] for x in mlx[-4:]] == ["seed", "read", "seed", "read"] and mlx[-2] == ("seed", 42)   # every time


def test_word_times_are_asked_for_the_sound_there_is(mlx):
    w = norwegian.Whisper("/m/whisper")
    assert w.times([0] * 32000, "hei du") == [(" hei", 0.0, 0.5), (" du", 1.0, 1.5)]
    assert mlx[-1] == ("times", 200)
    assert w.times([0] * 16000 * 40, "hei") and mlx[-1] == ("times", 3000)
    n = len(mlx)
    assert w.times([0] * 32000, "a " * 441) == [] and len(mlx) == n              # more than its window takes


# --- into the transcript ------------------------------------------------------------------

def _result(turns, clips=None, turns_from="nemotron"):
    ts = [dict(start=s, end=e, spk=spk, text=text,
               words=[dict(text=w, start=s + i * 0.1, end=s + i * 0.1 + 0.1) for i, w in enumerate(text.split())])
          for s, e, spk, text in turns]
    return dict(turns=ts, clips=clips if clips is not None else [[t["start"], t["end"]] for t in ts],
                turns_from=turns_from)


def _texts(doc):
    return [(s["text"], s.get("lang")) for s in doc["sentences"]]


def test_nothing_written_changes_nothing():
    doc = _doc((3.0, "b"), (1.0, "a"))
    for clips in ([], [[0.0, 9.0]]):
        assert norwegian.merge(doc, _result([], clips))[0] is doc


def test_a_norwegian_turn_takes_the_place_of_parakeets_words():
    doc = _doc((0.0, "hello there"), (5.0, "hej på dig", 1.0), (9.0, "goodbye now", 0.1))
    was = copy.deepcopy(doc)
    got, gone = norwegian.merge(doc, _result([(4.9, 6.5, "s1", "hei på deg")]))
    assert gone == 3 and doc == was                                              # and the caller's stays as it was
    assert _texts(got) == [(" hello there", None), (" hei på deg", "nb"), (" goodbye now", None)]
    assert got["text"] == "hello there hei på deg goodbye now"
    s = got["sentences"][1]
    assert s == dict(start=4.9, end=6.5, text=" hei på deg", lang="nb", spk="s1", duration=1.6, tokens=[
        dict(text=" " + w, start=4.9 + i * 0.1, end=4.9 + i * 0.1 + 0.1) for i, w in enumerate(["hei", "på", "deg"])])
    assert got["sentences"][0] == was["sentences"][0] and got["sentences"][2] == was["sentences"][2]


def test_a_word_goes_by_its_middle():
    doc = _doc((0.0, "a b c d"))                                                 # middles at 0.2, 0.7, 1.2, 1.7
    got, gone = norwegian.merge(doc, _result([(0.8, 1.6, "s", "x")], [[0.7, 1.7]]))
    assert gone == 2 and _texts(got) == [(" a", None), (" x", "nb"), (" d", None)]


def test_a_word_goes_with_all_its_pieces():
    toks = [(" Fre", 0.0, 0.2), ("drik", 0.2, 0.9), (",", 0.9, 1.0), (" du", 1.2, 1.4), (".", 1.4, 1.5)]
    doc = finish([dict(start=0.0, end=1.5, text=" Fredrik, du.",
                       tokens=[dict(text=t, start=s, end=e, confidence=0.9) for t, s, e in toks])])
    assert norwegian.merge(doc, _result([(0.4, 0.6, "s", "x")], [[0.4, 0.6]]))[0]["text"] == "x du."
    got, gone = norwegian.merge(doc, _result([(0.7, 1.1, "s", "x")], [[0.7, 1.1]]))
    assert gone == 0 and got["text"] == "Fredrik, x du."                         # its middle is at 0.5


FAR = [(" vi", 0.0, 0.2), (" fått", 1.0, 1.4), (".", 7.0, 7.4)]                   # the stop is timed 6 s behind its word


def _far():
    return finish([dict(start=0.0, end=7.4, text=" vi fått.",
                        tokens=[dict(text=t, start=s, end=e, confidence=0.9) for t, s, e in FAR])])


def test_a_word_is_where_its_letters_are_and_not_its_full_stop():
    got, gone = norwegian.merge(_far(), _result([(0.9, 1.5, "s", "fått")]))
    assert gone == 1 and got["text"] == "vi fått"                                # not "fått" twice
    got, gone = norwegian.merge(_far(), _result([(3.0, 5.0, "s", "hei")]))       # the middle of the two lies here
    assert gone == 0 and got["text"] == "vi fått. hei"
    assert norwegian.lies([dict(text=" ...", start=2.0, end=3.0)]) == (2.0, 3.0)


def test_the_worker_places_a_word_by_its_letters_too(job):
    d = job([(0.8, 2.0, "s0"), (3.0, 5.0, "s1")], Reader(lambda s, e, t: "fått" if s < 2 else ""), _far())[1]
    assert [w["surface"] for w in d["debug"]["dropped"]] == ["fått."] and d["debug"]["dropped"][0]["end"] == 1.4
    langs = lambda s, e: dict(no=0.4, en=0.3, sv=0.2)                            # v3's words count for the check as well
    en = _doc((1.0, "you know"))
    far = copy.deepcopy(en)
    stop, toks = dict(text=".", start=20.0, end=20.4, confidence=0.99), far["sentences"][0]["tokens"]
    toks[:] = [toks[0], stop, toks[1], stop]
    for u, v in ((en, far), (far, en)):
        assert job([(0, 5, "s0")], Reader(langs=langs), u, v3=v)[1]["debug"]["turns"][0]["why"] == "english-words"


def test_a_full_stop_is_not_left_by_itself():
    toks = [(" Hej", 0.0, 0.4), (" .", 2.0, 2.1)]
    doc = finish([dict(start=0.0, end=2.1, text=" Hej .",
                       tokens=[dict(text=t, start=s, end=e) for t, s, e in toks])])
    got, gone = norwegian.merge(doc, _result([(0.0, 1.0, "s", "Hei.")]))
    assert gone == 1 and got["text"] == "Hei."


def test_norwegian_between_two_words_splits_the_sentence():
    doc = _doc((0.0, "before"), (0.5, "x"))
    doc["sentences"][0]["tokens"] += [dict(text=" after", start=8.0, end=8.4, confidence=0.9)]
    doc["sentences"][0].update(end=8.4, text=" before after", source="ultra")
    got, gone = norwegian.merge(finish([doc["sentences"][0]]), _result([(3.0, 5.0, "s", "nå")]))
    assert gone == 0 and _texts(got) == [(" before", None), (" nå", "nb"), (" after", None)]
    assert [s.get("source") for s in got["sentences"]] == ["ultra", None, "ultra"]            # and keeps its marks


def test_another_languages_sentences_are_never_touched():
    th = dict(start=1.0, end=3.0, text=" สวัสดี", lang="th", spk="s0")
    doc = finish([dict(th), *_doc((1.0, "hej"))["sentences"]])
    got, gone = norwegian.merge(doc, _result([(0.0, 5.0, "s1", "hei")]))
    assert gone == 1 and [s for s in got["sentences"] if s.get("lang") == "th"] == [dict(th, duration=2.0)]


def test_a_sentence_without_word_times_goes_only_when_all_of_it_is_covered():
    doc = finish([dict(start=1.0, end=3.0, text=" ett två"), dict(start=4.0, end=8.0, text=" tre")])
    got, gone = norwegian.merge(doc, _result([(1.0, 3.0, "s", "en to"), (5.0, 7.0, "s", "tre")]))
    assert gone == 2 and _texts(got) == [(" en to", "nb"), (" tre", None), (" tre", "nb")]


def test_what_stays_keeps_its_order_and_the_documents_other_keys():
    doc = dict(finish(_doc((5.0, "late"))["sentences"] + _doc((1.0, "early"))["sentences"], keep_order=True), extra=7)
    got = norwegian.merge(doc, _result([(8.0, 9.0, "s", "sist"), (0.0, 0.5, "s", "først")]))[0]
    assert got["extra"] == 7 and [t for t, _ in _texts(got)] == [" først", " late", " early", " sist"]


def test_turns_from_pauses_have_no_speaker_and_words_without_times_no_tokens():
    r = _result([(0.0, 5.0, "vad", "hei")], turns_from="energy")
    r["turns"][0]["words"] = []
    assert norwegian.merge(_doc((9.0, "x")), r)[0]["sentences"][0] == dict(
        start=0.0, end=5.0, text=" hei", lang="nb", duration=5.0)


def test_the_speaker_merge_reads_the_result():
    got = norwegian.merge(_doc((6.0, "hello there")), _result([(0.0, 5.0, "s0", "hei på deg")]))[0]
    assert [w for w in merge_speakers.seg_words(got["sentences"][0])]


def test_the_words_the_gap_repair_added_are_found_again():
    before = _doc((0.0, "ja ja nei"), (9.0, "slutt"))
    extra = _doc((4.0, "you know", 0.7))["sentences"]
    after = finish(copy.deepcopy(before["sentences"]) + extra)
    got = norwegian.added(before, after)
    assert [w["surface"] for w in got] == ["you", "know"] and got[0] == dict(
        surface="you", norm="you", start=4.0, end=4.4, conf=0.7)
    assert norwegian.added(before, before) == []
    assert [(w["surface"], w["end"]) for w in norwegian.added(before, finish(before["sentences"] + _far()["sentences"]))] == [
        ("vi", 0.2), ("fått.", 1.4)]                                             # each where its letters are
    twice = finish(copy.deepcopy(before["sentences"]) * 2)
    assert len(norwegian.added(before, twice)) == len(words(before))             # one for one, not by name


# --- its command, and stopping it ---------------------------------------------------------

def test_its_command_line():
    assert argv.norwegian("/t/python", "/w/a.wav", "/w/u.json", None, "/w/o.json", model="/m/w", state="asked") == [
        "/t/python", "-I", "-B", "-X", "utf8", "-m", "audiointake.steps.norwegian", "run", "/w/a.wav", "/w/u.json", "",
        "/w/o.json", "--model", "/m/w", "--state", "asked"]
    full = argv.norwegian("/t/python", "/w/a.wav", "/w/u.json", "/w/v.json", "/w/o.json", model="/m/w", state="forced",
                          reread="/w/r.json", exclude="/w/x.json", rttm="/w/a.rttm", fluidaudiocli="/t/fa",
                          diar_models="/m/n")
    assert full[8:12] == ["/w/a.wav", "/w/u.json", "/w/v.json", "/w/o.json"] and full[12:] == [
        "--model", "/m/w", "--state", "forced", "--reread", "/w/r.json", "--exclude", "/w/x.json", "--rttm",
        "/w/a.rttm", "--fluidaudio", "/t/fa", "--nemotron", "/m/n"]
    o = norwegian._parser().parse_args(full[7:])                                 # and the worker takes all of it
    assert (o.v3, o.state, o.reread, o.exclude, o.rttm, o.fluidaudio, o.nemotron) == (
        "/w/v.json", "forced", "/w/r.json", "/w/x.json", "/w/a.rttm", "/t/fa", "/m/n")


@pytest.mark.parametrize("bad", [dict(state="auto"), dict(fluidaudiocli="/t/fa"), dict(diar_models="/m/n"),
                                 dict(rttm="a.rttm"), dict(model="m"), dict(reread="r"), dict(exclude="x")])
def test_its_command_line_refuses(bad):
    with pytest.raises(ValueError):
        argv.norwegian("/t/python", "/w/a", "/w/u", None, "/w/o", **{**dict(model="/m/w", state="asked"), **bad})


def test_stopped_it_takes_its_diarizer_with_it(tmp_path):
    fa = _sleeper(tmp_path / "bin" / "fluidaudiocli", tmp_path / "pid")
    (tmp_path / "weights.safetensors").write_bytes(b"x")
    (tmp_path / "u.json").write_text('{"text": "", "sentences": []}', encoding="utf-8")
    tmpdir = tmp_path / "tmp"
    tmpdir.mkdir()
    rc, err = _stop_and_check(f"""
        import types
        from audiointake.steps import norwegian, thai
        thai.Audio = lambda wav: types.SimpleNamespace(dur=10.0)
        sys.exit(norwegian.main(["run", {str(tmp_path / 'a.wav')!r}, {str(tmp_path / 'u.json')!r}, "",
                                 {str(tmp_path / 'out.json')!r}, "--model", {str(tmp_path)!r}, "--state", "asked",
                                 "--fluidaudio", {str(fa)!r}, "--nemotron", {str(tmp_path)!r}]))
    """, tmp_path / "pid", tmpdir)
    assert rc == 128 + signal.SIGTERM, err
    assert list(tmpdir.iterdir()) == []                                          # its folder went too
    assert not (tmp_path / "out.json").exists()
