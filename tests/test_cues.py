"""How subtitles are cut (``audiointake.cues``): sentence ends, word times, line and time limits, Thai, and what
happens without word times. The files' layout is tested in tests/test_outputs.py."""
from __future__ import annotations

import json
import time
import unicodedata
from pathlib import Path

import pytest

from audiointake import cues, render
from audiointake.steps import merge_speakers

STEPS = Path(__file__).parent / "fixtures" / "steps"
RTTMS = [None, "diar-1", "diar-2", "diar-3", "diar-4"]
# made-up Thai without a space: marks above and below, vowels written before and after their consonant
THAI = "สวัสดีครับวันนี้เราจะประชุมเรื่องงบประมาณของโครงการใหม่และแผนงานสำหรับปีหน้าน้ำเปล่ากับที่นั่งเก้าอี้"


def said(text: str, start: float, step: float = 0.5, spoken: float = 0.5) -> dict:
    """A sentence whose words start every ``step`` seconds and last ``spoken``."""
    words = [[round(start + i * step, 2), round(start + i * step + spoken, 2), w] for i, w in enumerate(text.split())]
    return {"start": words[0][0], "end": words[-1][1], "text": text, "w": words}


def untimed(text: str, start: float, end: float) -> dict:
    return {"start": start, "end": end, "text": text}


def turn(text: str, start: float, end: float, label: str | None = None, display: str = "") -> dict:
    return {"label": label, "display": display, "start": start, "end": end, "text": text}


def cut(sentences: list[dict] | None, turns: list[dict] | None = None) -> list[cues.Cue]:
    """The cues of these sentences, in one turn unless ``turns`` says otherwise."""
    if turns is None:
        turns = [turn(" ".join(s["text"] for s in sentences), sentences[0]["start"], sentences[-1]["end"])]
    asr = None if sentences is None else {"sentences": sentences}
    got = cues.cues(asr, [render.as_turn(t) for t in turns])
    check(got, turns)
    return got


def shape(got: list[cues.Cue]) -> list[tuple]:
    return [(c.start, c.end, c.lines) for c in got]


def check(got: list[cues.Cue], turns: list[dict]) -> None:
    """What holds for every transcript."""
    for k, t in enumerate(turns):
        text = " ".join(" ".join(c.lines) for c in got if c.turn == k)
        assert "".join(text.split()) == "".join(t["text"].split())              # every word once, in order, in its turn
        if all(len(w) <= cues.LINE for w in t["text"].split()):
            assert text.split() == t["text"].split()
    assert all(1 <= len(c.lines) <= 2 and all(0 < len(x) <= 42 for x in c.lines) for c in got)
    assert all(0 < c.end - c.start <= 7000 for c in got)
    assert [c.first for c in got] == [i == 0 or got[i - 1].turn != c.turn for i, c in enumerate(got)]
    for a, b in zip(got, got[1:]):
        assert a.start < b.start and a.turn <= b.turn
        assert a.end <= b.start                                                 # one at a time
        assert a.end - a.start >= 1000 or a.end == b.start                      # shorter only when the next one starts
    assert not got or got[-1].end - got[-1].start >= 1000


def merged(asr: dict, rttm: str | None) -> list[dict]:
    m = merge_speakers.merge(asr, rttm, None)
    turns = m.turns if any(t.label for t in m.turns) else render.paragraphs(asr["sentences"])
    return [render.turn_dict(t) for t in turns]


def test_whole_sentences_share_a_cue_while_they_fit():
    assert shape(cut([said("One two three.", 0), said("Four five six.", 1.5)])) == [
        (0, 3000, ("One two three. Four five six.",))]


def test_a_cut_falls_at_the_sentence_end_not_at_the_last_word_that_fits():
    sentences = [said("alpha bravo charlie delta echo foxtrot golf hotel.", 0, 0.3, 0.3),
                 said("india juliett kilo lima mike november oscar papa.", 2.4, 0.3, 0.3)]
    assert [" ".join(c.lines) for c in cut(sentences)] == [s["text"] for s in sentences]


def test_the_end_of_a_long_sentence_is_not_joined_to_the_next():
    got = cut([said(" ".join(["alpha"] * 18) + " end.", 0, 0.3, 0.3), said("Next one.", 5.7, 0.3, 0.3)])
    assert got[-1].lines == ("Next one.",)


def test_a_pause_ends_a_cue_and_a_short_cue_runs_into_it():
    assert shape(cut([said("One two.", 0, 0.3, 0.3), said("Three four.", 1.6, 0.3, 0.3)])) == [
        (0, 1000, ("One two.",)), (1600, 2600, ("Three four.",))]


def test_word_times_cut_a_sentence_at_its_pause():
    s = {"start": 0.0, "end": 6.0, "text": "One two three four.",
         "w": [[0.0, 0.4, "One"], [0.4, 1.0, "two"], [5.0, 5.4, "three"], [5.4, 6.0, "four."]]}
    assert shape(cut([s])) == [(0, 1000, ("One two",)), (5000, 6000, ("three four.",))]


def test_a_short_cue_stops_where_the_next_speaker_starts():
    got = cut([said("Yes.", 0, 0.3, 0.3), said("No.", 0.5, 0.3, 0.3)],
              [turn("Yes.", 0, 0.3, "speaker_0", "Speaker 1"), turn("No.", 0.5, 0.8, "speaker_1", "Speaker 2")])
    assert shape(got) == [(0, 500, ("Yes.",)), (500, 1500, ("No.",))] and [c.turn for c in got] == [0, 1]


def test_a_three_minute_turn():
    got = cut([said(" ".join(f"word{i}x{j}" for j in range(30)) + ".", 15 * i) for i in range(12)])
    assert len(got) > 25 and got[-1].end == 180_000


def test_a_sentence_without_word_times_is_cut_in_proportion():
    text = " ".join(["aaaa"] * 8 + ["bbbb"] * 8 + ["cccc"] * 8 + ["dddd"] * 8)
    a, b = cut([untimed(text, 10, 18)])
    assert a.start == 10_000 and b.end == 18_000 and a.end == b.start and abs(b.start - 14_000) <= 300


def test_a_slow_sentence_without_word_times_is_not_cut_into_single_words():
    got = cut([untimed("one two three four five six seven eight nine ten.", 0, 16)])
    assert len(got) == 3 and got[-1].end == 16_000


@pytest.mark.parametrize("following", [60, 5], ids=["room after it", "the next starts at once"])
def test_a_turn_of_no_length(following: int):
    text = " ".join(["lorem ipsum dolor sit amet"] * 7)
    got = cut([untimed(text, 5, 5), untimed("End.", following, following + 1)],
              [turn(text, 5, 5, "speaker_0", "Speaker 1"),
               turn("End.", following, following + 1, "speaker_1", "Speaker 2")])
    mine = [c for c in got if c.turn == 0]
    assert len(mine) == 3 and mine[0].start == 5000
    if following == 60:                               # a second or so each, not one flash and a long rest
        assert mine[-1].end <= 9000 and all(c.end - c.start >= 700 for c in mine)


def _thai_lines(text: str) -> list[str]:
    lines = [x for c in cut([untimed(text, 0, 30)]) for x in c.lines]
    for x in lines:
        assert unicodedata.category(x[0]) not in ("Mn", "Mc") and x[0] not in "ะาำๅๆฯ", x
        assert x[-1] not in "เแโใไ", x
    return lines


def test_thai_is_never_cut_inside_a_character_with_its_marks():
    assert len(_thai_lines(f"{THAI} {THAI}")) > 4
    for n in range(1, 43):                            # moves every possible cut over every character
        _thai_lines("ก" * n + THAI + THAI)


@pytest.mark.parametrize("word", ["a" * 42 + ".", "a" * 42 + ").", "https://example.com/" + "a" * 21 + "/,"])
def test_punctuation_after_a_word_as_long_as_a_line(word: str):
    got = cut([untimed(f"{word} End.", 0, 5)])                          # check() holds every line to 42 characters
    assert not any(x[0] in ".,)/" for c in got for x in c.lines)


def test_a_long_run_of_punctuation_keeps_to_the_line():
    assert [len(x) for c in cut([untimed("." * 100, 0, 5)]) for x in c.lines] == [42, 42, 16]


def test_turns_the_words_dont_spell_are_cut_between_their_own_times():
    turns = [turn("One two.", 0, 1), turn("Other words.", 20, 21)]
    want = [(0, 1000, ("One two.",)), (20_000, 21_000, ("Other words.",))]
    assert shape(cut([said("One two.", 0), said("Three four.", 20)], turns)) == want
    assert shape(cut([], turns)) == want and shape(cut(None, turns)) == want


@pytest.mark.parametrize("rttm", RTTMS, ids=lambda r: r or "no speakers")
def test_every_step_fixture(rttm: str | None):
    text = (STEPS / f"{rttm}.rttm.txt").read_text(encoding="utf-8") if rttm else None
    seen = 0
    for path in sorted(STEPS.glob("*.json")):
        try:
            asr = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if not isinstance(asr, dict) or not asr.get("sentences"):
            continue
        turns = merged(asr, text)
        check(cues.cues(asr, [render.as_turn(t) for t in turns]), turns)
        seen += 1
    assert seen > 50


def test_a_name_never_moves_a_cut():
    asr = json.loads((STEPS / "asr-g1a.json").read_text(encoding="utf-8"))
    rttm = (STEPS / "diar-1.rttm.txt").read_text(encoding="utf-8")
    plain, named = (merge_speakers.merge(asr, rttm, names).turns
                    for names in (None, {"speaker_0": "A much longer name than the number it replaces"}))
    assert {t.display for t in plain} != {t.display for t in named}
    assert cues.cues(asr, plain) == cues.cues(asr, named)


def test_a_word_timed_far_too_late_stays_with_its_sentence():
    """AMI ES2004a: "little" timed 9 s late, between two sentences that follow each other."""
    got = cut([said("That's a", 465.12, 0.28, 0.28), said("little", 474.72, 0.08, 0.08), said("bit hard to stay on.", 465.68, 0.2, 0.2),
               said("Two-handed version.", 466.72, 1.0, 1.0), said("I gather that was off the top of my mind.", 469.0, 0.5)])
    assert " ".join(got[0].lines) == "That's a little bit hard to stay on. Two-handed version."
    assert got[0].start == 465120
    assert got[1].start == 469000


def test_a_word_timed_far_too_early_stays_with_its_sentence():
    got = cut([said("We start with the budget.", 60.0), said("then", 3.0), said("we look at the plan.", 62.6)])
    assert got[0].start == 60000 and all(c.start >= 60000 for c in got)


def test_no_cue_flashes_by_when_people_interrupt_each_other():
    words = [("Yes.", 10.0, None), ("No.", 10.08, None), ("Well.", 10.16, None), ("Listen to me now please.", 10.4, None)]
    sentences = [said(w, at, 0.3, 0.08) for w, at, _ in words]
    got = cut(sentences, [turn(w, at, at + 0.1, f"speaker_{i}") for i, (w, at, _) in enumerate(words)])
    assert [c.start for c in got] == [10000, 10500, 11000, 11400]              # the last one a second late, not more
    assert [c.end for c in got[:-1]] == [c.start for c in got[1:]]


def test_a_remark_during_someone_elses_sentence_is_readable():
    got = cut([said("I have been saying this for a long time now", 20.0), said("Yeah.", 23.0, 0.2, 0.2), said("and I mean it.", 24.6)],
              [turn("I have been saying this for a long time now", 20.0, 25.0, "a"), turn("Yeah.", 23.0, 23.2, "b"),
               turn("and I mean it.", 24.6, 26.6, "a")])
    assert [c.lines[0] for c in got if c.turn == 1] == ["Yeah."]
    assert all(c.end - c.start >= 500 for c in got)


@pytest.mark.parametrize("wrong_at", [309.0, 3.0])
@pytest.mark.parametrize("second", ["a", "b"])
def test_a_mistimed_first_word_after_a_pause_stays_with_its_sentence(wrong_at, second):
    late = said("Then we start again after lunch.", 300.0)
    late["w"][0][:2] = [wrong_at, wrong_at + 0.3]
    first = said("We close the first part here.", 10.0)
    got = cut([first, late], [turn(first["text"], 10.0, 12.0, "a"), turn(late["text"], 300.0, 303.0, second)])
    assert [" ".join(c.lines) for c in got] == ["We close the first part here.", "Then we start again after lunch."]
    assert 300000 <= got[1].start <= 300500


def test_a_mistimed_very_first_word_waits_for_the_speech():
    s = said("Good morning and welcome to everybody.", 120.0)
    s["w"][0][:2] = [130.0, 130.3]
    got = cut([s])
    assert got[0].start >= 120000 and got[0].lines[0].startswith("Good morning")


@pytest.mark.parametrize("off", [30.0, 300.0, -30.0])
@pytest.mark.parametrize("wrong, total", [(20, 60), (45, 100)])
def test_a_long_mistimed_opening_ends_where_the_rest_of_its_sentence_starts(wrong, total, off):
    first = said(" ".join(f"one{i}" for i in range(80)) + ".", 60.0)               # till 100
    words = [f"two{i}" for i in range(total)]
    late = said(" ".join(words), 105.0)
    for w in late["w"][:wrong]:
        w[:2] = [w[0] + off, w[1] + off]
    got = [c for c in cut([first, late]) if c.lines[0].startswith("two")]
    for c in got:
        said_at = 105000 + 500 * words.index(c.lines[0].split()[0])
        assert abs(c.start - said_at) <= 1500 and c.end - c.start >= 500, c


def test_a_mistimed_opening_waits_for_the_sentence_before():
    units = [cues._Unit(0, True, "a", 1000, 5000)]
    units += [cues._Unit(1, True, "b", 90000 + 500 * i, 90500 + 500 * i) for i in range(4)]
    units += [cues._Unit(1, True, "c", 6000 + 500 * i, 6500 + 500 * i) for i in range(5)]
    assert [(u.start, u.end) for u in cues._in_order(units)][:6] == [
        (1000, 5000), (5000, 5500), (5500, 6000), (6000, 6000), (6000, 6000), (6000, 6500)]


def test_each_mistimed_opening_counts_its_own_words_only():
    units = [cues._Unit(0, True, "a", 1000, 2000)]
    for s, start in ((1, 20000), (2, 40000)):
        units += [cues._Unit(s, True, "b", 90000 + 1000 * s, 90500 + 1000 * s)]
        units += [cues._Unit(s, True, "c", start + 500 * i, start + 500 + 500 * i) for i in range(3)]
    assert [u.start for u in cues._in_order(units)] == [1000, 19500, 20000, 20500, 21000, 39500, 40000, 40500, 41000]


def test_a_mistimed_first_word_with_a_wrong_length_stays_with_its_sentence():
    late = said("Then we start again after lunch.", 300.0)
    late["w"][0][:2] = [3.0, 300.4]                                                # its end is right, its start isn't
    got = cut([said("We close the first part here.", 10.0), late])
    assert [" ".join(c.lines) for c in got] == ["We close the first part here.", "Then we start again after lunch."]
    assert 299000 <= got[1].start <= 300500


def test_mistimed_words_end_before_the_next_one_starts():
    units = [cues._Unit(0, True, "a", 1000, 1200), cues._Unit(0, True, "b", 9000, 9900), cues._Unit(0, True, "c", 1300, 1500)]
    got = cues._in_order(units)
    assert [(u.start, u.end) for u in got] == [(1000, 1200), (1200, 1300), (1300, 1500)]


def test_many_mistimed_words_at_the_end_take_no_time():
    n = 20000
    units = [cues._Unit(i, True, "a", 1000 * i, 1000 * i + 300) for i in range(n)]
    units += [cues._Unit(n + i, True, "b", 500 * i % 7000, 500 * i % 7000 + 300) for i in range(n)]
    began = time.process_time()
    got = cues._in_order(units)
    assert time.process_time() - began < 5 and all(a.start <= b.start for a, b in zip(got, got[1:]))
