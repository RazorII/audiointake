"""steps/holes.py: finding the parts of a turn without a word, and putting in what Parakeet heard there."""
from __future__ import annotations

import copy
import json
import random
import sys
import types
import wave

import pytest

from audiointake.steps import holes
from audiointake.steps.ensemble import finish, words


def tok(text, start, end, conf=0.95):
    return {"text": text, "start": start, "end": end, "confidence": conf}


def sent(*ws, **extra):
    """A sentence of ``(word, start, end)``."""
    toks = [tok(" " + w, a, b) for w, a, b in ws]
    return dict(start=toks[0]["start"], end=toks[-1]["end"], text="".join(t["text"] for t in toks), tokens=toks, **extra)


def doc(*sents):
    return finish(copy.deepcopy(list(sents)), keep_order=True)


def reading(a, b, *ws, conf=0.95):
    return {"start": a, "end": b, "tokens": [tok(" " + w, s, e, conf) for w, s, e in ws]}


def text(d):
    return [w["surface"] for w in words(d)]


# --------------------------------------------------------------------------- find
def test_an_empty_turn_is_one_hole():
    assert holes.find(doc(sent(("one", 0.0, 0.5))), [(0.0, 0.6), (2.0, 5.0)]) == [(2.0, 5.0)]


def test_a_hole_inside_a_turn_needs_two_whole_seconds():
    d = doc(sent(("one", 0.0, 1.0), ("two", 2.99, 4.0), ("three", 6.0, 7.0)))
    assert holes.find(d, [(0.0, 8.9)]) == [(4.0, 6.0)]


def test_silence_outside_every_turn_is_no_hole():
    assert holes.find(doc(sent(("one", 0.0, 1.0), ("two", 30.0, 31.0))), [(0.0, 1.0), (30.0, 31.0)]) == []


def test_another_speakers_words_end_a_hole():
    assert holes.find(doc(sent(("one", 4.0, 5.0))), [(2.0, 9.0), (4.0, 5.0)]) == [(2.0, 4.0), (5.0, 9.0)]


def test_a_sentence_without_word_times_covers_its_whole_stretch_and_a_second_around_it():
    """Whisper gives a sentence's end to about a second: its last words must not be read again as a hole."""
    d = doc({"start": 4.0, "end": 8.0, "text": " Whisper's sentence.", "source": "whisper"})
    assert holes.find(d, [(0.0, 12.0)]) == [(0.0, 3.0), (9.0, 12.0)]
    assert holes.find(d, [(2.1, 9.9)]) == []


def test_two_speakers_holes_are_never_read_twice():
    got = holes.find(doc(sent(("one", 0.0, 0.1))), [(1.0, 5.0), (4.0, 10.0), (6.0, 7.5), (9.5, 12.0)])
    assert got == [(1.0, 4.0), (4.0, 10.0), (10.0, 12.0)]
    assert all(a[1] <= b[0] for a, b in zip(got, got[1:]))


def test_an_empty_transcript_has_a_hole_for_every_turn():
    assert holes.find({"text": "", "sentences": []}, [(0.0, 3.0), (3.0, 3.5)]) == [(0.0, 3.0)]


# --------------------------------------------------------------------------- put
def test_a_reading_goes_between_the_sentences_around_it():
    d = doc(sent(("one", 0.0, 1.0)), sent(("four", 6.0, 7.0)))
    got, n, w = holes.put(d, [reading(2.0, 5.0, ("two", 2.0, 3.0), ("three", 3.5, 4.5))])
    assert (n, w) == (1, 2) and text(got) == ["one", "two", "three", "four"]
    assert got["text"] == "one two three four"
    assert [bool(s.get("fill")) for s in got["sentences"]] == [False, True, False]
    assert all(t["fill"] for t in got["sentences"][1]["tokens"])


def test_a_reading_inside_a_sentence_splits_it_there():
    d = doc(sent(("one", 0.0, 1.0), ("two", 1.0, 2.0), ("five", 7.0, 8.0), ("six", 8.0, 9.0), lang="de"))
    got, _, _ = holes.put(d, [reading(2.0, 7.0, ("three", 3.0, 4.0), ("four", 5.0, 6.0))])
    assert [s["text"] for s in got["sentences"]] == [" one two", " three four", " five six"]
    assert [s.get("lang") for s in got["sentences"]] == ["de", None, "de"]


def test_an_unsure_reading_stays_a_hole_and_nothing_changes():
    d = doc(sent(("one", 0.0, 1.0)))
    before = json.dumps(d)
    got, n, w = holes.put(d, [reading(2.0, 5.0, ("kra", 2.0, 3.0), ("bap", 3.5, 4.5), conf=0.86)])
    assert got is d and (n, w) == (0, 0) and json.dumps(d) == before


def test_the_limit_is_the_mean_over_the_words_that_count():
    r = reading(2.0, 5.0, ("a", 2.0, 3.0), ("b", 3.0, 4.0))
    r["tokens"][0]["confidence"], r["tokens"][1]["confidence"] = 0.80, 0.94
    assert len(holes.heard(r)) == 2
    r["tokens"][1]["confidence"] = 0.93
    assert holes.heard(r) == []


def test_a_neighbours_word_in_the_margin_doesnt_come_twice():
    d = doc(sent(("one", 0.0, 2.0)), sent(("three", 4.0, 5.0)))
    got, _, _ = holes.put(d, [reading(2.0, 4.0, ("one", 1.9, 2.0), ("two", 2.5, 3.0), ("three", 4.0, 4.1))])
    assert text(got) == ["one", "two", "three"]


def test_a_word_two_clips_both_heard_goes_in_once():
    """Two speakers' holes that touch: a word on the edge, timed alike or a little differently by each reading."""
    d = doc(sent(("one", 0.0, 1.0)))
    for a, b in ((3.95, 4.05), (3.9, 4.06)):
        got, n, w = holes.put(d, [reading(1.0, 4.0, ("two", 2.0, 3.0), ("edge", a, b)),
                                  reading(4.0, 9.0, ("edge", 4.01, 4.11), ("three", 5.0, 6.0))])
        assert text(got) == ["one", "two", "edge", "three"]


def test_a_neighbour_timed_into_the_hole_isnt_said_again():
    d = doc(sent(("hello", 1.0, 1.92)), sent(("bye", 5.0, 5.5)))
    got, _, w = holes.put(d, [reading(1.92, 5.0, ("Hello,", 1.90, 2.06), ("bob", 2.5, 3.0), ("bye.", 4.8, 4.99))])
    assert text(got) == ["hello", "bob", "bye"] and w == 1
    got, n, w = holes.put(d, [reading(1.92, 5.0, ("hello", 1.90, 2.06))])
    assert got is d and (n, w) == (0, 0)


def test_a_word_said_again_later_on_stays():
    d = doc(sent(("no", 1.0, 1.4)))
    assert text(holes.put(d, [reading(1.4, 5.0, ("no", 2.0, 2.3), ("no", 2.4, 2.6))])[0]) == ["no", "no", "no"]


def test_the_end_of_whispers_sentence_isnt_said_again():
    d = doc({"start": 0.0, "end": 10.0, "text": " We meet again on Friday.", "source": "whisper"},
            {"start": 20.0, "end": 25.0, "text": " See you then.", "source": "whisper"})
    got, n, w = holes.put(d, [reading(11.0, 19.0, ("on", 11.0, 11.2), ("friday", 11.2, 11.6), ("okay", 12.0, 12.5),
                                      ("see", 18.5, 18.8))])
    assert [s["text"] for s in got["sentences"]] == [" We meet again on Friday.", " okay", " See you then."]
    assert (n, w) == (1, 1)


def test_a_reading_stays_behind_the_word_before_the_hole():
    d = doc(sent(("one", 0.0, 1.9), ("two", 1.92, 2.0)))
    got, _, _ = holes.put(d, [reading(2.0, 5.0, ("new", 1.90, 2.4))])
    assert text(got) == ["one", "two", "new"] and got["sentences"][1]["start"] == 2.0


def test_a_confidence_that_isnt_a_number_isnt_sure():
    assert holes.heard(reading(2.0, 4.0, ("word", 2.1, 3.0), conf=float("nan"))) == []


def test_unknown_marks_never_go_in():
    assert holes.heard(reading(2.0, 4.0, ("<unk>", 2.1, 3.0))) == []


def test_no_word_is_lost_moved_or_changed_whatever_the_holes():
    r = random.Random(7)
    for _ in range(200):
        t, sents = 0.0, []
        for _ in range(r.randint(0, 6)):
            ws = []
            for _ in range(r.randint(1, 6)):
                t += r.choice([0.0, 0.0, 0.2, 1.5, 4.0])
                ws.append((r.choice("abcdef") + str(len(ws)), round(t, 2), round(t + 0.3, 2)))
                t += 0.3
            sents.append(sent(*ws))
        d = doc(*sents)
        turns = sorted((a, a + r.uniform(0.5, 9.0)) for a in (r.uniform(0, t + 3) for _ in range(5)))
        found = holes.find(d, turns)
        assert all(b - a >= holes.LEAST for a, b in found) and all(a[1] <= b[0] for a, b in zip(found, found[1:]))
        got, n, w = holes.put(d, [reading(a, b, ("new", a, a + 0.4), ("words", a + 0.4, a + 0.8)) for a, b in found])
        assert (n, w) == (len(found), 2 * len(found))
        old = [(x["surface"], x["start"], x["end"]) for x in words(d)]
        now = [(x["surface"], x["start"], x["end"]) for x in words(got)]
        assert [x for x in now if x[0] not in ("new", "words")] == old
        assert [x[1] for x in now] == sorted(x[1] for x in now)


# --------------------------------------------------------------------------- the child
def test_a_long_hole_is_cut_where_its_quiet():
    np = pytest.importorskip("numpy")
    x = np.ones(150 * holes.RATE, dtype=np.float32)
    x[55 * holes.RATE:56 * holes.RATE] = 0
    got = holes.parts(lambda a, b: x[int(a * holes.RATE):int(b * holes.RATE)], 0.0, 150.0)
    assert 55.0 <= got[0][1] <= 56.0 and got[0][0] == 0.0 and got[-1][1] == 150.0
    assert all(a[1] == b[0] for a, b in zip(got, got[1:])) and all(0 < b - a <= holes.LONGEST for a, b in got)


@pytest.fixture
def fake_model(monkeypatch):
    """parakeet_mlx and mlx replaced: the model "hears" one token per whole second of the clip it gets."""
    pytest.importorskip("numpy")
    clips = []

    def generate(mel):
        clips.append(len(mel))
        n = int(len(mel) / holes.RATE)
        toks = [types.SimpleNamespace(text=f" w{i}", start=float(i), end=i + 0.5, confidence=0.9) for i in range(n)]
        return [types.SimpleNamespace(sentences=[types.SimpleNamespace(tokens=toks)])]
    audio = types.ModuleType("parakeet_mlx.audio")
    audio.get_logmel, audio.stft = (lambda x, cfg: x), None
    pk = types.ModuleType("parakeet_mlx")
    pk.audio, pk.from_pretrained = audio, lambda path: types.SimpleNamespace(preprocessor_config=None, generate=generate)
    core = types.ModuleType("mlx.core")
    core.array, core.clear_cache = (lambda x: x), (lambda: None)
    mlx = types.ModuleType("mlx")
    mlx.core = core
    for name, mod in {"mlx": mlx, "mlx.core": core, "parakeet_mlx": pk, "parakeet_mlx.audio": audio}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return clips


def wav(path, seconds, rate=holes.RATE):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(rate)
        f.writeframes(b"\0\0" * int(seconds * rate))
    return str(path)


def test_the_child_reads_each_hole_by_itself_on_the_recordings_clock(fake_model, tmp_path):
    (tmp_path / "h.json").write_text("[[10.0, 13.0], [0.0, 2.0]]")
    assert holes.main([wav(tmp_path / "a.wav", 20), "--model", "/m", "--holes", str(tmp_path / "h.json"),
                       "--out", str(tmp_path / "o.json")]) == 0
    got = json.loads((tmp_path / "o.json").read_text())
    assert [(g["start"], g["end"]) for g in got] == [(10.0, 13.0), (0.0, 2.0)]
    assert [t["start"] for t in got[0]["tokens"]] == [9.9, 10.9, 11.9] and got[1]["tokens"][0]["start"] == 0.0
    assert fake_model == [pytest.approx(3.2 * holes.RATE, abs=2), pytest.approx(2.1 * holes.RATE, abs=2)]
    assert not (tmp_path / "o.json.part").exists()


def test_a_word_at_a_cut_is_kept_once(fake_model, tmp_path):
    got = holes.read(wav(tmp_path / "a.wav", 130), "/m", [(0.0, 130.0)])
    at = [t["start"] for t in got[0]["tokens"]]
    assert at == sorted(at) and all(0.5 < b - a < 1.5 for a, b in zip(at, at[1:]))
    assert max(fake_model) <= (holes.LONGEST + 2 * holes.MARGIN) * holes.RATE


def test_a_turn_past_the_recordings_end_reads_what_there_is(fake_model, tmp_path):
    a = wav(tmp_path / "a.wav", 60)
    got = holes.read(a, "/m", [(5.0, 8.0), (10.0, 140.0), (60.0, 63.0), (59.8, 70.0)])
    assert [len(g["tokens"]) for g in got] == [3, 50, 0, 0] and len(fake_model) == 2


def test_only_the_holes_are_loaded(fake_model, tmp_path, monkeypatch):
    """Never the whole recording: four hours of it would be over 900 MB of samples."""
    seen = []
    real = wave.Wave_read.readframes
    monkeypatch.setattr(wave.Wave_read, "readframes", lambda f, n: (seen.append(n), real(f, n))[1])
    holes.read(wav(tmp_path / "a.wav", 300), "/m", [(10.0, 12.0), (200.0, 205.0)])
    assert sum(seen) <= 7.5 * holes.RATE


def test_another_kind_of_wav_is_refused(fake_model, tmp_path):
    with pytest.raises(ValueError, match="16 kHz mono"):
        holes.read(wav(tmp_path / "a.wav", 5, rate=8000), "/m", [(0.0, 2.0)])
