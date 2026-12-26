"""bench/lid_screen.py: the language screen's windows kept in full, and the warning rule's cut-offs measured on them.

Runs on fake audio and a fake language ID: no model, no GPU, no audio files beyond empty placeholders.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audiointake.steps import thai  # noqa: E402


def _load():
    spec = importlib.util.spec_from_file_location("lid_screen", ROOT / "bench" / "lid_screen.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ls = _load()


class FakeAudio:
    """dur seconds, every 30-second window voiced."""

    def __init__(self, dur: float) -> None:
        self.dur = dur

    def voiced(self, s: float, e: float) -> float:
        return 1.0


class FakeLID:
    """Returns the given distributions in order, one per window asked for."""

    def __init__(self, dists: list[dict[str, float]]) -> None:
        self.dists = list(dists)
        self.spans: list[tuple[float, float]] = []

    def __call__(self, au, spans):
        self.spans += list(spans)
        return [self.dists.pop(0) for _ in spans]


def test_windows_keep_the_top_language_and_p_th_in_thai_screens_own_windows():
    lid = FakeLID([{"no": 0.8, "sv": 0.15, "th": 0.01}, {"sv": 0.6, "no": 0.3}, {"th": 0.9, "lo": 0.05}])
    rows = ls.windows(FakeAudio(75.0), lid, thai.screen)
    assert rows == [["no", 0.8, 0.01], ["sv", 0.6, 0.0], ["th", 0.9, 0.9]]
    assert lid.spans == [(0.0, 30.0), (30.0, 60.0), (60.0, 75.0)]       # screen()'s windows, untouched


def test_tally_writes_names_relative_to_the_folder_and_no_text(tmp_path):
    d = tmp_path / "set"
    (d / "nb_no").mkdir(parents=True)
    (d / "nb_no" / "1.wav").write_bytes(b"")
    (d / "nb_no" / "2.wav").write_bytes(b"")
    lid = FakeLID([{"no": 0.9}, {"da": 0.7}])
    out = tmp_path / "t.json"
    ls.tally(out, ls.wavs([str(d)]), "unread", "/models/whisper-x", audio=lambda p: FakeAudio(10.0), lid=lid,
             screen=thai.screen)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data == {"schema": 1, "label": "unread", "lid_model": "whisper-x",
                    "files": {"nb_no/1.wav": {"seconds": 10.0, "windows": [["no", 0.9, 0.0]]},
                              "nb_no/2.wav": {"seconds": 10.0, "windows": [["da", 0.7, 0.0]]}}}


def test_wavs_refuses_missing_paths_empty_sets_and_clashing_names(tmp_path):
    with pytest.raises(ls.BenchError, match="neither"):
        ls.wavs([str(tmp_path / "nope")])
    with pytest.raises(ls.BenchError, match="no .wav"):
        ls.wavs([str(tmp_path)])
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "x.wav").write_bytes(b"")
    with pytest.raises(ls.BenchError, match="same name"):
        ls.wavs([str(tmp_path / "a" / "x.wav"), str(tmp_path / "b" / "x.wav")])


def test_wavs_counts_a_language_once_when_its_folder_has_the_sample_and_every_recording(tmp_path, capsys):
    """bench/fleurs.py writes both into the same folder."""
    for f in ("nb_no/7.wav", "nb_no/12.wav", "nb_no/7-0003.wav", "nb_no/7-0151.wav", "nb_no/31-12345.wav",
              "sv_se/7.wav", "da_dk/7-0003.wav", "da_dk/8-0004.wav", "talks/2026-1226.wav"):
        (tmp_path / f).parent.mkdir(exist_ok=True)
        (tmp_path / f).write_bytes(b"")
    names = {n for _, n in ls.wavs([str(tmp_path)])}
    assert names == {"nb_no/7.wav", "nb_no/12.wav", "sv_se/7.wav", "da_dk/7-0003.wav", "da_dk/8-0004.wav",
                     "talks/2026-1226.wav"}
    assert "left out 3 recordings" in capsys.readouterr().err
    assert len(ls.wavs([str(tmp_path / "da_dk")])) == 2 and capsys.readouterr().err == ""


def test_the_rule_needs_k_windows_and_a_share_f_at_p_min():
    wins = [["cy", 0.9, 0.0], ["cy", 0.6, 0.0], ["sv", 0.9, 0.0], ["en", 0.9, 0.0]]
    assert ls.warns(wins, 2, 0.5, 0.5, thai.THAI_LIKE)
    assert not ls.warns(wins, 3, 0.5, 0.5, thai.THAI_LIKE)         # only two not-read windows
    assert not ls.warns(wins, 1, 0.5, 0.7, thai.THAI_LIKE)         # one at 0.7 or more: a share of 1/4
    assert not ls.warns([], 1, 0.1, 0.5, thai.THAI_LIKE)


def test_whispers_norwegian_is_a_language_audiointake_reads():
    for heard in ("no", "nn", "nb", "sv", "th"):
        assert ls.is_read(heard) and not ls.warns([[heard, 0.99, 0.0]] * 9, 1, 0.1, 0.5, thai.THAI_LIKE), heard
    assert not ls.is_read("cy") and not ls.is_read("is") and ls.is_read("cy", ["cy"])
    tally = {"schema": 1, "label": "read", "files": {
        "nb_no/1.wav": {"windows": [["no", 0.9, 0.0], ["nn", 0.9, 0.0], ["is", 0.9, 0.0]]}}}
    assert ls.rule([tally], thai.THAI_LIKE)["per_language"] == {"read:nb_no": {"not_read_windows": 1, "windows": 3}}


def test_thai_like_windows_dont_count_once_the_screen_found_thai():
    thai_call = [["th", 0.8, 0.8], ["vi", 0.9, 0.2], ["ko", 0.9, 0.1]]
    assert not ls.warns(thai_call, 1, 0.1, 0.5, thai.THAI_LIKE)
    no_thai = [["vi", 0.9, 0.2], ["ko", 0.9, 0.1]]                  # no window at P(th) 0.5: they count
    assert ls.warns(no_thai, 2, 0.5, 0.5, thai.THAI_LIKE)


def test_rule_finds_the_cut_offs_with_no_false_alarm_that_catch_the_most():
    read = {"schema": 1, "label": "read", "files": {
        "da_dk/1.wav": {"windows": [["is", 0.7, 0.0], ["da", 0.9, 0.0], ["da", 0.9, 0.0]]},
        "en/2.wav": {"windows": [["en", 0.99, 0.0]] * 5}}}
    unread = {"schema": 1, "label": "unread", "files": {
        "is_is/1.wav": {"windows": [["is", 0.95, 0.0]] * 4},
        "is_is/2.wav": {"windows": [["is", 0.65, 0.0], ["is", 0.9, 0.0], ["sv", 0.8, 0.0]]}}}
    r = ls.rule([read, unread], thai.THAI_LIKE)
    assert (r["read_files"], r["unread_files"]) == (2, 2)
    assert r["best"]["false_alarms"] == 0 and r["best"]["hits"] == 2
    assert all(g["false_alarms"] >= 1 for g in r["grid"] if (g["k"], g["f"], g["p_min"]) == (1, 0.1, 0.5))
    assert r["per_language"]["read:da_dk"] == {"not_read_windows": 1, "windows": 3}
    assert "K " in ls.report(r) and "da_dk: 1 of 3" in ls.report(r)


def test_rule_command_refuses_a_file_that_isnt_a_tally(tmp_path, capsys):
    bad = tmp_path / "x.json"
    bad.write_text("{}", encoding="utf-8")
    assert ls.main(["rule", str(bad)]) == 2
    assert "isn't a lid_screen tally" in capsys.readouterr().err


def _fleurs():
    spec = importlib.util.spec_from_file_location("fleurs_lid", ROOT / "bench" / "fleurs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fleurs_pins_a_test_set_for_every_language_audiointake_reads_and_eight_the_core_models_and_thai_dont():
    from audiointake.contracts import LANGS
    fl = _fleurs()
    have = {k.split("_", 1)[0] for k in fl.PARQUETS}
    assert set(LANGS) <= have
    unread = {k.split("_", 1)[0] for k in fl.LID_UNREAD}
    assert len(unread) == 8 and unread & set(LANGS) == {"nb"}      # only the Norwegian pack reads that one
    for lang, (size, sha) in fl.PARQUETS.items():
        assert size > 1_000_000 and len(sha) == 64 and int(sha, 16) >= 0, lang


def test_a_language_without_fixed_ids_draws_the_same_fifty_every_time():
    fl = _fleurs()
    rows = [{"id": i} for i in range(1600, 2100)] * 3
    a, b = fl.ids_for("nb_no", rows), fl.ids_for("nb_no", list(reversed(rows)))
    assert a == b and len(a) == fl.SAMPLE_N and len(set(a)) == fl.SAMPLE_N
    assert fl.ids_for("de_de", rows) == fl.IDS["de_de"]               # the scored languages keep their fixed lists
