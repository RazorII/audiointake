"""Norwegian in the pipeline, on fakes: when the step runs and what it's given, what it leaves in every output, how the
way it was asked for is kept, and that nothing at all changes for a run that didn't ask for it."""
from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from audiointake import lock, outputs, pipeline, platforms, record

from fakes import STDOUT_MARK, audio, cli_json, stub_steps, use_fakes, voiceprint

GAPFILL = "parakeet-ultra-mlx+parakeet-tdt-0.6b-v3-gapfill"
TAG = GAPFILL + "+whisper-large-v3-norwegian"
A, B = "Vandrel Oskel", "Nirvo Crondi"
# The recording's sentences are at 0-1.2, 1.68-3.52, 4-7.44, 7.84-10.32, ... The first turn lies over two of them;
# only a run that was forced writes the second.
FOUND, FORCED = "Hallo og velkommen hit", "Takk for i dag"
NB = {"turns": [[0.0, 3.6, FOUND]], "forced": [[4.0, 7.5, FORCED]]}
HEARD = ("Lorvin", "Embrask", "Tuvane")
SOUNDS = {"thai": {"screened": True, "windows": 8,
                   "window_langs": [["no", 0.9]] * 3 + [["nn", 0.8]] * 3 + [["en", 0.95]] * 2}}
HU = {"hu_route": "no_pack", "hu_share": 0.4}


@pytest.fixture
def fx(monkeypatch, tmp_path):
    stub_steps.CALLS.clear()
    return use_fakes(monkeypatch, tmp_path, packs=("core", "nb"))


@pytest.fixture
def argvs(monkeypatch):
    """Every command line the run starts, in order."""
    from audiointake import proc
    seen: list[list[str]] = []
    real = proc.run

    def run(cmd, *a, **kw):
        seen.append([os.fspath(x) for x in cmd])
        return real(cmd, *a, **kw)
    monkeypatch.setattr(proc, "run", run)
    return seen


@pytest.fixture
def kept(monkeypatch, tmp_path):
    """The folder the worker's whole output is kept in; its ``debug`` holds what the worker was given."""
    monkeypatch.setenv(pipeline.KEEP_STEPS, str(tmp_path / "kept"))
    return lambda stem="x": json.loads((tmp_path / "kept" / f"{stem}.norwegian.json").read_text(encoding="utf-8"))


def run(capsys, *args):
    code, obj, _ = cli_json(capsys, "transcribe", *args)
    return code, obj["records"][0]


def apply(capsys, ref, *args):
    code, obj, _ = cli_json(capsys, "apply", ref, *args)
    assert code == 0, obj
    return obj["records"][0]


def codes(rec, key="warnings"):
    return [w["code"] for w in rec[key]]


def workers(argvs):
    return [a for a in argvs if "audiointake.steps.norwegian" in a]


def doc(folder: Path, stem="x") -> dict:
    return json.loads((folder / f"{stem} (transcript).json").read_text(encoding="utf-8"))


def text(folder: Path, stem="x") -> str:
    return outputs.plain_text(doc(folder, stem)["asr"])


# --------------------------------------------------------------------------- found
def test_the_norwegian_turns_are_in_every_output(fx, tmp_path, capsys):
    run(capsys, audio(tmp_path / "plain.m4a"))
    heard = [s["text"] for s in doc(tmp_path, "plain")["asr"]["sentences"]]
    code, rec = run(capsys, audio(tmp_path / "x.m4a", norwegian={**NB, "looped": 2, "repaired": 1, "given_up": 1}),
                    "--lang", "en,nb", "--format", "md,json,txt,vtt,srt,sidecars")
    assert code == 0 and rec["status"] == "done" and rec["warnings"] == [] and "norwegian_none" not in codes(rec, "notes")
    for name in ("x (transcript).md", "x (transcript).txt", "x (transcript).vtt", "x (transcript).srt", "x.txt",
                 "x.asr.json"):
        assert FOUND in (tmp_path / name).read_text(encoding="utf-8").replace("\n", " "), name
        assert FORCED not in (tmp_path / name).read_text(encoding="utf-8"), name
    sents = doc(tmp_path)["asr"]["sentences"]
    assert [s["text"].strip() for s in sents] == [FOUND, *(s.strip() for s in heard[2:])]    # two of the core's went
    assert sents[0]["lang"] == "nb" and sents[0]["spk"] in ("speaker_0", "speaker_1") and "lang" not in sents[1]
    assert rec["engines"]["asr_tag"] == TAG and f"asr={TAG} named" in (tmp_path / "x.diarmeta.txt").read_text()
    assert {k: v for k, v in rec["signals"].items() if k.startswith("norwegian")} == {
        "norwegian_turns": 1, "norwegian_seconds": 3.6, "norwegian_looped": 2, "norwegian_repaired": 1,
        "norwegian_given_up": 1}
    assert rec["counts"]["sentences"] == len(sents) and rec["counts"]["words"] == len(text(tmp_path).split())
    assert list((platforms.cache_dir() / "work").iterdir()) == []


def test_only_norwegian_is_forced_and_beside_another_language_asked(fx, tmp_path, capsys, argvs):
    for stem, langs, state in (("a", "nb", "forced"), ("b", "no", "forced"), ("c", "nb,no", "forced"),
                               ("d", "en,nb", "asked"), ("e", "no,sv", "asked")):
        code, rec = run(capsys, audio(tmp_path / f"{stem}.m4a", norwegian=NB), "--lang", langs)
        w = workers(argvs)[-1]
        assert code == 0 and w[w.index("--state") + 1] == state, langs
        assert FOUND in text(tmp_path, stem) and (FORCED in text(tmp_path, stem)) == (state == "forced"), langs
        assert rec["options"]["norwegian"] == doc(tmp_path, stem)["options"]["norwegian"] == state
        assert "no" not in rec["options"]["lang"] and "nb" in rec["options"]["lang"]


def test_a_failed_merge_still_has_the_norwegian(fx, tmp_path, capsys, monkeypatch):
    stub = pipeline.engine()

    def broken(*a):
        raise RuntimeError("no merge")
    monkeypatch.setattr(pipeline, "engine", lambda: SimpleNamespace(**{**vars(stub), "merge": broken}))
    _, rec = run(capsys, audio(tmp_path / "x.m4a", norwegian=NB), "--lang", "nb", "--format", "txt,sidecars")
    assert "merge_failed" in codes(rec)
    for name in ("x (transcript).txt", "x.txt"):
        assert FOUND in (tmp_path / name).read_text(encoding="utf-8")


def test_the_log_has_no_words_from_the_recording(fx, tmp_path, capsys):
    _, rec = run(capsys, audio(tmp_path / "x.m4a", norwegian=NB), "--lang", "nb")
    log = Path(rec["log"]).read_text(encoding="utf-8")
    assert "norwegian: 2 turns" in log and "norwegian: -" in log
    assert STDOUT_MARK not in log and not any(w in log for w in (FOUND + " " + FORCED).split() if len(w) > 3)


def test_progress_says_norwegian_only_when_it_runs(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a", norwegian=NB)
    assert "x.m4a: Norwegian" in cli_json(capsys, "transcribe", a, "--lang", "nb")[2]
    assert "Norwegian" not in cli_json(capsys, "transcribe", a, "--overwrite")[2]


# --------------------------------------------------------------------------- what the worker is given
def test_words_the_gap_repair_added_are_read_again(fx, tmp_path, capsys, kept):
    """12 s after the last word were read alone: those aren't in what either Parakeet wrote, so the worker is told."""
    run(capsys, audio(tmp_path / "x.m4a", diar_duration=40.0, holes={"words": HEARD}, norwegian=NB), "--lang", "nb")
    told = kept()["debug"]["reread"]
    assert len(told) % 3 == 0 and {w["surface"] for w in told} == set(HEARD)
    assert 28 < told[-3]["start"] < told[-1]["end"] <= 40
    assert "Tuvane" in text(tmp_path) and FOUND in text(tmp_path)
    run(capsys, audio(tmp_path / "y.m4a", diar_duration=40.0, norwegian=NB), "--lang", "nb")
    assert "reread" not in kept("y")["debug"]                            # nothing was added, and no option is given


def test_what_the_thai_step_wrote_is_left_out(monkeypatch, tmp_path, capsys, kept):
    use_fakes(monkeypatch, tmp_path, packs=("core", "th", "nb"))
    thai = {"screened": True, "turns": 2, "thai_windows": 1, "seconds": 5.4, "lines": [2, 4]}
    _, rec = run(capsys, audio(tmp_path / "x.m4a", ensemble={"thai": thai}, norwegian=NB), "--lang", "nb,th")
    assert kept()["debug"]["exclude"] == [[4.0, 7.44], [11.36, 14.32]]
    assert [s["lang"] for s in doc(tmp_path)["asr"]["sentences"] if s.get("lang")] == ["nb", "th", "th"]
    assert rec["engines"]["asr_tag"] == (GAPFILL + "+typhoon-whisper-large-v3-thai+whisper-large-v3-norwegian")
    run(capsys, audio(tmp_path / "y.m4a", norwegian=NB), "--lang", "nb,th")
    assert "exclude" not in kept("y")["debug"]


def _way(argv) -> set[str]:
    return {x for x in ("--rttm", "--fluidaudio", "--nemotron") if x in argv}


def _wavs(argvs) -> list[str]:
    return [a[-1] for a in argvs if a[-1].endswith(".16k.wav")]


def test_the_turns_come_from_the_diarizer(fx, tmp_path, capsys, argvs):
    run(capsys, audio(tmp_path / "x.m4a", norwegian=NB), "--lang", "nb")
    [w] = workers(argvs)
    assert _way(w) == {"--rttm"} and w[w.index("--rttm") + 1].endswith("x.diar.rttm")
    assert _wavs(argvs) == [next(x for x in w if x.endswith(".16k.wav"))]        # the one that was there already
    assert w[w.index("--model") + 1].endswith("/m/whisper")


@pytest.mark.parametrize("program", [True, False])
def test_without_speakers_the_worker_finds_the_turns_itself(monkeypatch, tmp_path, capsys, argvs, program):
    use_fakes(monkeypatch, tmp_path, packs=("core", "nb"), fluidaudio=program, fluidaudio_stays=True)
    there: list[bool] = []
    real = pipeline._merge_into
    monkeypatch.setattr(pipeline, "_merge_into", lambda *a: (there.append(os.path.exists(_wavs(argvs)[-1])), real(*a))[1])
    _, rec = run(capsys, audio(tmp_path / "x.m4a", norwegian=NB), "--lang", "nb", "--no-speakers")
    [w] = workers(argvs)
    assert _way(w) == ({"--fluidaudio", "--nemotron"} if program else set())
    assert FOUND in text(tmp_path) and rec["engines"]["asr_tag"] == TAG and rec["warnings"] == []
    assert doc(tmp_path)["rttm"] is None and "Speaker" not in (tmp_path / "x (transcript).md").read_text()
    assert len(_wavs(argvs)) == 1 and there == [False]                   # its own wav goes when it's done
    assert ("spk" in doc(tmp_path)["asr"]["sentences"][0]) == program


@pytest.mark.parametrize("how", ["exit", "empty", "nofile"])
def test_after_a_diarizer_without_turns_it_goes_by_the_pauses(fx, tmp_path, capsys, argvs, how):
    run(capsys, audio(tmp_path / "x.m4a", norwegian=NB, fail={"diarize": how}), "--lang", "nb")
    [w] = workers(argvs)
    assert _way(w) == set() and len(_wavs(argvs)) == 1 and FOUND in text(tmp_path)


def test_without_the_second_model_its_file_is_empty(fx, tmp_path, capsys, argvs):
    _, rec = run(capsys, audio(tmp_path / "x.m4a", norwegian=NB, fail={"fill": "exit"}), "--lang", "nb")
    [w] = workers(argvs)
    i = w.index("run")
    assert w[i + 2].endswith("/raw/ultra.json") and w[i + 3] == "" and codes(rec) == ["fill_failed"]
    assert FOUND in text(tmp_path)


@pytest.mark.parametrize("stem", ["norwegian", "reread", "ultra", "raw", "exclude"])
def test_a_recording_named_like_one_of_the_steps_files(fx, tmp_path, capsys, argvs, stem):
    code, rec = run(capsys, audio(tmp_path / f"{stem}.m4a", diar_duration=40.0, holes={"words": HEARD}, norwegian=NB),
                    "--lang", "nb", "--format", "md,json,sidecars")
    assert code == 0 and rec["warnings"] == [] and FOUND in text(tmp_path, stem) and "Tuvane" in text(tmp_path, stem)
    [w] = workers(argvs)
    mine = {Path(w[w.index("run") + 4]), Path(w[w.index("--reread") + 1])}
    assert not mine & {Path(stub_steps.CALLS[-1]["outdir"]) / f"{stem}.json"}    # the ensemble's own output


# --------------------------------------------------------------------------- none, failed, skipped
def _same_as_a_plain_run(tmp_path, capsys, rec_name="x"):
    run(capsys, audio(tmp_path / "plain.m4a"), "--format", "txt,json")
    assert (tmp_path / f"{rec_name} (transcript).txt").read_bytes() == (tmp_path / "plain (transcript).txt").read_bytes()
    assert doc(tmp_path, rec_name)["asr"] == doc(tmp_path, "plain")["asr"]


def test_a_recording_without_norwegian_stays_as_it_is(fx, tmp_path, capsys, argvs):
    code, rec = run(capsys, audio(tmp_path / "x.m4a"), "--lang", "nb", "--format", "txt,json")
    assert code == 0 and len(workers(argvs)) == 1 and rec["warnings"] == []
    [n] = [n for n in rec["notes"] if n["code"] == "norwegian_none"]
    assert n["message"] == "No Norwegian was found in x.m4a, so its transcript is the core models' own."
    assert rec["engines"]["asr_tag"] == GAPFILL and not [k for k in rec["signals"] if k.startswith("norwegian")]
    _same_as_a_plain_run(tmp_path, capsys)


@pytest.mark.parametrize("how", ["exit", "partial", "garbage", "nofile", "hang", "no copy", "given up"])
def test_a_failed_norwegian_step_keeps_the_core_models_text(fx, tmp_path, capsys, monkeypatch, how):
    a = audio(tmp_path / "x.m4a", norwegian={"given_up": 2} if how == "given up" else NB, fail={"norwegian": how})
    if how == "hang":
        real = pipeline._timeout
        monkeypatch.setattr(pipeline, "_timeout", lambda kind, s: 1.0 if kind == "norwegian" else real(kind, s))
    if how == "no copy":
        stub = pipeline.engine()

        def transcribe(*args, **kw):
            return stub.transcribe(*args, **{**kw, "keep_raw": False})
        transcribe.__signature__ = inspect.signature(stub.transcribe)
        monkeypatch.setattr(pipeline, "engine", lambda: SimpleNamespace(**{**vars(stub), "transcribe": transcribe}))
    code, rec = run(capsys, a, "--lang", "nb", "--format", "txt,json,sidecars")
    assert code == 0 and rec["status"] == "done" and codes(rec) == ["norwegian_failed"]
    assert "norwegian_none" not in codes(rec, "notes")
    assert rec["engines"]["asr_tag"] == GAPFILL + "+nb-failed"
    assert f"asr={GAPFILL}+nb-failed named" in (tmp_path / "x.diarmeta.txt").read_text()
    assert not [k for k in rec["signals"] if k.startswith("norwegian")]
    _same_as_a_plain_run(tmp_path, capsys)
    assert list((platforms.cache_dir() / "work").iterdir()) == []


def test_without_a_wav_the_step_fails_and_the_transcript_stands(fx, tmp_path, capsys, argvs):
    code, rec = run(capsys, audio(tmp_path / "x.m4a", norwegian=NB, fail={"diar_wav": 1}), "--lang", "nb")
    assert code == 0 and codes(rec) == ["speakers_failed", "norwegian_failed"] and workers(argvs) == []


def test_norwegian_is_skipped_after_the_hungarian_vote(monkeypatch, tmp_path, capsys, argvs):
    """Both asked for, and Hungarian took the recording: its text stands, and a warning says why."""
    use_fakes(monkeypatch, tmp_path, packs=("core", "hu", "nb"))
    stub_steps.CALLS.clear()
    code, rec = run(capsys, audio(tmp_path / "x.m4a", ensemble=HU, norwegian=NB), "--lang", "hu,nb")
    assert code == 0 and codes(rec) == ["norwegian_skipped"] and workers(argvs) == []
    assert rec["engines"]["asr_tag"] == "whisper-large-v3+ultra/v3-vote" and FOUND not in text(tmp_path)
    assert stub_steps.CALLS[-1]["not_by_itself"] == ()                          # it was asked for


@pytest.mark.parametrize("packs", [("core", "nb"), ("core", "hu", "nb")])
def test_hungarian_heard_in_it_doesnt_take_the_recording(monkeypatch, tmp_path, capsys, packs):
    """... and nobody is told that a pack they have isn't installed."""
    use_fakes(monkeypatch, tmp_path, packs=packs)
    stub_steps.CALLS.clear()
    _, rec = run(capsys, audio(tmp_path / "x.m4a", ensemble=HU, norwegian=NB), "--lang", "nb,en")
    assert rec["warnings"] == [] and rec["engines"]["asr_tag"] == TAG and FOUND in text(tmp_path)
    assert stub_steps.CALLS[-1]["not_by_itself"] == ("hu",) and stub_steps.CALLS[-1]["keep_raw"] is True


def test_a_plain_run_with_the_pack_never_looks_for_norwegian(fx, tmp_path, capsys, argvs):
    for i, langs in enumerate(([], ["--lang", "en"], ["--lang", "sv,da"])):
        _, rec = run(capsys, audio(tmp_path / f"{i}.m4a", norwegian=NB), *langs)
        assert rec["engines"]["asr_tag"] == GAPFILL and "norwegian" not in rec["options"]
        assert stub_steps.CALLS[-1]["keep_raw"] is False and stub_steps.CALLS[-1]["not_by_itself"] == ()
    assert workers(argvs) == []


# --------------------------------------------------------------------------- the pack isn't there
def test_asked_for_without_its_pack(monkeypatch, tmp_path, capsys, argvs, network_attempts):
    fs = use_fakes(monkeypatch, tmp_path)
    stub_steps.CALLS.clear()
    code, rec = run(capsys, audio(tmp_path / "x.m4a", ensemble=SOUNDS, norwegian=NB), "--lang", "nb")
    assert code == 0 and codes(rec) == ["pack_not_installed"] and workers(argvs) == []   # and no norwegian_heard
    assert rec["warnings"][0]["params"]["reason"] == "asked" and rec["warnings"][0]["params"]["code"] == "nb"
    assert [o["options"] for o in rec["offers"] if o["kind"] == "language"] == [["nb"]]
    assert stub_steps.CALLS[-1]["keep_raw"] is False and stub_steps.CALLS[-1]["not_by_itself"] == ()
    assert rec["engines"]["asr_tag"] == GAPFILL and rec["options"]["norwegian"] == "forced"
    assert not [c for c in fs.calls if c[0] == "install"] and network_attempts == []


# --------------------------------------------------------------------------- how it was asked for, and apply
def test_heard_then_applied_then_typed(fx, tmp_path, capsys):
    """Applied, only what sounds Norwegian is written as Norwegian; typed, all that isn't English is. The first never
    stands in for the second."""
    a = audio(tmp_path / "x.m4a", ensemble=SOUNDS, norwegian=NB)
    first = run(capsys, a)[1]
    assert "norwegian" not in first["options"] and "norwegian" not in doc(tmp_path)["options"]
    second = apply(capsys, first["id"], "--lang", "nb")
    assert second["options"]["lang"] == ["nb"] and second["options"]["norwegian"] == "asked"
    assert second["options_digest"] == doc(tmp_path)["options_digest"] != first["options_digest"]
    assert FOUND in text(tmp_path) and FORCED not in text(tmp_path) and "norwegian_heard" not in codes(second)

    n = len(stub_steps.CALLS)
    code, rec = run(capsys, a, "--lang", "nb")                            # another setting, as any other one
    assert code == 2 and rec["error"]["code"] == "output_exists" and "already_done" not in codes(rec, "notes")
    code, rec = run(capsys, a, "--lang", "nb", "--overwrite")
    assert code == 0 and len(stub_steps.CALLS) == n + 1 and rec["options"]["norwegian"] == "forced"
    assert FORCED in text(tmp_path)
    code, rec = run(capsys, a, "--lang", "no")                            # and now it's done
    assert code == 0 and codes(rec, "notes")[-1] == "already_done" and len(stub_steps.CALLS) == n + 1
    code, rec = run(capsys, a, "--lang", "nb,en")
    assert rec["error"]["code"] == "output_exists"


@pytest.mark.parametrize("typed,state", [("nb", "forced"), ("en,no", "asked")])
def test_a_pack_that_came_later_changes_nothing_about_how_it_was_asked_for(monkeypatch, tmp_path, capsys, typed, state):
    fs = use_fakes(monkeypatch, tmp_path)
    a = audio(tmp_path / "x.m4a", norwegian=NB)
    first = run(capsys, a, "--lang", typed)[1]
    record.record_path(first["id"]).unlink()                              # the transcript remembers it as well
    rec = apply(capsys, tmp_path / "x (transcript).json", "--lang", "no")
    assert ("install", {"pack_ids": ["nb"]}) in fs.calls and rec["options"]["norwegian"] == state
    assert rec["options_digest"] == first["options_digest"] and rec["engines"]["asr_tag"] == TAG
    assert FOUND in text(tmp_path) and (FORCED in text(tmp_path)) == (state == "forced")


def test_applying_another_language_keeps_it_forced(fx, tmp_path, capsys):
    thai = {"thai": {"screened": True, "screen_only": True, "thai_windows": 2}}
    first = run(capsys, audio(tmp_path / "x.m4a", ensemble=thai, norwegian=NB), "--lang", "nb")[1]
    rec = apply(capsys, first["id"], "--lang", "th")
    assert rec["options"]["lang"] == ["nb", "th"] and rec["options"]["norwegian"] == "forced"
    assert FORCED in text(tmp_path)


def test_follow_ups_keep_how_it_was_asked_for(fx, tmp_path, capsys):
    """Another format, a name typed in and speakers found later leave the text and the option as they were."""
    a = audio(tmp_path / "x.m4a", norwegian=NB)
    first = run(capsys, a, "--lang", "nb")[1]
    said = text(tmp_path)
    code, rec = run(capsys, a, "--lang", "nb", "--format", "md,json,vtt")
    assert code == 0 and rec["options"]["norwegian"] == "forced" and FOUND in (tmp_path / "x (transcript).vtt").read_text()
    code, obj, _ = cli_json(capsys, "relabel", first["id"], "--label", "speaker_0", "--name", A)
    assert code == 0 and doc(tmp_path)["options"]["norwegian"] == "forced" and text(tmp_path) == said
    voiceprint(platforms.data_dir() / "voices", B)
    code, rec = run(capsys, a, "--lang", "nb")
    assert code == 0 and codes(rec, "notes")[-1] == "voices_changed"
    rec = apply(capsys, rec["id"], "--choice", "names")
    assert doc(tmp_path)["options"]["norwegian"] == "forced" and text(tmp_path) == said
    assert doc(tmp_path)["options_digest"] == first["options_digest"]


def test_adding_speakers_later_doesnt_look_for_norwegian_again(monkeypatch, tmp_path, capsys, argvs):
    fs = use_fakes(monkeypatch, tmp_path, packs=("core", "nb"), fluidaudio=False)
    first = run(capsys, audio(tmp_path / "x.m4a", norwegian=NB), "--lang", "nb")[1]
    said = text(tmp_path)
    fs.fluidaudio = True
    del argvs[:]
    apply(capsys, first["id"], "--choice", "speakers")
    assert workers(argvs) == [] and text(tmp_path) == said and "**Speaker 1**" in (tmp_path / "x (transcript).md").read_text()
    assert doc(tmp_path)["options"]["norwegian"] == "forced"


def test_a_transcript_from_before_norwegian_works_as_it_did(fx, tmp_path, capsys):
    """Without the pack's language there is nothing new in the files, so an older version's are these: the same keys,
    the same digest, and every follow-up on them."""
    a = audio(tmp_path / "x.m4a", ensemble=HU, match={"speaker_1": B})
    first = run(capsys, a)[1]
    old = doc(tmp_path)
    assert list(old["options"]) == ["lang", "names", "speakers_off", "format", "voices"]
    assert list(first["options"]) == ["lang", "speakers", "names", "speakers_off", "format", "voices", "voices_dir"]
    assert old["options_digest"] == "52efce1a24460c27e0aa0ed0ea602fce8ffc36afc7e4b525b6599091658241dc"
    assert list(first["signals"]) == ["hu_word_share", "hu_detected", "hu_route", "thai_screened", "thai_windows",
                                      "thai_turns", "thai_seconds", "speaker_count"]
    voiceprint(platforms.data_dir() / "voices", B)
    code, rec = run(capsys, a)
    assert code == 0 and codes(rec, "notes")[-1] == "voices_changed"             # the digest is recognised
    apply(capsys, rec["id"], "--choice", "names")
    assert doc(tmp_path)["displays"]["speaker_1"] == B
    code, obj, _ = cli_json(capsys, "enroll", A, "--from", tmp_path / "x (transcript).json", "--label", "speaker_0")
    assert code == 0, obj
    rec = apply(capsys, tmp_path / "x (transcript).json", "--lang", "hu")
    assert rec["engines"]["asr_tag"] == "whisper-large-v3+ultra/v3-vote" and list(rec["options"]) == list(first["options"])


# --------------------------------------------------------------------------- Norwegian nobody asked for
def test_norwegian_heard_in_a_plain_run_is_offered(monkeypatch, tmp_path, capsys):
    use_fakes(monkeypatch, tmp_path, packs=("core", "th"), sizes={"core": 4.3e9, "hu": 3.1e9, "th": 9.3e9, "nb": 3.1e9})
    code, rec = run(capsys, audio(tmp_path / "x.m4a", ensemble=SOUNDS, norwegian=NB), "--lang", "en")
    assert code == 0 and codes(rec) == ["norwegian_heard"]                # not unsupported_language as well
    [w] = rec["warnings"]
    assert w["params"]["share"] == 75.0 and set(w["params"]) <= {"share", "id"}
    assert w["message"].startswith("75 % of this recording sounds Norwegian") and f"apply {rec['id']} --lang nb" in w["message"]
    [o] = [o for o in rec["offers"] if o["kind"] == "language"]
    assert o["options"] == ["nb"] and o["summary"][0].endswith("There's nothing to download.")   # Thai brought its model


def test_norwegian_heard_with_the_pack_there(fx, tmp_path, capsys):
    """The pack reads nothing until it's asked for, so having it is no reason to say nothing."""
    first = run(capsys, audio(tmp_path / "x.m4a", ensemble=SOUNDS, norwegian=NB))[1]
    assert codes(first) == ["norwegian_heard"] and FOUND not in text(tmp_path)
    apply(capsys, first["id"], "--lang", "nb")
    assert FOUND in text(tmp_path)


def test_norwegian_heard_without_room_for_its_pack(monkeypatch, tmp_path, capsys):
    use_fakes(monkeypatch, tmp_path, free_bytes=1e9)
    _, rec = run(capsys, audio(tmp_path / "x.m4a", ensemble=SOUNDS))
    assert codes(rec) == ["pack_not_installed"] and rec["warnings"][0]["params"]["reason"] == "no_room"
    assert not [o for o in rec["offers"] if o["kind"] == "language"]


@pytest.mark.parametrize("langs", ["nb", "en,no"])
def test_norwegian_asked_for_is_never_offered(fx, tmp_path, capsys, langs):
    _, rec = run(capsys, audio(tmp_path / "x.m4a", ensemble=SOUNDS, norwegian=NB), "--lang", langs)
    assert rec["warnings"] == [] and not [o for o in rec["offers"] if o["kind"] == "language"]


def test_norwegian_heard_cut_offs():
    from audiointake.contracts import ThaiSummary
    from audiointake.pipeline import norwegian_heard, unsupported_language

    def h(wl, thai_windows=0):
        return norwegian_heard(ThaiSummary(True, windows=len(wl), thai_windows=thai_windows, window_langs=wl))
    assert h([("no", 0.7)] * 2 + [("nn", 0.7)] * 2) == 100.0                       # both ways of writing it, together
    assert h([("no", 0.99)] * 3) is None and h([("no", 0.69)] * 9) is None and h([]) is None
    assert h([("no", 0.9)] * 4 + [("sv", 0.9)] * 5) is None and h([("no", 0.9)] * 4 + [("sv", 0.9)] * 4) == 50.0
    assert h([("sv", 0.99)] * 9) is None and h([("da", 0.99)] * 9) is None
    assert h([("nn", 0.9)] * 4 + [("vi", 0.9)] * 9 + [("th", 0.9)], thai_windows=1) == 80.0    # as the other warning
    mixed = ThaiSummary(True, windows=8, window_langs=[("no", 0.9)] * 4 + [("cy", 0.9)] * 4)
    assert unsupported_language(mixed) == ("cy", 50.0) and norwegian_heard(mixed) == 50.0


# --------------------------------------------------------------------------- --plan and the estimate
def test_a_plan_has_the_step_only_when_asked_for(fx, tmp_path, capsys):
    a = audio(tmp_path / "x.m4a", duration=600.0)

    def plan(*args):
        return run(capsys, a, "--plan", *args)[1]["plan"]
    assert plan() == {"routes": ["asr", "thai_screen", "diarization"], "estimate_s": None}
    assert plan("--lang", "nb") == {"routes": ["asr", "thai_screen", "norwegian_turns", "diarization"], "estimate_s": None}
    with lock.run_lock():
        record.speed_add("core", 6.0)
    assert plan()["estimate_s"] == plan("--lang", "en")["estimate_s"] == 60.0
    assert plan("--lang", "en,no")["estimate_s"] == 60.0 + 10 * pipeline.NORWEGIAN_S_PER_MIN
    with lock.run_lock():
        record.speed_add("norwegian_turns", 20.0)                           # this Mac's own, once there is one
    assert plan("--lang", "nb")["estimate_s"] == 200.0 and plan()["estimate_s"] == 60.0


def test_a_plan_without_the_pack_doesnt_count_it(monkeypatch, tmp_path, capsys):
    use_fakes(monkeypatch, tmp_path, packs=("core", "hu"))
    with lock.run_lock():
        record.speed_add("core", 6.0)
    _, rec = run(capsys, audio(tmp_path / "x.m4a", duration=600.0), "--plan", "--lang", "nb")
    assert "norwegian_turns" not in rec["plan"]["routes"] and rec["plan"]["estimate_s"] == 60.0


def test_its_speed_is_kept_on_its_own(fx, tmp_path, capsys):
    run(capsys, audio(tmp_path / "x.m4a", norwegian=NB), "--lang", "nb")
    assert record.speed_median("norwegian_turns") is not None and record.speed_median("core") is None
    run(capsys, audio(tmp_path / "y.m4a", norwegian=NB))
    assert record.speed_median("core") is not None


# --------------------------------------------------------------------------- AUDIOINTAKE_KEEP_STEPS, for measuring
def test_the_workers_output_is_kept_only_when_a_folder_is_named(fx, tmp_path, capsys, monkeypatch):
    monkeypatch.delenv(pipeline.KEEP_STEPS, raising=False)
    before = {p for p in tmp_path.rglob("*norwegian*")}
    run(capsys, audio(tmp_path / "x.m4a", norwegian=NB), "--lang", "nb")
    monkeypatch.setenv(pipeline.KEEP_STEPS, "")
    run(capsys, audio(tmp_path / "y.m4a", norwegian=NB), "--lang", "nb")
    assert {p for p in tmp_path.rglob("*norwegian*")} == before
    monkeypatch.setenv(pipeline.KEEP_STEPS, str(tmp_path / "kept" / "run1"))
    run(capsys, audio(tmp_path / "Møte 1.m4a", norwegian=NB), "--lang", "nb")
    run(capsys, audio(tmp_path / "z.m4a", norwegian=NB))                       # the step didn't run
    assert [p.name for p in (tmp_path / "kept" / "run1").iterdir()] == ["Møte 1.norwegian.json"]
    got = json.loads((tmp_path / "kept" / "run1" / "Møte 1.norwegian.json").read_text(encoding="utf-8"))
    assert set(got) == {"norwegian", "state", "model", "turns_from", "turns", "clips", "stats", "debug"}


def test_a_folder_that_cant_be_written_costs_nothing(fx, tmp_path, capsys, monkeypatch):
    (tmp_path / "file").write_text("in the way", encoding="utf-8")
    monkeypatch.setenv(pipeline.KEEP_STEPS, str(tmp_path / "file"))
    _, rec = run(capsys, audio(tmp_path / "x.m4a", norwegian=NB), "--lang", "nb")
    assert rec["warnings"] == [] and FOUND in text(tmp_path)
    assert "keep steps: FileExistsError" in Path(rec["log"]).read_text(encoding="utf-8")
