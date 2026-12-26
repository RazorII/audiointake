"""bench/norwegian_routes.py: the whole command on Norwegian clips, and the score of Norwegian conversation.

The command is a pretend one, a small program that writes the transcript and prints the record `audiointake
transcribe` would; what it says of each clip is set in a file beside it. No model, no network.
"""
from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RAN, CORE, NONE = "core+whisper-large-v3-norwegian", "core", "norwegian_none"


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "bench" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


nr = _load("norwegian_routes")


# --------------------------------------------------------------------------- numbers and text

@pytest.mark.parametrize("n,words", [
    (0, "null"), (7, "sju"), (20, "tjue"), (25, "tjuefem"), (100, "hundre"), (101, "hundre og en"),
    (450, "fire hundre og femti"), (1000, "tusen"), (2500, "to tusen fem hundre"), (3012, "tre tusen og tolv"),
    (100000, "hundre tusen"), (1000000, "en million"), (2000001, "to millioner og en"),
    (3 * 10 ** 9, "tre milliarder")])
def test_cardinals(n, words):
    assert nr.cardinal(n) == words


@pytest.mark.parametrize("n,word", [(1, "første"), (3, "tredje"), (13, "trettende"), (16, "sekstende"), (20, "tjuende"),
                                    (21, "tjueførste"), (30, "trettiende"), (31, "trettiførste"), (40, "førtiende")])
def test_ordinals(n, word):
    assert nr.ordinal(n) == word


@pytest.mark.parametrize("s,words", [("1987", "nittenåttisju"), ("1900", "nittenhundre"), ("2014", "totusenogfjorten"),
                                     ("2000", "to tusen"), ("2100", "to tusen hundre"), ("07", "null sju"),
                                     ("0", "null"), ("1234567890123", "en to tre fire fem seks sju åtte ni null en to tre")])
def test_a_run_of_digits_is_said_as_people_say_it(s, words):
    assert nr.digits(s) == words


@pytest.mark.parametrize("text,words", [
    ("Klokka 21 kom hun.", "klokka tjueen kom hun"),
    ("den 3. mai", "den tredje mai"), ("Han er nr. 3. Hun", "han er nr tre hun"), ("i 3.", "i tre"),
    ("25 000 kroner", "tjuefem tusen kroner"), ("(25 000)", "tjuefem tusen"), ("25.000 kroner", "tjuefem tusen kroner"),
    ("kl. 18:30", "kl atten tretti"), ("kl. 08.00", "kl åtte null null"), ("3,5 meter", "tre komma fem meter"),
    ("20% av", "tjue prosent av"), ("20 % av", "tjue prosent av"), ("i 1987.", "i nittenåttisju"),
    ("7 8 9", "sju åtte ni"), ("vi går [×7] hjem", "vi går hjem")])
def test_a_texts_scored_words(text, words):
    assert nr.words_of(text) == words.split()


@pytest.mark.parametrize("marked,clean", [
    ("vi <latter> ler", "vi ler"), ("korsjen\\hvordan går det", "hvordan går det"), ("%heh ja %unint", "ja"),
    ("en sj% skole", "en skole"), ("20% er 20%", "20% er 20%"), ("NRK£ sier", "sier"), ("New_York", "NewYork"),
    ("bare ord.", "bare ord.")])
def test_nb_samtales_marks_are_taken_out(marked, clean):
    assert nr.samtale_text(marked) == clean


# --------------------------------------------------------------------------- errors

def test_the_errors_are_counted_by_kind():
    ref, hyp = "en to tre fire".split(), "en ti tre fire fem".split()
    assert nr.tally(ref, hyp) == {"words": 4, "wrong": 1, "added": 1, "left_out": 0, "missing": 0, "edits": 2}
    assert nr.tally(ref, []) == {"words": 4, "wrong": 0, "added": 0, "left_out": 4, "missing": 0, "edits": 4}
    assert nr.tally([], ["en"]) == {"words": 0, "wrong": 0, "added": 1, "left_out": 0, "missing": 0, "edits": 1}


def test_words_left_out_count_as_missing_speech_from_five_in_a_row():
    ref = "a b c d e f g".split()
    assert nr.tally(ref, ["a", "g"])["missing"] == 5
    assert nr.tally(ref, ["a", "f", "g"])["missing"] == 0


def test_the_edits_are_the_fleurs_scorers():
    rng = random.Random(1)
    for _ in range(300):
        ref, hyp = ([rng.choice("abcd") for _ in range(rng.randrange(9))] for _ in range(2))
        got = nr.tally(ref, hyp)
        assert got["edits"] == nr.fleurs.edit_distance(ref, hyp)
        assert len(ref) - got["left_out"] == len(hyp) - got["added"]


# --------------------------------------------------------------------------- the command

CLI = """#!{python}
import json, sys
from pathlib import Path
here = Path(__file__).parent
argv = sys.argv[1:]
if argv == ["--version"]:
    print((here / "version").read_text())
    sys.exit(0)
calls = here / "calls.json"
calls.write_text(json.dumps(json.loads(calls.read_text()) + [argv] if calls.exists() else [argv]))
says = json.loads((here / "says.json").read_text())
n = argv.index("--format")
nb = "--lang" in argv
out, records = Path(argv[argv.index("--outdir") + 1]), []
for w in argv[1:argv.index("--lang") if nb else n]:
    x = {{**says["*"], **says.get(Path(w).stem, {{}})}}
    if x.get("no_record"):
        continue
    if not x.get("no_file"):
        turns = [{{"label": "Speaker 1", "start": 0, "end": 1, "text": t}} for t in x["turns"]]
        (out / (Path(w).stem + " (transcript).json")).write_text(json.dumps({{"turns": turns}}))
    records.append({{"exit": 0, "status": x["status"], "error": x["error"], "input": {{"path": w}},
                    "engines": {{"asr_tag": x["tag"] if nb else x["plain_tag"]}},
                    "warnings": [{{"code": c, "params": {{}}}} for c in x["warnings"]],
                    "notes": [{{"code": c}} for c in x["notes"]]}})
if says.get("garbage"):
    print("oh no")
    sys.exit(3)
print(json.dumps({{"exit": 0, "records": records}}))
"""
SAYS = {"turns": ["Hei", "på deg"], "status": "done", "error": None, "tag": RAN, "plain_tag": CORE, "warnings": [],
        "notes": []}


class Pretend:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        folder.mkdir()
        self.path = folder / "audiointake"
        self.path.write_text(CLI.format(python=sys.executable), encoding="utf-8")
        self.path.chmod(0o755)
        self.version("audiointake 9.9.9")
        self.says()

    def version(self, text: str) -> None:
        (self.folder / "version").write_text(text, encoding="utf-8")

    def says(self, clips: dict | None = None, garbage: bool = False, **every) -> None:
        (self.folder / "says.json").write_text(json.dumps({"*": {**SAYS, **every}, **(clips or {}), "garbage": garbage}),
                                               encoding="utf-8")

    @property
    def calls(self) -> list[list[str]]:
        p = self.folder / "calls.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


@pytest.fixture
def cli(tmp_path: Path) -> Pretend:
    return Pretend(tmp_path / "bin")


def _refs(path: Path, refs: dict[str, str]) -> Path:
    path.write_text("".join(json.dumps({"id": i, "ref": r, "group": f"P{n}"}) + "\n"
                            for n, (i, r) in enumerate(refs.items())), encoding="utf-8")
    return path


@pytest.fixture
def talk(tmp_path: Path, cli: Pretend):
    """Three conversation clips in a folder, their reference list, and how to run the command on them."""
    clips = tmp_path / "clips"
    (clips / "sub").mkdir(parents=True)
    for name in ("a.wav", "sub/b.wav", "c.wav", "not listed.wav"):
        (clips / name).write_bytes(b"RIFF")
    refs = _refs(tmp_path / "refs.jsonl", {"a": "Hei på deg", "b": "Klokka 21", "c": "hei"})

    class Talk:
        out = tmp_path / "out"

        @staticmethod
        def run(*flags: str) -> int:
            return nr.main(["samtale", str(clips), str(refs), str(Talk.out), "--cli", str(cli.path), *flags])
    Talk.clips, Talk.refs = clips, refs
    return Talk


def _texts(d: Path) -> dict[str, str]:
    return {p.stem: p.read_text(encoding="utf-8").strip() for p in d.glob("*.txt")}


def test_the_whole_command_runs_with_lang_nb_and_its_turns_are_the_text(talk, cli, capsys):
    cli.says({"b": {"turns": ["Klokka 21 [×4]", "ja"]}})
    assert talk.run("--batch", "2") == 0
    assert _texts(talk.out / "norwegian") == {"a": "Hei på deg", "b": "Klokka 21 ja", "c": "Hei på deg"}
    assert len(cli.calls) == 2                                         # three clips, two at a time
    argv = cli.calls[0]
    assert argv[:3] == ["transcribe", str(talk.clips / "a.wav"), str(talk.clips / "sub" / "b.wav")]
    n = argv.index("--outdir")
    assert argv[3:n] == ["--lang", "nb", "--format", "json"] and argv[n + 2:] == ["--no-names", "--overwrite", "--json"]
    book = json.loads((talk.out / "norwegian" / "clips.json").read_text(encoding="utf-8"))
    assert (book["cli"], book["lang"]) == ("audiointake 9.9.9", "nb")
    assert book["clips"]["a"] == {"tag": RAN, "warnings": [], "notes": []}
    assert [p.name for p in (talk.out / "norwegian").iterdir() if p.is_dir()] == []    # no transcripts left behind
    assert f"3 clips; tags {{'{RAN}': 3}}" in capsys.readouterr().out


def test_plain_runs_the_same_clips_without_lang_nb_into_a_folder_of_its_own(talk, cli):
    assert talk.run("--plain") == 0
    assert "--lang" not in cli.calls[0]
    assert set(_texts(talk.out / "plain")) == {"a", "b", "c"} and not (talk.out / "norwegian").exists()


@pytest.mark.parametrize("says,why", [
    ({"tag": CORE}, "nothing in its record shows that the Norwegian step ran (core)"),
    ({"tag": ""}, "nothing in its record shows"),
    ({"tag": "core+nb-failed"}, "a route failed"),
    ({"tag": CORE, "warnings": ["norwegian_failed"]}, "warns of norwegian_failed"),
    ({"tag": CORE, "warnings": ["norwegian_skipped"]}, "warns of norwegian_skipped"),
    ({"tag": CORE, "warnings": ["pack_not_installed"]}, "warns of pack_not_installed"),
    ({"warnings": ["no_speaker_labels"]}, "warns of no_speaker_labels"),
    ({"tag": CORE, "warnings": ["norwegian_heard"]}, "nothing in its record shows"),
    ({"status": "failed", "error": {"code": "asr_failed"}}, "says 'failed', asr_failed"),
    ({"no_record": True}, "gave no record"),
    ({"no_file": True}, "wrote no transcript"),
], ids=lambda x: x if isinstance(x, str) else "")
def test_a_clip_the_step_didnt_vouch_for_is_refused_and_gets_no_text(talk, cli, says, why):
    cli.says({"b": says})
    with pytest.raises(SystemExit) as stop:
        talk.run()
    assert "1 clip(s) refused" in str(stop.value) and f"  b: " in str(stop.value) and why in str(stop.value)
    assert set(_texts(talk.out / "norwegian")) == {"a", "c"}
    with pytest.raises(SystemExit, match="lacks 1 transcript"):        # so it can't be scored either
        nr.main(["score", str(talk.refs), str(talk.out), "norwegian"])


def test_plain_refuses_a_clip_the_step_ran_on(talk, cli):
    cli.says({"c": {"plain_tag": RAN}})
    with pytest.raises(SystemExit, match="ran without being asked"):
        talk.run("--plain")


def test_a_clip_with_nothing_norwegian_found_counts_and_is_named(talk, cli, capsys):
    cli.says({"c": {"tag": CORE, "notes": [NONE], "turns": ["hej"]}})
    assert talk.run() == 0
    assert _texts(talk.out / "norwegian")["c"] == "hej"
    assert "the step found no Norwegian in 1: c" in capsys.readouterr().out
    assert nr.main(["score", str(talk.refs), str(talk.out), "norwegian"]) == 0
    assert "the step found no Norwegian in 1 clip(s)" in capsys.readouterr().out


def test_a_batch_refused_whole_stops_the_run(talk, cli):
    cli.says(tag=CORE)
    with pytest.raises(SystemExit, match="1 clip.s. refused"):
        talk.run("--batch", "1")
    assert len(cli.calls) == 1


def test_no_records_at_all_stop_the_run(talk, cli):
    cli.says(garbage=True)
    with pytest.raises(SystemExit, match="printed no records .exit 3."):
        talk.run()


def test_a_new_run_leaves_no_text_of_an_earlier_one(talk, cli):
    assert talk.run() == 0
    cli.says({"b": {"tag": CORE}})
    with pytest.raises(SystemExit):
        talk.run()
    assert "b" not in _texts(talk.out / "norwegian")


def test_resume_reads_only_what_is_missing_and_only_for_the_same_version(talk, cli):
    cli.says({"b": {"tag": CORE}})
    with pytest.raises(SystemExit):
        talk.run()
    cli.says()
    assert talk.run("--resume") == 0
    assert [Path(x).stem for x in cli.calls[-1][1:cli.calls[-1].index("--lang")]] == ["b"]
    assert set(_texts(talk.out / "norwegian")) == {"a", "b", "c"}
    cli.version("audiointake 9.9.10")
    with pytest.raises(SystemExit, match="was begun by audiointake 9.9.9"):
        talk.run("--resume")
    n = len(cli.calls)
    assert talk.run() == 0 and len(cli.calls) == n + 1                  # without --resume it starts afresh


def test_clips_missing_or_there_twice_are_refused(talk):
    (talk.clips / "sub" / "a.wav").write_bytes(b"RIFF")
    with pytest.raises(SystemExit, match="two clips called a.wav"):
        talk.run()
    (talk.clips / "sub" / "a.wav").unlink()
    (talk.clips / "c.wav").unlink()
    with pytest.raises(SystemExit, match="lacks 1 of the clips, c.wav"):
        talk.run()


# --------------------------------------------------------------------------- FLEURS

@pytest.fixture
def sentences(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(nr, "FLEURS_CLIPS", 2)
    d = tmp_path / "w" / "fl" / "nb_no"
    d.mkdir(parents=True)
    for i, ref in (("1855-0000", "Hei på deg"), ("1716-0001", "Klokka 21")):
        (d / f"{i}.wav").write_bytes(b"RIFF")
        (d / f"{i}.ref").write_text(ref, encoding="utf-8")
    return tmp_path / "w"


def test_the_fleurs_clips_go_where_the_fleurs_scorer_reads(sentences, cli, capsys):
    assert nr.main(["fleurs", str(sentences), "--cli", str(cli.path)]) == 0
    assert nr.main(["fleurs", str(sentences), "--cli", str(cli.path), "--plain"]) == 0
    assert nr.fleurs.score(sentences, ["norwegian", "plain"], None, every=True) in (0, None)
    out = capsys.readouterr().out
    # 5 words: the second clip's 2 come out as 3 others. "21" stays "21" here, as for every FLEURS language.
    assert "norwegian=60.00%" in out and "plain=60.00%" in out


def test_a_part_of_the_fleurs_test_set_is_refused(sentences, cli):
    (sentences / "fl" / "nb_no" / "1716-0001.wav").unlink()
    with pytest.raises(SystemExit, match="doesn't hold the 2 clips"):
        nr.main(["fleurs", str(sentences), "--cli", str(cli.path)])
    (sentences / "fl" / "nb_no" / "1716-0001.ref").unlink()
    with pytest.raises(SystemExit, match="--every-recording"):
        nr.main(["fleurs", str(sentences), "--cli", str(cli.path)])
    assert cli.calls == []


# --------------------------------------------------------------------------- NB Samtale

def _segment(n: int, **over) -> dict:
    return {"file_name": f"data/test/bm/s_{n:04}.wav", "orthography": "bm", "orthographic": f"ord nummer {n}",
            "overlap_previous": False, "overlap_next": False, "duration": 2.0, "speaker_id": f"P{n % 20}",
            "source_file_id": "s", "segment_id": f"{n:04}", **over}


def test_the_reference_list_takes_clean_bokmal_and_few_clips_a_speaker(tmp_path):
    rows = [_segment(0, orthography="nn"), _segment(1, overlap_previous=True), _segment(2, overlap_next=True),
            _segment(3, duration=0.99), _segment(4, orthographic="<latter> %heh"),
            _segment(5, orthographic="ja %heh <latter> 5"), _segment(6, duration=1)]
    assert nr.samtale_refs(rows) == [{"id": "s_0005", "ref": "ja 5", "group": "P5"},
                                     {"id": "s_0006", "ref": "ord nummer 6", "group": "P6"}]
    many = [_segment(n, speaker_id="P1") for n in range(100)] + [_segment(n) for n in range(100, 1100)]
    kept = nr.samtale_refs(many)
    assert len(kept) == 600 and [x["id"] for x in kept] == sorted(x["id"] for x in kept)
    assert sum(x["group"] == "P1" for x in kept) <= 40
    assert nr.samtale_refs(many) == kept                                 # drawn the same way every time
    (tmp_path / "m.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert nr.main(["refs", str(tmp_path / "m.jsonl"), str(tmp_path / "r.jsonl")]) == 0
    assert list(nr.load_refs(tmp_path / "r.jsonl")) == ["s_0005", "s_0006"]


def test_metadata_without_its_columns_is_refused():
    row = _segment(1)
    del row["overlap_next"]
    with pytest.raises(SystemExit, match="no overlap_next"):
        nr.samtale_refs([row])


def test_numbers_score_as_words_on_both_sides(tmp_path, capsys):
    refs = _refs(tmp_path / "r.jsonl", {"a": "Klokka 21 kom hun", "b": "fem av seks", "c": "bare ord her"})
    d = tmp_path / "out" / "x"
    d.mkdir(parents=True)
    for i, t in (("a", "klokka tjueen kom hun"), ("b", "5 av 6"), ("c", "bare her")):
        (d / f"{i}.txt").write_text(t, encoding="utf-8")
    assert nr.main(["score", str(refs), str(tmp_path / "out"), "x", "--json", str(tmp_path / "s.json"),
                    "--groups", str(tmp_path / "g.json")]) == 0
    assert "x=10.00% (no digit 16.67%): 0 wrong, 0 added, 1 left out, 0 of them in runs" in capsys.readouterr().out
    got = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))["nb_samtale"]["x"]
    assert (got["kind"], got["rate"], got["no_digit_ids"]) == ("WER", 10.0, ["b", "c"])
    assert got["clips"] == {"a": [4, 0], "b": [3, 0], "c": [3, 1]}
    assert json.loads((tmp_path / "g.json").read_text(encoding="utf-8")) == {"a": "P0", "b": "P1", "c": "P2"}


@pytest.mark.parametrize("lines", ['{"id": "a", "ref": "ja"}\n{"id": "a", "ref": "nei"}\n', '{"id": "a", "ref": " - "}\n',
                                   '{"ref": "ja"}\n', "", "not json\n"], ids=["twice", "no-words", "no-id", "empty", "json"])
def test_a_reference_list_with_nothing_to_score_against_is_refused(tmp_path, lines):
    (tmp_path / "r.jsonl").write_text(lines, encoding="utf-8")
    with pytest.raises(SystemExit):
        nr.load_refs(tmp_path / "r.jsonl")
