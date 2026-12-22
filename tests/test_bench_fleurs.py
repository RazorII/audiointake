"""bench/fleurs.py --every-recording: the whole test set kept and scored, and the default left as it was.

Made-up sentences and a few made-up bytes in place of sound: no download, no audio.
"""
from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"bench_{name}", ROOT / "bench" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fl, st = _load("fleurs"), _load("stats")


def made_up_rows(ids) -> list[dict]:
    """Three recordings of every id, in no order; the bytes say which row they are."""
    order = [int(i) for i in ids] * 3
    random.Random(5).shuffle(order)
    return [{"id": i, "raw_transcription": f"Blim nar {i % 7} florp {'dax' if i % 2 else 'nine'}.",
             "audio": {"bytes": b"row %d" % n, "path": f"{n}.wav"}} for n, i in enumerate(order)]


@pytest.fixture
def parquet(tmp_path, monkeypatch):
    """A pinned parquet per language, in a folder prep is told to look in."""
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    src = tmp_path / "parquets"
    src.mkdir()

    def make(lang: str, rows: list[dict]) -> Path:
        p = src / f"{lang}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), p)
        monkeypatch.setitem(fl.PARQUETS, lang, (p.stat().st_size, fl.sha256_file(p)))
        return src
    return make


def listing(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir())}


def test_every_recording_keeps_the_whole_parquet_in_its_order(tmp_path, parquet, capsys):
    rows = made_up_rows(range(1600, 1690))                             # more than one batch of 64
    src = parquet("nb_no", rows)
    assert fl.main(["prep", str(tmp_path / "w"), "nb_no", "--parquet-dir", str(src), "--every-recording"]) == 0
    assert capsys.readouterr().out == "nb_no: 270/270 clips\n"
    out = tmp_path / "w" / "fl" / "nb_no"
    want = {}
    for n, r in enumerate(rows):
        want[f"{r['id']}-{n:04d}.wav"] = b"row %d" % n
        want[f"{r['id']}-{n:04d}.ref"] = r["raw_transcription"].encode()
    assert listing(out) == dict(sorted(want.items()))
    assert fl.every_ids(out) == [f"{r['id']}-{n:04d}" for n, r in enumerate(rows)]


def test_every_recording_of_a_scored_language_isnt_cut_to_its_fixed_list(tmp_path, parquet, capsys):
    src = parquet("de_de", made_up_rows([*fl.IDS["de_de"], 3000]))     # 51 sentences, 50 of them in the list
    assert fl.main(["prep", str(tmp_path / "w"), "de_de", "--parquet-dir", str(src), "--every-recording"]) == 0
    assert capsys.readouterr().out == "de_de: 153/153 clips\n"


def test_the_default_still_writes_one_recording_of_each_listed_sentence(tmp_path, parquet, capsys):
    rows = made_up_rows(fl.IDS["de_de"])
    src = parquet("de_de", rows)
    assert fl.main(["prep", str(tmp_path / "w"), "de_de", "--parquet-dir", str(src)]) == 0
    assert capsys.readouterr().out == "de_de: 50/50 clips\n"
    shuffled = list(rows)
    random.Random(42).shuffle(shuffled)
    first = {}
    for r in shuffled:
        first.setdefault(str(r["id"]), r["audio"]["bytes"])
    got = listing(tmp_path / "w" / "fl" / "de_de")
    assert {k[:-4]: v for k, v in got.items() if k.endswith(".wav")} == first
    assert sorted(got) == sorted([f"{i}.wav" for i in fl.IDS["de_de"]] + [f"{i}.ref" for i in fl.IDS["de_de"]])


def test_every_recording_is_scored_and_drawn_by_sentence(tmp_path, capsys):
    ref, hyp = tmp_path / "fl" / "nb_no", tmp_path / "fo"
    ref.mkdir(parents=True)
    said = {"1600-0000": "blim nar", "1601-0001": "florp dax zib", "1600-0002": "blim nar", "1601-0003": "florp 9 zib"}
    for i, text in said.items():
        (ref / f"{i}.ref").write_text(text, encoding="utf-8")
    (ref / "1600.ref").write_text("a listed clip, not one of these", encoding="utf-8")
    for system, wrong in (("one", "1600-0002"), ("two", "1601-0001")):
        (hyp / system / "nb_no").mkdir(parents=True)
        for i, text in said.items():
            (hyp / system / "nb_no" / f"{i}.txt").write_text("zub zub" if i == wrong else text, encoding="utf-8")
    score, groups = tmp_path / "score.json", tmp_path / "groups.json"
    assert fl.main(["score", str(tmp_path), "one", "two", "--every-recording", "--json", str(score),
                    "--groups", str(groups)]) == 0
    capsys.readouterr()
    d = json.loads(score.read_text(encoding="utf-8"))["nb_no"]
    assert d["one"]["clips"] == {"1600-0000": [2, 0], "1601-0001": [3, 0], "1600-0002": [2, 2], "1601-0003": [3, 0]}
    assert d["two"]["no_digit_ids"] == ["1600-0000", "1601-0001", "1600-0002"]
    assert json.loads(groups.read_text(encoding="utf-8")) == {i: i[:4] for i in said}
    assert st.main(["diff", str(score), "nb_no:one", "nb_no:two", "--groups", str(groups), "--json"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert (r["clips"], r["groups"], r["diff"]) == (4, 2, -10.0)


def test_groups_need_every_recording(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        fl.main(["score", str(tmp_path), "one", "--groups", str(tmp_path / "g.json")])
    assert e.value.code == 2 and "--every-recording" in capsys.readouterr().err
