"""bench/stats.py: paired intervals over single clips and over whole groups of clips.

Made-up counts only. The intervals of the ungrouped runs were taken from the script as it was before it learned
groups, so they also pin that a run without a group file prints what it always printed.
"""
from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("bench_stats", ROOT / "bench" / "stats.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


st = _load()


def made_up(n: int = 40) -> dict:
    """Two systems on n clips, three recordings of most sentences; every fourth clip has a digit in its reference."""
    r = random.Random(7)
    ref = {f"{100 + k // 3}-{k:04d}": r.randint(5, 30) for k in range(n)}
    clips = lambda worst: {i: [w, r.randint(0, min(w, worst))] for i, w in ref.items()}
    nodigit = [i for k, i in enumerate(ref) if k % 4]
    return {"xx_xx": {"one": {"clips": clips(6), "no_digit_ids": nodigit},
                      "two": {"clips": clips(8), "no_digit_ids": nodigit}}}


@pytest.fixture
def score(tmp_path) -> Path:
    p = tmp_path / "score.json"
    p.write_text(json.dumps(made_up()), encoding="utf-8")
    return p


def run(capsys, *argv) -> str:
    assert st.main(["diff", *map(str, argv)]) == 0
    return capsys.readouterr().out


def refused(capsys, *argv) -> str:
    with pytest.raises(SystemExit) as e:
        st.main(["diff", *map(str, argv)])
    assert e.value.code == 2
    return capsys.readouterr().err


def put(path: Path, value) -> Path:
    path.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")
    return path


PAIR = ("xx_xx:one", "xx_xx:two")
GOLDEN = {
    (): "xx_xx:one 20.38% - xx_xx:two 28.32% = -7.94 points [95% -16.10, +0.00] over 40 clips (all); interval includes 0",
    ("--json",): '{"a": "xx_xx:one", "b": "xx_xx:two", "subset": "all", "clips": 40, "rate_a": 20.38, "rate_b": 28.325, "diff": -7.945, "ci95": [-16.102, 0.0], "excludes_zero": false, "resamples": 10000, "seed": 42}',
    ("--subset", "no_digit"): "xx_xx:one 22.57% - xx_xx:two 29.93% = -7.36 points [95% -18.10, +2.70] over 30 clips (no_digit); interval includes 0",
    ("--subset", "no_digit", "--resamples", "500", "--seed", "3", "--json"): '{"a": "xx_xx:one", "b": "xx_xx:two", "subset": "no_digit", "clips": 30, "rate_a": 22.565, "rate_b": 29.929, "diff": -7.363, "ci95": [-18.075, 1.983], "excludes_zero": false, "resamples": 500, "seed": 3}',
}


@pytest.mark.parametrize("options", GOLDEN, ids=lambda o: " ".join(o) or "plain")
def test_without_a_group_file_the_output_is_what_it_always_was(score, capsys, options):
    assert run(capsys, score, *PAIR, *options) == GOLDEN[options] + "\n"


@pytest.mark.parametrize("subset", ["all", "no_digit"])
def test_one_clip_per_group_gives_the_ungrouped_interval_exactly(score, tmp_path, capsys, subset):
    clips = made_up()["xx_xx"]["one"]["clips"]
    groups = put(tmp_path / "g.json", {i: f"g{n}" for n, i in enumerate(clips)})
    options = (score, *PAIR, "--subset", subset, "--json")
    plain, grouped = json.loads(run(capsys, *options)), json.loads(run(capsys, *options, "--groups", groups))
    assert grouped.pop("groups") == plain["clips"]
    assert grouped == plain


def test_one_clip_per_group_draws_the_same_to_the_last_bit():
    d = made_up()["xx_xx"]
    a, b = d["one"]["clips"], d["two"]["clips"]
    ids = sorted(a)
    names = [f"g{n}" for n in range(len(ids))]
    random.Random(1).shuffle(names)   # what the groups are called doesn't matter
    assert st.paired_bootstrap(a, b, ids, 2000, 42, dict(zip(ids, names))) == st.paired_bootstrap(a, b, ids, 2000, 42)


def test_whole_groups_are_drawn_and_paired():
    """Every drawn sum has to be made of whole groups, the same ones on both sides."""
    a = {"a1": [10, 1], "a2": [10, 1], "b1": [10, 5], "c1": [20, 2], "c2": [20, 0]}
    b = {i: [w, e + 1] for i, (w, e) in a.items()}
    groups = {i: i[0] for i in a}
    diff, lo, hi = st.paired_bootstrap(a, b, list(a), 3000, 42, groups)
    per = {"a": (20, 2, 4), "b": (10, 5, 6), "c": (40, 2, 4)}
    possible = set()
    for x in per.values():
        for y in per.values():
            for z in per.values():
                ref, ea, eb = map(sum, zip(x, y, z))
                possible.add(100.0 * ea / ref - 100.0 * eb / ref)
    assert diff == 100.0 * 9 / 70 - 100.0 * 14 / 70
    assert lo in possible and hi in possible and lo < diff < hi


def test_groups_widen_the_interval_when_clips_of_a_group_agree(tmp_path, capsys):
    clips = {f"{g:02d}-{k}": g for g in range(12) for k in range(5)}
    d = {"xx_xx": {"one": {"clips": {i: [10, 3 * (g % 2)] for i, g in clips.items()}},
                   "two": {"clips": {i: [10, 1] for i in clips}}}}
    s, g = put(tmp_path / "s.json", d), put(tmp_path / "g.json", clips)   # whole numbers are fine as names
    width = lambda r: r["ci95"][1] - r["ci95"][0]
    plain = json.loads(run(capsys, s, *PAIR, "--json"))
    grouped = json.loads(run(capsys, s, *PAIR, "--json", "--groups", g))
    assert grouped["diff"] == plain["diff"] == 5.0
    assert (grouped["clips"], grouped["groups"]) == (60, 12)
    assert width(grouped) > 1.8 * width(plain)


def test_any_count_per_clip_compares_with_its_own_reference_units(tmp_path, capsys):
    """Missing words, or words with the wrong speaker, as systems that carry nothing but their clips."""
    d = {"set": {"one-missing": {"clips": {"x": [10, 0], "y": [30, 6], "z": [20, 0]}},
                 "two-missing": {"clips": {"x": [12, 6], "y": [30, 0], "z": [20, 0]}}}}
    s = put(tmp_path / "s.json", d)
    r = json.loads(run(capsys, s, "set:one-missing", "set:two-missing", "--json"))
    assert (r["rate_a"], r["rate_b"], r["diff"]) == (10.0, round(600 / 62, 3), round(10 - 600 / 62, 3))


def test_a_list_of_ids_is_the_same_as_a_score_with_only_those_clips(score, tmp_path, capsys):
    keep = sorted(made_up()["xx_xx"]["one"]["clips"])[5:20]
    small = made_up()
    for system in small["xx_xx"].values():
        system["clips"] = {i: v for i, v in system["clips"].items() if i in keep}
    listed = put(tmp_path / "women.txt", "\n".join(reversed(keep)) + "\n\n")
    r = json.loads(run(capsys, score, *PAIR, "--ids", listed, "--json"))
    assert r.pop("ids") == "women.txt" and r["clips"] == 15
    assert r == json.loads(run(capsys, put(tmp_path / "small.json", small), *PAIR, "--json"))
    both = json.loads(run(capsys, score, *PAIR, "--ids", listed, "--subset", "no_digit", "--json"))
    assert both["clips"] == len(set(keep) & set(made_up()["xx_xx"]["one"]["no_digit_ids"])) < 15


def test_the_text_line_names_the_groups_and_the_list(score, tmp_path, capsys):
    clips = sorted(made_up()["xx_xx"]["one"]["clips"])
    groups = put(tmp_path / "g.json", {i: i.split("-")[0] for i in clips})
    listed = put(tmp_path / "some.txt", "\n".join(clips[:9]))
    assert "over 40 clips in 14 groups (all); " in run(capsys, score, *PAIR, "--groups", groups)
    assert "over 9 clips in 3 groups (all, some.txt); " in run(capsys, score, *PAIR, "--groups", groups, "--ids", listed)


def test_a_group_file_that_cannot_be_right_is_refused(score, tmp_path, capsys):
    clips = sorted(made_up()["xx_xx"]["one"]["clips"])
    whole = {i: "g" + i for i in clips}
    g = tmp_path / "g.json"
    why = lambda value: refused(capsys, score, *PAIR, "--groups", put(g, value))
    assert f"no group for 1 of 40 clips, {clips[3]} first" in why({i: v for i, v in whole.items() if i != clips[3]})
    assert "in one group" in why(dict.fromkeys(clips, "same"))
    assert "isn't a name" in why({**whole, clips[0]: None})
    assert "isn't a name" in why({**whole, clips[0]: ""})
    assert "isn't one JSON object" in why(clips)
    assert "names a clip twice" in why(f'{{"{clips[0]}": "a", "{clips[0]}": "b"}}')
    assert "error:" in why("not json")
    assert "No such file" in refused(capsys, score, *PAIR, "--groups", tmp_path / "none.json")


def test_a_group_file_may_name_more_clips_than_are_compared(score, tmp_path, capsys):
    clips = made_up()["xx_xx"]["one"]["clips"]
    g = {i: i.split("-")[0] for i in clips}
    a = run(capsys, score, *PAIR, "--json", "--groups", put(tmp_path / "a.json", g))
    assert a == run(capsys, score, *PAIR, "--json", "--groups", put(tmp_path / "b.json", {**g, "other": "z"}))


def test_a_list_that_names_an_unknown_clip_or_none_is_refused(score, tmp_path, capsys):
    clips = sorted(made_up()["xx_xx"]["one"]["clips"])
    assert "1 of its 2 ids aren't in both sides, nope first" in refused(
        capsys, score, *PAIR, "--ids", put(tmp_path / "i.txt", f"{clips[0]}\nnope\n"))
    assert "no clip is left" in refused(capsys, score, *PAIR, "--ids", put(tmp_path / "i.txt", "\n"))
