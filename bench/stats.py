#!/usr/bin/env python3
"""Paired bootstrap intervals for differences in corpus error rate, from `fleurs.py score --json` output.

  stats.py diff SCORE.json LANG_A:SYSTEM_A LANG_B:SYSTEM_B [--subset no_digit] [--ids FILE] [--groups FILE]
                [--resamples N] [--seed S] [--json]

Prints the corpus error rate of each side, their difference (A minus B, in points), and a 95 % percentile interval
of that difference from a paired bootstrap: N resamples (default 10,000) of the clip ids, with replacement, drawn with
random.Random(S) (default 42); each resample recomputes both corpus rates over the same drawn ids. Pairing is by
clip id, so it works across languages when the two sets are translations of the same sentences (fleurs.py's de_de
and es_419 ids are the same 50 sentence ids) and across systems on one language. --subset no_digit restricts both
sides to the clips whose reference has no digit in either language. --json prints the result as one JSON object.

--groups FILE draws whole groups instead of single clips, for clips that aren't independent: several recordings of
one sentence, or several clips of one speaker, video or meeting. FILE is one JSON object, {clip id: group}, and has to
name every clip compared (it may name more). Each resample draws as many groups as there are, with replacement, and a
drawn group brings all its clips on both sides. With one clip per group the interval is the one without the file.
--ids FILE keeps only the clips it lists, one id per line, all of them in both sides; it combines with --subset.

The counts can be anything counted per clip over reference units: a system's "clips" are {clip id: [reference units,
count]}, and nothing else is read unless --subset asks for it. So errors, missing words or words with the wrong
speaker compare the same way, each as a system of its own in SCORE.json. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path


def corpus(clips: dict[str, list[int]], ids: list[str]) -> float:
    ref = sum(clips[i][0] for i in ids)
    return 100.0 * sum(clips[i][1] for i in ids) / ref if ref else 0.0


def group_totals(clips: dict[str, list[int]], ids: list[str], groups: dict[str, str]) -> dict[str, list[int]]:
    """{group: [reference units, count]} summed over ids, the groups in the order their first clip has in ids."""
    out: dict[str, list[int]] = {}
    for i in ids:
        t = out.setdefault(groups[i], [0, 0])
        t[0] += clips[i][0]
        t[1] += clips[i][1]
    return out


def paired_bootstrap(a: dict[str, list[int]], b: dict[str, list[int]], ids: list[str], resamples: int = 10000,
                     seed: int = 42, groups: dict[str, str] | None = None) -> tuple[float, float, float]:
    """(difference, low, high): corpus rate of a minus b over ids, and the 95 % percentile interval. With groups
    ({clip id: group}), each resample draws whole groups instead of single clips."""
    if groups is not None:
        a, b = group_totals(a, ids, groups), group_totals(b, ids, groups)
        ids = list(a)   # one entry per group, in clip order: one clip per group draws exactly as without groups
    rng = random.Random(seed)
    diffs = []
    for _ in range(resamples):
        draw = [rng.choice(ids) for _ in ids]
        diffs.append(corpus(a, draw) - corpus(b, draw))
    diffs.sort()
    lo = diffs[int(0.025 * resamples)]
    hi = diffs[min(resamples - 1, int(0.975 * resamples))]
    return corpus(a, ids) - corpus(b, ids), lo, hi


def read_groups(path: Path) -> dict[str, str]:
    """{clip id: group} from a JSON object whose values are names or whole numbers; ValueError for anything else."""
    def once(pairs):
        d = dict(pairs)
        if len(d) != len(pairs):
            raise ValueError(f"{path} names a clip twice")
        return d
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=once)
    if not isinstance(data, dict):
        raise ValueError(f"{path} isn't one JSON object of clip ids and groups")
    bad = [i for i, g in data.items() if isinstance(g, bool) or not isinstance(g, (str, int)) or g == ""]
    if bad:
        raise ValueError(f"{path}: the group of {bad[0]} isn't a name or a whole number")
    return {i: str(g) for i, g in data.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="stats.py")
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("diff")
    d.add_argument("score", type=Path)
    d.add_argument("a")
    d.add_argument("b")
    d.add_argument("--subset", choices=("all", "no_digit"), default="all")
    d.add_argument("--ids", type=Path, metavar="FILE", help="keep only these clips: one id per line")
    d.add_argument("--groups", type=Path, metavar="FILE", help="draw whole groups: JSON object, clip id to group")
    d.add_argument("--resamples", type=int, default=10000)
    d.add_argument("--seed", type=int, default=42)
    d.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    score = json.loads(a.score.read_text(encoding="utf-8"))
    sides = []
    for spec in (a.a, a.b):
        lang, _, system = spec.partition(":")
        if lang not in score or system not in score[lang]:
            ap.error(f"{spec}: no such language and system in {a.score}")
        sides.append((lang, system, score[lang][system]))
    (la, sa, ea), (lb, sb, eb) = sides
    ids = sorted(set(ea["clips"]) & set(eb["clips"]), key=lambda x: (len(x), x))
    if a.subset == "no_digit":
        ids = [i for i in ids if i in set(ea["no_digit_ids"]) & set(eb["no_digit_ids"])]
    groups, n_groups = None, 0
    try:
        if a.ids:
            listed = {x.strip() for x in a.ids.read_text(encoding="utf-8").splitlines() if x.strip()}
            strange = sorted(listed - (set(ea["clips"]) & set(eb["clips"])))
            if strange:
                ap.error(f"{a.ids}: {len(strange)} of its {len(listed)} ids aren't in both sides, {strange[0]} first")
            ids = [i for i in ids if i in listed]
        if a.groups:
            groups = read_groups(a.groups)
    except (OSError, ValueError) as e:
        ap.error(str(e))
    if not ids:
        ap.error("no clip is left" if a.ids else "the two sides share no clip id")
    if groups is not None:
        lacking = [i for i in ids if i not in groups]
        if lacking:
            ap.error(f"{a.groups} gives no group for {len(lacking)} of {len(ids)} clips, {lacking[0]} first")
        n_groups = len({groups[i] for i in ids})
        if n_groups < 2:
            ap.error(f"{a.groups} puts every clip in one group: there is nothing to draw, so no interval")
    diff, lo, hi = paired_bootstrap(ea["clips"], eb["clips"], ids, a.resamples, a.seed, groups)
    res = {"a": f"{la}:{sa}", "b": f"{lb}:{sb}", "subset": a.subset, "clips": len(ids),
           "rate_a": round(corpus(ea["clips"], ids), 3), "rate_b": round(corpus(eb["clips"], ids), 3),
           "diff": round(diff, 3), "ci95": [round(lo, 3), round(hi, 3)], "excludes_zero": lo > 0 or hi < 0,
           "resamples": a.resamples, "seed": a.seed}
    if a.ids:
        res["ids"] = a.ids.name
    if groups is not None:
        res["groups"] = n_groups
    if a.json:
        print(json.dumps(res))
    else:
        drawn = f" in {n_groups} groups" if groups is not None else ""
        kept = f"{a.subset}, {a.ids.name}" if a.ids else a.subset
        print(f"{res['a']} {corpus(ea['clips'], ids):.2f}% - {res['b']} {corpus(eb['clips'], ids):.2f}% = {diff:+.2f} points "
              f"[95% {lo:+.2f}, {hi:+.2f}] over {len(ids)} clips{drawn} ({kept}); "
              f"interval {'excludes' if res['excludes_zero'] else 'includes'} 0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
