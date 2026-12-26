#!/usr/bin/env python3
"""Run `audiointake transcribe --lang nb` on single clips, and score Norwegian conversation.

fleurs_routes.py's `e2e` calls the speech ensemble by itself. The Norwegian step comes after it, in the whole command,
so e2e would score the core models' text and nothing would say so. This runs the installed command instead and reads
its record of every clip.

  norwegian_routes.py fleurs WORKDIR --cli CLI [--plain] [--batch N] [--resume]
      The 357 clips `fleurs.py prep WORKDIR nb_no --every-recording` wrote, into WORKDIR/fo/norwegian/nb_no/<id>.txt,
      which `fleurs.py score WORKDIR norwegian --every-recording` reads.
  norwegian_routes.py samtale CLIPS REFS OUT --cli CLI [--plain] [--batch N] [--resume]
      The NB Samtale clips REFS names, each a <id>.wav anywhere under CLIPS, into OUT/norwegian/<id>.txt.
  norwegian_routes.py refs METADATA REFS
      Write that reference list from the corpus' own test_metadata.jsonl: Bokmål segments of 1 s or more that overlap
      no other, at most 40 a speaker and 600 in all, drawn with random.Random(42). One JSON object a line: id, ref,
      group (the speaker). From the published test set that is 516 clips.
  norwegian_routes.py score REFS OUT SYSTEM... [--json FILE] [--groups FILE]
      Word error rates of OUT/<system>/, with numbers as words on both sides. FILE is what stats.py reads.

--plain runs the same clips without `--lang nb`, into fo/plain/nb_no/ or OUT/plain/: what audiointake writes when
nobody says it's Norwegian.

A clip is refused, and gets no text, when its record doesn't show that the Norwegian step ran, names a step that
failed, or, with --plain, shows that the step ran after all. The other clips are still read, then the command exits 1
and names the refused ones; when a whole batch is refused it stops there. Where the step ran and found no Norwegian,
the transcript is the core models' own: that is what somebody using --lang nb gets, so the clip keeps its text and
counts, and every summary says how many there are. clips.json beside the texts holds each clip's route tag, warning
and note codes. --resume goes on with a folder that the same version began, for instance after a refusal; without it
the folder is read afresh.

Numbers: NB Samtale's reference and a transcript write them differently ("21" and "tjueen"), so both are turned into
Bokmål words first. FLEURS is scored as every FLEURS language is, by fleurs.py. Standard library only. Nothing is
written outside the folders named, except audiointake's own records and logs.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

sys.dont_write_bytecode = True   # no __pycache__ beside the bench scripts, wherever the clone lives
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fleurs  # noqa: E402
import fleurs_routes  # noqa: E402

FLEURS_LANG = "nb_no"
FLEURS_CLIPS = 357                     # every recording of nb_no's test set at fleurs.DATASET_COMMIT
SAMTALE = "nb_samtale"                 # the name the scores go under, where fleurs.py has a language
STEP_RAN = "whisper-large-v3-norwegian"   # the part of a transcript's asr_tag the step adds when it wrote something
NONE_FOUND = "norwegian_none"          # the note of a run whose step found nothing Norwegian
# Warnings, beside every *_failed one, after which the text isn't what the route writes.
STOP_WARNINGS = {"no_speaker_labels", "pack_not_installed", "pack_broken", "pack_outdated", "norwegian_skipped"}
BATCH = 25
SEED, PER_SPEAKER, MOST = 42, 40, 600
MISSING_RUN = 5                        # words left out in runs this long count as missing speech


# --------------------------------------------------------------------------- numbers as words
ONES = ("null en to tre fire fem seks sju åtte ni ti elleve tolv tretten fjorten femten seksten sytten atten "
        "nitten").split()
TENS = "_ _ tjue tretti førti femti seksti sytti åtti nitti".split()
ORDINALS = {1: "første", 2: "andre", 3: "tredje", 4: "fjerde", 5: "femte", 6: "sjette", 7: "sjuende", 8: "åttende",
            9: "niende", 10: "tiende", 11: "ellevte", 12: "tolvte", 13: "trettende", 14: "fjortende", 15: "femtende",
            16: "sekstende", 17: "syttende", 18: "attende", 19: "nittende", 20: "tjuende", 30: "trettiende"}


def cardinal(n: int) -> str:
    """A whole number in Bokmål words: 25 tjuefem, 450 fire hundre og femti, 2500 to tusen fem hundre."""
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + (ONES[n % 10] if n % 10 else "")
    for size, one, many in ((10 ** 9, "en milliard", "milliarder"), (10 ** 6, "en million", "millioner"),
                            (1000, "tusen", "tusen"), (100, "hundre", "hundre")):
        if n >= size:
            break
    head, rest = divmod(n, size)
    out = one if head == 1 else f"{cardinal(head)} {many}"
    return out + (f" og {cardinal(rest)}" if 0 < rest < 100 else f" {cardinal(rest)}" if rest else "")


def ordinal(n: int) -> str:
    if n in ORDINALS:
        return ORDINALS[n]
    if n < 100:
        return TENS[n // 10] + (ORDINALS[n % 10] if n % 10 else "ende")
    return cardinal(n)


def digits(s: str) -> str:
    """One run of digits as somebody says it: a year in one word, as NB Samtale's word-for-word text writes them."""
    n = int(s)
    if len(s) > 12 or (len(s) > 1 and s[0] == "0"):
        return " ".join(ONES[int(c)] for c in s)
    if len(s) == 4 and 1100 <= n < 2000:
        return cardinal(n // 100) + (cardinal(n % 100) if n % 100 else "hundre")
    if len(s) == 4 and 2000 < n < 2100:
        return "totusenog" + cardinal(n % 100)
    return cardinal(n)


THOUSANDS = re.compile(r"\d{1,3}(?:\.\d{3})+(?!\d)")
CLOCK = re.compile(r"(?<!\d)([01]?\d|2[0-4])[:.]([0-5]\d)(?!\d)")
DECIMAL = re.compile(r"(\d+),(\d+)")


def in_words(token: str, after: str = "") -> str:
    """One written word with its digits turned into words. ``after``, the next word, tells "3. mai" from "i 3."."""
    if not any(c.isdigit() for c in token):
        return token.replace("%", " prosent ") if token.strip(".,;:!?") == "%" else token
    m = re.fullmatch(r"(\d{1,2})\.", token)
    if m and after[:1].islower():
        return ordinal(int(m[1]))
    t = THOUSANDS.sub(lambda m: m[0].replace(".", ""), token)
    t = CLOCK.sub(lambda m: f" {digits(str(int(m[1])))} " + ("null null" if m[2] == "00" else digits(m[2])) + " ", t)
    t = DECIMAL.sub(lambda m: f" {digits(m[1])} komma {digits(m[2])} ", t)
    return re.sub(r"\d+", lambda m: f" {digits(m[0])} ", t).replace("%", " prosent ")


# --------------------------------------------------------------------------- text
FOLDED = re.compile(r"\[×\d+\]")       # audiointake's mark for a phrase folded because the model repeated it
TAG = re.compile(r"<[^<>]*>")


def unmarked(text: str) -> str:
    """A transcript without its fold marks: nobody said them, so they aren't words to score."""
    return re.sub(r"\s+", " ", FOLDED.sub(" ", text)).strip()


def words_of(text: str) -> list[str]:
    """A text's scored words, digits as words. "25 000" counts as one number."""
    tokens, out, i = FOLDED.sub(" ", text).split(), [], 0
    while i < len(tokens):
        t, i = tokens[i], i + 1
        if re.fullmatch(r"\(?[1-9]\d{0,2}", t):
            while i < len(tokens) and re.fullmatch(r"\d{3}\D*", tokens[i]):
                t, i = t + tokens[i], i + 1
        out += fleurs.norm(in_words(t, tokens[i] if i < len(tokens) else ""))
    return out


def samtale_text(text: str) -> str:
    """An NB Samtale text without its transcribers' marks, some of which the published clean-up left in."""
    t = TAG.sub(" ", text)
    t = re.sub(r"(?<!\S)[^\s\\]*\\(?=\S)", "", t)           # <spoken>\<standard>: the standard form stays
    t = re.sub(r"(?<![\w%])%[^\W\d_]+", " ", t)            # %heh, %unint; "20%" isn't one
    t = re.sub(r"(?<!\w)[^\W\d_]+%(?!\w)", " ", t)         # sj%: a word broken off
    t = re.sub(r"\S*£", " ", t)
    return re.sub(r"\s+", " ", re.sub(r"(?<=\w)_(?=\w)", "", t)).strip()


# --------------------------------------------------------------------------- counting errors
def alignment(ref: list[str], hyp: list[str]) -> list[tuple[int | None, int | None]]:
    """(reference index, transcript index) pairs in order; None for a word left out or added. Of equally good ones
    it's the one a walk back from the end finds when it prefers a match or a wrong word, then a word left out."""
    n = len(hyp)
    prev, back = list(range(n + 1)), []
    for i, w in enumerate(ref, 1):
        cur, how = [i] + [0] * n, bytearray(n + 1)
        how[0] = 1
        for j, h in enumerate(hyp, 1):
            best, way = prev[j - 1] + (w != h), 0
            if prev[j] + 1 < best:
                best, way = prev[j] + 1, 1
            if cur[j - 1] + 1 < best:
                best, way = cur[j - 1] + 1, 2
            cur[j], how[j] = best, way
        prev = cur
        back.append(how)
    i, j, out = len(ref), n, []
    while i or j:
        way = back[i - 1][j] if i else 2
        i, j = i - (way != 2), j - (way != 1)
        out.append((None if way == 2 else i, None if way == 1 else j))
    return out[::-1]


def tally(ref: list[str], hyp: list[str]) -> dict[str, int]:
    """Wrong, added and left-out words, and of the left-out ones those in runs of five or more."""
    steps = alignment(ref, hyp)
    wrong = sum(i is not None and j is not None and ref[i] != hyp[j] for i, j in steps)
    added = sum(i is None for i, _ in steps)
    out, missing, run = sum(j is None for _, j in steps), 0, 0
    for i, j in [*steps, (0, 0)]:
        if j is None:
            run += 1
        elif i is not None:                # a word added inside a run doesn't end it
            missing, run = missing + (run if run >= MISSING_RUN else 0), 0
    return {"words": len(ref), "wrong": wrong, "added": added, "left_out": out, "missing": missing,
            "edits": wrong + added + out}


# --------------------------------------------------------------------------- the command
def refusal(rec: dict[str, Any], norwegian: bool) -> str | None:
    """Why a clip's record doesn't vouch for its text, or None when it does."""
    if rec.get("error") or rec.get("status") != "done":
        return f"its record says {rec.get('status')!r}, {(rec.get('error') or {}).get('code')}"
    warnings, notes = codes(rec, "warnings"), codes(rec, "notes")
    stop = [c for c in warnings if c.endswith("_failed") or c in STOP_WARNINGS]
    if stop:
        return f"its record warns of {', '.join(stop)}"
    tag = tag_of(rec)
    if any(p.endswith("failed") for p in tag.split("+")):
        return f"a route failed ({tag})"
    ran = STEP_RAN in tag.split("+") or NONE_FOUND in notes
    if norwegian and not ran:
        return f"nothing in its record shows that the Norwegian step ran ({tag or 'no route tag'})"
    if not norwegian and ran:
        return f"the Norwegian step ran without being asked ({tag})"
    return None


def codes(rec: dict[str, Any], kind: str) -> list[str]:
    return sorted({str(x.get("code")) for x in rec.get(kind) or []})


def tag_of(rec: dict[str, Any]) -> str:
    return str((rec.get("engines") or {}).get("asr_tag") or "")


def call(cli: Path, wavs: Sequence[Path], out: Path, norwegian: bool) -> dict[str, dict[str, Any]]:
    """{clip id: its record} of one `audiointake transcribe` over the clips."""
    argv = [str(cli), "transcribe", *map(str, wavs), *(["--lang", "nb"] if norwegian else []), "--format", "json",
            "--outdir", str(out), "--no-names", "--overwrite", "--json"]
    r = subprocess.run(argv, env=fleurs_routes.child_env(), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    try:
        records = json.loads(r.stdout)["records"]
        return {Path(x["input"]["path"]).stem: x for x in records if (x.get("input") or {}).get("path")}
    except (ValueError, KeyError, TypeError, AttributeError):
        raise SystemExit(f"norwegian_routes: transcribe printed no records (exit {r.returncode}): "
                         f"{r.stderr.strip()[-400:]}") from None


def version_of(cli: Path) -> str:
    try:
        r = subprocess.run([str(cli), "--version"], env=fleurs_routes.child_env(), stdin=subprocess.DEVNULL,
                           capture_output=True, text=True)
    except OSError as exc:
        raise SystemExit(f"norwegian_routes: couldn't start {cli}: {exc}") from None
    if r.returncode or not r.stdout.strip():
        raise SystemExit(f"norwegian_routes: {cli} --version exited {r.returncode}")
    return r.stdout.strip().splitlines()[-1]


def read_clips(clips: dict[str, Path], out: Path, cli: Path, norwegian: bool, batch: int = BATCH,
               resume: bool = False) -> dict[str, dict[str, Any]]:
    """Transcribe {clip id: wav} into out/<id>.txt and out/clips.json; what clips.json then says of each clip."""
    out.mkdir(parents=True, exist_ok=True)
    book = out / "clips.json"
    head = {"cli": version_of(cli), "lang": "nb" if norwegian else None}
    done: dict[str, dict[str, Any]] = {}
    if resume and book.is_file():
        old = json.loads(book.read_text(encoding="utf-8"))
        if {k: old.get(k) for k in head} != head:
            raise SystemExit(f"norwegian_routes: {out} was begun by {old.get('cli')} with --lang {old.get('lang')}, "
                             f"not by {head['cli']} with --lang {head['lang']}: leave --resume out to read it afresh")
        done = {i: x for i, x in old["clips"].items() if i in clips and (out / f"{i}.txt").is_file()}
    for p in out.glob("*.txt"):            # nothing an earlier run left can be scored as this one's
        if p.stem not in done:
            p.unlink()
    todo, refused = [i for i in clips if i not in done], {}
    for n in range(0, len(todo), batch):
        ids = todo[n:n + batch]
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            recs = call(cli, [clips[i] for i in ids], Path(tmp), norwegian)
            for i in ids:
                rec = recs.get(i)
                why = "transcribe gave no record of it" if rec is None else refusal(rec, norwegian)
                written = Path(tmp) / f"{i} (transcript).json"
                if not why and not written.is_file():
                    why = "transcribe wrote no transcript of it"
                if why:
                    refused[i] = why
                    continue
                turns = json.loads(written.read_text(encoding="utf-8"))["turns"]
                (out / f"{i}.txt").write_text(unmarked(" ".join(t["text"] for t in turns)) + "\n", encoding="utf-8")
                done[i] = {"tag": tag_of(rec), "warnings": codes(rec, "warnings"), "notes": codes(rec, "notes")}
        tmp_book = book.with_name("clips.json.part")
        tmp_book.write_text(json.dumps({**head, "clips": done}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_book, book)
        print(f"  {min(n + batch, len(todo))} of {len(todo)}", file=sys.stderr, flush=True)
        if all(i in refused for i in ids):
            break
    if refused:
        shown = "\n".join(f"  {i}: {why}" for i, why in itertools.islice(refused.items(), 20))
        raise SystemExit(f"norwegian_routes: {len(refused)} clip(s) refused, so {out} isn't complete:\n{shown}")
    return done


def left_alone(clips: dict[str, dict[str, Any]]) -> list[str]:
    """The clips the Norwegian step ran on and found nothing Norwegian in: their text is the core models' own."""
    return sorted(i for i, x in clips.items() if NONE_FOUND in x["notes"] and STEP_RAN not in x["tag"].split("+"))


def summary(what: str, clips: dict[str, dict[str, Any]]) -> str:
    alone = left_alone(clips)
    tags = Counter(x["tag"] for x in clips.values())
    return (f"{what}: {len(clips)} clips; tags {dict(sorted(tags.items()))}"
            + (f"; the step found no Norwegian in {len(alone)}: {' '.join(alone)}" if alone else ""))


# --------------------------------------------------------------------------- the two sets
def fleurs_clips(work: Path) -> dict[str, Path]:
    """{clip id: wav} of the whole Norwegian test set in WORKDIR; refuses a part of it."""
    d = work / "fl" / FLEURS_LANG
    clips = {i: d / f"{i}.wav" for i in fleurs.every_ids(d)}
    if len(clips) != FLEURS_CLIPS or not all(p.is_file() for p in clips.values()):
        raise SystemExit(f"norwegian_routes: {d} doesn't hold the {FLEURS_CLIPS} clips ({len(clips)} there): run "
                         f"`fleurs.py prep WORKDIR {FLEURS_LANG} --every-recording`")
    return clips


SAMTALE_COLUMNS = {"file_name", "orthography", "orthographic", "overlap_previous", "overlap_next", "duration",
                   "speaker_id", "source_file_id", "segment_id"}


def samtale_refs(rows: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    """The reference list from the corpus' metadata: clean Bokmål segments, no speaker with more than 40."""
    take = []
    for r in rows:
        lacking = SAMTALE_COLUMNS - set(r)
        if lacking:
            raise SystemExit(f"norwegian_routes: the metadata has no {', '.join(sorted(lacking))}")
        ref = samtale_text(r["orthographic"])
        if (r["orthography"] == "bm" and not r["overlap_previous"] and not r["overlap_next"] and r["duration"] >= 1
                and words_of(ref)):
            take.append(({"id": Path(r["file_name"]).stem, "ref": ref, "group": r["speaker_id"]},
                         (r["source_file_id"], r["segment_id"])))
    random.Random(SEED).shuffle(take)
    n, kept = Counter(), []
    for x, at in take:
        n[x["group"]] += 1
        if n[x["group"]] <= PER_SPEAKER and len(kept) < MOST:
            kept.append((x, at))
    return [x for x, _ in sorted(kept, key=lambda k: k[1])]


def json_lines(path: Path) -> list[dict[str, Any]]:
    try:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError) as exc:
        raise SystemExit(f"norwegian_routes: couldn't read {path}: {exc}") from None


def load_refs(path: Path) -> dict[str, dict[str, Any]]:
    """{clip id: its line}, every line with an id of its own and words to score against."""
    refs: dict[str, dict[str, Any]] = {}
    for x in json_lines(path):
        i = x.get("id")
        if not i or i in refs or not words_of(str(x.get("ref") or "")):
            raise SystemExit(f"norwegian_routes: {path}: {i!r} is no id, is there twice, or has no words to score against")
        refs[i] = x
    if not refs:
        raise SystemExit(f"norwegian_routes: {path} names no clip")
    return refs


def samtale_clips(folder: Path, refs: Iterable[str]) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for p in sorted(folder.rglob("*.wav")):
        if found.setdefault(p.stem, p) != p:
            raise SystemExit(f"norwegian_routes: {folder} holds two clips called {p.name}")
    missing = [i for i in refs if i not in found]
    if missing:
        raise SystemExit(f"norwegian_routes: {folder} lacks {len(missing)} of the clips, {missing[0]}.wav first")
    return {i: found[i] for i in refs}


def score(refs_file: Path, out: Path, systems: Sequence[str], json_out: Path | None = None,
          groups_out: Path | None = None) -> dict[str, dict[str, Any]]:
    """{system: its scores}, in the shape `fleurs.py score --json` writes, so stats.py compares them."""
    refs = load_refs(refs_file)
    words = {i: words_of(x["ref"]) for i, x in refs.items()}
    no_digit = [i for i, x in refs.items() if not re.search(r"\d", x["ref"])]
    report: dict[str, dict[str, Any]] = {}
    print(f"{SAMTALE} WER ref_words={sum(map(len, words.values()))} clips={len(refs)} no_digit_clips={len(no_digit)}")
    for s in systems:
        missing = [i for i in refs if not (out / s / f"{i}.txt").is_file()]
        if missing:
            raise SystemExit(f"norwegian_routes: {out / s} lacks {len(missing)} transcript(s), {missing[0]}.txt first")
        got = {i: tally(words[i], words_of((out / s / f"{i}.txt").read_text(encoding="utf-8"))) for i in refs}
        rate = lambda ids: round(100 * sum(got[i]["edits"] for i in ids) / max(1, sum(got[i]["words"] for i in ids)), 4)
        sums = {k: sum(x[k] for x in got.values()) for k in ("wrong", "added", "left_out", "missing")}
        report[s] = {"kind": "WER", "rate": rate(refs), "no_digit_rate": rate(no_digit), **sums,
                     "clips": {i: [x["words"], x["edits"]] for i, x in got.items()}, "no_digit_ids": no_digit}
        book = out / s / "clips.json"
        alone = left_alone(json.loads(book.read_text(encoding="utf-8"))["clips"]) if book.is_file() else []
        print(f"  {s}={report[s]['rate']:.2f}% (no digit {report[s]['no_digit_rate']:.2f}%): {sums['wrong']} wrong, "
              f"{sums['added']} added, {sums['left_out']} left out, {sums['missing']} of them in runs of {MISSING_RUN} "
              f"or more" + (f"; the step found no Norwegian in {len(alone)} clip(s)" if alone else ""))
    if json_out:
        json_out.write_text(json.dumps({SAMTALE: report}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    if groups_out:
        lacking = [i for i, x in refs.items() if not x.get("group")]
        if lacking:
            raise SystemExit(f"norwegian_routes: {refs_file} gives {lacking[0]} no group")
        groups_out.write_text(json.dumps({i: x["group"] for i, x in refs.items()}, indent=1) + "\n", encoding="utf-8")
    return report


# --------------------------------------------------------------------------- command line
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="norwegian_routes.py", description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fleurs", help="transcribe the Norwegian FLEURS clips")
    f.add_argument("workdir", type=Path)
    s = sp.add_parser("samtale", help="transcribe the NB Samtale clips a reference list names")
    s.add_argument("clips", type=Path)
    s.add_argument("refs", type=Path)
    s.add_argument("out", type=Path)
    for p in (f, s):
        p.add_argument("--cli", type=Path, required=True, help="the audiointake command to measure")
        p.add_argument("--plain", action="store_true", help="without --lang nb")
        p.add_argument("--batch", type=int, default=BATCH, help=f"clips per call (default {BATCH})")
        p.add_argument("--resume", action="store_true", help="go on with a folder the same version began")
    r = sp.add_parser("refs", help="write the reference list from the corpus' metadata")
    r.add_argument("metadata", type=Path)
    r.add_argument("refs", type=Path)
    c = sp.add_parser("score", help="word error rates on NB Samtale")
    c.add_argument("refs", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("systems", nargs="+")
    c.add_argument("--json", type=Path)
    c.add_argument("--groups", type=Path, metavar="FILE", help="write each clip's speaker, for stats.py --groups")
    a = ap.parse_args(argv)
    if a.cmd == "refs":
        refs = samtale_refs(json_lines(a.metadata))
        a.refs.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in refs), encoding="utf-8")
        print(f"{len(refs)} clips of {len({x['group'] for x in refs})} speakers")
        return 0
    if a.cmd == "score":
        score(a.refs, a.out, a.systems, a.json, a.groups)
        return 0
    if a.batch < 1:
        ap.error("--batch takes a whole number from 1 up")
    system = "plain" if a.plain else "norwegian"
    if a.cmd == "fleurs":
        work = a.workdir.resolve()
        clips, out = fleurs_clips(work), work / "fo" / system / FLEURS_LANG
    else:
        clips, out = samtale_clips(a.clips.resolve(), load_refs(a.refs)), a.out.resolve() / system
    done = read_clips(clips, out, a.cli.absolute(), not a.plain, a.batch, a.resume)
    print(summary(f"{system} {FLEURS_LANG if a.cmd == 'fleurs' else SAMTALE}", done))
    return 0


if __name__ == "__main__":
    sys.exit(main())
