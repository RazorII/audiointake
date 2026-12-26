#!/usr/bin/env python3
"""FLEURS test clips with human transcripts, fixed by id: prepare them and score transcripts against them.

  fleurs.py prep WORKDIR [LANG...] [--parquet-dir DIR] [--keep] [--every-recording]
      Fetch each language's FLEURS test parquet (pinned below by dataset commit and SHA-256), write the listed clips to
      WORKDIR/fl/<lang>/<id>.wav with the human transcript in <id>.ref, and delete the parquet again unless --keep.
      A parquet already in --parquet-dir (or WORKDIR) with the pinned size and SHA-256 is used instead of fetching it.
      Default: every language below. Needs pyarrow (pip install "audiointake[bench]").
      --every-recording writes the whole test set instead of the listed clips: every recording of every sentence, as
      <id>-<row>.wav and .ref, where <row> is its place in the parquet, four digits, from 0000.
  fleurs.py score WORKDIR SYSTEM... [--json OUT] [--every-recording [--groups OUT]]
      Corpus word error rate per language for WORKDIR/fo/<system>/<lang>/<id>.txt (character error rate for th_th),
      plus the rate on the clips whose reference has no digit, and an accent-folded rate as a diagnostic. --json writes
      every clip's (reference units, edits) for each system, the input bench/stats.py bootstraps.
      --every-recording scores what prep --every-recording wrote, for every language in WORKDIR/fl. Recordings of
      one sentence aren't independent: --groups writes each clip's sentence, the file stats.py --groups draws by.
      Such clips pair between systems on one language, not between languages.
  fleurs.py ids LANG PARQUET
      Print the distinct ids of a parquet, reading only its id column.

Normalisation (both sides): NFC, lower case, every character that is neither a word character nor an apostrophe
becomes a space, then split on spaces. Unicode word characters keep á é í ó ú ü ñ ő ű ä ö ß; ¿ and ¡ are dropped.
Stricter than leaderboard normalisers (no number or spelling normalisation), so absolute numbers run a few points
above published FLEURS figures: compare systems, not model cards. Thai has no spaces between words, so th_th is
scored by character, in spoken form on both sides (numbers become Thai words and the repeat mark is spelled out), on
letters, marks and digits only; that needs pythainlp.

Clip choice. FLEURS records each sentence id once per speaker. The ids below are fixed: hu_hu and de_de are 50 ids
chosen in an earlier bench, th_th is random.Random(42).sample(sorted(test ids), 50), and es_419 is the de_de list,
because all 50 de_de ids are in the es_419 test set (checked 2026-11-17), so both languages are scored on
translations of the same sentences. Of each id's recordings, prep takes the first in the parquet's rows after
random.Random(42).shuffle(rows), which reproduces the earlier bench's choice exactly.

FLEURS (google/fleurs) is CC BY 4.0: Conneau et al., "FLEURS: Few-shot Learning Evaluation of Universal
Representations of Speech", 2022. Audio is fetched on demand and never committed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

DATASET_COMMIT = "d5f215a493cfee7cb1c6cf53fca907904cd02f61"   # google/fleurs refs/convert/parquet, read 2026-12-13
# Hugging Face retires old refs/convert/parquet commits (168de341 went 404 on 2026-12-10 with identical files),
# so a 404 on the pin falls back to the branch's current commit. The size and SHA-256 pins below still decide.
PARQUET_BRANCH_API = "https://huggingface.co/api/datasets/google/fleurs/revision/refs%2Fconvert%2Fparquet"
PARQUET_URL = "https://huggingface.co/datasets/google/fleurs/resolve/{commit}/{lang}/test/0000.parquet"
PARQUETS = {  # lang -> (bytes, sha256) of test/0000.parquet at DATASET_COMMIT (the only test shard of each)
    "de_de": (726207372, "3b40c214cabd603f1ddbf3da0499f7780975d6c56b75240f07a8990dbb7a6c07"),
    "es_419": (703040007, "f1e8b7f6eecb91d16b79d91bc1838d8b0e5ebc0b37b317e2b58eb8694c64d3c0"),
    "hu_hu": (695869203, "6917a16373dcddd900aebe82e93a49ad3d4548b170d9c714f6f6914fcad34723"),
    "th_th": (784707801, "9a7223b0678bf9ce9bf0a716a0e703cceecb0bbb7fe6093c84a1a046b723a802"),
}
# For the language screen's measurement (bench/lid_screen.py): the other 22 languages the core models read, and eight
# they don't. nb_no is one of the eight, and bench/norwegian_routes.py's test set too, whole: the nb pack reads it.
# Same commit; sizes and SHA-256 read from the dataset's file listing (2026-12-17). Their clips are SAMPLE_N ids drawn at prep time, as th_th's list was made: random.Random(42).sample(sorted(test ids), SAMPLE_N).
LID_PARQUETS = {
    "bg_bg": (427060720, "add62dde8f667a27f31043d2cae4930e2ea70784783cf61dc271c6b18444c78d"),
    "cs_cz": (560328277, "c1ee814b2a5461cd5f87e0a68c522968447b0a5f358ee87d4d149f0434311456"),
    "da_dk": (660392792, "0588b3da249eb8e668fa8eee17cf8727a4169fe4359a75bf2919035eea93d5f6"),
    "el_gr": (438177399, "11000f96d937817a47de27343ee0fa816302ed11c3b3329b11137fce0c086d0a"),
    "en_us": (401722686, "6428a4d04d3aac29e16b45e039bb1470a8bd7aa334cf92f7984c9c520d1f234d"),
    "et_ee": (682826064, "e96286608c13c469a7045d0db2e91a3ebf325ae1e0f47243862fd1b581a530a7"),
    "fi_fi": (744865013, "1ebca1177f39a6b5a476ab36b4a250ba29ec0edc32d4737293fc3510ae88d859"),
    "fr_fr": (445464011, "99a08ff00edbc7b6f040e23b33e49bc4a1fce38f364d50c603227d612fd797ef"),
    "hr_hr": (579556594, "637904a6c94ff0486accffaac28a757a5f5a4d22dbf797be23efb11f92c18251"),
    "it_it": (806437035, "6b648b2851cd0d0cf50254c9a7ecf8d91d7e41ecdb536f5614b10ef33b6b11a8"),
    "lt_lt": (677422866, "2675b6ad121384ff1a6e913937b9f6dcb2fa275058f4c788d33a3670909bb95d"),
    "lv_lv": (638573554, "ec808603d8be00cf6cfcea9b55b85a6a28e7724041945692083596a2c39196b4"),
    "mt_mt": (797173708, "21623250cb42d2cd867406e8b27d8fc9516fa84e3e6973c777a0b730484ec30b"),
    "nl_nl": (216860601, "a89456e5219b9cd311d1fedc9088a8fcaa4724c840de6db32df613a7968b15a1"),
    "pl_pl": (461991776, "99b9ac3c34e21290bf1c7cc97715bf448f4bd30275d96b2056b18540b51a1757"),
    "pt_br": (741766051, "dde5da617c30a9c88703f1095077bc1e263c31190f76d613ba31bdc57602ff49"),
    "ro_ro": (582565178, "7261a11a2aff1ddb2c447b4512eed3368b973ad92ffd586ef38b0c0529e63aef"),
    "ru_ru": (564710562, "1e5bbee150c05a219c6c318e95d765886d34b4d179e8ab06dbecdb2791ac9a5d"),
    "sk_sk": (585283129, "8265c95f508b86af5bc225863c592526045a077afad0522e202577860b32e262"),
    "sl_si": (519036599, "31762cee19d49e36d13ac0b70ebe2dc9ef240b9aea0f80d870d1e75ea1036707"),
    "sv_se": (537731833, "efaddda3e8460662b26d07c9fa1e52cbf57fb18365acf5bc232ea1bcf43ed935"),
    "uk_ua": (510536923, "6b495a04bc8c630f978f6e3ec071bd08d00958ea7bce524eec90a0b5105b1049"),
}
LID_UNREAD = {
    "nb_no": (287071127, "2f632d6d98efe7500c4cff5932478fefbdd3070cc24a69eb68628f7760bdc00f"),
    "is_is": (41233899, "e99b8cb31b8cd77b61f1e0e9f7d1f632b13f6c0067dfb54d966fb66be864968c"),
    "tr_tr": (589905449, "ced63953ed29a51ae618fffb03125c04bdf2b14ea461ccea503406cc61f94d3d"),
    "ar_eg": (297291130, "3386d58ff9619c2b1395dcaed0a476363fae15420bc68b7ca4870cffdff9936d"),
    "ja_jp": (541651710, "e954b67e934b9a31d7a74a070a75225379660d50c8d1aacdb755852c57f23e6b"),
    "hi_in": (305903369, "8a0be26c5584c1478233a6f47fb90275c713f72565327ea1da76c9f1cd5dd38b"),
    "vi_vn": (691128728, "65325be18bef84bb97b5bad1145958ae752919bb0b6696e7cfa8409ef5c46c77"),
    "ko_kr": (291159866, "1a8319fc61c7996e8c15acde633786de97054e28ae1e463eb13901716176a7ec"),
}
PARQUETS.update(LID_PARQUETS)
PARQUETS.update(LID_UNREAD)
SAMPLE_N = 50
_DE = ("1662 1665 1670 1687 1688 1697 1704 1710 1712 1721 1722 1730 1742 1748 1767 1770 1772 1778 1786 1787 1811 "
       "1812 1816 1818 1821 1829 1835 1836 1853 1855 1857 1859 1863 1864 1868 1885 1901 1908 1930 1935 1939 1949 "
       "1958 1966 1979 1990 1991 2001 2002 2006")
IDS: dict[str, list[str]] = {
    "hu_hu": ("1660 1670 1676 1677 1680 1683 1684 1694 1713 1721 1726 1732 1735 1736 1737 1738 1742 1750 1754 1755 "
              "1758 1761 1777 1798 1801 1807 1808 1809 1818 1829 1835 1839 1850 1869 1894 1903 1904 1913 1920 1936 "
              "1948 1951 1960 1964 1977 1984 1986 1989 1999 2009").split(),
    "de_de": _DE.split(),
    "es_419": _DE.split(),   # the de_de ids: all 50 are in the es_419 test set, so no Random(42) top-up was needed
    "th_th": ("1663 1672 1673 1675 1676 1682 1700 1704 1707 1709 1712 1717 1723 1731 1739 1741 1761 1770 1771 1772 "
              "1774 1779 1785 1795 1800 1802 1810 1832 1834 1836 1843 1853 1854 1874 1876 1889 1895 1918 1934 1939 "
              "1942 1947 1961 1962 1968 1969 1981 1987 1992 2007").split(),
}
CER_LANGS = {"th_th"}
THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
CHUNK = 1 << 20


# --------------------------------------------------------------------------- normalisation and scoring
def norm(text: str) -> list[str]:
    """Words for scoring: lower case, NFC, non-word characters except apostrophes to spaces."""
    return re.sub(r"[^\w' ]+", " ", unicodedata.normalize("NFC", text.lower())).split()


def fold(words: list[str]) -> list[str]:
    """Accent-folded words (diagnostic only): canonical decomposition with combining marks removed."""
    return ["".join(c for c in unicodedata.normalize("NFD", w) if unicodedata.category(c) != "Mn") for w in words]


def thai_spoken(text: str) -> str:
    """Numbers to Thai words and the repeat mark spelled out, so digit and spoken-form transcripts compare equal."""
    from pythainlp.tokenize import word_tokenize
    from pythainlp.util import num_to_thaiword
    t = re.sub(r"(?<=\d),(?=\d{3})", "", text.translate(THAI_DIGITS))
    t = re.sub(r"(\d+)(?:\.(\d+))?", lambda m: num_to_thaiword(int(m[1])) + (
        "จุด" + "".join(num_to_thaiword(int(d)) for d in m[2]) if m[2] else ""), t)
    out: list[str] = []
    for w in word_tokenize(t, engine="newmm", keep_whitespace=False):
        out.append(out[-1] if w == "ๆ" and out else w)
    return "".join(out)


def units(text: str, lang: str) -> list[str]:
    """Scoring units: words, or for a character-scored language its letters, marks and digits."""
    if lang not in CER_LANGS:
        return norm(text)
    t = thai_spoken(unicodedata.normalize("NFC", text.lower()))
    return [c for c in t if unicodedata.category(c)[0] in "LMN"]


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


# --------------------------------------------------------------------------- prep
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def open_parquet_url(lang: str):
    """The pinned commit's file, or, if Hugging Face has retired that commit, the branch's current one."""
    headers = {"User-Agent": "audiointake-bench"}
    try:
        return urllib.request.urlopen(urllib.request.Request(
            PARQUET_URL.format(commit=DATASET_COMMIT, lang=lang), headers=headers), timeout=60)
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
    with urllib.request.urlopen(urllib.request.Request(PARQUET_BRANCH_API, headers=headers), timeout=60) as r:
        commit = json.load(r)["sha"]
    print(f"fleurs: pinned commit {DATASET_COMMIT[:8]} is gone; fetching {lang} from {commit[:8]} "
          f"(checked against the SHA-256 pin). Update DATASET_COMMIT to {commit}.", file=sys.stderr)
    return urllib.request.urlopen(urllib.request.Request(
        PARQUET_URL.format(commit=commit, lang=lang), headers=headers), timeout=60)


def fetch_parquet(lang: str, dest: Path) -> None:
    size, sha = PARQUETS[lang]
    part = dest.with_name(dest.name + ".part")
    h = hashlib.sha256()
    with open_parquet_url(lang) as r, open(part, "wb") as f:
        for b in iter(lambda: r.read(CHUNK), b""):
            f.write(b)
            h.update(b)
    if part.stat().st_size != size or h.hexdigest() != sha:
        part.unlink()
        raise SystemExit(f"fleurs: {lang} parquet doesn't match its pin (size or SHA-256); nothing kept")
    os.replace(part, dest)


def find_parquet(lang: str, dirs: list[Path]) -> Path | None:
    size, sha = PARQUETS[lang]
    for d in dirs:
        p = d / f"{lang}.parquet"
        if p.is_file() and p.stat().st_size == size and sha256_file(p) == sha:
            return p
    return None


def ids_for(lang: str, rows: list[dict]) -> list[str]:
    """The fixed ids for a scored language; for the language screen's, SAMPLE_N of the parquet's test ids drawn
    with Random(42) from their sorted list (the pinned SHA-256 makes the draw the same every time)."""
    if lang in IDS:
        return IDS[lang]
    every = sorted({int(r["id"]) for r in rows})
    return [str(i) for i in sorted(random.Random(42).sample(every, min(SAMPLE_N, len(every))))]


def chosen_rows(parquet: Path, lang: str, columns: tuple[str, ...] = ("id", "audio", "raw_transcription")) -> dict:
    """{id: row} for the listed ids: the first recording of each id after Random(42).shuffle of all rows."""
    import pyarrow.parquet as pq
    rows = pq.read_table(str(parquet), columns=list(columns)).to_pylist()
    want, out = set(ids_for(lang, rows)), {}
    random.Random(42).shuffle(rows)
    for r in rows:
        i = str(r["id"])
        if i in want and i not in out:
            out[i] = r
    return out


EVERY = re.compile(r"(\d+)-(\d{4,})")   # a clip id of prep --every-recording: the sentence id and the parquet row


def every_row(parquet: Path, columns: tuple[str, ...] = ("id", "audio", "raw_transcription")):
    """(clip id, row) for every recording in the parquet, in its order, a few at a time."""
    import pyarrow.parquet as pq
    n = 0
    for batch in pq.ParquetFile(str(parquet)).iter_batches(batch_size=64, columns=list(columns)):
        for r in batch.to_pylist():
            yield f"{r['id']}-{n:04d}", r
            n += 1


def every_ids(folder: Path) -> list[str]:
    """The clip ids prep --every-recording wrote to a language's folder, in the parquet's order."""
    return sorted((p.stem for p in folder.glob("*.ref") if EVERY.fullmatch(p.stem)),
                  key=lambda i: int(i.split("-")[1]))


def prep(workdir: Path, langs: list[str], parquet_dirs: list[Path], keep: bool, every: bool = False) -> int:
    workdir.mkdir(parents=True, exist_ok=True)
    for lang in langs:
        pqf = find_parquet(lang, parquet_dirs + [workdir])
        fetched = pqf is None
        if fetched:
            pqf = workdir / f"{lang}.parquet"
            fetch_parquet(lang, pqf)
        out = workdir / "fl" / lang
        out.mkdir(parents=True, exist_ok=True)
        n_want = len(IDS[lang]) if lang in IDS and not every else None
        n = 0
        for i, r in every_row(pqf) if every else chosen_rows(pqf, lang).items():
            (out / f"{i}.wav").write_bytes(r["audio"]["bytes"])
            (out / f"{i}.ref").write_text(r["raw_transcription"], encoding="utf-8")
            n += 1
        if fetched and not keep:
            pqf.unlink()
        print(f"{lang}: {n}/{n_want or n} clips")
        if n_want is not None and n != n_want:
            return 1
    return 0


# --------------------------------------------------------------------------- score
def score(workdir: Path, systems: list[str], json_out: Path | None, every: bool = False,
          groups_out: Path | None = None) -> int:
    report: dict = {}
    groups: dict[str, str] = {}
    for lang in sorted(p.name for p in (workdir / "fl").glob("*")) if every else IDS:
        fl = workdir / "fl" / lang
        if not fl.is_dir():
            continue
        ids = every_ids(fl) if every else IDS[lang]
        if not ids:   # a folder that holds only the listed clips
            continue
        if every:
            groups.update((i, i.split("-")[0]) for i in ids)
        raw = {i: (fl / f"{i}.ref").read_text(encoding="utf-8") for i in ids}
        refs = {i: units(raw[i], lang) for i in ids}
        nodigit = [i for i in ids if not re.search(r"\d", raw[i])]
        kind = "CER" if lang in CER_LANGS else "WER"
        line = [f"{lang} {kind} ref_units={sum(map(len, refs.values()))} no_digit_clips={len(nodigit)}"]
        for s in systems:
            d = workdir / "fo" / s / lang
            if not d.is_dir():
                continue
            hyps = {i: (d / f"{i}.txt").read_text(encoding="utf-8") for i in ids}
            clips = {i: [len(refs[i]), edit_distance(refs[i], units(hyps[i], lang))] for i in ids}
            rate = lambda sel: 100 * sum(clips[i][1] for i in sel) / max(1, sum(clips[i][0] for i in sel))
            entry = {"kind": kind, "rate": round(rate(ids), 4), "no_digit_rate": round(rate(nodigit), 4),
                     "clips": clips, "no_digit_ids": nodigit}
            if lang not in CER_LANGS:
                fc = {i: [len(refs[i]), edit_distance(fold(refs[i]), fold(norm(hyps[i])))] for i in ids}
                entry["folded_rate"] = round(100 * sum(v[1] for v in fc.values()) / max(1, sum(v[0] for v in fc.values())), 4)
            report.setdefault(lang, {})[s] = entry
            line.append(f"{s}={entry['rate']:.2f}% (no digit {entry['no_digit_rate']:.2f}%"
                        + (f", folded {entry['folded_rate']:.2f}%" if "folded_rate" in entry else "") + ")")
        print("  ".join(line))
    if json_out:
        json_out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    if groups_out:
        groups_out.write_text(json.dumps(groups, indent=1) + "\n", encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fleurs.py", description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prep")
    p.add_argument("workdir", type=Path)
    p.add_argument("langs", nargs="*", default=[])
    p.add_argument("--parquet-dir", type=Path, action="append", default=[])
    p.add_argument("--keep", action="store_true")
    p.add_argument("--every-recording", action="store_true",
                   help="the whole test set: every recording of every sentence, not the listed clips")
    s = sp.add_parser("score")
    s.add_argument("workdir", type=Path)
    s.add_argument("systems", nargs="+")
    s.add_argument("--json", type=Path)
    s.add_argument("--every-recording", action="store_true", help="score what prep --every-recording wrote")
    s.add_argument("--groups", type=Path, metavar="OUT", help="write each clip's sentence, for stats.py --groups")
    i = sp.add_parser("ids")
    i.add_argument("lang")
    i.add_argument("parquet", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "prep":
        unknown = [x for x in a.langs if x not in PARQUETS]
        if unknown:
            ap.error(f"unknown language {unknown[0]}; known: {', '.join(sorted(PARQUETS))}")
        return prep(a.workdir, a.langs or sorted(IDS), a.parquet_dir, a.keep, a.every_recording)
    if a.cmd == "score":
        if a.groups and not a.every_recording:
            ap.error("--groups goes with --every-recording: the listed clips are one per sentence")
        return score(a.workdir, a.systems, a.json, a.every_recording, a.groups)
    import pyarrow.parquet as pq
    print(" ".join(sorted({str(x) for x in pq.read_table(str(a.parquet), columns=["id"]).column("id").to_pylist()},
                          key=int)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
