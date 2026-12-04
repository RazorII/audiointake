"""Fake ffmpeg: "converts" a fake recording by copying its description into the output wav; with
``-hide_banner ... -i FILE`` it prints the Duration and Stream lines a real ffmpeg prints on stderr.

Fails as the description's ``fail`` says: ``decode`` (every conversion), ``diar_wav`` (the diarizer's
``<stem>.16k.wav`` only), ``stream_copy`` (``-c copy``); every conversion also fails on a recording whose own
choice of stream is Apple Positional Audio (``fakes.undecodable``), as a real ffmpeg has no decoder for it.
``-map 0:a:N -c copy`` writes a description that holds stream N alone.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from fakes import read_desc, streams, undecodable

LAYOUT = {1: "mono", 2: "stereo", 3: "2.1", 4: "4.0", 6: "5.1", 8: "7.1"}


def _info(src: str) -> int:
    d = read_desc(src)
    if d is None:
        print(f"{src}: Invalid data found when processing input", file=sys.stderr)
        return 1
    print(f"Input #0, mov,mp4,m4a,3gp,3g2,mj2, from '{src}':", file=sys.stderr)
    print("  Metadata:", file=sys.stderr)
    if d.get("creation_time"):
        print(f"    creation_time   : {d['creation_time']}", file=sys.stderr)
    for i in range(12):
        print(f"    tag{i}           : filler", file=sys.stderr)
    dur = float(d.get("duration") or 0)
    h, rem = divmod(dur, 3600)
    m, s = divmod(rem, 60)
    print(f"  Duration: {int(h):02d}:{int(m):02d}:{s:05.2f}, start: 0.000000, bitrate: 64 kb/s", file=sys.stderr)
    layouts = d.get("layouts") or [LAYOUT.get(int(c), f"{int(c)} channels") for c in d.get("channels") or []]
    given = d.get("streams")
    for i, lay in enumerate(layouts):
        if isinstance(given, list):
            s = streams(d)[i]
            codec = {"aac": "aac (LC)"}.get(s["codec"], s["codec"])
            fourcc = int.from_bytes(s["tag"].encode("ascii")[:4].ljust(4, b" "), "little")
            print(f"  Stream #0:{i}[0x{i + 1}](und): Audio: {codec} ({s['tag']} / 0x{fourcc:08X}), 48000 Hz, {lay}, "
                  f"s16p, 396 kb/s{' (default)' if s['default'] else ''}", file=sys.stderr)
        else:
            print(f"  Stream #0:{i}[0x{i + 1}](und): Audio: aac (LC) (mp4a / 0x6134706D), 48000 Hz, {lay}, fltp, "
                  "64 kb/s (default)", file=sys.stderr)
        print("      Metadata:", file=sys.stderr)
        print("        handler_name    : Core Media Audio", file=sys.stderr)
    print("At least one output file must be specified", file=sys.stderr)
    return 1


def _copy(d: dict, argv: list[str], out: str) -> int:
    """``-map 0:a:N -c copy``: a description holding audio stream N alone (its channels, codec and layout)."""
    if (d.get("fail") or {}).get("stream_copy"):
        print("Could not write header (incorrect codec parameters ?)", file=sys.stderr)
        return 1
    spec = argv[argv.index("-map") + 1] if "-map" in argv else ""
    n = int(spec.rsplit(":", 1)[-1]) if spec.startswith("0:a:") else -1
    st = streams(d)
    if not 0 <= n < len(st):
        print(f"Stream map '{spec}' matches no streams.", file=sys.stderr)
        return 1
    one = {**d, "channels": [d["channels"][n]], "streams": [{"codec": st[n]["codec"], "default": True}],
           "copied_stream": n}
    if d.get("layouts"):
        one["layouts"] = [d["layouts"][n]]
    Path(out).write_text(json.dumps(one), encoding="utf-8")
    return 0


def main(argv: list[str]) -> int:
    src = argv[argv.index("-i") + 1] if "-i" in argv else ""
    if "-hide_banner" in argv:
        return _info(src)
    if "-f" in argv and argv[argv.index("-f") + 1] == "lavfi":
        Path(argv[-1]).write_text('{"fake_audio": 1, "duration": 3.0, "channels": [1]}', encoding="utf-8")
        return 0
    d = read_desc(src)
    out = argv[-1]
    fail = (d or {}).get("fail") or {}
    if d is not None and "-c" in argv and argv[argv.index("-c") + 1] == "copy":
        return _copy(d, argv, out)
    if d is None or fail.get("decode"):
        print("Error while decoding stream", file=sys.stderr)
        return 1
    if undecodable(d):
        print("Decoder (codec apac) not found for input stream #0:1", file=sys.stderr)
        return 1
    if fail.get("diar_wav") and out.endswith(".16k.wav"):
        print("Conversion failed", file=sys.stderr)
        return 1
    Path(out).write_text(Path(src).read_text(encoding="utf-8"), encoding="utf-8")
    return 0
