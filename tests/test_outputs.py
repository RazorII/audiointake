"""Output names and formats, the digests, the diarmeta line, the sealed transcript JSON, the .md, .vtt and .srt
renderers, the probe."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import pytest

from audiointake import outputs, probe, render
from audiointake.contracts import Turn
from audiointake.errors import UsageError

from fakes import audio, use_fakes


# --------------------------------------------------------------------------- formats and names
def test_formats_default_and_order():
    assert outputs.parse_formats(None) == ("md", "json")
    assert outputs.parse_formats("sidecars,txt, md") == ("md", "txt", "sidecars")
    assert outputs.parse_formats("srt,sidecars,vtt,json,md") == ("md", "json", "vtt", "srt", "sidecars")


@pytest.mark.parametrize("value", ["", ",", "md,pdf", "webvtt", "md,json,ass"])
def test_formats_refuse_unknown(value):
    with pytest.raises(UsageError) as e:
        outputs.parse_formats(value)
    assert e.value.code == "bad_arguments" and e.value.exit == 2


def test_names():
    assert outputs.name_for("Team sync", "md") == "Team sync (transcript).md"
    assert outputs.names("a", ("md", "json", "txt")) == ["a (transcript).md", "a (transcript).json",
                                                         "a (transcript).txt"]
    assert outputs.names("a", ("md", "json", "vtt", "srt")) == ["a (transcript).md", "a (transcript).json",
                                                                "a (transcript).vtt", "a (transcript).srt"]
    assert outputs.names("a", ("sidecars",)) == ["a.txt", "a.asr.json", "a.diar.rttm", "a.speakers.json",
                                                 "a.diarmeta.txt"]


def test_options_digest():
    d = outputs.options_digest(langs=["en", "de"], names=True, speakers_off=False)
    assert d == outputs.options_digest(langs=["de", "en", "en"], names=True, speakers_off=False)
    assert d != outputs.options_digest(langs=["de"], names=True, speakers_off=False)
    assert d != outputs.options_digest(langs=["en", "de"], names=False, speakers_off=False)
    assert d != outputs.options_digest(langs=["en", "de"], names=True, speakers_off=True)
    # the digest every version gave, so a transcript of an older one is still recognised
    assert outputs.options_digest(langs=[], names=True, speakers_off=False) == hashlib.sha256(
        b'{"lang":[],"names":true,"speakers_off":false}').hexdigest()
    asked, forced = (outputs.options_digest(langs=["nb"], names=True, speakers_off=False, norwegian=s)
                     for s in ("asked", "forced"))
    assert len({asked, forced, outputs.options_digest(langs=["nb"], names=True, speakers_off=False)}) == 3
    assert len(d) == 64


def test_diarmeta_line_is_the_classic_one():
    line = outputs.diarmeta(speakers=3, runs=1, fluidaudio_tag="v0.18.0", spatial="no",
                            asr_tag="parakeet-ultra-mlx+parakeet-tdt-0.6b-v3-gapfill", named="Ana Doe,Bo Roe")
    assert line == ("speakers=3 runs=1 threshold=0.4 engine=fluidaudio-v0.18.0-nemotron3-offline spatial=no "
                    "asr=parakeet-ultra-mlx+parakeet-tdt-0.6b-v3-gapfill named=Ana Doe,Bo Roe\n")
    assert outputs.diarmeta(speakers=None, runs=None, fluidaudio_tag="v0.18.0", spatial="yes", asr_tag="x",
                            named="-").startswith("speakers=? runs=- threshold=0.4 ")


def test_plain_text_is_the_ensembles_line():
    asr = {"sentences": [{"text": " Hello there."}, {"text": " Second one. "}, {"text": ""}]}
    assert outputs.plain_text(asr) == "Hello there. Second one.\n"
    assert outputs.plain_text({"sentences": []}) == "\n"
    assert outputs.word_count(asr) == (2, 4)


# --------------------------------------------------------------------------- the seal
def test_transcript_seal_round_trip_and_edits():
    data = outputs.transcript_bytes({"record_id": "r-20260101-00000000", "turns": [{"text": 'x "seal": "y"'}]})
    assert data.endswith(b"\n")
    assert outputs.seal_ok(data)
    doc = outputs.parse_transcript(data)
    assert doc["format"] == "audiointake-transcript" and doc["version"] == 1 and len(doc["seal"]) == 64
    assert list(doc)[:3] == ["format", "version", "seal"]
    edited = data.replace(b"r-20260101", b"r-20260102")
    assert not outputs.seal_ok(edited)
    assert not outputs.seal_ok(b'{"format": "audiointake-transcript"}')


def test_parse_transcript_keeps_keys_it_does_not_know():
    # A key added to format 1 (as "tool" was in 0.1.1) leaves the version at 1; readers pass over what they don't know.
    data = outputs.transcript_bytes({"record_id": "r-20260101-00000000", "a_later_key": {"x": 1}, "turns": []})
    doc = outputs.parse_transcript(data)
    assert doc is not None and doc["version"] == 1 and doc["a_later_key"] == {"x": 1} and outputs.seal_ok(data)


def test_parse_transcript_refuses_other_files():
    assert outputs.parse_transcript(b"not json") is None
    assert outputs.parse_transcript(json.dumps({"format": "other", "version": 1}).encode()) is None
    assert outputs.parse_transcript(json.dumps({"format": "audiointake-transcript", "version": 2}).encode()) is None


# --------------------------------------------------------------------------- the renderer
def test_clock():
    assert render.clock(192.9, hours=False) == "03:12"
    assert render.clock(3725, hours=True) == "1:02:05"
    assert render.clock(0, hours=True) == "0:00:00"


def test_dialogue_switches_to_hours_past_an_hour():
    turns = [Turn("speaker_0", "Speaker 1", 5.0, 9.0, "One."), Turn("speaker_1", "Ana", 3700.2, 3705, "Two.")]
    assert render.dialogue(turns, duration_s=3800) == "**Speaker 1** [0:00:05]\nOne.\n\n**Ana** [1:01:40]\nTwo.\n"
    assert render.dialogue(turns[:1], duration_s=3600) == "**Speaker 1** [00:05]\nOne.\n"
    assert render.dialogue([{"label": None, "display": "", "start": 61, "end": 62, "text": "Plain."}]) == \
        "[01:01]\nPlain.\n"
    assert render.dialogue([]) == ""


def test_paragraphs_break_at_two_second_pauses():
    sents = [{"start": 0, "end": 2, "text": " A."}, {"start": 2.5, "end": 4, "text": " B."},
             {"start": 6.0, "end": 7, "text": " C."}, {"start": 7.1, "end": 8, "text": ""}]
    ps = render.paragraphs(sents)
    assert [(p.start, p.text) for p in ps] == [(0.0, "A. B."), (6.0, "C.")]
    assert all(p.label is None and p.display == "" for p in ps)


def test_header_variants():
    t = [Turn("speaker_0", "Ana", 0, 1, "Hi.")]
    md = render.md_file(title="Team sync", recorded_at="2026-11-16T09:30:00", duration_s=2473.2, turns=t,
                              speakers=(3, 1))
    assert md == "# Team sync\n\n2026-11-16 · 0:41:13 · 3 speakers (1 named)\n\n**Ana** [00:00]\nHi.\n"
    md = render.md_file(title="x", recorded_at=None, duration_s=30, turns=t, speakers=None)
    assert md.splitlines()[2] == "0:00:30"
    assert render.speaker_part(1, 0) == "1 speaker (0 named)"


# --------------------------------------------------------------------------- the probe
def test_layout_table_is_closed():
    assert probe.layout_channels("aac (LC), 48000 Hz, 4.0, fltp") == 4
    assert probe.layout_channels("aac (LC), 48000 Hz, quad, fltp") == 4
    assert probe.layout_channels("pcm_s16le, 16000 Hz, mono, s16") == 1
    assert probe.layout_channels("opus, 48000 Hz, 3 channels, fltp") == 3
    assert probe.layout_channels("aac, 48000 Hz, 5.1(side), fltp") == 6
    assert probe.layout_channels("pcm_s16le, 16000 Hz, 3.1, s16") == 4
    assert probe.layout_channels("pcm_s16le, 16000 Hz, 4 channels (FL+FR+LFE+BC), s16") == 4   # a custom layout
    assert probe.layout_channels("aac, 48000 Hz, ambisonic 1, fltp") is None
    assert probe.layout_channels("aac") is None


def test_parse_ffmpeg_info():
    text = ("Input #0, mov, from 'x':\n  Metadata:\n    creation_time   : 2026-11-16T08:30:00.000000Z\n"
            "  Duration: 00:41:13.20, start: 0.000000, bitrate: 64 kb/s\n"
            "  Stream #0:0[0x1](und): Audio: aac (LC), 48000 Hz, stereo, fltp, 64 kb/s (default)\n"
            "  Stream #0:1[0x2](und): Audio: aac (LC), 48000 Hz, 4.0, fltp\n"
            "  Stream #0:2[0x3](und): Video: h264\n")
    info = probe.parse_ffmpeg_info(text)
    assert info["has_audio"] and info["channels"] == [2, 4] and info["spatial"] == "yes"
    assert info["duration_s"] == pytest.approx(2473.2)
    assert info["creation_time"] == "2026-11-16T08:30:00.000000Z"
    assert info["decode_stream"] is None
    assert probe.parse_ffmpeg_info("nothing")["has_audio"] is False
    assert probe.parse_ffmpeg_info("nothing")["decode_stream"] is None


# Apple Positional Audio beside a stream ffmpeg decodes, both ways round
DEFAULT_APAC = ("Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'x':\n"
                "  Duration: 00:02:08.45, start: 0.000000, bitrate: 1085 kb/s\n"
                "  Stream #0:0[0x1](und): Audio: alac (alac / 0x63616C61), 48000 Hz, stereo, s16p, 686 kb/s\n"
                "      Metadata:\n        handler_name    : Core Media Audio\n"
                "  Stream #0:1[0x2](und): Audio: apple_apac (apac / 0x63617061), 48000 Hz, stereo, 396 kb/s (default)\n"
                "  Stream #0:2[0x3](und): Data: none (mebx / 0x7862656D), 0 kb/s (default)\n")
DEFAULT_AAC = ("Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'x':\n"
               "  Duration: 00:00:42.10, start: 0.000000, bitrate: 500 kb/s\n"
               "  Stream #0:0[0x1](und): Audio: aac (LC) (mp4a / 0x6134706D), 48000 Hz, stereo, fltp, 64 kb/s "
               "(default)\n"
               "  Stream #0:1[0x2](und): Audio: apple_apac (apac / 0x63617061), 48000 Hz, 4.0, 390 kb/s\n")


def test_parse_ffmpeg_info_finds_a_default_apac_stream():
    info = probe.parse_ffmpeg_info(DEFAULT_APAC)
    assert info["channels"] == [2, 2]                     # the public list is unchanged: Data streams aren't in it
    assert info["spatial"] == "yes" and info["decode_stream"] == 0


def test_parse_ffmpeg_info_leaves_a_default_aac_stream_alone():
    info = probe.parse_ffmpeg_info(DEFAULT_AAC)
    assert info["channels"] == [2, 4] and info["spatial"] == "yes" and info["decode_stream"] is None


def test_parse_ffmpeg_info_knows_apac_by_its_tag():
    old = DEFAULT_APAC.replace("apple_apac (apac", "none (apac")     # an ffmpeg that doesn't know the codec
    info = probe.parse_ffmpeg_info(old)
    assert info["spatial"] == "yes" and info["decode_stream"] == 0


def test_banner_stream():
    assert probe.banner_stream("alac (alac / 0x63616C61), 48000 Hz, stereo, s16p, 686 kb/s", 2) == {
        "codec": "alac", "tag": "alac", "channels": 2, "default": False}
    assert probe.banner_stream("apple_apac (apac / 0x63617061), 48000 Hz, stereo, 396 kb/s (default)", 2) == {
        "codec": "apple_apac", "tag": "apac", "channels": 2, "default": True}
    assert probe.banner_stream("aac (LC) (mp4a / 0x6134706D), 48000 Hz, mono, fltp (default)", 1)["tag"] == "mp4a"
    assert probe.banner_stream("aac (LC), 48000 Hz, 4.0, fltp", 4) == {"codec": "aac", "tag": "", "channels": 4,
                                                                      "default": False}
    assert probe.banner_stream("", None) == {"codec": "", "tag": "", "channels": None, "default": False}


def _js(*streams):
    return json.dumps({"programs": [], "streams": [
        {"codec_name": c, "codec_tag_string": t, "channels": ch, "disposition": {"default": d}}
        for c, t, ch, d in streams]})


def test_parse_streams_json():
    assert probe.parse_streams_json(_js(("alac", "alac", 2, 0), ("apple_apac", "apac", 2, 1))) == [
        {"codec": "alac", "tag": "alac", "channels": 2, "default": False},
        {"codec": "apple_apac", "tag": "apac", "channels": 2, "default": True}]
    assert probe.parse_streams_json('{"streams": [{"channels": true}, 7]}') == [
        {"codec": "", "tag": "", "channels": None, "default": False}]
    for bad in ("", "not json", "[]", '{"streams": 3}', "null"):
        assert probe.parse_streams_json(bad) == []


def _s(codec, channels, default):
    return {"codec": codec, "tag": {"apple_apac": "apac"}.get(codec, codec), "channels": channels,
            "default": default}


APAC_, ALAC_, AAC_ = "apple_apac", "alac", "aac"


@pytest.mark.parametrize("streams,want", [
    ([_s(ALAC_, 2, False), _s(APAC_, 2, True)], 0),                   # APAC is the default: read the other one
    ([_s(AAC_, 2, True), _s(APAC_, 4, False)], None),                 # the default decodes: nothing changes
    ([_s(APAC_, 4, False), _s(AAC_, 2, False)], 1),                   # no default: ffmpeg takes the most channels
    ([_s(AAC_, 2, True), _s(APAC_, 4, True)], 0),                     # two defaults: the most channels again
    ([_s(APAC_, 2, True), _s(ALAC_, 2, False), _s(AAC_, 6, False)], 2),   # among the others, ffmpeg's own order
    ([_s(APAC_, 2, True), _s(AAC_, 2, False), _s(ALAC_, 2, False)], 1),   # a tie: the first
    ([_s(APAC_, 2, True), _s(AAC_, None, False)], 1),                 # an unknown count still beats nothing
    ([_s(APAC_, 2, True)], None),                                     # nothing else to read
    ([_s(APAC_, 2, True), _s(APAC_, 4, False)], None),
    ([_s(APAC_, None, False), _s(AAC_, None, False)], None),          # ffmpeg picks nothing at all
    ([{"codec": "none", "tag": "apac", "channels": 2, "default": True}, _s(AAC_, 1, False)], 1),
    ([], None),
])
def test_decode_stream(streams, want):
    assert probe.decode_stream(streams) == want


CASES = [
    {"channels": [1], "duration": 75.5},
    {"channels": [2], "duration": 12.0, "creation_time": "2026-11-16T08:30:00.000000Z"},
    {"channels": [2, 4], "duration": 600.25},
    {"channels": [6], "duration": 3700.0},
    {"channels": [4], "duration": 30.0},
]
STREAM_CASES = [
    ({"channels": [2, 2], "streams": [{"codec": "alac", "default": False}, {"codec": "apple_apac", "default": True}],
      "duration": 128.45}, 0),
    ({"channels": [2, 4], "streams": [{"codec": "aac", "default": True}, {"codec": "apple_apac", "default": False}],
      "duration": 42.1}, None),
    ({"channels": [2], "streams": [{"codec": "apple_apac", "default": True}], "duration": 9.0}, None),
    ({"channels": [1, 2], "streams": [{"codec": "aac", "default": False}, {"codec": "alac", "default": True}],
      "duration": 9.0}, None),
]


def test_a_name_with_next_year_in_it(tmp_path):
    """Voice Memos named a recording of 27 December 2026 "20271227 163742"; its creation_time was right."""
    def year(name, created):
        r = probe.recorded_at(tmp_path / name, created)
        assert r["recorded_at_source"] == "filename"
        return r["recorded_at"]
    memo = "20271227 163742-C4C163AB.m4a"
    assert year(memo, "2026-12-27T16:37:42+00:00") == "2026-12-27T16:37:42"
    assert year(memo, "2026-12-27T23:37:42Z") == "2026-12-27T16:37:42"            # recorded in another time zone
    for created in (None, "2027-12-27T16:37:42Z", "2028-12-27T16:37:42Z", "2026-11-20T16:37:42Z", "1970-01-01T00:00:00Z"):
        assert year(memo, created) == "2027-12-27T16:37:42"
    assert year("20280229 100000.m4a", "2027-02-28T10:00:00Z") == "2028-02-29T10:00:00"


def test_recorded_at_precedence(tmp_path):
    p = tmp_path / "20261116 093000 Team.m4a"
    p.write_text("x")
    assert probe.recorded_at(p, "2025-01-01T00:00:00Z") == {"recorded_at": "2026-11-16T09:30:00",
                                                            "recorded_at_source": "filename"}
    q = tmp_path / "Team.m4a"
    q.write_text("x")
    r = probe.recorded_at(q, "2026-03-04T05:06:07")
    assert r["recorded_at_source"] == "metadata"
    assert r == {"recorded_at": probe.parse_creation_time("2026-03-04T05:06:07"), "recorded_at_source": "metadata"}
    os.utime(q, (time.time(), 1_700_000_000))
    r = probe.recorded_at(q, "1970-01-01T00:00:00Z")
    assert r["recorded_at_source"] == "file_date"
    assert r["recorded_at"] == time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(1_700_000_000))


def test_creation_time_utc_becomes_local():
    from datetime import datetime, timezone
    want = datetime(2026, 11, 16, 8, 30, tzinfo=timezone.utc).astimezone().strftime("%Y-%m-%dT%H:%M:%S")
    assert probe.parse_creation_time("2026-11-16T08:30:00.000000Z") == want
    assert probe.parse_creation_time("garbage") is None


CASES = [
    {"channels": [1], "duration": 75.5},
    {"channels": [2], "duration": 12.0, "creation_time": "2026-11-16T08:30:00.000000Z"},
    {"channels": [2, 4], "duration": 600.25},
    {"channels": [6], "duration": 3700.0},
    {"channels": [4], "duration": 30.0},
]


@pytest.mark.parametrize("desc", CASES)
def test_both_probe_paths_agree(monkeypatch, tmp_path, desc):
    with_probe = use_fakes(monkeypatch, tmp_path)
    rt1, _ = with_probe.resolve()
    from fakes.stub_setup import FakeSetup
    rt2, _ = FakeSetup(tmp_path / "noprobe", ffprobe=False).resolve()
    assert rt2.tools.ffprobe is None
    a = audio(tmp_path / "clip.m4a", **desc)
    one = probe.probe(a, rt1.tools, env=rt1.env, workdir=rt1.work_root)
    two = probe.probe(a, rt2.tools, env=rt2.env, workdir=rt2.work_root)
    assert one == two
    assert one["spatial"] == ("yes" if 4 in desc["channels"] else "no")
    assert one["channels"] == desc["channels"]
    assert one["decode_stream"] is None
    assert list(rt2.work_root.iterdir()) == []                     # the stderr file is gone


@pytest.mark.parametrize("desc,want", STREAM_CASES)
def test_both_probe_paths_agree_on_codecs_and_defaults(monkeypatch, tmp_path, desc, want):
    with_probe = use_fakes(monkeypatch, tmp_path)
    rt1, _ = with_probe.resolve()
    from fakes.stub_setup import FakeSetup
    rt2, _ = FakeSetup(tmp_path / "noprobe", ffprobe=False).resolve()
    a = audio(tmp_path / "clip.mp4", **desc)
    one = probe.probe(a, rt1.tools, env=rt1.env, workdir=rt1.work_root)
    two = probe.probe(a, rt2.tools, env=rt2.env, workdir=rt2.work_root)
    assert one == two
    assert one["channels"] == desc["channels"] and one["decode_stream"] == want
    apac = any(s["codec"] == "apple_apac" for s in desc["streams"])
    assert one["spatial"] == ("yes" if apac or 4 in desc["channels"] else "no")


def test_probe_without_audio(monkeypatch, tmp_path):
    fs = use_fakes(monkeypatch, tmp_path)
    rt, _ = fs.resolve()
    p = tmp_path / "notes.m4a"
    p.write_text("these are not sounds")
    assert probe.probe(p, rt.tools, env=rt.env)["has_audio"] is False


# the probe against the real ffmpeg 9 and ffprobe: layouts the fake can't show (3.1, a custom one, two streams)
HB = Path("/opt/homebrew/bin")
REAL_LAYOUTS = [("l31.wav", ["3.1"]), ("quad.wav", ["quad"]), ("l40.wav", ["4.0"]), ("custom.wav", ["FL+FR+LFE+BC"]),
                ("side.m4a", ["quad(side)"]), ("l51.wav", ["5.1"]), ("l60.wav", ["6.0"]), ("mono.opus", ["mono"]),
                ("two.mp4", ["stereo", "quad"])]


@pytest.mark.skipif(not ((HB / "ffmpeg").exists() and (HB / "ffprobe").exists()),
                    reason="needs Homebrew's ffmpeg and ffprobe")
@pytest.mark.parametrize("name,layouts", REAL_LAYOUTS, ids=[n for n, _ in REAL_LAYOUTS])
def test_both_probe_paths_agree_on_real_files(tmp_path, name, layouts):
    import subprocess
    import sys

    from audiointake.contracts import Tools
    f = tmp_path / name
    cmd = [str(HB / "ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    for lay in layouts:
        cmd += ["-f", "lavfi", "-i", f"anullsrc=r=16000:cl={lay}"]
    for i in range(len(layouts)):
        cmd += ["-map", str(i)]
    cmd += ["-t", "3"] + (["-c:a", "aac"] if name.endswith(".mp4") else []) + [str(f)]
    subprocess.run(cmd, check=True, timeout=60, stdin=subprocess.DEVNULL)
    def tools(ffprobe):
        return Tools(ffmpeg=HB / "ffmpeg", ffprobe=(HB / "ffprobe") if ffprobe else None, python=Path(sys.executable),
                     parakeet_cli=tmp_path / "none", whisper_cli=tmp_path / "none", fluidaudiocli=None,
                     fluidaudio_tag="v0.18.0")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "LANG": "C.UTF-8", "LC_CTYPE": "C.UTF-8"}
    work = tmp_path / "work"
    work.mkdir()
    one = probe.probe(f, tools(True), env=env, workdir=work)
    two = probe.probe(f, tools(False), env=env, workdir=work)
    assert one["has_audio"] and two["has_audio"]
    assert one["channels"] == two["channels"] and None not in two["channels"]
    assert one["spatial"] == two["spatial"] == ("yes" if 4 in one["channels"] else "no")
    assert abs(one["duration_s"] - two["duration_s"]) <= 0.0051              # ffmpeg -i shows 10 ms steps
    assert list(work.iterdir()) == []


# Apple Positional Audio against the real ffmpeg: no encoder makes it, so an ALAC track's sample entry is renamed
# "apac", which ffmpeg then reads as Apple Positional Audio and can't decode, as it can't a real one
def _boxes(data: bytes, start: int, end: int):
    i = start
    while i + 8 <= end:
        size, hdr = int.from_bytes(data[i:i + 4], "big"), 8
        if size == 1:
            size, hdr = int.from_bytes(data[i + 8:i + 16], "big"), 16
        elif size == 0:
            size = end - i
        yield bytes(data[i + 4:i + 8]), i + hdr, i + size
        i += size


def _as_apac(path: Path, track: int) -> None:
    data = bytearray(path.read_bytes())
    def child(box, name):
        return next(b for b in _boxes(data, box[1], box[2]) if b[0] == name)
    moov = next(b for b in _boxes(data, 0, len(data)) if b[0] == b"moov")
    trak = [b for b in _boxes(data, moov[1], moov[2]) if b[0] == b"trak"][track]
    stsd = child(child(child(child(trak, b"mdia"), b"minf"), b"stbl"), b"stsd")
    at = stsd[1] + 8 + 4                                  # version, flags, entry count; then the entry's size, type
    assert data[at:at + 4] == b"alac"
    data[at:at + 4] = b"apac"
    path.write_bytes(bytes(data))


def _two_track_mp4(path: Path, channels: list[int], default: int, apac: int) -> Path:
    import subprocess
    cmd = [str(HB / "ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    for k in range(len(channels)):
        cmd += ["-f", "lavfi", "-i", f"sine=f={440 + 220 * k}:d=3:r=48000"]
    for k in range(len(channels)):
        cmd += ["-map", str(k)]
    for k, c in enumerate(channels):
        cmd += [f"-ac:a:{k}", str(c), f"-disposition:a:{k}", "default" if k == default else "0"]
    subprocess.run(cmd + ["-c:a", "alac", str(path)], check=True, timeout=60, stdin=subprocess.DEVNULL)
    _as_apac(path, apac)
    return path


@pytest.mark.skipif(not ((HB / "ffmpeg").exists() and (HB / "ffprobe").exists()),
                    reason="needs Homebrew's ffmpeg and ffprobe")
@pytest.mark.parametrize("shape", ["apac_default", "aac_default"])
def test_apac_on_real_files(tmp_path, shape):
    import subprocess
    import sys

    from audiointake import argv
    from audiointake.contracts import Tools
    if shape == "apac_default":     # stereo ALAC not default, positional audio the default (2 channels, as shown)
        f, channels, want = _two_track_mp4(tmp_path / "rec.mp4", [2, 2], 1, 1), [2, 2], 0
    else:                           # stereo default, positional audio 4 channels beside it
        f, channels, want = _two_track_mp4(tmp_path / "rec.mp4", [2, 4], 0, 1), [2, 4], None

    def tools(ffprobe):
        return Tools(ffmpeg=HB / "ffmpeg", ffprobe=(HB / "ffprobe") if ffprobe else None, python=Path(sys.executable),
                     parakeet_cli=tmp_path / "none", whisper_cli=tmp_path / "none", fluidaudiocli=None,
                     fluidaudio_tag="v0.18.0")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "LANG": "C.UTF-8", "LC_CTYPE": "C.UTF-8"}
    work = tmp_path / "work"
    work.mkdir()
    one = probe.probe(f, tools(True), env=env, workdir=work)
    two = probe.probe(f, tools(False), env=env, workdir=work)
    assert one["channels"] == two["channels"] == channels
    assert one["spatial"] == two["spatial"] == "yes"
    assert one["decode_stream"] == two["decode_stream"] == want

    def run(cmd, **kw):
        return subprocess.run(cmd, capture_output=True, timeout=60, stdin=subprocess.DEVNULL, **kw)
    plain = run(argv.decode_check(HB / "ffmpeg", f))
    if want is None:
        assert plain.returncode == 0                      # ffmpeg's own choice decodes, so nothing is copied
        return
    assert plain.returncode != 0                          # the bug: ffmpeg's own choice has no decoder
    copy = tmp_path / "audio-stream.mka"
    assert run(argv.audio_stream_copy(HB / "ffmpeg", f, want, copy)).returncode == 0
    assert run(argv.decode_check(HB / "ffmpeg", copy)).returncode == 0
    pcm = [str(HB / "ffmpeg"), "-nostdin", "-v", "error", "-i"]
    tail = ["-f", "s16le", "-ac", "1", "-ar", "16000", "-"]
    heard = run(pcm + [str(copy)] + tail).stdout                       # what the steps hear from the copy
    meant = run(pcm + [str(f), "-map", f"0:a:{want}"] + tail).stdout  # the stream itself, decoded in place
    assert heard and heard == meant
    assert probe.probe(copy, tools(True), env=env)["decode_stream"] is None          # the copy decodes as it is


# --------------------------------------------------------------------------- subtitles: WebVTT and SRT
SUB_TURNS = [
    {"label": "speaker_0", "display": "Jane Doe", "start": 0.32, "end": 4.42, "text": "Hello there."},
    {"label": "speaker_1", "display": "Speaker 2", "start": 3725.5, "end": 3727.25, "text": "Fish & <chips> --> yes"},
    {"label": None, "display": "", "start": 3730.0, "end": 3731.0, "text": "A paragraph\nwith  no speaker."},
]


def test_cue_times_over_an_hour_and_past_99_hours():
    assert render.cue_time(0, sep=".") == "00:00:00.000"
    assert render.cue_time(3_725_500, sep=".") == "01:02:05.500"
    assert render.cue_time(3_725_500, sep=",") == "01:02:05,500"
    assert render.cue_time(100 * 3_600_000 + 1, sep=".") == "100:00:00.001"


def test_vtt_file():
    assert render.vtt_file(SUB_TURNS) == (
        "WEBVTT\n"
        "\n00:00:00.320 --> 00:00:04.420\n<v Jane Doe>Hello there.</v>\n"
        "\n01:02:05.500 --> 01:02:07.250\n<v Speaker 2>Fish &amp; &lt;chips&gt; --&gt; yes</v>\n"
        "\n01:02:10.000 --> 01:02:11.000\nA paragraph with no speaker.\n")
    assert render.vtt_file([]) == "WEBVTT\n"


def test_vtt_escapes_display_names_and_names_only_labelled_turns():
    turns = [{"label": "speaker_0", "display": "A&B <Co> Ltd", "start": 1, "end": 2, "text": "x"},
             {"label": "speaker_0", "display": "Jane Doe", "start": 2, "end": 3, "text": "  "},    # no text, no cue
             {"label": "speaker_1", "display": "", "start": 3, "end": 3, "text": "no display"},
             {"label": None, "display": "Speaker 1", "start": 4, "end": 5, "text": "no label"}]
    assert render.vtt_file(turns) == (
        "WEBVTT\n"
        "\n00:00:01.000 --> 00:00:02.000\n<v A&amp;B &lt;Co&gt; Ltd>x</v>\n"
        "\n00:00:03.000 --> 00:00:04.000\nno display\n"                       # no length: it lasts to the next one
        "\n00:00:04.000 --> 00:00:05.000\nno label\n")


def test_srt_file():
    assert render.srt_file(SUB_TURNS) == (
        "1\n00:00:00,320 --> 00:00:04,420\nJane Doe: Hello there.\n"
        "\n2\n01:02:05,500 --> 01:02:07,250\nSpeaker 2: Fish & <chips> --> yes\n"
        "\n3\n01:02:10,000 --> 01:02:11,000\nA paragraph with no speaker.\n")
    assert render.srt_file([]) == ""
    assert render.srt_file([{"label": None, "display": "Speaker 1", "start": 0, "end": 1, "text": "x"}]) == (
        "1\n00:00:00,000 --> 00:00:01,000\nx\n")


def test_subtitles_render_turns_and_their_json_form_alike():
    turns = [render.as_turn(t) for t in SUB_TURNS]
    assert render.vtt_file(turns) == render.vtt_file(SUB_TURNS)
    assert render.srt_file(turns) == render.srt_file(SUB_TURNS)


def test_a_long_turn_is_named_once_in_srt_and_on_every_cue_in_vtt():
    turns = [{"label": "speaker_0", "display": "Jane Doe", "start": 0, "end": 6,
              "text": "This first sentence is long enough to need two lines. This second one starts a cue of its own, "
                      "and has two as well."}]
    assert render.srt_file(turns) == (
        "1\n00:00:00,000 --> 00:00:02,869\nJane Doe: This first sentence is long\nenough to need two lines.\n\n"
        "2\n00:00:02,869 --> 00:00:06,000\nThis second one starts a cue of\nits own, and has two as well.\n")
    assert render.vtt_file(turns).count("<v Jane Doe>") == render.vtt_file(turns).count("</v>") == 2
