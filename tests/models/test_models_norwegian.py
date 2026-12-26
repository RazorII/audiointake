"""Real models: Norwegian, asked for on a Norwegian clip and on an English one.

Run by scripts/models-local.sh, as test_models_routes.py. What the two tests assert is in models_support.py, and
test_norwegian_checks.py checks it on made-up outputs without any model.
"""
from __future__ import annotations

import json

import pytest

from models_support import (NORWEGIAN_CLIP, check_norwegian_transcript, needs_apple_silicon, peak_by_kind, report,
                            same_but_for_norwegian, transcribe)

pytestmark = pytest.mark.models


@needs_apple_silicon
def test_a_norwegian_clip_comes_out_as_norwegian(models_env, pinned_audio, tmp_path):
    clip = pinned_audio(NORWEGIAN_CLIP)
    ref = pinned_audio(f"{NORWEGIAN_CLIP}-ref").read_text(encoding="utf-8")
    _, rec, children = transcribe(models_env, clip, tmp_path / "out", "--lang", "nb", "--no-names", fmt="json", sample=True)
    doc = json.loads((tmp_path / "out" / f"{clip.stem} (transcript).json").read_text(encoding="utf-8"))
    wrong = check_norwegian_transcript(rec, doc, children, ref)
    report({"test": "norwegian_clip", "wrong_words": wrong, "seconds": rec["timing"]["seconds"],
            "peak_footprint_bytes": peak_by_kind(children)})


@needs_apple_silicon
def test_asking_for_norwegian_leaves_english_alone(models_env, pinned_audio, tmp_path):
    ami = pinned_audio("ami-es2004a-825-915")
    _, plain = transcribe(models_env, ami, tmp_path / "en", "--lang", "en", "--no-names", fmt="json,sidecars")
    _, asked, children = transcribe(models_env, ami, tmp_path / "en-nb", "--lang", "en,nb", "--no-names",
                                    fmt="json,sidecars", sample=True)
    same_but_for_norwegian((plain, tmp_path / "en"), (asked, tmp_path / "en-nb"), children, ami.stem)
