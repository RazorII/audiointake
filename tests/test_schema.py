"""docs/schemas/audiointake-transcript.v1.schema.json: the transcript JSON's schema agrees with its doc and the code.

* The schema is a valid JSON Schema (Draft 2020-12) at its published ``$id``, and docs/transcript-json.md links it.
* It requires exactly the keys the doc's table lists but ``tool``, which files written by 0.1.0 lack; ``format`` and
  ``version`` are the code's constants; and every object may hold keys the schema doesn't list, since a key added
  to format 1 is optional and readers ignore keys they don't know (the doc's versioning rule).
* Every transcript JSON a test builds through ``pipeline.json_bytes`` is validated against it (tests/conftest.py,
  ``transcript_schema_problems``). Here a run of each kind is validated as well, so the check holds when this file
  runs alone: speakers numbered and named, no speaker labels, every named format, and a relabel.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

from audiointake import outputs, platforms

from fakes import audio, cli_json, use_fakes, voiceprint

jsonschema = pytest.importorskip("jsonschema")

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "docs" / "schemas" / "audiointake-transcript.v1.schema.json"
DOC = ROOT / "docs" / "transcript-json.md"
ID = ("https://raw.githubusercontent.com/RazorII/audiointake/main/docs/schemas/"
      "audiointake-transcript.v1.schema.json")
NAME = "Jane Doe"


def schema() -> dict:
    return json.loads(SCHEMA.read_text(encoding="utf-8"))


def problems(doc: dict) -> list[str]:
    v = jsonschema.Draft202012Validator(schema())
    return sorted(f"{'/'.join(map(str, e.absolute_path)) or '$'}: {e.message}" for e in v.iter_errors(doc))


def doc_keys() -> list[str]:
    """The top-level keys docs/transcript-json.md's Shape table lists, in order."""
    text = DOC.read_text(encoding="utf-8")
    shape = re.search(r"^## Shape\n(.*?)(?=^## )", text, flags=re.S | re.M).group(1)
    keys: list[str] = []
    for line in shape.splitlines():
        if line.startswith("| `"):
            keys += re.findall(r"`([a-z_]+)`", line.split("|")[1])
    return keys


def test_the_schema_is_draft_2020_12_at_its_id_and_the_doc_links_it():
    s = schema()
    jsonschema.Draft202012Validator.check_schema(s)
    assert s["$schema"] == "https://json-schema.org/draft/2020-12/schema" and s["$id"] == ID
    assert "(schemas/audiointake-transcript.v1.schema.json)" in DOC.read_text(encoding="utf-8")


def test_the_schema_requires_what_the_doc_lists_but_tool():
    s = schema()
    keys = doc_keys()
    assert "tool" in keys and set(s["properties"]) == set(keys)
    assert sorted(s["required"]) == sorted(k for k in keys if k != "tool")
    assert s["properties"]["format"] == {"const": outputs.TRANSCRIPT_FORMAT}
    assert s["properties"]["version"] == {"const": outputs.TRANSCRIPT_VERSION}
    # no object closes itself to keys it doesn't list
    assert '"additionalProperties": false' not in SCHEMA.read_text(encoding="utf-8")


def test_conftest_checks_every_transcript_the_suite_builds():
    import conftest
    from audiointake import pipeline
    assert pipeline.json_bytes.__qualname__.startswith("_transcripts_follow_the_schema.")
    assert "$: 'turns' is a required property" in conftest.transcript_schema_problems({"format": "x"})


@pytest.fixture
def fx(monkeypatch, tmp_path):
    return use_fakes(monkeypatch, tmp_path)


def _transcribe(capsys, path: Path, *args: str) -> tuple[dict, dict]:
    code, obj, _ = cli_json(capsys, "transcribe", str(path), *args)
    assert code == 0, obj
    rec = obj["records"][0]
    jp = next(Path(o["path"]) for o in rec["outputs"] if o["kind"] == "json")
    return rec, json.loads(jp.read_text(encoding="utf-8"))


def test_every_kind_of_run_writes_a_transcript_the_schema_takes(fx, tmp_path, capsys):
    voiceprint(platforms.data_dir() / "voices", NAME)
    rec, doc = _transcribe(capsys, audio(tmp_path / "Named.m4a", match={"speaker_0": NAME}))
    assert doc["speakers"] and problems(doc) == []
    _, doc = _transcribe(capsys, audio(tmp_path / "Plain.m4a"), "--no-speakers")
    assert doc["rttm"] is None and {t["label"] for t in doc["turns"]} == {None} and problems(doc) == []
    _, doc = _transcribe(capsys, audio(tmp_path / "All.m4a"), "--format", ",".join(outputs.NAMED_KINDS))
    assert problems(doc) == []
    code, obj, _ = cli_json(capsys, "relabel", rec["id"], "--label", "speaker_1", "--name", "Alice Example")
    assert code == 0, obj
    doc = json.loads((tmp_path / "Named (transcript).json").read_text(encoding="utf-8"))
    assert doc["names_override"] == {"speaker_1": "Alice Example"} and problems(doc) == []


def _example(fx, tmp_path, capsys) -> dict:
    return _transcribe(capsys, audio(tmp_path / "Team sync.m4a"))[1]


def test_a_file_written_by_0_1_0_has_no_tool_and_passes(fx, tmp_path, capsys):
    doc = _example(fx, tmp_path, capsys)
    del doc["tool"]
    assert problems(doc) == []


def test_unknown_keys_pass_everywhere(fx, tmp_path, capsys):
    doc = _example(fx, tmp_path, capsys)
    doc["a_later_key"] = {"x": 1}
    doc["input"]["a_later_key"] = 1
    doc["turns"][0]["a_later_key"] = []
    assert problems(doc) == []


@pytest.mark.parametrize("change, says", [
    (lambda d: d.pop("turns"), "$: 'turns' is a required property"),
    (lambda d: d.update(format="another-format"), "format: 'audiointake-transcript' was expected"),
    (lambda d: d.update(version=2), "version: 1 was expected"),
    (lambda d: d.update(seal="…"), "seal: '…' does not match '^[0-9a-f]{64}$'"),
    (lambda d: d.update(tool={}), "tool: 'version' is a required property"),
    (lambda d: d["options"].update(voices="/some/folder"), "options/voices: '/some/folder' is not one of ['default', 'custom']"),
    (lambda d: d["turns"][0].pop("display"), "turns/0: 'display' is a required property"),
    (lambda d: d["turns"][0].update(start="0:00"), "turns/0/start: '0:00' is not of type 'number'"),
])
def test_the_schema_refuses_what_the_doc_rules_out(fx, tmp_path, capsys, change, says):
    doc = copy.deepcopy(_example(fx, tmp_path, capsys))
    change(doc)
    assert says in problems(doc)
