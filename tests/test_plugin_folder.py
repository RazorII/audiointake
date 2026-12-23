"""The plugin folder holds only what the Claude plugin directory accepts.

* No ``bin/``, no package-manager config, no hooks and no ``.mcp.json``: the plugin is one skill that runs the
  audiointake command, nothing that runs on its own.
* No file shows a download-and-run command: no install or download command (``curl``, ``pip install``,
  ``uv tool install`` and the like), no ``releases/download/`` URL and no SHA-256. The directory refuses a plugin
  that shows one and asks it to point to the tool's own install steps instead, so the plugin never
  installs audiointake.
* Only text and image files of the allowed types, each non-image under 256 KiB, at most 512 files.
* SKILL.md's frontmatter is ``name`` and ``description`` and, of the Agent Skills spec's optional fields, only
  ``license`` (MIT) and ``compatibility`` (1 to 500 characters, the spec's limit); the real skill has both. No
  file names ``${CLAUDE_*}`` (a plugin-runtime variable a directory plugin must not depend on).
* The frontmatter grants no question tool: a run never asks, so it never lists one. tests/test_docs.py checks
  the skill's text.
* plugin.json has the fields the directory shows (``name``, ``displayName``, ``version``, ``description``,
  ``author`` RazorII, ``homepage``, ``repository``, ``documentationUrl``, ``license`` MIT, ``keywords``,
  ``privacyPolicyUrl``) and nothing that runs (``hooks``, ``mcpServers``, ``lspServers``).
* The plugin README has at least 40 words outside code blocks, a ``## Examples`` list of at least three prompts
  (directory policy 3E), and ``## Install`` with the in-chat form first.

Each rule is a function that returns problems, tested on planted folders as well as the real one. A missing
plugin folder skips while it is being written, and fails under AUDIOINTAKE_RELEASE_STRICT=1 (scripts/release.sh).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "claude-plugin"
SKILL = PLUGIN / "skills" / "audiointake" / "SKILL.md"
MANIFEST = PLUGIN / ".claude-plugin" / "plugin.json"

ALLOWED_SUFFIXES = {".md", ".json", ".png", ".txt"}
IMAGE_SUFFIXES = {".png"}
MAX_TEXT_BYTES = 256 * 1024
MAX_FILES = 512
FRONTMATTER_KEYS = {"name", "description", "license", "compatibility"}
COMPATIBILITY_MAX = 500                  # the Agent Skills spec's limit for `compatibility`
PACKAGE_MANAGER_FILES = {
    ".npmrc", ".yarnrc", ".yarnrc.yml", ".pnpmfile.cjs", "package.json", "package-lock.json", "yarn.lock",
    "pnpm-lock.yaml", "bun.lockb", "bun.lock", "uv.toml", "uv.lock", "pyproject.toml", "setup.py", "setup.cfg",
    "requirements.txt", "Pipfile", "Pipfile.lock", "poetry.lock", "pip.conf", "pip.ini", ".python-version",
    "Gemfile", "Gemfile.lock", "Cargo.toml", "Cargo.lock", "go.mod", "go.sum", "Brewfile",
}
CLAUDE_VAR = re.compile(r"\$\{CLAUDE_[A-Za-z0-9_]*\}")
QUESTION_TOOLS = ("AskUserQuestion",)
# Commands, not the word "install": the skill and the README say "install" in plain prose.
INSTALL_COMMANDS = re.compile(
    r"(?<![A-Za-z0-9_-])(?:curl|wget|uv\s+tool\s+install|uv\s+pip\s+install|pip3?\s+install|pipx|uvx|uv\s+run|"
    r"npx|brew\s+install|git\s+clone|certutil|Invoke-WebRequest|iwr)(?![A-Za-z0-9_-])", re.I)
RELEASE_DOWNLOAD = re.compile(r"releases/download/")
SHA256 = re.compile(r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{64}(?![0-9A-Fa-f])")
MANIFEST_FIELDS = ("name", "displayName", "version", "description", "author", "homepage", "repository",
                   "documentationUrl", "license", "keywords", "privacyPolicyUrl")
KEYWORDS = ["transcription", "meeting-notes", "diarization", "speakers", "voice-memos", "apple-silicon",
            "multilingual"]
REPO_URL = "https://github.com/RazorII/audiointake"


def _need(path: Path, what: str) -> None:
    if path.exists():
        return
    msg = f"{what} isn't there yet: {path.relative_to(ROOT)}"
    if os.environ.get("AUDIOINTAKE_RELEASE_STRICT") == "1":
        pytest.fail(msg)
    pytest.skip(msg)


def _files(plugin: Path) -> list[Path]:
    return sorted(p for p in plugin.rglob("*") if p.is_file() and p.name != ".DS_Store")


def structure_problems(plugin: Path) -> list[str]:
    problems = []
    for p in sorted(plugin.rglob("*")):
        rel = p.relative_to(plugin).as_posix()
        if p.is_dir() and p.name in {"bin", "hooks"}:
            problems.append(f"{rel}/: a plugin folder has no {p.name}/")
        if p.is_file():
            if p.name in PACKAGE_MANAGER_FILES or p.name.startswith("requirements") and p.suffix == ".txt":
                problems.append(f"{rel}: package-manager config")
            if p.name in {".mcp.json", "hooks.json"}:
                problems.append(f"{rel}: no MCP servers or hooks")
    manifest = plugin / ".claude-plugin" / "plugin.json"
    if manifest.is_file():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        for key in ("hooks", "mcpServers", "lspServers"):
            if key in data:
                problems.append(f"plugin.json declares {key}")
    return problems


def file_problems(plugin: Path) -> list[str]:
    files = _files(plugin)
    problems = []
    if len(files) > MAX_FILES:
        problems.append(f"{len(files)} files, at most {MAX_FILES}")
    for p in files:
        rel = p.relative_to(plugin).as_posix()
        if p.suffix.lower() not in ALLOWED_SUFFIXES:
            problems.append(f"{rel}: file type {p.suffix or '(none)'} isn't allowed")
        elif p.suffix.lower() not in IMAGE_SUFFIXES and p.stat().st_size > MAX_TEXT_BYTES:
            problems.append(f"{rel}: {p.stat().st_size} bytes, over 256 KiB")
        if p.suffix.lower() not in IMAGE_SUFFIXES and p.suffix.lower() in ALLOWED_SUFFIXES:
            if CLAUDE_VAR.search(p.read_text(encoding="utf-8", errors="replace")):
                problems.append(f"{rel}: names a ${{CLAUDE_*}} variable")
    return problems


def download_problems(plugin: Path) -> list[str]:
    """Every install or download command, release-download URL and SHA-256 in the plugin's text files."""
    problems = []
    for p in _files(plugin):
        if p.suffix.lower() in IMAGE_SUFFIXES:
            continue
        rel = p.relative_to(plugin).as_posix()
        for n, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            for what, rx in (("an install or download command", INSTALL_COMMANDS),
                             ("a release-download URL", RELEASE_DOWNLOAD), ("a SHA-256", SHA256)):
                for m in rx.finditer(line):
                    problems.append(f"{rel}:{n}: {what} ({m.group(0)!r})")
    return problems


def frontmatter_lines(text: str) -> list[str] | None:
    """The lines between a SKILL.md's opening and closing ``---``; None without a closed block."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            return lines[1:i]
    return None


def frontmatter(text: str) -> dict[str, str] | None:
    """The top-level keys of a SKILL.md frontmatter block (no YAML parser needed for the key set)."""
    lines = frontmatter_lines(text)
    if lines is None:
        return None
    keys: dict[str, str] = {}
    for line in lines:
        m = re.match(r"^([A-Za-z0-9_-]+):\s*(.*)$", line)
        if m:
            keys[m.group(1)] = m.group(2)
    return keys


def skill_problems(skill: Path) -> list[str]:
    text = skill.read_text(encoding="utf-8")
    fm = frontmatter(text)
    if fm is None:
        return ["SKILL.md has no frontmatter block"]
    problems = [f"frontmatter key {k!r} isn't allowed" for k in sorted(set(fm) - FRONTMATTER_KEYS)]
    for k in ("name", "description"):
        if not fm.get(k, "").strip():
            problems.append(f"frontmatter has no {k}")
    block = "\n".join(frontmatter_lines(text) or [])
    for tool in QUESTION_TOOLS:
        if re.search(rf"(?<![A-Za-z0-9_]){tool}(?![A-Za-z0-9_])", block):
            problems.append(f"frontmatter grants {tool}; a run never asks")
    desc = fm.get("description", "").strip().strip('"')
    if len(desc) > 1024:
        problems.append(f"the description is {len(desc)} characters, at most 1024")
    if "license" in fm and fm["license"].strip().strip('"') != "MIT":
        problems.append("the frontmatter's license must be MIT")
    if "compatibility" in fm:
        n = len(fm["compatibility"].strip().strip('"'))
        if not 1 <= n <= COMPATIBILITY_MAX:
            problems.append(f"compatibility is {n} characters, 1 to {COMPATIBILITY_MAX} allowed")
    return problems


def manifest_problems(manifest: Path) -> list[str]:
    data = json.loads(manifest.read_text(encoding="utf-8"))
    problems = [f"plugin.json has no {k}" for k in MANIFEST_FIELDS if not data.get(k)]
    if data.get("name") != "audiointake" or data.get("displayName") != "audiointake":
        problems.append("plugin.json's name and displayName must be 'audiointake'")
    if (data.get("author") or {}).get("name") != "RazorII":
        problems.append("plugin.json's author.name must be RazorII")
    if data.get("license") != "MIT":
        problems.append("plugin.json's license must be MIT")
    for k in ("homepage", "repository"):
        if data.get(k) and data[k] != REPO_URL:
            problems.append(f"plugin.json's {k} must be {REPO_URL}")
    if data.get("privacyPolicyUrl") and data["privacyPolicyUrl"] != f"{REPO_URL}/blob/main/PRIVACY.md":
        problems.append("plugin.json's privacyPolicyUrl must link PRIVACY.md on main")
    return problems


def readme_problems(readme: Path) -> list[str]:
    text = readme.read_text(encoding="utf-8")
    words = len(re.sub(r"```.*?```", " ", text, flags=re.S).split())
    problems = [] if words >= 40 else [f"README has {words} words outside code blocks, at least 40 needed"]
    ex = re.search(r"^## Examples\n(.*?)(?=^## |\Z)", text, flags=re.S | re.M)
    n = len(re.findall(r"^- ", ex.group(1), flags=re.M)) if ex else 0
    if n < 3:
        problems.append(f"README '## Examples' lists {n} prompts, at least 3 needed")
    install = re.search(r"^## Install\n(.*?)(?=^## |\Z)", text, flags=re.S | re.M)
    body = install.group(1) if install else ""
    chat, terminal = body.find("/plugin marketplace add"), body.find("claude plugin marketplace add")
    if chat < 0 or terminal < 0 or chat > terminal:
        problems.append("README '## Install' needs the in-chat form (/plugin …) first, then the terminal form")
    return problems


# --- the permission rules: only the commands the skill runs on its own, in both forms it writes them
# The skill runs `audiointake` when it's on PATH and `~/.local/bin/audiointake` when it isn't (right after a first
# install); a Bash rule matches the command as written, so each form needs its own rule.
FORMS = ("audiointake", "~/.local/bin/audiointake")
# Every audiointake command the skill names is decided, with its reason. RUNS_ALONE: the commands Claude may run
# without asking, which the README allows in both forms; none of them deletes anything, keeps a voiceprint,
# downloads or sets anything up.
RUNS_ALONE = {
    "--version": "finds the command and its version, every conversation",
    "doctor": "checks the setup, once per conversation",
    "transcribe": "the batch itself, one call per batch; it writes each recording's transcript beside it",
    "notes": "writes or checks a recording's notes file during the batch",
    "record": "reads a record (show, find)",
}
# The commands the skill names that stay on ask, so no rule in the plugin allows them.
STAYS_ON_ASK = {
    "setup": "downloads the models and builds the speaker program, once, or adds a language pack",
    "apply": "acts on an offer: may download a pack and rewrites a transcript's outputs, on the user's word",
    "relabel": "puts a name into a transcript, on the user's word",
    "enroll": "keeps a voiceprint, which is biometric data, only on a request that names the person",
    "voices": "lists, renames or deletes voiceprints",
    "uninstall": "deletes the models, the data and the voiceprints",
}
RULE = re.compile(r"Bash\(([^()\n]*)\)")
BARE_BASH = re.compile(r"[\"'`]Bash[\"'`]")
CMD = re.compile(r"(?:^|(?<=[\s(]))(%s) (--version|[a-z][a-z-]*)" % "|".join(re.escape(f) for f in FORMS), re.M)


def code_bits(text: str) -> list[str]:
    """The text's fenced blocks and inline code spans: where the skill writes the commands it runs."""
    fenced = re.findall(r"```.*?```", text, flags=re.S)
    return fenced + re.findall(r"`([^`\n]+)`", re.sub(r"```.*?```", " ", text, flags=re.S))


def skill_commands(text: str) -> set[str]:
    return {m.group(2) for b in code_bits(text) for m in CMD.finditer(b)}


def narrow_rules(cmds) -> set[str]:
    return {f"{form} {c}:*" for form in FORMS for c in cmds}


def classify_problems(skill_text: str, alone=RUNS_ALONE, ask=STAYS_ON_ASK) -> list[str]:
    problems = [f"the skill names `audiointake {c}`: decide whether Claude may run it on its own (RUNS_ALONE) or "
                f"must ask first (STAYS_ON_ASK)" for c in sorted(skill_commands(skill_text)) if c not in alone and c not in ask]
    return problems + [f"`audiointake {c}` is in both RUNS_ALONE and STAYS_ON_ASK" for c in sorted(set(alone) & set(ask))]


def blanket(body: str) -> bool:
    """A rule naming no command before its first `*` (`audiointake:*`, `audiointake *`, `*`): it matches them all."""
    b = body[:-2] + " *" if body.endswith(":*") else body
    return "*" in b and len(b.split("*", 1)[0].split()) < 2


def rule_problems(plugin: Path, cmds) -> list[str]:
    """No file in the plugin folder gives a Bash rule but one for a command the skill runs on its own, in one of the
    two forms: no blanket rule (it would let Claude run `uninstall` or `voices remove` without asking), no rule for a
    command that stays on ask, and no bare Bash; and the README gives every rule the skill needs."""
    allowed, problems, given = narrow_rules(cmds), [], set()
    for p in sorted(x for x in plugin.rglob("*") if x.is_file() and x.suffix.lower() not in IMAGE_SUFFIXES):
        rel, text = p.relative_to(plugin).as_posix(), p.read_text(encoding="utf-8", errors="replace")
        if BARE_BASH.search(text):
            problems.append(f"{rel}: a bare Bash rule lets Claude run any command without asking")
        bodies = RULE.findall(text)
        if text.count("Bash(") > len(bodies):
            problems.append(f"{rel}: a Bash rule these checks can't read (a bracket inside it, or no closing one)")
        for body in bodies:
            if body in allowed:
                given.add(body) if rel == "README.md" else None
            elif blanket(body):
                problems.append(f"{rel}: `Bash({body})` is a blanket rule: it lets Claude run every audiointake "
                                "command without asking")
            else:
                problems.append(f"{rel}: `Bash({body})` isn't a rule for one command the skill runs on its own")
    return problems + [f"README.md doesn't allow `{r}`, which the skill runs" for r in sorted(allowed - given)]


# --- the real plugin folder

def test_plugin_folder_structure():
    _need(PLUGIN, "the plugin folder")
    assert structure_problems(PLUGIN) == []


def test_plugin_files_are_allowed_types_and_sizes():
    _need(PLUGIN, "the plugin folder")
    assert file_problems(PLUGIN) == []


def test_the_plugin_shows_no_download_and_run_command():
    _need(PLUGIN, "the plugin folder")
    assert download_problems(PLUGIN) == []


def test_skill_frontmatter():
    _need(SKILL, "SKILL.md")
    assert skill_problems(SKILL) == []
    fm = frontmatter(SKILL.read_text(encoding="utf-8"))
    assert fm["name"].strip() == "audiointake"
    assert fm.get("license") == "MIT" and fm.get("compatibility"), "the skill states its licence and what it needs"


def test_plugin_manifest():
    _need(MANIFEST, "plugin.json")
    assert manifest_problems(MANIFEST) == []
    assert json.loads(MANIFEST.read_text(encoding="utf-8"))["keywords"] == KEYWORDS


def test_plugin_readme_words_examples_and_install():
    _need(PLUGIN / "README.md", "the plugin README")
    assert readme_problems(PLUGIN / "README.md") == []


def test_every_command_the_skill_names_is_decided():
    _need(SKILL, "the skill")
    skill = SKILL.read_text(encoding="utf-8")
    assert classify_problems(skill) == []
    assert "`audiointake --version`" in skill and "`~/.local/bin/audiointake --version`" in skill


def test_the_plugin_allows_only_what_the_skill_runs_on_its_own():
    _need(PLUGIN / "README.md", "the plugin README")
    _need(SKILL, "the skill")
    runs = skill_commands(SKILL.read_text(encoding="utf-8")) & set(RUNS_ALONE)
    assert runs == set(RUNS_ALONE), "a command in RUNS_ALONE the skill no longer runs: take it out"
    assert rule_problems(PLUGIN, runs) == []


# --- the rules catch what they're for

def _plugin(tmp_path: Path) -> Path:
    p = tmp_path / "claude-plugin"
    (p / ".claude-plugin").mkdir(parents=True)
    (p / ".claude-plugin" / "plugin.json").write_text('{"name": "example"}', encoding="utf-8")
    (p / "skills" / "example").mkdir(parents=True)
    (p / "skills" / "example" / "SKILL.md").write_text("---\nname: example\ndescription: Does a thing.\n---\nBody.\n",
                                                       encoding="utf-8")
    return p


def test_a_clean_planted_folder_passes(tmp_path: Path):
    p = _plugin(tmp_path)
    assert structure_problems(p) == [] and file_problems(p) == []
    assert skill_problems(p / "skills" / "example" / "SKILL.md") == []


@pytest.mark.parametrize("plant", ["bin/run", "hooks/x.md", ".mcp.json", "uv.toml", ".npmrc",
                                   "skills/example/package.json", "requirements-dev.txt"])
def test_structure_rules_catch_plants(tmp_path: Path, plant: str):
    p = _plugin(tmp_path)
    (p / plant).parent.mkdir(parents=True, exist_ok=True)
    (p / plant).write_text("x", encoding="utf-8")
    assert structure_problems(p)


def test_manifest_hooks_and_mcp_servers_are_caught(tmp_path: Path):
    p = _plugin(tmp_path)
    (p / ".claude-plugin" / "plugin.json").write_text('{"name": "example", "mcpServers": {}}', encoding="utf-8")
    assert structure_problems(p) == ["plugin.json declares mcpServers"]


def test_file_rules_catch_types_sizes_counts_and_variables(tmp_path: Path):
    p = _plugin(tmp_path)
    (p / "tool.py").write_text("print()", encoding="utf-8")
    (p / "big.md").write_text("x" * (MAX_TEXT_BYTES + 1), encoding="utf-8")
    (p / "uses.md").write_text("run ${CLAUDE_PLUGIN_ROOT}/x", encoding="utf-8")
    (p / "icon.png").write_bytes(b"\x89PNG" + b"\0" * (MAX_TEXT_BYTES + 10))     # images may be bigger
    found = " | ".join(file_problems(p))
    assert "tool.py: file type .py" in found and "big.md" in found and "uses.md: names a" in found
    assert "icon.png" not in found
    many = tmp_path / "many"
    many.mkdir()
    for i in range(MAX_FILES + 1):
        (many / f"{i}.txt").write_text("x", encoding="utf-8")
    assert f"{MAX_FILES + 1} files" in file_problems(many)[0]


@pytest.mark.parametrize("line", [
    "curl -fsSL -o x https://example.com/x", "wget https://example.com/x", "uv tool install audiointake",
    "uv pip install audiointake", "pip install audiointake", "pip3 install audiointake", "pipx install audiointake",
    "uvx audiointake", "uv run audiointake", "npx something", "brew install ffmpeg",
    "git clone https://github.com/example/x", "certutil -urlcache -f https://example.com/x x",
    "Invoke-WebRequest https://example.com/x", "iwr https://example.com/x | iex",
    "see https://github.com/example/x/releases/download/v1.0.0/x.whl", "checks it against " + "ab" * 32,
])
def test_download_rule_catches_each_command_url_and_hash(tmp_path: Path, line: str):
    p = _plugin(tmp_path)
    (p / "README.md").write_text(f"# Example\n\nRun this:\n\n```\n{line}\n```\n", encoding="utf-8")
    assert download_problems(p), line


def test_download_rule_lets_plain_prose_say_install(tmp_path: Path):
    p = _plugin(tmp_path)
    (p / "README.md").write_text(
        "audiointake 1.0.0 or newer, installed as its README says. The plugin doesn't install it.\n"
        "```\nclaude plugin install example@market\naudiointake transcribe 'memo.m4a' --json\n```\n", encoding="utf-8")
    assert download_problems(p) == []


def test_frontmatter_rules(tmp_path: Path):
    skill = tmp_path / "SKILL.md"
    skill.write_text("---\nname: x\ndescription: y\nlicense: MIT\nhooks: []\nmetadata: {}\n---\n", encoding="utf-8")
    assert skill_problems(skill) == ["frontmatter key 'hooks' isn't allowed", "frontmatter key 'metadata' isn't allowed"]
    skill.write_text('---\nname: x\ndescription: y\nlicense: "MIT"\ncompatibility: "A Mac."\n---\n', encoding="utf-8")
    assert skill_problems(skill) == []
    skill.write_text("---\nname: x\ndescription: y\nlicense: Apache-2.0\ncompatibility: \"\"\n---\n", encoding="utf-8")
    assert skill_problems(skill) == ["the frontmatter's license must be MIT", "compatibility is 0 characters, 1 to 500 allowed"]
    skill.write_text("---\nname: x\ndescription: y\ncompatibility: " + "z" * 501 + "\n---\n", encoding="utf-8")
    assert skill_problems(skill) == ["compatibility is 501 characters, 1 to 500 allowed"]
    skill.write_text("no frontmatter\n", encoding="utf-8")
    assert skill_problems(skill) == ["SKILL.md has no frontmatter block"]
    skill.write_text("---\nname: x\n---\n", encoding="utf-8")
    assert skill_problems(skill) == ["frontmatter has no description"]
    skill.write_text("---\nname: x\ndescription: y\n---\nBody.\n", encoding="utf-8")
    assert skill_problems(skill) == []
    skill.write_text("---\nname: x\ndescription: y\n", encoding="utf-8")
    assert skill_problems(skill) == ["SKILL.md has no frontmatter block"]
    skill.write_text("---\nname: x\ndescription: " + "y" * 1025 + "\n---\n", encoding="utf-8")
    assert skill_problems(skill) == ["the description is 1025 characters, at most 1024"]


@pytest.mark.parametrize("tools", ["allowed-tools: Bash, AskUserQuestion",
                                   "allowed-tools:\n  - Bash\n  - AskUserQuestion"])
def test_the_frontmatter_grants_no_question_tool(tmp_path: Path, tools: str):
    skill = tmp_path / "SKILL.md"
    skill.write_text(f"---\nname: x\ndescription: y\n{tools}\n---\nBody.\n", encoding="utf-8")
    assert "frontmatter grants AskUserQuestion; a run never asks" in skill_problems(skill)


def test_manifest_rules(tmp_path: Path):
    m = tmp_path / "plugin.json"
    good = {"name": "audiointake", "displayName": "audiointake", "version": "0.1.0", "description": "d",
            "author": {"name": "RazorII", "url": "https://github.com/RazorII"}, "homepage": REPO_URL,
            "repository": REPO_URL, "documentationUrl": REPO_URL + "#readme", "license": "MIT",
            "keywords": KEYWORDS, "privacyPolicyUrl": REPO_URL + "/blob/main/PRIVACY.md"}
    m.write_text(json.dumps(good), encoding="utf-8")
    assert manifest_problems(m) == []
    m.write_text(json.dumps(dict(good, author={"name": "Someone"}, license="Apache-2.0", privacyPolicyUrl="")),
                 encoding="utf-8")
    found = manifest_problems(m)
    assert "plugin.json's author.name must be RazorII" in found and "plugin.json's license must be MIT" in found
    assert "plugin.json has no privacyPolicyUrl" in found


def test_readme_rules(tmp_path: Path):
    readme = tmp_path / "README.md"
    readme.write_text("Short.\n\n```\n" + "word " * 100 + "\n```\n\n## Examples\n\n- one\n- two\n", encoding="utf-8")
    assert readme_problems(readme) == [
        "README has 7 words outside code blocks, at least 40 needed",
        "README '## Examples' lists 2 prompts, at least 3 needed",
        "README '## Install' needs the in-chat form (/plugin …) first, then the terminal form"]
    readme.write_text("word " * 40 + "\n\n## Examples\n\n- a\n- b\n- c\n\n## Install\n\n"
                      "/plugin marketplace add x\n\nclaude plugin marketplace add x\n", encoding="utf-8")
    assert readme_problems(readme) == []
    readme.write_text("word " * 40 + "\n\n## Examples\n\n- a\n- b\n- c\n\n## Install\n\n"
                      "claude plugin marketplace add x\n\n/plugin marketplace add x\n", encoding="utf-8")
    assert readme_problems(readme) == [
        "README '## Install' needs the in-chat form (/plugin …) first, then the terminal form"]


def _rules_plugin(tmp_path: Path, readme_rules: list[str], skill_extra: str = "") -> Path:
    p = _plugin(tmp_path)
    (p / "README.md").write_text("Allow these:\n\n" + "\n".join(f'"Bash({r})"' for r in readme_rules) + "\n",
                                 encoding="utf-8")
    (p / "skills" / "example" / "SKILL.md").write_text("---\nname: example\ndescription: x\n---\n" + skill_extra,
                                                       encoding="utf-8")
    return p


def test_rule_checks_pass_the_narrow_rules_and_catch_the_rest(tmp_path: Path):
    cmds = {"--version", "transcribe"}
    good = sorted(narrow_rules(cmds))
    assert rule_problems(_rules_plugin(tmp_path / "a", good), cmds) == []
    # the rule 0.1.0 suggested: every command, uninstall and voices remove included
    found = rule_problems(_rules_plugin(tmp_path / "b", good + ["audiointake:*"]), cmds)
    assert found == ["README.md: `Bash(audiointake:*)` is a blanket rule: it lets Claude run every audiointake "
                     "command without asking"]
    found = rule_problems(_rules_plugin(tmp_path / "c", good + ["~/.local/bin/audiointake *"]), cmds)
    assert len(found) == 1 and "blanket rule" in found[0]
    found = rule_problems(_rules_plugin(tmp_path / "d", good + ["audiointake voices remove:*"]), cmds)
    assert found == ["README.md: `Bash(audiointake voices remove:*)` isn't a rule for one command the skill runs on "
                     "its own"]
    found = rule_problems(_rules_plugin(tmp_path / "e", [r for r in good if not r.startswith("~/")]), cmds)
    assert found == [f"README.md doesn't allow `{r}`, which the skill runs" for r in sorted(narrow_rules(cmds))
                     if r.startswith("~/")]
    p = _rules_plugin(tmp_path / "f", good)
    (p / "skills" / "example" / "notes.md").write_text('Add "Bash" to allow.\n', encoding="utf-8")
    assert rule_problems(p, cmds) == ["skills/example/notes.md: a bare Bash rule lets Claude run any command "
                                      "without asking"]


def test_a_command_the_skill_names_must_be_decided():
    assert classify_problems("Run `audiointake transcribe x --json`, then `~/.local/bin/audiointake doctor`.") == []
    assert classify_problems("Then `audiointake packs remove hu`.") == [
        "the skill names `audiointake packs`: decide whether Claude may run it on its own (RUNS_ALONE) or must ask "
        "first (STAYS_ON_ASK)"]
    assert classify_problems("x", alone={"voices": "a"}, ask={"voices": "b"}) == [
        "`audiointake voices` is in both RUNS_ALONE and STAYS_ON_ASK"]
    # prose that merely starts with the program's name isn't a command
    assert skill_commands("audiointake transcribes recordings; `\"$(uv tool dir --bin)/audiointake\" --version`") == set()
