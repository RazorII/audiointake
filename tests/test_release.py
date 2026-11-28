"""The command, the plugin and the skill carry one version, and a release can only go out whole.

Claude Code only hands out a new copy of a plugin when its version changes, and the skill upgrades the command
when it's older than the version the skill names. So all three move together on every release: plugin.json's
``version``, the skill's "audiointake X or newer" and its install line's wheel, and the README's install line, all
equal ``audiointake.__version__``. Every install is the wheel attached to this version's GitHub release, never a
source archive or a git URL. The skill and the plugin README pin that wheel by one SHA-256, and the skill checks the
download against it before uv installs it; the root README, which the wheel's metadata embeds, carries no hash.
Whether the pin is the wheel this commit builds is scripts/release.sh's gate (tools/pin_wheel.py --check), not a
unit test's. The skill installs uv from one pinned release with a pinned SHA-256 (a ``network`` test checks it
against the checksum uv publishes).

The rest checks the release machinery itself, never against GitHub:

* the workflows keep their purpose (test.yml's suite, offline and ci-ok jobs; install-smoke, by hand only,
  installs the release's wheel the way the skill does, checked against the skill's pin at that tag; resolve runs
  weekly, wheels only; mlx-probe by hand only);
* CODEOWNERS and the pull-request template;
* ``scripts/release.sh`` runs against a fake ``git``, ``gh``, ``scripts/models-local.sh``, ``tools/pin_wheel.py``
  and release scan in a temporary repo. Without a RELEASE_SCAN command it can find (unset, empty, more than one
  line, no command, not found) it runs nothing at all. It refuses to tag on every gate: a version that isn't
  X.Y.Z or isn't ``__version__``, a dirty tree, a checkout that isn't on main, an unset git identity, any author,
  committer or config name or email other than RazorII's noreply identity on the commits GitHub's main doesn't
  have yet (all commits when there is no main; a failure to ask GitHub stops instead of counting as "no main"), a
  main this checkout lacks, a skipped or failed repo-level test, a failed models gate, immutable releases off (a
  404 or ``enabled: false``), a gh failure reported as itself, a failed ``pin_wheel.py --check``, a wheel of
  another name, a skill or plugin README that pins anything but the built wheel, a failed release scan, a tag
  elsewhere or a lightweight one, and a tagger other than RazorII's noreply identity; after the tag, a failed
  push, a tag that didn't reach GitHub, more than one release for the tag, a draft that holds anything but the
  wheel at its pinned digest (left by an earlier run, or uploaded wrong), and a published release that isn't
  immutable or doesn't hold the wheel. The release goes out in GitHub's order for immutable releases (draft,
  upload, check the digest, publish, check again), and a rerun accepts its own annotated tag at HEAD and resumes
  from a draft without the wheel, a draft with it, or a published release;
* ``scripts/dev-install.sh`` makes the environment at ``$VIRTUAL_ENV`` (never inside the source folder) and
  installs editable with ``[test]``, or with ``--tool`` installs the tool the way a user gets it.

Files other units write skip while missing and fail under AUDIOINTAKE_RELEASE_STRICT=1, which release.sh sets.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path
from typing import Any

import pytest

from audiointake import __version__

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "claude-plugin"
SKILL = PLUGIN / "skills" / "audiointake" / "SKILL.md"
MANIFEST = PLUGIN / ".claude-plugin" / "plugin.json"
README = ROOT / "README.md"
WORKFLOWS = ROOT / ".github" / "workflows"
SCRIPTS = ROOT / "scripts"
SLUG = "RazorII/audiointake"
NOREPLY = "1577315+RazorII@users.noreply.github.com"
WHEEL_URL = re.compile(r"https://github\.com/RazorII/audiointake/releases/download/v(\d+\.\d+\.\d+)/"
                       r"audiointake-(\d+\.\d+\.\d+)-py3-none-any\.whl")
WHEEL_SHA = re.compile(r'echo "([0-9a-f]{64})  \$HOME/\.local/bin/(audiointake-\d+\.\d+\.\d+-py3-none-any\.whl)" '
                       r'\| shasum -a 256 -c -')
HEX64 = re.compile(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")
# A source archive (GitHub's /archive/ URLs, served from codeload) or a git install: neither is the checked wheel.
NOT_THE_WHEEL = re.compile(r"github\.com/[^/\s]+/[^/\s]+/archive/|codeload\.github\.com|git\+https?://|"
                           r"github\.com/RazorII/audiointake(?:\.git)?@")
UV_URL = re.compile(r"https://github\.com/astral-sh/uv/releases/download/(\d+\.\d+\.\d+)/uv-aarch64-apple-darwin\.tar\.gz")
SHA_LINE = re.compile(r'echo "([0-9a-f]{64})  \$HOME/\.local/bin/uv-aarch64-apple-darwin\.tar\.gz" \| shasum -a 256 -c -')


def _strict() -> bool:
    return os.environ.get("AUDIOINTAKE_RELEASE_STRICT") == "1"


def _need(path: Path) -> Path:
    if not path.exists():
        msg = f"{path.relative_to(ROOT)} isn't there yet"
        if _strict():
            pytest.fail(msg)
        pytest.skip(msg)
    return path


# --- one version everywhere

def test_plugin_version_matches_package():
    manifest = json.loads(_need(MANIFEST).read_text(encoding="utf-8"))
    assert manifest["version"] == __version__


def test_skill_names_the_current_version():
    skill = _need(SKILL).read_text(encoding="utf-8")
    named = (set(re.findall(r"audiointake (\d+\.\d+\.\d+) or newer", skill)) | set(re.findall(r"older than (\d+\.\d+\.\d+)", skill))
             | set(re.findall(r"Installing audiointake (\d+\.\d+\.\d+)", skill)))
    assert named == {__version__}, named


def _wheel() -> str:
    return f"audiointake-{__version__}-py3-none-any.whl"


def _wheel_url() -> str:
    return f"https://github.com/{SLUG}/releases/download/v{__version__}/{_wheel()}"


def _pins(text: str) -> set[str]:
    """The SHA-256s on the lines that name this version's wheel."""
    return {h for line in text.splitlines() if _wheel() in line for h in HEX64.findall(line)}


@pytest.mark.parametrize("doc", [SKILL, README, PLUGIN / "README.md"], ids=["SKILL", "README", "plugin-README"])
def test_every_install_line_is_this_releases_wheel(doc: Path):
    text = _need(doc).read_text(encoding="utf-8")
    assert set(WHEEL_URL.findall(text)) == {(__version__, __version__)}, f"{doc.name}: {WHEEL_URL.findall(text)}"
    assert "git+" not in text, f"{doc.name}: a git+ install needs git, which a Mac without the developer tools lacks"
    assert not NOT_THE_WHEEL.search(text), f"{doc.name}: an install from a source archive or the git way"
    for line in text.splitlines():
        if "uv tool install" in line:
            assert "--python 3.14" in line, f"{doc.name}: an install line without --python 3.14: {line.strip()}"


def test_the_skill_and_the_plugin_readme_pin_the_wheel_by_one_sha256_and_the_readme_by_none():
    skill, plugin, readme = (_need(p).read_text(encoding="utf-8") for p in (SKILL, PLUGIN / "README.md", README))
    pins = _pins(skill)
    assert len(pins) == 1 and _pins(plugin) == pins, (pins, _pins(plugin))
    assert {name for _sha, name in WHEEL_SHA.findall(skill)} == {_wheel()}
    assert {sha for sha, _name in WHEEL_SHA.findall(skill)} == pins
    # The wheel's metadata embeds the root README, so it can never hold the wheel's own hash.
    assert f"uv tool install --python 3.14 {_wheel_url()}" in readme
    assert not HEX64.search(readme), "the root README carries a SHA-256"


def test_the_skill_checks_the_wheel_before_uv_installs_it():
    skill = _need(SKILL).read_text(encoding="utf-8")
    (block,) = [b for b in re.findall(r"```\n(.*?)```", skill, flags=re.S) if _wheel() in b]
    local = f"~/.local/bin/{_wheel()}"                   # it keeps its wheel file name, which uv reads
    assert f"curl -fsSL -o {local} {_wheel_url()}" in block
    assert block.index("curl ") < block.index("shasum -a 256 -c -") < block.index("uv tool install"), block
    assert f"uv tool install --force --python 3.14 {local}" in block
    _ok, failed = block.split(" || ", 1)
    assert f"rm -f {local}" in failed and "false" in failed, "a bad download is deleted, and the command fails"
    assert "A wheel that doesn't match the fingerprint is deleted before anything is installed." in skill
    assert block.strip() in (PLUGIN / "README.md").read_text(encoding="utf-8"), "the plugin README shows the command"


def test_no_install_anywhere_is_a_source_archive_or_git():
    files = [README, PLUGIN / "README.md", SKILL, ROOT / "PRIVACY.md", ROOT / "CONTRIBUTING.md",
             *sorted((ROOT / "docs").glob("*.md")), *sorted((ROOT / "src").rglob("*.py")),
             *sorted(WORKFLOWS.glob("*.yml")), *sorted(SCRIPTS.glob("*.sh")), *sorted((ROOT / "tools").glob("*.py"))]
    hits = [f"{p.relative_to(ROOT)}: {m.group(0)}" for p in files if p.is_file()
            for m in NOT_THE_WHEEL.finditer(p.read_text(encoding="utf-8"))]
    assert hits == []


def _skill_uv() -> tuple[str, str]:
    skill = _need(SKILL).read_text(encoding="utf-8")
    versions, shas = set(UV_URL.findall(skill)), set(SHA_LINE.findall(skill))
    assert len(versions) == 1 and len(shas) == 1, (versions, shas)
    return versions.pop(), shas.pop()


def test_the_skill_installs_uv_from_one_pinned_release():
    version, sha = _skill_uv()
    skill = SKILL.read_text(encoding="utf-8")
    assert re.fullmatch(r"\d+\.\d+\.\d+", version) and re.fullmatch(r"[0-9a-f]{64}", sha)
    block = next(b for b in re.findall(r"```\n(.*?)```", skill, flags=re.S) if "astral-sh/uv" in b)
    # Check, then unpack: the fingerprint is checked before tar runs, and a bad download is deleted.
    assert block.index("shasum -a 256 -c -") < block.index("tar -xzf"), block
    assert "rm -f ~/.local/bin/uv-aarch64-apple-darwin.tar.gz" in block
    assert not re.search(r"\|\s*(?:sh|bash|zsh)\b", skill), "never pipe a download into a shell"


@pytest.mark.network
def test_the_skills_uv_checksum_is_the_one_uv_publishes():
    import urllib.request

    version, sha = _skill_uv()
    url = f"https://github.com/astral-sh/uv/releases/download/{version}/uv-aarch64-apple-darwin.tar.gz.sha256"
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            published = r.read().decode("ascii").split()[0]
    except OSError as exc:                                  # URLError, a timeout, no route: no network here
        if _strict():
            pytest.fail(f"couldn't read uv's published checksum ({exc}); a release needs this check")
        pytest.skip(f"no network to read uv's published checksum ({exc})")
    assert published == sha


# --- the workflows keep their purpose

yaml = pytest.importorskip("yaml")


def _wf(name: str) -> dict[str, Any]:
    data = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    data["on"] = data.pop(True, data.get("on"))           # YAML 1.1 reads the key `on` as true
    return data


def _runs(job: dict[str, Any]) -> str:
    return "\n".join(str(s.get("run", "")) for s in job.get("steps", []))


def test_the_test_workflow_has_suite_offline_and_ci_ok():
    wf = _wf("test.yml")
    assert set(wf["jobs"]) == {"suite", "offline", "ci-ok"}
    assert set(wf["on"]) == {"push", "pull_request", "workflow_dispatch"}
    matrix = wf["jobs"]["suite"]["strategy"]["matrix"]["include"]
    assert {(r["os"], r["python"]) for r in matrix} == {("macos-15", "3.12"), ("macos-latest", "3.14")}
    for name in ("suite", "offline"):
        runs = _runs(wf["jobs"][name])
        assert "scripts/dev-install.sh" in runs and "pytest" in runs, name
        assert runs.index("scripts/dev-install.sh") < runs.index("pytest"), name
    offline = _runs(wf["jobs"]["offline"])
    assert "sandbox-exec -p '(version 1)(allow default)(deny network*)'" in offline
    assert '-m "cli_subprocess and not network"' in offline
    assert wf["env"] == {"PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}


def test_ci_ok_sums_up_both_jobs_through_env():
    job = _wf("test.yml")["jobs"]["ci-ok"]
    assert job["if"] == "always()"
    assert job["needs"] == ["suite", "offline"]
    (step,) = job["steps"]
    assert step["env"] == {"SUITE": "${{ needs.suite.result }}", "OFFLINE": "${{ needs.offline.result }}"}
    assert '[ "$SUITE" = success ] && [ "$OFFLINE" = success ]' in step["run"]


def test_install_smoke_installs_the_release_wheel_the_skills_way_by_hand_only():
    wf = _wf("install-smoke.yml")
    assert list(wf["on"]) == ["workflow_dispatch"]
    assert wf["on"]["workflow_dispatch"]["inputs"]["tag"]["required"] is True
    (job,) = wf["jobs"].values()
    assert job["env"]["TAG"] == "${{ inputs.tag }}"
    steps = job["steps"]
    check = next(i for i, s in enumerate(steps) if '[[ "$TAG" =~ ^v[0-9]+\\.[0-9]+\\.[0-9]+$ ]]' in str(s.get("run", "")))
    (checkout,) = [i for i, s in enumerate(steps) if str(s.get("uses", "")).startswith("actions/checkout@")]
    assert check < checkout, "the tag is checked before anything uses it"
    # The tag is checked out only to read the skill's pin at that tag; nothing of the checkout is installed.
    assert steps[checkout]["with"] == {"ref": "${{ inputs.tag }}", "persist-credentials": False}
    runs = _runs(job)
    local = '~/.local/bin/"$wheel"'
    assert 'wheel="audiointake-${TAG#v}-py3-none-any.whl"' in runs
    assert 'open("claude-plugin/skills/audiointake/SKILL.md", encoding="utf-8")' in runs
    assert "if len(pins) != 1:" in runs, "the skill at the tag must pin exactly one SHA-256 for the wheel"
    curl = f'curl -fsSL -o {local} "https://github.com/RazorII/audiointake/releases/download/$TAG/$wheel"'
    shasum = 'echo "$pin  $HOME/.local/bin/$wheel" | shasum -a 256 -c -'
    install = f"uv tool install --force --python 3.14 {local}"
    assert curl in runs and shasum in runs and install in runs
    assert runs.index(curl) < runs.index(shasum) < runs.index(install), "the wheel is checked before uv installs it"
    assert runs.count("uv tool install") == 1
    assert not NOT_THE_WHEEL.search(runs), "install-smoke installs the wheel, not a source archive"
    assert "audiointake --version" in runs and "audiointake doctor --json" in runs
    assert '[ "$out" = "audiointake ${TAG#v}" ]' in runs, "the version must match exactly, not as a substring"
    assert '[ "$rc" = 3 ]' in runs and "not_set_up" in runs
    assert "dev-install.sh" not in runs, "install-smoke must install the release, not this checkout"
    assert set(job["strategy"]["matrix"]["os"]) == {"macos-15", "macos-latest"}


def test_resolve_runs_weekly_wheels_only_for_every_python():
    wf = _wf("resolve.yml")
    assert set(wf["on"]) == {"schedule", "workflow_dispatch"}
    (cron,) = [c["cron"] for c in wf["on"]["schedule"]]
    _minute, _hour, dom, month, dow = cron.split()
    assert dom == "*" and month == "*" and dow.isdigit()
    (job,) = wf["jobs"].values()
    assert job["strategy"]["matrix"]["python"] == ["3.12", "3.13", "3.14", "3.15"]
    runs = _runs(job)
    assert "uv pip compile" in runs and "--only-binary :all:" in runs and "--python-platform aarch64-apple-darwin" in runs


def test_mlx_probe_is_by_hand_and_pins_the_projects_mlx():
    wf = _wf("mlx-probe.yml")
    assert list(wf["on"]) == ["workflow_dispatch"]
    (job,) = wf["jobs"].values()
    runs = _runs(job)
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    mlx = next(d for d in deps if d.startswith("mlx=="))
    assert f'"{mlx}"' in runs
    for pkg in re.findall(r'"([A-Za-z0-9_.-]+[=<>!~][^"]*)"', runs):
        assert re.fullmatch(r"[A-Za-z0-9_.-]+==[0-9][0-9A-Za-z.]*", pkg), f"not an exact pin: {pkg}"
    assert "mx.ones(4).sum()" in runs and "model.predict" in runs


def test_codeowners_require_razorii():
    lines = [l.split() for l in (ROOT / ".github" / "CODEOWNERS").read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.startswith("#")]
    owners = {l[0]: l[1:] for l in lines}
    assert owners["*"] == ["@RazorII"]
    for path in ("/src/audiointake/setup/", "/src/audiointake/proc.py", "/.github/", "/scripts/", "/pyproject.toml"):
        assert owners.get(path) == ["@RazorII"], path


def test_pull_request_template():
    code = (ROOT / ".github" / "PULL_REQUEST_TEMPLATE" / "code.md").read_text(encoding="utf-8")
    for words in ("No audio in the repo", "tests/test_hygiene.py", "proc.py", "argv.py", "errors.py",
                  "Jane Doe", "network connection", "docs/add-a-platform.md"):
        assert words in code, words


# --- release.sh, read

def test_release_sh_is_gdocouts_core_with_the_design_gates():
    text = (SCRIPTS / "release.sh").read_text(encoding="utf-8")
    for line in ('[[ "$v" =~ ^(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)$ ]]',
                 'src/audiointake/__init__.py',
                 'publisher="RazorII"',
                 f'noreply="{NOREPLY}"',
                 'range=FETCH_HEAD..HEAD',
                 "git log --format='%an%n%cn' \"$range\"",
                 "git log --format='%ae%n%ce' \"$range\"",
                 'git config user.email',
                 'AUDIOINTAKE_RELEASE_STRICT=1',
                 'tests/test_release.py tests/test_docs.py tests/test_plugin_folder.py tests/test_workflows.py',
                 'scripts/models-local.sh',
                 'repos/$slug/immutable-releases',
                 'git tag -a "$tag" -m "audiointake $v"',
                 "%(taggername)|%(taggeremail)",
                 'git push --atomic origin HEAD "refs/tags/$tag"',
                 'git ls-remote --exit-code --tags origin "refs/tags/$tag"',
                 'gh release create "$tag" --repo "$slug" --verify-tag --draft',
                 '[ -z "$(git status --porcelain)" ]',
                 'git symbolic-ref --short -q HEAD',
                 'git ls-remote --exit-code --heads origin main',
                 'usage: RELEASE_SCAN=\'<command> [args...]\' scripts/release.sh X.Y.Z',
                 'read -ra scan <<< "$RELEASE_SCAN"',
                 '"$py" tools/pin_wheel.py --check --out "$work/dist"',
                 '"${scan[@]}" "$wheel"',
                 'repos/$slug/releases?per_page=100',
                 'gh release upload "$tag" "$wheel" --repo "$slug"',
                 'gh release edit "$tag" --repo "$slug" --draft=false'):
        assert line in text, line
    # Nothing is uploaded over an asset, and nothing goes out before the scan and the pin have passed.
    assert "--clobber" not in text
    assert (text.index("tools/pin_wheel.py --check") < text.index('"${scan[@]}" "$wheel"')
            < text.index('git tag -a "$tag"') < text.index("gh release create"))
    assert text.index("gh release upload") < text.index("--draft=false")
    low = text.lower()
    for word in ("pypi", "twine", "pdfintake"):
        assert word not in low, word


# --- release.sh against fakes

FAKE_GIT = r'''
import json, os, sys
state_path = os.environ["FAKE_STATE"]
state = json.load(open(state_path, encoding="utf-8"))
a = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a", encoding="utf-8") as log:
    log.write("git " + " ".join(a) + "\n")
def save():
    json.dump(state, open(state_path, "w", encoding="utf-8"))
FIELDS = {"%an": "an", "%cn": "cn", "%ae": "ae", "%ce": "ce"}
if a == ["rev-parse", "--show-toplevel"]:
    print(state["root"])
elif a == ["status", "--porcelain"]:
    sys.stdout.write(state["porcelain"])
elif a[:3] == ["ls-remote", "--exit-code", "--heads"]:
    if state["remote_main"] == "error":
        print("fatal: unable to access 'https://github.com/RazorII/audiointake.git/': Could not resolve host",
              file=sys.stderr)
        sys.exit(128)
    sys.exit(0 if state["remote_main"] else 2)
elif a == ["symbolic-ref", "--short", "-q", "HEAD"]:
    if state["branch"] is None:
        sys.exit(1)
    print(state["branch"])
elif a[:2] == ["ls-remote", "--exit-code"] and a[2] == "--tags":
    sys.exit(0 if a[-1].rsplit("/", 1)[1] in state["remote_tags"] else 2)
elif a[0] == "fetch":
    state["fetched"] = True
    save()
elif a[:2] == ["merge-base", "--is-ancestor"]:
    sys.exit(0 if state["fast_forward"] else 1)
elif a[0] == "log":
    fmt = a[1].split("=", 1)[1].split("%n")
    commits = state["commits"] if a[2] == "HEAD" else [c for c in state["commits"] if not c["pushed"]]
    assert a[2] in ("HEAD", "FETCH_HEAD..HEAD"), a
    print("\n".join(c[FIELDS[f]] for c in commits for f in fmt))
elif a == ["config", "user.name"]:
    if state["user"] is None:
        sys.exit(1)
    print(state["user"])
elif a == ["config", "user.email"]:
    if state["email"] is None:
        sys.exit(1)
    print(state["email"])
elif a[:2] == ["cat-file", "-t"]:
    tag = a[2].rsplit("/", 1)[1]
    if tag not in state["tags"]:
        sys.exit(128)
    print(state["tags"][tag]["type"])
elif a == ["rev-parse", "HEAD"]:
    print(state["head"])
elif a[0] == "rev-parse":
    tag = a[1].split("/")[-1].split("^")[0]
    if tag not in state["tags"]:
        sys.exit(128)
    print(state["tags"][tag]["commit"])
elif a[:2] == ["tag", "-a"]:
    tag = a[2]
    assert a[3] == "-m", a
    if tag in state["tags"]:
        print(f"fatal: tag '{tag}' already exists", file=sys.stderr)
        sys.exit(128)
    state["tags"][tag] = {"type": "tag", "commit": state["head"], "message": a[4],
                          "tagger": state.get("tagger_name") or state["user"],
                          "tagger_email": state.get("tagger_email") or state["email"]}
    save()
elif a[0] == "for-each-ref":
    tag = a[-1].rsplit("/", 1)[1]
    t = state["tags"][tag]
    if t["type"] == "tag":
        print(f"{t['tagger']}|<{t['tagger_email']}>")
    else:
        print("|")
elif a[:2] == ["push", "--atomic"]:
    if not state["push_ok"]:
        print("fake git: push refused", file=sys.stderr)
        sys.exit(1)
    if state["push_lands"]:
        state["remote_tags"].append(a[4].rsplit("/", 1)[1])
    save()
else:
    print("fake git: unexpected " + " ".join(a), file=sys.stderr)
    sys.exit(99)
'''

FAKE_GH = r'''
import hashlib, json, os, sys
state_path = os.environ["FAKE_STATE"]
state = json.load(open(state_path, encoding="utf-8"))
a = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a", encoding="utf-8") as log:
    log.write("gh " + " ".join(a) + "\n")
def save():
    json.dump(state, open(state_path, "w", encoding="utf-8"))
def fail(msg):
    print("fake gh: " + msg, file=sys.stderr)
    sys.exit(1)
def not_found():
    print(json.dumps({"message": "Not Found", "status": "404"}))
    print("gh: Not Found (HTTP 404)", file=sys.stderr)
    sys.exit(1)
def by_tag(tag):
    # gh finds a draft by the tag it will get, as well as a published release by its tag.
    found = [r for r in state["releases"] if r["tag_name"] == tag]
    if not found:
        fail("release not found")
    return found[0]
slug = "repos/RazorII/audiointake"
if a[0] == "api":
    path = a[1]
    if path == f"{slug}/immutable-releases":
        kind = state.get("gh_fails")
        if kind:
            print({"network": "error connecting to api.github.com", "auth": "gh: Bad credentials (HTTP 401)"}[kind],
                  file=sys.stderr)
            sys.exit(1)
        if state["immutable"] == "disabled":
            print(json.dumps({"enabled": False, "enforced_by_owner": False}))
        elif state["immutable"]:
            print(json.dumps({"enabled": True, "enforced_by_owner": False}))
        else:
            not_found()
    elif path == f"{slug}/releases?per_page=100":
        shown = state["releases"]
        # The listing can lag a create: a release this fake made is missing from the next `lag` looks.
        if state.get("lag", 0) > 0 and any(r.get("created_here") for r in shown):
            state["lag"] -= 1
            save()
            shown = [r for r in shown if not r.get("created_here")]
        print(json.dumps(shown))
    elif path.startswith(f"{slug}/releases/") and path.rsplit("/", 1)[1].isdigit():
        found = [r for r in state["releases"] if r["id"] == int(path.rsplit("/", 1)[1])]
        if not found:
            not_found()
        shown = json.loads(json.dumps(found[0]))
        if state.get("digest_pending", 0) > 0:          # GitHub hasn't worked out the digest yet
            state["digest_pending"] -= 1
            save()
            for asset in shown["assets"]:
                asset["digest"] = None
        print(json.dumps(shown))
    else:
        sys.exit(99)
elif a[:2] == ["release", "create"]:
    tag = a[2]
    assert "--verify-tag" in a and "--draft" in a and a[a.index("--repo") + 1] == "RazorII/audiointake", a
    assert a[a.index("--title") + 1] == "audiointake " + tag[1:], a
    if tag not in state["remote_tags"]:
        fail("tag not on the remote")
    state["releases"].append({"id": 41 + len(state["releases"]), "tag_name": tag, "draft": True,
                              "immutable": False, "assets": [], "created_here": True})
    save()
elif a[:2] == ["release", "upload"]:
    tag, file = a[2], a[3]
    assert a[4:] == ["--repo", "RazorII/audiointake"], a
    rel = by_tag(tag)
    if not rel["draft"]:
        fail("an immutable release takes no new assets")
    name = os.path.basename(file)
    if any(x["name"] == name for x in rel["assets"]):
        fail(f"asset under the same filename already exists: {name}")
    with open(file, "rb") as f:
        digest = state.get("upload_digest") or "sha256:" + hashlib.sha256(f.read()).hexdigest()
    rel["assets"].append({"name": name, "digest": digest, "state": "uploaded"})
    save()
elif a[:2] == ["release", "edit"]:
    assert a[3:] == ["--repo", "RazorII/audiointake", "--draft=false"], a
    rel = by_tag(a[2])
    rel["draft"] = False
    rel["immutable"] = state["publish_immutable"]
    save()
else:
    print("fake gh: unexpected " + " ".join(a), file=sys.stderr)
    sys.exit(99)
'''

# tools/pin_wheel.py --check --out DIR: "builds" a wheel into DIR. Whether the docs pin it is the helper's own
# check in release.sh, so this stub never looks at them; FAKE_PIN_RC plays a pin_wheel.py that refused.
STUB_PIN = r'''
import hashlib, os, sys
from pathlib import Path
a = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a", encoding="utf-8") as log:
    log.write("pin_wheel " + " ".join(a) + "\n")
assert a[:2] == ["--check", "--out"] and len(a) == 3, a
if os.environ.get("FAKE_PIN_RC", "0") != "0":
    print("pin_wheel: claude-plugin/README.md pins another wheel", file=sys.stderr)
    sys.exit(int(os.environ["FAKE_PIN_RC"]))
out = Path(a[2])
out.mkdir(parents=True, exist_ok=True)
name = os.environ.get("FAKE_WHEEL_NAME", "audiointake-0.2.0-py3-none-any.whl")
data = os.environ.get("FAKE_WHEEL_BYTES", "the audiointake 0.2.0 wheel").encode()
(out / name).write_bytes(data)
print(hashlib.sha256(data).hexdigest() + "  " + name)
'''

# The release scan logs its arguments and the SHA-256 of the file it was given last, the wheel.
STUB_SCAN = '''
for w; do :; done
echo "scan $* sha256=$(shasum -a 256 "$w" | cut -d' ' -f1)" >> "$FAKE_LOG"
exit "${FAKE_SCAN_RC:-0}"
'''

STUB_TEST = '''
import os
import pytest


def test_gate():
    with open(os.environ["FAKE_LOG"], "a", encoding="utf-8") as log:
        log.write("pytest {name} strict=" + os.environ.get("AUDIOINTAKE_RELEASE_STRICT", "") + "\\n")
    if os.environ.get("FAKE_SKIP") == "{name}":
        pytest.skip("planted skip")
    assert os.environ.get("FAKE_FAIL") != "{name}"
'''


def _tool(bin_dir: Path, name: str, code: str) -> None:
    script = bin_dir / f"{name}_fake.py"
    script.write_text(code, encoding="utf-8")
    wrapper = bin_dir / name
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
    wrapper.chmod(0o755)


def _shell(path: Path, body: str) -> None:
    path.write_text("#!/bin/sh\n" + textwrap.dedent(body), encoding="utf-8")
    path.chmod(0o755)


def _bash() -> str:
    # The release Mac's /bin/bash is 3.2: the scripts must run there.
    return "/bin/bash" if sys.platform == "darwin" and Path("/bin/bash").exists() else (shutil.which("bash") or "bash")


posix = pytest.mark.skipif(sys.platform == "win32", reason="the release scripts are bash; releases are cut on a Mac")


def _commit(name: str = "RazorII", email: str = NOREPLY, *, pushed: bool = False, **over: str) -> dict[str, Any]:
    c = {"an": name, "cn": name, "ae": email, "ce": email, "pushed": pushed}
    c.update(over)
    return c


WHEEL = "audiointake-0.2.0-py3-none-any.whl"
WHEEL_BYTES = b"the audiointake 0.2.0 wheel"
SHA = hashlib.sha256(WHEEL_BYTES).hexdigest()
OTHER = "0" * 64


def _pinned(sha: str = SHA, name: str = WHEEL) -> str:
    """A skill or plugin README whose install command pins ``name`` at ``sha``."""
    return (f"Install:\n\n```\ncurl -fsSL -o ~/.local/bin/{name} https://example.com/{name} && "
            f'echo "{sha}  $HOME/.local/bin/{name}" | shasum -a 256 -c - && uv tool install ~/.local/bin/{name}\n```\n')


class FakeRelease:
    """A temporary repo with release.sh, fake git, gh, pin_wheel.py and release scan, and a state file they share."""

    VERSION = "0.2.0"
    DOCS = {"skill": "claude-plugin/skills/audiointake/SKILL.md", "plugin README": "claude-plugin/README.md"}

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.root = tmp / "my répo"
        self.bin = tmp / "bin"
        self.log = tmp / "calls.log"
        self.state_path = tmp / "state.json"
        self.bin.mkdir()
        for d in ("src/audiointake", "scripts", "tests", "tools", "claude-plugin/skills/audiointake"):
            (self.root / d).mkdir(parents=True)
        (self.root / "src/audiointake/__init__.py").write_text(
            f'__version__ = "{self.VERSION}"          # the only version source; release.sh greps this exact line\n',
            encoding="utf-8")
        shutil.copy(SCRIPTS / "release.sh", self.root / "scripts/release.sh")
        _shell(self.root / "scripts/models-local.sh", 'echo "models-local" >> "$FAKE_LOG"\nexit "${FAKE_MODELS_RC:-0}"\n')
        for name in ("test_release", "test_docs", "test_plugin_folder", "test_workflows"):
            (self.root / "tests" / f"{name}.py").write_text(STUB_TEST.replace("{name}", name), encoding="utf-8")
        (self.root / "tools/pin_wheel.py").write_text(STUB_PIN, encoding="utf-8")
        for doc in self.DOCS.values():
            (self.root / doc).write_text(_pinned(), encoding="utf-8")
        _tool(self.bin, "git", FAKE_GIT)
        _tool(self.bin, "gh", FAKE_GH)
        _shell(self.bin / "scan", STUB_SCAN)
        self.state: dict[str, Any] = {
            "root": str(self.root), "porcelain": "", "user": "RazorII", "email": NOREPLY, "branch": "main",
            "commits": [_commit(pushed=True), _commit()], "remote_main": True, "fast_forward": True,
            "tags": {}, "head": "c0ffee", "remote_tags": [], "push_ok": True, "push_lands": True,
            "immutable": True, "releases": [], "publish_immutable": True,
        }

    def run(self, version: str | None = None, **env: str | None) -> subprocess.CompletedProcess[str]:
        """Run release.sh from the temporary folder. RELEASE_SCAN is the stub scan unless given; None unsets it."""
        self.state_path.write_text(json.dumps(self.state), encoding="utf-8")
        e = {k: v for k, v in os.environ.items()
             if k not in {"AUDIOINTAKE_RELEASE_STRICT", "VIRTUAL_ENV", "RELEASE_SCAN", "SOURCE_DATE_EPOCH"}}
        scan = env.pop("RELEASE_SCAN", f"{self.bin / 'scan'} --strict")
        if scan is not None:
            e["RELEASE_SCAN"] = scan
        e.update(PATH=f"{self.bin}{os.pathsep}{e['PATH']}", FAKE_STATE=str(self.state_path), FAKE_LOG=str(self.log),
                 PYTHON=sys.executable, PYTHONDONTWRITEBYTECODE="1", **env)
        proc = subprocess.run([_bash(), str(self.root / "scripts/release.sh"), version or self.VERSION],
                              cwd=self.tmp, env=e, capture_output=True, text=True, timeout=300)
        self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
        return proc

    def calls(self) -> list[str]:
        return self.log.read_text(encoding="utf-8").splitlines() if self.log.exists() else []

    def index_of(self, prefix: str, after: int = -1) -> int:
        return next(i for i, c in enumerate(self.calls()) if i > after and c.startswith(prefix))

    def ran(self, prefix: str) -> bool:
        return any(c.startswith(prefix) for c in self.calls())

    def tagged(self) -> bool:
        return any(c.startswith(("git tag", "git push")) for c in self.calls())

    def released(self) -> bool:
        return any(c.startswith("gh release create") for c in self.calls())

    def changed_a_release(self) -> bool:
        return any(c.startswith(("gh release create", "gh release upload", "gh release edit")) for c in self.calls())

    def tagged_and_pushed_before(self) -> None:
        """An earlier run made the tag at HEAD and pushed it."""
        self.state["tags"]["v0.2.0"] = {"type": "tag", "commit": "c0ffee", "tagger": "RazorII", "tagger_email": NOREPLY}
        self.state["remote_tags"] = ["v0.2.0"]

    def release(self) -> dict[str, Any]:
        (found,) = [r for r in self.state["releases"] if r["tag_name"] == "v0.2.0"]
        return found


@pytest.fixture
def rel(tmp_path: Path) -> FakeRelease:
    return FakeRelease(tmp_path)


LISTING = "gh api repos/RazorII/audiointake/releases?per_page=100"
BY_ID = "gh api repos/RazorII/audiointake/releases/41"


@posix
def test_release_happy_path(rel: FakeRelease):
    proc = rel.run()
    assert proc.returncode == 0, proc.stderr
    assert f"v0.2.0 is published as an immutable release, with {WHEEL} at sha256:{SHA}" in proc.stdout
    order = [rel.index_of(p) for p in ("pytest test_release strict=", "git status --porcelain",
                                       "git log --format=%an%n%cn FETCH_HEAD..HEAD",
                                       "pytest test_docs strict=1", "models-local",
                                       "gh api repos/RazorII/audiointake/immutable-releases",
                                       "pin_wheel --check --out ", "scan --strict ",
                                       "git tag -a v0.2.0 -m audiointake 0.2.0", "git for-each-ref",
                                       "git push --atomic origin HEAD refs/tags/v0.2.0",
                                       "git ls-remote --exit-code --tags origin refs/tags/v0.2.0",
                                       LISTING, "gh release create v0.2.0 --repo RazorII/audiointake --verify-tag --draft",
                                       "gh release upload v0.2.0 ", BY_ID,
                                       "gh release edit v0.2.0 --repo RazorII/audiointake --draft=false")]
    assert order == sorted(order), rel.calls()
    assert rel.calls()[-1] == BY_ID, "the published release is checked last"
    published = rel.release()
    assert published["draft"] is False and published["immutable"] is True
    assert [(x["name"], x["digest"]) for x in published["assets"]] == [(WHEEL, f"sha256:{SHA}")]
    assert rel.state["tags"]["v0.2.0"]["tagger_email"] == NOREPLY
    # The scan saw the very wheel that was uploaded, and the upload is that file under its wheel name.
    (scan,) = [c for c in rel.calls() if c.startswith("scan ")]
    (upload,) = [c for c in rel.calls() if c.startswith("gh release upload ")]
    wheel = upload.split()[4]
    assert scan == f"scan --strict {wheel} sha256={SHA}"
    assert Path(wheel).name == WHEEL and upload.endswith(" --repo RazorII/audiointake")


@posix
@pytest.mark.parametrize("scan, says", [
    (None, "RELEASE_SCAN is unset or empty."),
    ("", "RELEASE_SCAN is unset or empty."),
    ("   ", "RELEASE_SCAN holds no command."),
    ("scan --strict\nrm -rf /", "RELEASE_SCAN holds more than one line."),
    ("no-such-release-scan --strict", "RELEASE_SCAN's command isn't found: no-such-release-scan."),
    ("tools/scan", "RELEASE_SCAN's command isn't found: "),
], ids=["unset", "empty", "blank", "two-lines", "not-found", "relative-not-found"])
def test_without_a_release_scan_nothing_runs(rel: FakeRelease, scan: str | None, says: str):
    proc = rel.run(RELEASE_SCAN=scan)
    assert proc.returncode != 0 and says in proc.stderr, proc.stderr
    assert "refusing to release" in proc.stderr
    assert rel.calls() == [], "nothing may run before RELEASE_SCAN is checked"


@posix
def test_a_relative_release_scan_is_taken_from_where_the_script_starts(rel: FakeRelease):
    proc = rel.run(RELEASE_SCAN="bin/scan --strict")              # the script starts in rel.tmp, then cds
    assert proc.returncode == 0, proc.stderr
    assert rel.ran("scan --strict ")


@posix
def test_a_failed_release_scan_tags_nothing(rel: FakeRelease):
    proc = rel.run(FAKE_SCAN_RC="1")
    assert proc.returncode != 0 and "the release scan stopped the release" in proc.stderr, proc.stderr
    assert rel.ran("scan --strict ") and not rel.tagged() and not rel.changed_a_release()


@posix
def test_a_failed_pin_check_tags_nothing(rel: FakeRelease):
    proc = rel.run(FAKE_PIN_RC="1")
    assert proc.returncode != 0 and "pin_wheel: claude-plugin/README.md pins another wheel" in proc.stderr
    assert not rel.ran("scan ") and not rel.tagged()


@posix
@pytest.mark.parametrize("doc, text, says", [
    ("skill", _pinned(OTHER), f"pins {OTHER} for {WHEEL}; the built wheel is {SHA}"),
    ("plugin README", _pinned(OTHER), f"pins {OTHER} for {WHEEL}; the built wheel is {SHA}"),
    ("skill", _pinned() + _pinned(OTHER), f"pins {OTHER} for {WHEEL}, {SHA} for {WHEEL}; the built wheel"),
    ("skill", _pinned(SHA, "audiointake-0.1.9-py3-none-any.whl"),
     f"pins {SHA} for audiointake-0.1.9-py3-none-any.whl; the built wheel is {SHA} for {WHEEL}"),
    ("plugin README", "No install command here.\n", "pins nothing; the built wheel"),
], ids=["skill-other-sha", "plugin-readme-other-sha", "skill-two-shas", "skill-other-wheel", "plugin-readme-no-pin"])
def test_the_uploaded_wheel_is_hashed_again_against_both_pins(rel: FakeRelease, doc: str, text: str, says: str):
    # The stub pin_wheel.py passes whatever the docs say: this is release.sh's own check of the file it uploads.
    (rel.root / rel.DOCS[doc]).write_text(text, encoding="utf-8")
    proc = rel.run()
    assert proc.returncode != 0 and f"{rel.DOCS[doc]} {says}" in proc.stderr, proc.stderr
    assert "tools/pin_wheel.py --write" in proc.stderr
    assert not rel.ran("scan ") and not rel.tagged()


@posix
def test_a_wheel_of_another_name_tags_nothing(rel: FakeRelease):
    proc = rel.run(FAKE_WHEEL_NAME="audiointake-0.1.9-py3-none-any.whl")
    assert proc.returncode != 0 and "tools/pin_wheel.py built ['audiointake-0.1.9-py3-none-any.whl']" in proc.stderr
    assert not rel.tagged()


@posix
def test_gate_1_runs_every_repo_level_test_strictly(rel: FakeRelease):
    assert rel.run().returncode == 0
    strict = [c for c in rel.calls() if c.startswith("pytest ") and c.endswith("strict=1")]
    assert sorted(c.split()[1] for c in strict) == ["test_docs", "test_plugin_folder", "test_release", "test_workflows"]


@posix
@pytest.mark.parametrize("case, says", [
    ("not-a-version", "not a version"),
    ("version", "is not at 0.3.0"),
    ("dirty", "commit everything first"),
])
def test_the_basic_gates(rel: FakeRelease, case: str, says: str):
    if case == "dirty":
        rel.state["porcelain"] = " M README.md\n"
    proc = rel.run({"not-a-version": "v0.2", "version": "0.3.0"}.get(case))
    assert proc.returncode != 0 and says in proc.stderr, proc.stderr
    assert not rel.tagged() and not rel.released()


@posix
@pytest.mark.parametrize("who, says", [
    ({"an": "Someone Else"}, "must be by RazorII"),
    ({"cn": "Someone Else"}, "must be by RazorII"),
    ({"ae": "someone@example.com"}, f"must carry {NOREPLY}"),
    ({"ce": "someone@example.com"}, f"must carry {NOREPLY}"),
])
def test_an_unpushed_commit_by_anyone_else_stops_the_release(rel: FakeRelease, who: dict[str, str], says: str):
    rel.state["commits"].append(_commit(**who))
    proc = rel.run()
    assert proc.returncode != 0 and says in proc.stderr, proc.stderr
    assert not rel.tagged() and not any(c.startswith("models-local") for c in rel.calls())


@posix
@pytest.mark.parametrize("key, value, says", [("user", "Someone Else", "must be by RazorII"),
                                              ("email", "someone@example.com", f"must carry {NOREPLY}")])
def test_the_identity_the_tag_would_carry_is_checked_first(rel: FakeRelease, key: str, value: str, says: str):
    rel.state[key] = value
    proc = rel.run()
    assert proc.returncode != 0 and says in proc.stderr, proc.stderr
    assert not rel.tagged()


@posix
def test_a_merged_contribution_on_main_keeps_its_own_names(rel: FakeRelease):
    rel.state["commits"].insert(0, _commit("Contributor", "contributor@example.com", pushed=True))
    proc = rel.run()
    assert proc.returncode == 0, proc.stderr
    assert "git fetch --quiet origin main" in rel.calls()


@posix
def test_without_a_main_on_github_every_commit_is_checked(rel: FakeRelease):
    rel.state["remote_main"] = False
    rel.state["commits"].insert(0, _commit("Contributor", "contributor@example.com", pushed=True))
    proc = rel.run()
    assert proc.returncode != 0 and "must be by RazorII" in proc.stderr
    assert "git log --format=%an%n%cn HEAD" in rel.calls()
    assert not any(c.startswith("git fetch") for c in rel.calls())


@posix
def test_a_failure_to_ask_github_for_main_stops_instead_of_counting_as_no_main(rel: FakeRelease):
    rel.state["remote_main"] = "error"
    rel.state["commits"].insert(0, _commit("Contributor", "contributor@example.com", pushed=True))
    proc = rel.run()
    assert proc.returncode != 0 and "couldn't ask GitHub for its main branch (git ls-remote exit 128)" in proc.stderr
    assert "Could not resolve host" in proc.stderr and "must be by RazorII" not in proc.stderr
    assert not any(c.startswith("git log") for c in rel.calls()) and not rel.tagged()


@posix
@pytest.mark.parametrize("unset", ["user", "email"])
def test_an_unset_git_identity_says_so(rel: FakeRelease, unset: str):
    rel.state[unset] = None
    proc = rel.run()
    assert proc.returncode != 0 and "git config user.name and user.email must be set" in proc.stderr, proc.stderr
    assert not rel.tagged()


@posix
@pytest.mark.parametrize("branch, says", [("feature", "this checkout is on feature"),
                                          (None, "this checkout is on a detached HEAD")])
def test_a_release_is_cut_from_main_only(rel: FakeRelease, branch: str | None, says: str):
    rel.state["branch"] = branch
    proc = rel.run()
    assert proc.returncode != 0 and says in proc.stderr, proc.stderr
    assert not rel.tagged() and not any(c.startswith("models-local") for c in rel.calls())


@posix
def test_a_main_this_checkout_lacks_stops_the_release(rel: FakeRelease):
    rel.state["fast_forward"] = False
    proc = rel.run()
    assert proc.returncode != 0 and "git pull --ff-only origin main first" in proc.stderr
    assert not rel.tagged()


@posix
@pytest.mark.parametrize("plant", ["FAKE_SKIP", "FAKE_FAIL"])
@pytest.mark.parametrize("test", ["test_docs", "test_plugin_folder", "test_workflows"])
def test_gate_1_refuses_a_skipped_or_failed_repo_test(rel: FakeRelease, plant: str, test: str):
    proc = rel.run(**{plant: test})
    assert proc.returncode != 0 and "the repo-level tests must all run and pass" in proc.stderr, proc.stderr
    assert not rel.tagged() and not any(c.startswith("models-local") for c in rel.calls())


@posix
def test_gate_2_refuses_a_failed_models_run(rel: FakeRelease):
    proc = rel.run(FAKE_MODELS_RC="1")
    assert proc.returncode != 0
    assert "models-local" in rel.calls() and not rel.tagged()
    assert not any(c.startswith("gh ") for c in rel.calls())


@posix
def test_gate_2_refuses_without_the_models_script(rel: FakeRelease):
    (rel.root / "scripts/models-local.sh").unlink()
    proc = rel.run()
    assert proc.returncode != 0 and "scripts/models-local.sh is missing" in proc.stderr
    assert not rel.tagged()


@posix
@pytest.mark.parametrize("answer", ["404", "disabled"])
def test_gate_3_refuses_while_immutable_releases_are_off(rel: FakeRelease, answer: str):
    rel.state["immutable"] = False if answer == "404" else "disabled"
    proc = rel.run()
    assert proc.returncode != 0 and "immutable releases are off" in proc.stderr, proc.stderr
    assert not rel.tagged() and not rel.released()


@posix
@pytest.mark.parametrize("kind, said", [("network", "error connecting to api.github.com"),
                                        ("auth", "Bad credentials (HTTP 401)")])
def test_a_failed_settings_read_says_so_instead_of_calling_it_off(rel: FakeRelease, kind: str, said: str):
    rel.state["gh_fails"] = kind
    proc = rel.run()
    assert proc.returncode != 0 and not rel.tagged()
    assert "couldn't read the immutable-releases setting for RazorII/audiointake: " in proc.stderr
    assert said in proc.stderr and "immutable releases are off" not in proc.stderr


@posix
@pytest.mark.parametrize("tagger", [{"tagger_email": "someone@example.com"}, {"tagger_name": "Someone Else"}])
def test_a_tag_by_anyone_else_is_never_pushed(rel: FakeRelease, tagger: dict[str, str]):
    # git takes the tagger from GIT_COMMITTER_NAME/EMAIL when set, which the config check can't see.
    rel.state.update(tagger)
    proc = rel.run()
    assert proc.returncode != 0 and f"must be by RazorII <{NOREPLY}>" in proc.stderr, proc.stderr
    assert "git tag -a v0.2.0 -m audiointake 0.2.0" in rel.calls()
    assert not any(c.startswith("git push") for c in rel.calls()) and not rel.released()


@posix
def test_a_rerun_accepts_its_own_annotated_tag_at_head(rel: FakeRelease):
    rel.state["tags"]["v0.2.0"] = {"type": "tag", "commit": "c0ffee", "tagger": "RazorII", "tagger_email": NOREPLY}
    proc = rel.run()
    assert proc.returncode == 0, proc.stderr
    assert not any(c.startswith("git tag") for c in rel.calls())
    assert "git push --atomic origin HEAD refs/tags/v0.2.0" in rel.calls()


@posix
def test_a_rerun_refuses_its_tag_at_head_by_anyone_else(rel: FakeRelease):
    rel.state["tags"]["v0.2.0"] = {"type": "tag", "commit": "c0ffee", "tagger": "RazorII",
                                   "tagger_email": "someone@example.com"}
    proc = rel.run()
    assert proc.returncode != 0 and "it is by RazorII <someone@example.com>" in proc.stderr
    assert not any(c.startswith("git push") for c in rel.calls())


@posix
@pytest.mark.parametrize("tag", [{"type": "tag", "commit": "0ld"}, {"type": "commit", "commit": "c0ffee"}],
                         ids=["elsewhere", "lightweight"])
def test_a_tag_elsewhere_or_a_lightweight_one_is_never_replaced(rel: FakeRelease, tag: dict[str, str]):
    rel.state["tags"]["v0.2.0"] = dict(tag, tagger="RazorII", tagger_email=NOREPLY)
    proc = rel.run()
    assert proc.returncode != 0 and "is never replaced" in proc.stderr
    assert not any(c.startswith(("git tag", "git push")) for c in rel.calls())


@posix
def test_a_failed_push_publishes_nothing(rel: FakeRelease):
    rel.state["push_ok"] = False
    proc = rel.run()
    assert proc.returncode != 0 and not rel.released()


@posix
def test_a_tag_that_did_not_reach_github_publishes_nothing(rel: FakeRelease):
    rel.state["push_lands"] = False
    proc = rel.run()
    assert proc.returncode != 0 and "v0.2.0 did not reach GitHub" in proc.stderr
    assert not rel.released()


@posix
def test_the_release_listing_lag_is_waited_out(rel: FakeRelease):
    rel.state["lag"] = 1
    proc = rel.run()
    assert proc.returncode == 0, proc.stderr
    assert [c for c in rel.calls() if c.startswith("gh api repos/RazorII/audiointake/releases")] == [
        LISTING, LISTING, LISTING, BY_ID, BY_ID], rel.calls()   # before the create, lagging, found; draft, published


@posix
def test_a_digest_github_has_not_worked_out_yet_is_waited_for(rel: FakeRelease):
    rel.state["digest_pending"] = 1
    proc = rel.run()
    assert proc.returncode == 0, proc.stderr
    edit = rel.index_of("gh release edit")
    assert [c for c in rel.calls()[:edit] if c == BY_ID] == [BY_ID, BY_ID], "pending once, then the digest"


@posix
def test_a_release_github_did_not_make_immutable_is_reported(rel: FakeRelease):
    rel.state["publish_immutable"] = False
    proc = rel.run()
    assert proc.returncode != 0 and "the v0.2.0 release: it isn't immutable" in proc.stderr, proc.stderr
    assert "fix it with the next patch version" in proc.stderr


def _draft(*assets: tuple[str, str | None]) -> dict[str, Any]:
    return {"id": 41, "tag_name": "v0.2.0", "draft": True, "immutable": False,
            "assets": [{"name": n, "digest": d, "state": "uploaded"} for n, d in assets]}


@posix
def test_a_rerun_after_a_published_release_only_checks_it(rel: FakeRelease):
    rel.tagged_and_pushed_before()
    rel.state["releases"] = [dict(_draft((WHEEL, f"sha256:{SHA}")), draft=False, immutable=True)]
    proc = rel.run()
    assert proc.returncode == 0, proc.stderr
    assert not rel.ran("git tag") and not rel.changed_a_release()
    assert rel.calls()[-2:] == [LISTING, BY_ID]


@posix
def test_a_published_release_without_the_wheel_is_reported_never_changed(rel: FakeRelease):
    rel.tagged_and_pushed_before()
    rel.state["releases"] = [dict(_draft(), draft=False, immutable=True)]
    proc = rel.run()
    assert proc.returncode != 0 and f"the v0.2.0 release: {WHEEL} isn't attached" in proc.stderr, proc.stderr
    assert "A published release never changes: fix it with the next patch version" in proc.stderr
    assert not rel.changed_a_release()


@posix
def test_a_rerun_uploads_the_wheel_to_a_draft_without_it(rel: FakeRelease):
    rel.tagged_and_pushed_before()
    rel.state["releases"] = [_draft()]
    proc = rel.run()
    assert proc.returncode == 0, proc.stderr
    assert not rel.released() and rel.ran("gh release upload v0.2.0 ") and rel.ran("gh release edit v0.2.0 ")
    assert [(x["name"], x["digest"]) for x in rel.release()["assets"]] == [(WHEEL, f"sha256:{SHA}")]
    assert rel.release()["draft"] is False


@posix
def test_a_rerun_publishes_a_draft_that_holds_the_wheel(rel: FakeRelease):
    rel.tagged_and_pushed_before()
    rel.state["releases"] = [_draft((WHEEL, f"sha256:{SHA}"))]
    proc = rel.run()
    assert proc.returncode == 0, proc.stderr
    assert not rel.released() and not rel.ran("gh release upload")
    assert rel.index_of(BY_ID) < rel.index_of("gh release edit v0.2.0 ") < rel.index_of(BY_ID, rel.index_of("gh release edit"))
    assert rel.release()["draft"] is False and rel.release()["immutable"] is True


@posix
@pytest.mark.parametrize("assets, says", [
    ([(WHEEL, f"sha256:{OTHER}")], f"{WHEEL} has digest sha256:{OTHER}, the skill pins sha256:{SHA}"),
    ([(WHEEL, f"sha256:{SHA}"), ("notes.txt", "sha256:" + "1" * 64)],
     f"notes.txt is attached, and only {WHEEL} belongs there"),
    ([("audiointake-0.2.0.tar.gz", "sha256:" + "1" * 64)], f"{WHEEL} isn't attached"),
], ids=["wrong-digest", "extra-asset", "other-asset"])
def test_a_draft_holding_anything_else_stops_until_it_is_deleted_on_github(rel: FakeRelease, assets, says: str):
    rel.tagged_and_pushed_before()
    rel.state["releases"] = [_draft(*assets)]
    proc = rel.run()
    assert proc.returncode != 0 and says in proc.stderr, proc.stderr
    assert "A draft can still change: delete those assets on GitHub, then run this again" in proc.stderr
    assert not rel.changed_a_release()


@posix
def test_an_upload_github_stored_at_another_digest_is_never_published(rel: FakeRelease):
    rel.state["upload_digest"] = f"sha256:{OTHER}"
    proc = rel.run()
    assert proc.returncode != 0 and f"the v0.2.0 draft: {WHEEL} has digest sha256:{OTHER}" in proc.stderr, proc.stderr
    assert "delete those assets on GitHub, then run this again" in proc.stderr
    assert rel.ran("gh release upload") and not rel.ran("gh release edit")
    assert rel.release()["draft"] is True


@posix
def test_more_than_one_release_for_the_tag_stops_the_release(rel: FakeRelease):
    rel.tagged_and_pushed_before()
    rel.state["releases"] = [_draft(), dict(_draft(), id=42)]
    proc = rel.run()
    assert proc.returncode != 0 and "GitHub has 2 releases for v0.2.0: delete the extra drafts" in proc.stderr
    assert not rel.changed_a_release()


# --- dev-install.sh against a fake uv

FAKE_UV = r'''
import os, sys
from pathlib import Path
a = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a", encoding="utf-8") as log:
    log.write("uv " + " ".join(a) + "\n")
if a[0] == "venv":
    py = Path(a[-1]) / "bin" / "python"
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text("#!/bin/sh\n", encoding="utf-8")
    py.chmod(0o755)
elif a[:3] == ["tool", "dir", "--bin"]:
    print(os.environ["FAKE_TOOL_BIN"])
elif a[0] in ("pip", "tool"):
    pass
else:
    sys.exit(99)
'''


class FakeInstall:
    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.root = tmp / "my répo"
        self.bin = tmp / "bin"
        self.log = tmp / "calls.log"
        self.bin.mkdir()
        (self.root / "scripts").mkdir(parents=True)
        shutil.copy(SCRIPTS / "dev-install.sh", self.root / "scripts/dev-install.sh")
        _tool(self.bin, "uv", FAKE_UV)
        self.github_path = tmp / "github_path"

    def run(self, *args: str, cwd: Path | None = None, **env: str) -> subprocess.CompletedProcess[str]:
        e = {k: v for k, v in os.environ.items() if k not in {"VIRTUAL_ENV", "UV", "GITHUB_PATH"}}
        e.update(PATH=f"{self.bin}{os.pathsep}{e['PATH']}", FAKE_LOG=str(self.log),
                 FAKE_TOOL_BIN=str(self.tmp / "toolbin"), PYTHONDONTWRITEBYTECODE="1", **env)
        return subprocess.run([_bash(), str(self.root / "scripts/dev-install.sh"), *args], cwd=cwd or self.tmp,
                              env=e, capture_output=True, text=True, timeout=120)

    def calls(self) -> list[str]:
        return self.log.read_text(encoding="utf-8").splitlines() if self.log.exists() else []


@pytest.fixture
def inst(tmp_path: Path) -> FakeInstall:
    return FakeInstall(tmp_path)


@posix
def test_dev_install_makes_the_environment_and_installs_editable_with_test(inst: FakeInstall):
    venv = inst.tmp / "dev env"
    proc = inst.run(VIRTUAL_ENV=str(venv), GITHUB_PATH=str(inst.github_path))
    assert proc.returncode == 0, proc.stderr
    assert inst.calls() == [f"uv venv --python 3.14 {venv}", f"uv pip install --python {venv}/bin/python -e .[test]"]
    assert inst.github_path.read_text(encoding="utf-8").strip() == f"{venv}/bin"


@posix
def test_dev_install_reuses_an_environment_and_takes_python_and_extras(inst: FakeInstall):
    venv = inst.tmp / "env"
    assert inst.run("--python", "3.12", VIRTUAL_ENV=str(venv)).returncode == 0
    assert inst.calls()[0] == f"uv venv --python 3.12 {venv}"
    inst.log.unlink()
    assert inst.run("--extras", "test,bench", VIRTUAL_ENV=str(venv)).returncode == 0
    assert inst.calls() == [f"uv pip install --python {venv}/bin/python -e .[test,bench]"]
    inst.log.unlink()
    assert inst.run("--extras", "", VIRTUAL_ENV=str(venv)).returncode == 0
    assert inst.calls() == [f"uv pip install --python {venv}/bin/python -e ."]


@posix
def test_dev_install_resolves_a_relative_environment_from_where_it_was_started(inst: FakeInstall):
    (inst.tmp / "work").mkdir()
    proc = inst.run(cwd=inst.tmp / "work", VIRTUAL_ENV="envs/dev")
    assert proc.returncode == 0, proc.stderr
    assert inst.calls()[0] == f"uv venv --python 3.14 {inst.tmp / 'work' / 'envs/dev'}"


@posix
def test_dev_install_needs_an_environment_outside_the_source_folder(inst: FakeInstall):
    proc = inst.run()
    assert proc.returncode == 2 and "set VIRTUAL_ENV" in proc.stderr
    proc = inst.run(VIRTUAL_ENV=str(inst.root / ".venv"))
    assert proc.returncode == 2 and "inside the source folder" in proc.stderr
    assert inst.calls() == []


@posix
def test_dev_install_tool_mode_is_the_users_install(inst: FakeInstall):
    proc = inst.run("--tool", GITHUB_PATH=str(inst.github_path))
    assert proc.returncode == 0, proc.stderr
    assert inst.calls() == ["uv tool install --force --python 3.14 .", "uv tool dir --bin"]
    assert inst.github_path.read_text(encoding="utf-8").strip() == str(inst.tmp / "toolbin")


@posix
def test_dev_install_needs_uv_and_known_arguments(inst: FakeInstall):
    proc = inst.run(UV="no-such-uv-command", VIRTUAL_ENV=str(inst.tmp / "env"))
    assert proc.returncode == 3 and "needs uv" in proc.stderr
    proc = inst.run("--frobnicate")
    assert proc.returncode == 2 and "unknown argument --frobnicate" in proc.stderr
