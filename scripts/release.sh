#!/usr/bin/env bash
# Tag an audiointake release, push it, publish it as an immutable GitHub release with its wheel, and prove it.
#
# audiointake is installed from the wheel attached to this version's GitHub release: the release
# attaches the wheel built from the tagged commit, and the release page lists its SHA-256. So a
# release ships exactly one asset, audiointake-X.Y.Z-py3-none-any.whl: a release without it, or with
# any other file under that name, breaks every new install. The build backend is pinned exactly, so
# one commit builds the same wheel byte for byte, and immutable releases lock the wheel once it's
# published. `git push --follow-tags` skips lightweight tags, so a tag can stay local without anyone
# noticing.
#
# Before anything is tagged this script refuses unless:
#   - RELEASE_SCAN names a command that is found (below); it is checked before anything else runs;
#   - the version is X.Y.Z and src/audiointake/__init__.py's __version__ line says it;
#   - tests/test_release.py passes, the tree is clean, and this checkout is on main;
#   - every commit that isn't on GitHub's main yet, and the name and email git will put on the tag,
#     are RazorII's, with RazorII's GitHub noreply address as both author and committer email. What
#     GitHub's main already has stays as it is: a contributor's merged pull request keeps its own
#     names, under the merge commit GitHub wrote. This checkout must contain GitHub's main;
#   - docs/benchmarks/history.json has an entry for this version (a run, or no_run with the reason),
#     and the chart and the table in docs/benchmarks.md are drawn from it as it stands;
#   - Gate 1: the repo-level tests pass in strict mode with nothing skipped (a missing document or a
#     left-over TBD marker fails instead of skipping);
#   - Gate 2: scripts/models-local.sh passes on this Mac: the real models end to end, nothing
#     skipped, including the run with the network denied;
#   - Gate 3: GitHub's immutable releases are on for the repo, so a published release, its tag and
#     its wheel can never change;
#   - Gate 4: the wheel builds from HEAD (tools/build_wheel.py, which builds it from a clean export
#     of HEAD) under this version's name; that build, the very file this script uploads, is the
#     wheel the release attaches, at the SHA-256 the release page lists;
#   - Gate 5: the release scan (RELEASE_SCAN) finds nothing in that wheel.
# Then it makes the annotated tag (a rerun accepts this release's own annotated tag at HEAD), checks
# the tagger like the commits, pushes the branch and the tag in one --atomic push, and checks the
# tag is on GitHub. Then, in GitHub's documented order for immutable releases: it creates the
# release as a draft, uploads the wheel, checks that the draft holds exactly that one asset at the
# digest of the wheel it built, publishes it, and checks that the published release is immutable
# with the same digest. A rerun resumes: a draft without the wheel gets it, a draft with the wheel at
# that digest is published, and a published release is only checked. A draft holding anything else
# stops the release until that asset is deleted on GitHub. A published release is never edited to
# change what it ships: a mistake is fixed by the next patch version.
#
# usage: RELEASE_SCAN='<command> [args...]' scripts/release.sh X.Y.Z
# Environment: PYTHON (default python3) has audiointake[test] installed; uv is on PATH (or UV names
# it) for tools/build_wheel.py's build. RELEASE_SCAN is required: the maintainer's release scan, a
# command (split on whitespace, never globbed; one line) that is run with the built wheel as its
# last argument (a relative command path is taken from where you start the script). A non-zero exit
# stops the release before anything is tagged. Without RELEASE_SCAN, or when its command isn't
# found, the script refuses to run at all.
set -euo pipefail
v="${1:?usage: RELEASE_SCAN='<command> [args...]' scripts/release.sh X.Y.Z}"
[[ "$v" =~ ^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$ ]] || { echo "not a version: $v" >&2; exit 1; }
no_scan="RELEASE_SCAN must hold the release scan command, which gets the built wheel as its argument; refusing to release"
[ -n "${RELEASE_SCAN:-}" ] || { echo "RELEASE_SCAN is unset or empty. $no_scan" >&2; exit 1; }
case "$RELEASE_SCAN" in *$'\n'*) echo "RELEASE_SCAN holds more than one line. $no_scan" >&2; exit 1 ;; esac
read -ra scan <<< "$RELEASE_SCAN"
[ ${#scan[@]} -gt 0 ] || { echo "RELEASE_SCAN holds no command. $no_scan" >&2; exit 1; }
case "${scan[0]}" in /*) ;; */*) scan[0]="$PWD/${scan[0]}" ;; esac   # the script cds to the repo top below
command -v -- "${scan[0]}" >/dev/null || { echo "RELEASE_SCAN's command isn't found: ${scan[0]}. $no_scan" >&2; exit 1; }
cd "$(git rev-parse --show-toplevel)"
grep -qE "^__version__ = \"${v//./\\.}\"([[:space:]]|\$)" src/audiointake/__init__.py \
  || { echo "src/audiointake/__init__.py is not at $v" >&2; exit 1; }
slug="RazorII/audiointake"
tag="v$v"
name="audiointake-$v-py3-none-any.whl"
publisher="RazorII"
noreply="1577315+RazorII@users.noreply.github.com"
py="${PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

"$py" -m pytest -q -p no:cacheprovider tests/test_release.py
[ -z "$(git status --porcelain)" ] || { echo "commit everything first" >&2; exit 1; }
# A release is cut from main: pushing HEAD from another branch would publish that branch and tag a commit
# main doesn't have.
branch="$(git symbolic-ref --short -q HEAD || true)"
[ "$branch" = main ] || { echo "release from main: this checkout is on ${branch:-a detached HEAD}" >&2; exit 1; }

# audiointake is published as RazorII. A fresh clone takes the global git identity, so check every
# commit GitHub doesn't have yet, and the identity the tag will carry, before anything is pushed.
cfg_name="$(git config user.name || true)"
cfg_email="$(git config user.email || true)"
[ -n "$cfg_name" ] && [ -n "$cfg_email" ] || { echo "git config user.name and user.email must be set in this checkout ($publisher, $noreply); found: '${cfg_name}' '${cfg_email}'" >&2; exit 1; }
# ls-remote --exit-code: 0 means GitHub has a main, 2 means it has none; anything else is a failure to ask,
# which must never pass for "no main" (that would check a different set of commits).
range=HEAD
rc=0
git ls-remote --exit-code --heads origin main > /dev/null 2> "$work/ls-remote.err" || rc=$?
case "$rc" in
  0)
    git fetch --quiet origin main
    git merge-base --is-ancestor FETCH_HEAD HEAD || { echo "GitHub's main has commits this checkout lacks (a merged pull request?): git pull --ff-only origin main first" >&2; exit 1; }
    range=FETCH_HEAD..HEAD ;;
  2) ;;
  *) echo "couldn't ask GitHub for its main branch (git ls-remote exit $rc): $(head -n 1 "$work/ls-remote.err")" >&2; exit 1 ;;
esac
names="$( { git log --format='%an%n%cn' "$range"; echo "$cfg_name"; } | sort -u)"
[ "$names" = "$publisher" ] || { echo "commits and the tag must be by $publisher (git config user.name $publisher); found: $(echo $names)" >&2; exit 1; }
emails="$( { git log --format='%ae%n%ce' "$range"; echo "$cfg_email"; } | sort -u)"
[ "$emails" = "$noreply" ] || { echo "commits and the tag must carry $noreply (git config user.email $noreply); found: $(echo $emails)" >&2; exit 1; }

# The benchmark history: this version has an entry (a run, or no_run with the reason), and the chart and
# the table in docs/benchmarks.md are drawn from history.json as it stands, as is its Test conditions section.
"$py" scripts/bench_history.py check --version "$v" || exit 1
"$py" scripts/bench_history.py render --check || exit 1
"$py" bench/bench_release.py conditions --check || exit 1

# The pins resolve on every Python pyproject.toml says audiointake supports (0.1.5 said 3.12 while its librosa
# needs 3.13; the gates below run on one Python only, so nothing here saw it).
"$py" tools/resolve_pythons.py || exit 1

cat > "$work/helper.py" <<'PY'
"""release.sh's helper: read pytest's report, the wheel, and GitHub's answers."""
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SLUG = "RazorII/audiointake"


def die(msg):
    print(msg, file=sys.stderr)
    sys.exit(1)


def no_skips(report, rc):
    root = ET.parse(report).getroot()
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    count = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "skipped", "failures", "errors")}
    if int(rc) != 0 or count["skipped"] or count["failures"] or count["errors"] or not count["tests"]:
        die(f"the repo-level tests must all run and pass: {count['tests']} tests, {count['skipped']} skipped, "
            f"{count['failures']} failed, {count['errors']} errors (pytest exit {rc})")


def wheel(folder, name):
    """The folder holds exactly this release's wheel; prints its SHA-256."""
    built = sorted(p.name for p in Path(folder).glob("*.whl"))
    if built != [name]:
        die(f"tools/build_wheel.py built {built}, expected [{name!r}]")
    print(hashlib.sha256((Path(folder) / name).read_bytes()).hexdigest())


def gh_answer(path, err, rc, what):
    """The JSON gh api printed, or None for a 404. Any other failure (auth, network, rate limit)
    stops here with gh's own words, so a setting that is on is never reported as off."""
    try:
        body = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        body = None
    try:
        said = [ln.strip() for ln in Path(err).read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    except OSError:
        said = []
    if int(rc) == 0:
        if body is None:
            die(f"couldn't read {what} for {SLUG}: GitHub's answer isn't JSON")
        return body
    if any("HTTP 404" in ln for ln in said) or (
            isinstance(body, dict) and (str(body.get("status")) == "404" or body.get("message") == "Not Found")):
        return None
    die(f"couldn't read {what} for {SLUG}: " + (said[0] if said else f"gh api exited {rc}"))


def immutable(path, err, rc):
    """The endpoint answers 404 while immutable releases are off, and 200 {enabled: false} too."""
    answer = gh_answer(path, err, rc, "the immutable-releases setting")
    if not (isinstance(answer, dict) and answer.get("enabled") is True):
        die(f"immutable releases are off for {SLUG}: turn them on in the repo's settings "
            "(Settings, General, Releases) before tagging")


def assets(release, sha, name):
    """What keeps the release from holding exactly the wheel at the digest it built, and whether GitHub
    hasn't given the wheel a digest yet."""
    attached = release.get("assets") or []
    ours = [a for a in attached if a.get("name") == name]
    problems, pending = [], False
    if not ours:
        problems.append(f"{name} isn't attached")
    elif ours[0].get("digest") is None:
        pending = True
    elif ours[0].get("digest") != f"sha256:{sha}":
        problems.append(f"{name} has digest {ours[0].get('digest')}, the built wheel is sha256:{sha}")
    problems += [f"{a.get('name')} is attached, and only {name} belongs there"
                 for a in attached if a.get("name") != name]
    return problems, pending


def state(listing, tag, sha, name):
    """missing | draft-empty | draft-complete | published, and the release id."""
    found = [r for r in json.loads(Path(listing).read_text(encoding="utf-8")) if r.get("tag_name") == tag]
    if not found:
        print("missing 0")
        return
    if len(found) > 1:
        die(f"GitHub has {len(found)} releases for {tag}: delete the extra drafts on GitHub, then run this again")
    rel = found[0]
    if not rel.get("draft"):
        print(f"published {rel['id']}")
        return
    if not rel.get("assets"):
        print(f"draft-empty {rel['id']}")
        return
    problems, _pending = assets(rel, sha, name)
    if problems:
        die(f"the {tag} draft holds something other than {name} at sha256:{sha}: " + "; ".join(problems)
            + ". A draft can still change: delete those assets on GitHub, then run this again")
    print(f"draft-complete {rel['id']}")


def check(path, tag, sha, name, mode):
    """mode draft: exactly the wheel at its digest, still a draft; prints ok, or pending while GitHub
    hasn't given the wheel a digest yet. mode published: the same, published and immutable."""
    rel = json.loads(Path(path).read_text(encoding="utf-8"))
    if rel.get("tag_name") != tag:
        die(f"GitHub answered with the release for {rel.get('tag_name')!r}, not {tag}")
    problems, pending = assets(rel, sha, name)
    if mode == "draft":
        if not rel.get("draft"):
            problems.append("it's no longer a draft")
        if problems:
            die(f"the {tag} draft: " + "; ".join(problems)
                + ". A draft can still change: delete those assets on GitHub, then run this again")
        print("pending" if pending else "ok")
        return
    if pending:
        problems.append(f"GitHub gives {name} no digest")
    if rel.get("draft"):
        problems.append("it's still a draft")
    if rel.get("immutable") is not True:
        problems.append("it isn't immutable")
    if problems:
        die(f"the {tag} release: " + "; ".join(problems)
            + ". A published release never changes: fix it with the next patch version")
    print("ok")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"no-skips": no_skips, "wheel": wheel, "immutable": immutable, "state": state, "check": check}[cmd](*args)
PY
helper() { "$py" "$work/helper.py" "$@"; }

# Gate 1: the repo-level tests, strict. A missing document or a left-over TBD marker fails instead of skipping.
rc=0
AUDIOINTAKE_RELEASE_STRICT=1 "$py" -m pytest -q -p no:cacheprovider -rs --junitxml "$work/repo.xml" \
  tests/test_release.py tests/test_docs.py tests/test_plugin_folder.py tests/test_workflows.py || rc=$?
[ -f "$work/repo.xml" ] || { echo "the repo-level tests didn't run (pytest exit $rc)" >&2; exit 1; }
helper no-skips "$work/repo.xml" "$rc"

# Gate 2: the real models on this Mac, nothing skipped, the network-denied run included.
[ -x scripts/models-local.sh ] || { echo "scripts/models-local.sh is missing or not executable" >&2; exit 1; }
PYTHON="$py" scripts/models-local.sh

# Gate 3: immutable releases on. The endpoint answers 404 while they're off; any other gh failure
# is reported as itself.
rc=0
gh api "repos/$slug/immutable-releases" > "$work/immutable.json" 2> "$work/immutable.err" || rc=$?
helper immutable "$work/immutable.json" "$work/immutable.err" "$rc"

# Gate 4: the wheel. build_wheel.py builds it from a clean export of HEAD, and that build is the
# wheel the release attaches; the helper checks its name and hashes the copy it kept, which is the
# file uploaded below.
"$py" tools/build_wheel.py --out "$work/dist" > "$work/build.txt"
sha="$(helper wheel "$work/dist" "$name")"
wheel="$work/dist/$name"
echo "$name is the wheel this release attaches, sha256:$sha"

# Gate 5: the release scan on the wheel this release ships.
"${scan[@]}" "$wheel" || { echo "the release scan stopped the release: see its findings above" >&2; exit 1; }

# The tag. A rerun after a failed push finds its own annotated tag already at HEAD and pushes it
# again. A tag anywhere else, or a lightweight one, stops here, and git tag -a never replaces one.
tag_type="$(git cat-file -t "refs/tags/$tag" 2>/dev/null || true)"
if [ -n "$tag_type" ]; then
  if [ "$tag_type" != tag ] || [ "$(git rev-parse "refs/tags/$tag^{commit}")" != "$(git rev-parse HEAD)" ]; then
    echo "fatal: tag '$tag' already exists and isn't this release's annotated tag at HEAD; it is never replaced" >&2
    exit 1
  fi
else
  git tag -a "$tag" -m "audiointake $v"
fi
tagger="$(git for-each-ref --format='%(taggername)|%(taggeremail)' "refs/tags/$tag")"
tagger_name="${tagger%%|*}"; tagger_email="${tagger#*|}"; tagger_email="${tagger_email#<}"; tagger_email="${tagger_email%>}"
if [ "$tagger_name" != "$publisher" ] || [ "$tagger_email" != "$noreply" ]; then
  echo "the tag $tag must be by $publisher <$noreply>; it is by $tagger_name <$tagger_email>. Delete it (git tag -d $tag), fix the identity, and run this again" >&2
  exit 1
fi

# --atomic: main and the tag land together or not at all, so a refused tag can't leave main published
# without its release (installs come from the release's wheel).
git push --atomic origin HEAD "refs/tags/$tag"
git ls-remote --exit-code --tags origin "refs/tags/$tag" >/dev/null || { echo "$tag did not reach GitHub" >&2; exit 1; }
echo "$tag is on GitHub"

# The release: draft, wheel, digest, publish. A rerun picks up wherever the last run stopped. The
# listing holds drafts, which the releases/tags endpoint never returns.
gh api "repos/$slug/releases?per_page=100" > "$work/releases.json"
st="$(helper state "$work/releases.json" "$tag" "$sha" "$name")"
state="${st%% *}"; id="${st##* }"
if [ "$state" = missing ]; then
  gh release create "$tag" --repo "$slug" --verify-tag --draft --title "audiointake $v" \
    --notes "audiointake $v. Release notes follow."
  # GitHub's release listing can lag the create by a few seconds, so look again before giving up.
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    gh api "repos/$slug/releases?per_page=100" > "$work/releases.json"
    st="$(helper state "$work/releases.json" "$tag" "$sha" "$name")"
    state="${st%% *}"; id="${st##* }"
    [ "$state" = missing ] || break
    sleep 3
  done
  [ "$state" = draft-empty ] || { echo "the $tag draft didn't appear on GitHub (state: $state)" >&2; exit 1; }
fi
if [ "$state" = draft-empty ]; then
  gh release upload "$tag" "$wheel" --repo "$slug"
fi
if [ "$state" != published ]; then
  # GitHub works out an asset's digest as it stores the file; give it a few seconds before giving up.
  verdict=pending
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    gh api "repos/$slug/releases/$id" > "$work/draft.json"
    verdict="$(helper check "$work/draft.json" "$tag" "$sha" "$name" draft)"
    [ "$verdict" = pending ] || break
    sleep 3
  done
  [ "$verdict" = ok ] || { echo "GitHub hasn't given $name on the $tag draft a digest yet: run this again in a minute" >&2; exit 1; }
  gh release edit "$tag" --repo "$slug" --draft=false
fi
gh api "repos/$slug/releases/$id" > "$work/published.json"
helper check "$work/published.json" "$tag" "$sha" "$name" published > /dev/null
echo "$tag is published as an immutable release, with $name at sha256:$sha"
