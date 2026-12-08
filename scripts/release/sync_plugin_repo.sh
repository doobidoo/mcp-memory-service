#!/bin/bash
#
# Plugin Repository Sync
#
# Copies claude-hooks/ at a release tag into the repository the Claude plugin
# directory reads the plugin from, as one commit plus one tag per plugin version.
#
# Why a second repository: the directory validates the whole repository a plugin
# is submitted from. This one carries Git LFS "filter" rules in its root
# .gitattributes, which stop that validation, and its archive is close to the
# 50 MiB limit. claude-hooks/ on its own is a few MiB. Development, tests and
# review stay here; the other repository is a mirror and takes no pull requests.
#
# What the mirror gets:
#   - the content of claude-hooks/ at tag vX.Y.Z, at the repository root
#   - LICENSE from the root of this repository
#   - .claude-plugin/marketplace.json, written here, listing the one plugin
# What it does not get: the files in EXCLUDES below.
#
# Nothing is pushed unless --push is given. Without it the script builds the
# commit in a temporary clone, prints what would be pushed and leaves the clone
# for inspection. It never forces and never moves an existing tag: if the
# plugin version is already tagged with other content, it stops.
#
# Run it after scripts/release/verify_artifacts.sh X.Y.Z exits 0. The plugin
# pins the service to ==X.Y.Z, so a mirror pushed before the PyPI upload would
# name a version nobody can install.
#
# Usage:
#   scripts/release/sync_plugin_repo.sh 13.2.2            # build and show, no push
#   scripts/release/sync_plugin_repo.sh 13.2.2 --push     # build and push
#   scripts/release/sync_plugin_repo.sh 13.2.2 --repo <url or path>
#
# Env overrides (for tests):
#   MCS_PLUGIN_REPO  target repository (default: the GitHub mirror below)
#   MCS_SOURCE_REPO  repository to read the tag from (default: this checkout)
#   MCS_CLAUDE_BIN   claude binary for the validation step (default: claude)
#
# Exit codes:
#   0 - mirror built (and pushed with --push), or already in sync
#   1 - a check failed; nothing was pushed
#   2 - bad usage

set -euo pipefail

DEFAULT_REPO="https://github.com/doobidoo/mcp-memory-service-claude-plugin.git"
MARKETPLACE_NAME="mcp-memory-service-claude-plugin"

# Development files that only make sense inside this repository: the two scripts
# read .claude-plugin/marketplace.json one level above the plugin folder, which
# the directory refuses ("path leaves the plugin folder"), and the third tests
# the first.
EXCLUDES="scripts/validate-plugin-schema.js scripts/test-plugin-install.sh tests/validate-plugin-schema.test.js"

# Limits of the plugin directory.
MAX_FILES=512
MAX_FILE_BYTES=262144   # 256 KiB, images and fonts exempt

VERSION=""
PUSH=0
REPO="${MCS_PLUGIN_REPO:-$DEFAULT_REPO}"
while [ $# -gt 0 ]; do
  case "$1" in
    --push) PUSH=1 ;;
    --repo) shift; REPO="${1:-}" ;;
    -h|--help) sed -n '2,43p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "Unknown option: $1" >&2; exit 2 ;;
    *) [ -z "$VERSION" ] || { echo "Only one version, got '$VERSION' and '$1'" >&2; exit 2; }; VERSION="$1" ;;
  esac
  shift
done
if ! echo "$VERSION" | grep -qE '^[0-9]+\.[0-9]+\.[0-9]+$' || [ -z "$REPO" ]; then
  echo "Usage: $0 X.Y.Z [--push] [--repo <url or path>]" >&2
  exit 2
fi

SOURCE="${MCS_SOURCE_REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"
TAG="v$VERSION"
CLAUDE_BIN="${MCS_CLAUDE_BIN:-claude}"

fail() { echo "FAIL: $*" >&2; exit 1; }

git -C "$SOURCE" rev-parse -q --verify "refs/tags/$TAG^{commit}" >/dev/null \
  || fail "tag $TAG not found in $SOURCE (git fetch --tags?)"
SOURCE_SHA="$(git -C "$SOURCE" rev-parse --short "refs/tags/$TAG^{commit}")"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/plugin-sync.XXXXXX")"
EXPORT="$WORK/export"
MIRROR="$WORK/mirror"
mkdir -p "$EXPORT" "$MIRROR"

# --- 1. Export ---------------------------------------------------------------
git -C "$SOURCE" archive "$TAG" claude-hooks | tar -x -C "$EXPORT" --strip-components=1
for path in $EXCLUDES; do
  rm -f "$EXPORT/$path"
done
git -C "$SOURCE" show "$TAG:LICENSE" > "$EXPORT/LICENSE" \
  || fail "no LICENSE at the root of $TAG"

PLUGIN_JSON="$EXPORT/.claude-plugin/plugin.json"
[ -f "$PLUGIN_JSON" ] || fail "claude-hooks/.claude-plugin/plugin.json missing at $TAG"
PLUGIN_VERSION="$(sed -n 's/.*"version"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$PLUGIN_JSON" | head -1)"
echo "$PLUGIN_VERSION" | grep -qE '^[0-9]+\.[0-9]+\.[0-9]+$' \
  || fail "could not read the plugin version from plugin.json (got '$PLUGIN_VERSION')"
PLUGIN_TAG="v$PLUGIN_VERSION"

cat > "$EXPORT/.claude-plugin/marketplace.json" <<EOF
{
  "name": "$MARKETPLACE_NAME",
  "owner": { "name": "doobidoo", "url": "https://github.com/doobidoo" },
  "metadata": {
    "description": "The Claude Code plugin of MCP Memory Service. Mirrored from github.com/doobidoo/mcp-memory-service, where it is developed."
  },
  "plugins": [
    {
      "name": "mcp-memory-service",
      "source": "./",
      "description": "Semantic memory for Claude Code sessions"
    }
  ]
}
EOF

# --- 2. Checks on the export -------------------------------------------------
# The plugin starts the service through uvx with an exact pin. A mirror whose
# pin is not the release it was cut from installs something else than it says.
grep -qF "mcp-memory-service[sqlite]==$VERSION\"" "$EXPORT/.mcp.json" \
  || fail ".mcp.json at $TAG does not pin mcp-memory-service[sqlite]==$VERSION"

# The rules this mirror exists for. "claude plugin validate" does not check them.
if [ -n "$(find "$EXPORT" -name .gitattributes -print)" ]; then
  fail "a .gitattributes would land in the mirror; the directory stops at filter rules"
fi
LFS_POINTERS="$(grep -rlE '^version https://git-lfs\.github\.com/spec' "$EXPORT" || true)"
[ -z "$LFS_POINTERS" ] || fail "Git LFS pointer instead of file content: $LFS_POINTERS"
JUNK="$(find "$EXPORT" \( -name .DS_Store -o -name Thumbs.db -o -name '*.pyc' -o -name __pycache__ \) -print)"
[ -z "$JUNK" ] || fail "files the directory refuses: $JUNK"
FILE_COUNT="$(find "$EXPORT" -type f | wc -l | tr -d ' ')"
[ "$FILE_COUNT" -le "$MAX_FILES" ] || fail "$FILE_COUNT files, the directory allows $MAX_FILES"
TOO_BIG="$(find "$EXPORT" -type f -size +"${MAX_FILE_BYTES}"c \
  ! -name '*.png' ! -name '*.jpg' ! -name '*.jpeg' ! -name '*.gif' ! -name '*.webp' ! -name '*.svg' \
  ! -name '*.woff' ! -name '*.woff2' ! -name '*.ttf' ! -name '*.otf' -print)"
[ -z "$TOO_BIG" ] || fail "over 256 KiB and not an image or font: $TOO_BIG"

# --- 3. Build the commit in a clone of the mirror ----------------------------
git -C "$MIRROR" init -q
git -C "$MIRROR" symbolic-ref HEAD refs/heads/main
git -C "$MIRROR" remote add origin "$REPO"
# The clone is new and has no config of its own. Without this the commit is
# authored with whatever the machine falls back to, which on a Mac without a
# global identity is <login>@<hostname>.local, published in a public repository.
# The address is the one the source repository commits with. If that is empty,
# stop: falling through to another level of config is how a wrong one gets out.
SOURCE_EMAIL="$(git -C "$SOURCE" config user.email || true)"
SOURCE_NAME="$(git -C "$SOURCE" config user.name || true)"
[ -n "$SOURCE_EMAIL" ] || fail "no git user.email configured in $SOURCE; set it before syncing"
git -C "$MIRROR" config user.email "$SOURCE_EMAIL"
[ -z "$SOURCE_NAME" ] || git -C "$MIRROR" config user.name "$SOURCE_NAME"
HAS_HISTORY=0
MIRROR_VERSION=""
if git -C "$MIRROR" ls-remote --exit-code --heads origin main >/dev/null 2>&1; then
  git -C "$MIRROR" fetch -q origin main "refs/tags/*:refs/tags/*"
  git -C "$MIRROR" reset -q --hard FETCH_HEAD
  HAS_HISTORY=1
  MIRROR_VERSION="$(sed -n 's/.*"version"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$MIRROR/.claude-plugin/plugin.json" 2>/dev/null | head -1 || true)"
  # Remove everything first, so a file deleted upstream disappears here too.
  git -C "$MIRROR" rm -rq --ignore-unmatch .
fi
cp -R "$EXPORT/." "$MIRROR/"
git -C "$MIRROR" add -A

CHANGED=1
if [ "$HAS_HISTORY" -eq 1 ] && git -C "$MIRROR" diff --cached --quiet; then
  CHANGED=0
fi

# Compared with the tag, not with main: a rerun for an older release must still
# be a no-op after later releases moved main on.
if git -C "$MIRROR" rev-parse -q --verify "refs/tags/$PLUGIN_TAG" >/dev/null; then
  if [ "$(git -C "$MIRROR" write-tree)" != "$(git -C "$MIRROR" rev-parse "$PLUGIN_TAG^{tree}")" ]; then
    fail "$PLUGIN_TAG already exists in the mirror with other content. A tag is never moved: bump the plugin version."
  fi
  echo "In sync: the mirror already has plugin $PLUGIN_VERSION from $TAG. Nothing to do."
  rm -rf "$WORK"
  exit 0
fi

# A catch-up run for a release that was never mirrored has no tag to be found
# above. If the mirror has moved past it, committing it would put the older
# plugin on main, and rerunning the newer release would not bring it back: that
# one is tagged and reports "In sync".
if [ -n "$MIRROR_VERSION" ] && [ "$MIRROR_VERSION" != "$PLUGIN_VERSION" ] \
   && [ "$(printf '%s\n%s\n' "$MIRROR_VERSION" "$PLUGIN_VERSION" | sort -V | tail -n 1)" = "$MIRROR_VERSION" ]; then
  fail "the mirror is at plugin $MIRROR_VERSION, newer than $PLUGIN_VERSION from $TAG. An older release is not put on top of a newer one."
fi

if [ "$CHANGED" -eq 1 ]; then
  git -C "$MIRROR" commit -q -m "Plugin $PLUGIN_VERSION, from mcp-memory-service $TAG ($SOURCE_SHA)"
fi

# --- 4. Validate what would be pushed ----------------------------------------
if command -v "$CLAUDE_BIN" >/dev/null 2>&1; then
  "$CLAUDE_BIN" plugin validate "$MIRROR" --profile directory --strict \
    || fail "claude plugin validate refused the mirror (clone kept at $MIRROR)"
else
  echo "SKIPPED: '$CLAUDE_BIN' not found, the mirror was not run through 'claude plugin validate'"
fi

git -C "$MIRROR" tag -a "$PLUGIN_TAG" -m "Plugin $PLUGIN_VERSION, from mcp-memory-service $TAG"

echo
echo "Plugin $PLUGIN_VERSION from $TAG ($SOURCE_SHA), $FILE_COUNT files"
git -C "$MIRROR" show --stat --format='%h %s' HEAD | tail -n 6

# --- 5. Push -----------------------------------------------------------------
if [ "$PUSH" -eq 1 ]; then
  # --atomic: a rejected branch update must not leave the tag behind, or the
  # retry would find the tag and stop.
  git -C "$MIRROR" push --atomic origin refs/heads/main "refs/tags/$PLUGIN_TAG"
  echo "Pushed main and $PLUGIN_TAG to $REPO"
  rm -rf "$WORK"
else
  echo
  echo "Not pushed (no --push). Clone to inspect: $MIRROR"
fi
