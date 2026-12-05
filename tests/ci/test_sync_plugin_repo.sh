#!/usr/bin/env bash
# Test harness for scripts/release/sync_plugin_repo.sh
# Plain bash. Builds a small source repository with release tags and a bare
# repository as the mirror, so nothing touches the network or the real mirror.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SCRIPT="$REPO_ROOT/scripts/release/sync_plugin_repo.sh"
TMPDIR_LOCAL="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_LOCAL"' EXIT

# The identity lives in the source repository's own config, as it does for the
# maintainer: the script has to carry it into its temporary clone.
# A caller's exported identity would override that config, and a caller's global
# config would stand in for a missing one, so both are taken out of the picture.
unset GIT_AUTHOR_NAME GIT_AUTHOR_EMAIL GIT_COMMITTER_NAME GIT_COMMITTER_EMAIL
export GIT_CONFIG_GLOBAL="$TMPDIR_LOCAL/gitconfig"
git config --global user.name "Global Identity"
git config --global user.email "global@example.invalid"
export TMPDIR="$TMPDIR_LOCAL"

SRC="$TMPDIR_LOCAL/source"
MIRROR="$TMPDIR_LOCAL/mirror.git"
PASS=0
FAIL=0

# release <service version> <pin> <plugin version>: commit the current tree and tag it
release() {
  local version="$1" pin="$2" plugin="$3"
  cat > "$SRC/claude-hooks/.mcp.json" <<EOF
{ "mcpServers": { "memory": { "command": "uvx", "args": ["--from", "mcp-memory-service[sqlite]==$pin", "memory", "server"] } } }
EOF
  cat > "$SRC/claude-hooks/.claude-plugin/plugin.json" <<EOF
{ "name": "mcp-memory-service", "version": "$plugin" }
EOF
  git -C "$SRC" add -A
  git -C "$SRC" commit -q -m "release $version"
  git -C "$SRC" tag "v$version"
}

# sync <args...>: run the script against the fixture, without the claude binary
sync() {
  env MCS_SOURCE_REPO="$SRC" MCS_PLUGIN_REPO="$MIRROR" MCS_CLAUDE_BIN="no-such-claude-binary" \
    bash "$SCRIPT" "$@" 2>&1
}

ok() { echo "ok - $1"; PASS=$((PASS + 1)); }
not_ok() { echo "not ok - $1"; [ -z "${2:-}" ] || echo "$2" | sed 's/^/    /'; FAIL=$((FAIL + 1)); }

# expect <name> <expected exit> <expected output or ""> <sync args...>
expect() {
  local name="$1" expected="$2" needle="$3" output status
  shift 3
  output=$(sync "$@") && status=0 || status=$?
  if [ "$status" -eq "$expected" ] && { [ -z "$needle" ] || echo "$output" | grep -qF -- "$needle"; }; then
    ok "$name"
  else
    not_ok "$name (exit $status, expected $expected)" "$output"
  fi
}

mirror_has() { git -C "$MIRROR" cat-file -e "main:$1" 2>/dev/null; }

git init -q "$SRC"
git -C "$SRC" config user.name "Source Identity"
git -C "$SRC" config user.email "source@example.invalid"
git init -q --bare "$MIRROR"
git -C "$MIRROR" symbolic-ref HEAD refs/heads/main
mkdir -p "$SRC/claude-hooks/.claude-plugin" "$SRC/claude-hooks/scripts" "$SRC/claude-hooks/core" "$SRC/claude-hooks/tests"
echo "license text" > "$SRC/LICENSE"
echo "outside the plugin" > "$SRC/README.md"
echo "# plugin" > "$SRC/claude-hooks/README.md"
echo "// hook" > "$SRC/claude-hooks/core/session-start.js"
echo "// old hook" > "$SRC/claude-hooks/core/retired.js"
echo "// dev only" > "$SRC/claude-hooks/scripts/validate-plugin-schema.js"
echo "# dev only" > "$SRC/claude-hooks/scripts/test-plugin-install.sh"
echo "// dev only" > "$SRC/claude-hooks/tests/validate-plugin-schema.test.js"
echo "// kept" > "$SRC/claude-hooks/tests/other.test.js"
release 1.0.0 1.0.0 0.1.0

# --- usage -------------------------------------------------------------------
expect "no version is a usage error" 2 "Usage:"
expect "a version that is not X.Y.Z is a usage error" 2 "Usage:" v1.0.0
expect "an unknown tag fails" 1 "tag v9.9.9 not found" 9.9.9

# --- without --push ----------------------------------------------------------
expect "without --push the commit is built and shown" 0 "Not pushed" 1.0.0
if git -C "$MIRROR" rev-parse -q --verify refs/heads/main >/dev/null; then
  not_ok "without --push the mirror stays empty"
else
  ok "without --push the mirror stays empty"
fi
expect "a missing claude binary is reported, not silent" 0 "SKIPPED" 1.0.0

# --- first sync --------------------------------------------------------------
expect "the first sync pushes into an empty mirror" 0 "Pushed main and v0.1.0" 1.0.0 --push
if mirror_has core/session-start.js && mirror_has .claude-plugin/plugin.json && mirror_has LICENSE \
   && mirror_has .claude-plugin/marketplace.json && mirror_has tests/other.test.js; then
  ok "the plugin sits at the mirror root, with LICENSE and a marketplace manifest"
else
  not_ok "the plugin sits at the mirror root, with LICENSE and a marketplace manifest" "$(git -C "$MIRROR" ls-tree -r --name-only main)"
fi
if mirror_has scripts/validate-plugin-schema.js || mirror_has scripts/test-plugin-install.sh \
   || mirror_has tests/validate-plugin-schema.test.js || mirror_has claude-hooks/README.md; then
  not_ok "development-only files and the claude-hooks/ prefix stay out" "$(git -C "$MIRROR" ls-tree -r --name-only main)"
else
  ok "development-only files and the claude-hooks/ prefix stay out"
fi
AUTHOR="$(git -C "$MIRROR" log -1 --format='%an <%ae> / %cn <%ce>' main)"
if [ "$AUTHOR" = "Source Identity <source@example.invalid> / Source Identity <source@example.invalid>" ]; then
  ok "the mirror commit carries the identity of the source repository"
else
  not_ok "the mirror commit carries the identity of the source repository" "$AUTHOR"
fi
if [ "$(git -C "$MIRROR" rev-parse 'v0.1.0^{commit}')" = "$(git -C "$MIRROR" rev-parse main)" ]; then
  ok "the plugin version is tagged on the pushed commit"
else
  not_ok "the plugin version is tagged on the pushed commit"
fi

# --- second run --------------------------------------------------------------
BEFORE="$(git -C "$MIRROR" rev-parse main)"
expect "a second run of the same release changes nothing" 0 "In sync" 1.0.0 --push
if [ "$(git -C "$MIRROR" rev-parse main)" = "$BEFORE" ]; then
  ok "the mirror head did not move"
else
  not_ok "the mirror head did not move"
fi

# --- next release, with a deletion -------------------------------------------
git -C "$SRC" rm -q claude-hooks/core/retired.js
echo "// hook v2" > "$SRC/claude-hooks/core/session-start.js"
release 1.0.1 1.0.1 0.1.1
expect "the next release adds a commit and a tag" 0 "Pushed main and v0.1.1" 1.0.1 --push
if mirror_has core/retired.js; then
  not_ok "a file deleted upstream is gone from the mirror"
else
  ok "a file deleted upstream is gone from the mirror"
fi
if [ "$(git -C "$MIRROR" rev-list --count main)" -eq 2 ] && git -C "$MIRROR" merge-base --is-ancestor "$BEFORE" main; then
  ok "the history is linear, nothing was forced"
else
  not_ok "the history is linear, nothing was forced" "$(git -C "$MIRROR" log --oneline main)"
fi

HEAD_NOW="$(git -C "$MIRROR" rev-parse main)"
expect "rerunning an older release after a newer one changes nothing" 0 "In sync" 1.0.0 --push
if [ "$(git -C "$MIRROR" rev-parse main)" = "$HEAD_NOW" ]; then
  ok "the older rerun left main on the newer release"
else
  not_ok "the older rerun left main on the newer release"
fi

# --- refusals ----------------------------------------------------------------
# A release that was never mirrored and is older than what the mirror has: its
# plugin tag does not exist, so only the version comparison can stop it.
release 0.9.9 0.9.9 0.0.9
expect "an older plugin that was never mirrored is not put on top of a newer one" 1 "newer than 0.0.9" 0.9.9 --push

git -C "$SRC" config user.email ""
expect "an empty user.email in the source is refused, not replaced by the global one" 1 "no git user.email" 1.0.1 --push
git -C "$SRC" config user.email "source@example.invalid"

echo "// hook v3" > "$SRC/claude-hooks/core/session-start.js"
release 1.0.2 1.0.2 0.1.1
expect "changed content under an existing plugin tag is refused" 1 "v0.1.1 already exists" 1.0.2 --push

echo "// hook v4" > "$SRC/claude-hooks/core/session-start.js"
release 1.0.3 1.0.2 0.1.2
expect "a pin that is not the release is refused" 1 "does not pin mcp-memory-service[sqlite]==1.0.3" 1.0.3 --push

echo "*.bin filter=lfs" > "$SRC/claude-hooks/.gitattributes"
release 1.0.4 1.0.4 0.1.3
expect "a .gitattributes in the plugin is refused" 1 ".gitattributes would land in the mirror" 1.0.4 --push
git -C "$SRC" rm -q claude-hooks/.gitattributes

printf 'version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 1\n' > "$SRC/claude-hooks/icon.png"
release 1.0.5 1.0.5 0.1.4
expect "a Git LFS pointer is refused" 1 "Git LFS pointer" 1.0.5 --push
git -C "$SRC" rm -q claude-hooks/icon.png

head -c 300000 /dev/zero > "$SRC/claude-hooks/core/big.js"
release 1.0.6 1.0.6 0.1.5
expect "a file over 256 KiB that is no image is refused" 1 "over 256 KiB" 1.0.6 --push

if [ "$(git -C "$MIRROR" rev-parse main)" = "$HEAD_NOW" ] && [ "$(git -C "$MIRROR" tag | wc -l | tr -d ' ')" -eq 2 ]; then
  ok "no refusal pushed anything"
else
  not_ok "no refusal pushed anything" "$(git -C "$MIRROR" tag)"
fi

echo
echo "Results: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
