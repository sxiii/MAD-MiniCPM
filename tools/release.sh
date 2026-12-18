#!/bin/sh
# Cut a release: the version in Cargo.toml becomes a tagged, published release.
#
# The version lives in one place, `workspace.package.version` in Cargo.toml, and is what `--version`,
# `/v1/models` and `amd-engine info` report. A release is a tag `vX.Y.Z` on the commit whose Cargo.toml
# says X.Y.Z; pushing the tag is what publishes (`.github/workflows/ci.yml`, job `release`: it checks
# the tag against Cargo.toml, builds the binaries and creates the GitHub release from the changelog
# section). This script does the part a human does: it moves the changelog's "Unreleased" section under
# the version, commits it and tags it. It never pushes — that is a separate, deliberate command.
#
#   tools/release.sh 0.2.0          check, move the changelog, commit, tag
#   tools/release.sh 0.2.0 --push   the same, then push the branch and the tag (publishes)
#   tools/release.sh --check        only check, change nothing
#
# What goes into which part of the version is in CONTRIBUTING.md, "Releases and versioning".
set -e
cd "$(dirname "$0")/.."

die() {
    printf 'release: %s\n' "$1" >&2
    exit 1
}

case "${1:-}" in
--check) CHECK_ONLY=1; VERSION="" ;;
"") die "usage: tools/release.sh X.Y.Z [--push]   (or --check)" ;;
*)
    CHECK_ONLY=0
    VERSION="$1"
    ;;
esac
[ "${2:-}" = "--push" ] && PUSH=1 || PUSH=0

# --- the version -------------------------------------------------------------------------------------
CARGO_VER=$(awk '/^version = / {gsub(/"/, "", $3); print $3; exit}' Cargo.toml)
[ -n "$CARGO_VER" ] || die "no version in Cargo.toml"
case "$CARGO_VER" in
*[!0-9.]* | *..*) die "Cargo.toml version \"$CARGO_VER\" is not X.Y.Z" ;;
esac
if [ -z "$VERSION" ]; then
    VERSION="$CARGO_VER"
    printf 'the version to release is Cargo.toml'"'"'s %s\n' "$CARGO_VER"
fi
[ "$VERSION" = "$CARGO_VER" ] ||
    die "asked for $VERSION but Cargo.toml says $CARGO_VER — bump it in a commit first"
git rev-parse -q --verify "refs/tags/v$VERSION" >/dev/null &&
    die "v$VERSION is tagged already"

# --- the changelog -----------------------------------------------------------------------------------
grep -q "^## Unreleased$" CHANGELOG.md || die "CHANGELOG.md has no \"## Unreleased\" section"
ENTRIES=$(awk '/^## Unreleased$/{f = 1; next} /^## /{f = 0} f && /^- /{n++} END{print n + 0}' \
    CHANGELOG.md)
[ "$ENTRIES" -gt 0 ] || die "the \"Unreleased\" section is empty: nothing to release"

# --- the tree ---------------------------------------------------------------------------------------
[ -z "$(git status --porcelain)" ] || die "the tree is not clean"
BRANCH=$(git rev-parse --abbrev-ref HEAD)
[ "$BRANCH" = "master" ] ||
    printf 'warning: on %s, not master (the workflow only publishes tags of any branch)\n' "$BRANCH"

if [ "$CHECK_ONLY" = 1 ]; then
    printf 'v%s is ready to cut: %s changelog entries, tree clean\n' "$VERSION" "$ENTRIES"
    exit 0
fi

# --- cut --------------------------------------------------------------------------------------------
DATE=$(date +%Y-%m-%d)
# the released section takes the place the unreleased one had, and a fresh empty "Unreleased" goes
# above it: the next change needs somewhere to be written, and the next release needs the section to find
awk -v v="## $VERSION ($DATE)" '
    /^## Unreleased$/ {print "## Unreleased"; print ""; print v; next}
    {print}
' CHANGELOG.md >CHANGELOG.md.new
# the section moved, so the next one starts fresh under it
mv CHANGELOG.md.new CHANGELOG.md
git add CHANGELOG.md
git commit -q -m "Release $VERSION

The changelog's unreleased section is now $VERSION; the tag is what publishes it."
git tag -a "v$VERSION" -m "$VERSION"
printf 'tagged v%s\n' "$VERSION"

if [ "$PUSH" = 1 ]; then
    git push origin "$BRANCH"
    git push origin "v$VERSION"
    printf 'pushed: the workflow builds and publishes v%s\n' "$VERSION"
else
    printf 'not pushed. To publish:\n  git push origin %s && git push origin v%s\n' "$BRANCH" "$VERSION"
fi

# the release tarball's checksum is what the AUR package pins, and cutting a release changes it
printf '\nafter the release is up, put the checksum of its archive into the AUR package:\n'
printf '  sha256sum <(curl -sL https://github.com/sxiii/MAD-Engine/releases/download/v%s/amd-engine-v%s-x86_64-linux.tar.xz)\n' "$VERSION" "$VERSION"
printf 'and put it in distribution/arch/PKGBUILD (sha256sums), then commit it.\n'