#!/bin/sh
# Bootstrap the mise binary version pinned in mise.toml.
#
# Reuses a mise already on PATH when it is at least the pinned version and otherwise
# bootstraps the pinned release into /usr/local/bin, or ~/.local/bin when that is
# not writable. The download is verified against the sha256 the release publishes
# in SHASUMS256.txt before extraction. Pass --force to reinstall the pinned version.
set -eu

FORCE=""
if [ "${1:-}" = "--force" ]; then
  FORCE="--force"
fi

log() { printf '%s\n' "$*" >&2; }

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
VERSION="$(grep -oE '"github:jdx/mise" = \{ version = "[0-9.]+' "$ROOT/mise.toml" | grep -oE '[0-9]+\.[0-9]+\.[0-9]+$')"
if [ -z "$VERSION" ]; then
  echo "could not read the mise pin from mise.toml" >&2
  exit 1
fi
log "required mise >= $VERSION"

# dotted numeric triple comparison: exit 0 when $1 >= $2
version_ge() {
  awk -v a="$1" -v b="$2" 'BEGIN {
    split(a, A, "."); split(b, B, ".")
    for (i = 1; i <= 3; i++) {
      if ((A[i] + 0) > (B[i] + 0)) exit 0
      if ((A[i] + 0) < (B[i] + 0)) exit 1
    }
    exit 0
  }'
}

if [ "$FORCE" != "--force" ]; then
  for EXISTING in "$(command -v mise 2>/dev/null || true)" "$HOME/.local/bin/mise" "/usr/local/bin/mise"; do
    [ -n "$EXISTING" ] && [ -x "$EXISTING" ] || continue
    INSTALLED="$("$EXISTING" --version 2>/dev/null | grep -oE '[0-9]{4}\.[0-9]+\.[0-9]+' | head -1)"
    if [ -n "$INSTALLED" ] && version_ge "$INSTALLED" "$VERSION"; then
      log "reusing mise $INSTALLED at $EXISTING (>= $VERSION)"
      printf '%s\n' "$EXISTING"
      exit 0
    fi
    if [ -n "$INSTALLED" ]; then
      log "mise at $EXISTING is $INSTALLED, older than $VERSION; installing $VERSION"
    fi
  done
else
  log "force reinstall of mise $VERSION"
fi

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64 | amd64) TARGET=x64 ;;
  aarch64 | arm64) TARGET=arm64 ;;
  *)
    log "unsupported arch: $ARCH"
    exit 1
    ;;
esac
# release assets spell the platform as <os>-<arch>[-musl]: the libc suffix trails the arch
case "$(uname -s)" in
  Linux) PLATFORM="linux-$TARGET-musl" ;;
  Darwin) PLATFORM="macos-$TARGET" ;;
  *)
    log "unsupported OS: $(uname -s)"
    exit 1
    ;;
esac

ASSET="mise-v$VERSION-$PLATFORM.tar.gz"
BASE="https://github.com/jdx/mise/releases/download/v$VERSION"

EXPECTED="$(curl -LsSf "$BASE/SHASUMS256.txt" | awk -v f="./$ASSET" '$2 == f { print $1 }')"
if [ -z "$EXPECTED" ]; then
  log "no sha256 for $ASSET in $BASE/SHASUMS256.txt"
  exit 1
fi

if [ -w /usr/local/bin ]; then
  BIN_DIR=/usr/local/bin
else
  BIN_DIR="$HOME/.local/bin"
  mkdir -p "$BIN_DIR"
  case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) log "note: add $BIN_DIR to PATH, or run through it" ;;
  esac
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
log "getting $BASE/$ASSET"
curl -LsSf -o "$TMP/$ASSET" "$BASE/$ASSET"
if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL="$(sha256sum "$TMP/$ASSET" | awk '{ print $1 }')"
else
  ACTUAL="$(shasum -a 256 "$TMP/$ASSET" | awk '{ print $1 }')"
fi
if [ "$ACTUAL" != "$EXPECTED" ]; then
  log "sha256 mismatch for $ASSET"
  log "  expected $EXPECTED"
  log "  actual   $ACTUAL"
  exit 1
fi
log "sha256 verified: $ACTUAL"
tar xzf "$TMP/$ASSET" -C "$TMP"
mv "$TMP/mise/bin/mise" "$BIN_DIR/mise"
chmod +x "$BIN_DIR/mise"
# prove the binary actually runs here before any recipe depends on it
if ! "$BIN_DIR/mise" --version >&2; then
  log "the installed mise does not run on this platform"
  exit 1
fi
log "installed at $BIN_DIR/mise"
printf '%s\n' "$BIN_DIR/mise"
