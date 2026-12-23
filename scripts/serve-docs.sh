#!/usr/bin/env bash
# Build the documentation site and open it in a browser on this computer (`just docs`).
#
# `docs/` is its own bun toolchain, like `presentation/`, and the two 08 Architecture buttons of
# the web demo already link to http://127.0.0.1:4400/ through window.ARCH_DOCS_BASE in
# static/site/index.html, so the local preview has to answer on exactly that host and port.
# Astro's preview server keeps the pages served for as long as the terminal is left open, and Ctrl+C
# stops them. It runs in the background of this script only so the waiter for the browser can be
# stopped with it.
#
# The address opens in the browser the system is configured with: `open` on macOS, `$BROWSER` and
# then `xdg-open` elsewhere. `ARCH_DOCS_BROWSER=Zen just docs` names a browser instead - an
# application name opened with `open -a` on macOS, a command elsewhere. The server also runs with
# no browser at all; the message then names the address.
set -euo pipefail

host=127.0.0.1
port=4400
url="http://$host:$port/"
os=$(uname -s)

# Hand the address to the browser the system is configured with, or to the one ARCH_DOCS_BROWSER
# names. Nothing else in this script depends on the opener: the pages stay served when none works,
# and the address is then printed instead.
open_docs() {
  if [ -n "${ARCH_DOCS_BROWSER:-}" ]; then
    if [ "$os" = Darwin ]; then
      open -a "$ARCH_DOCS_BROWSER" "$url" && return 0
    else
      "$ARCH_DOCS_BROWSER" "$url" && return 0
    fi
  elif [ "$os" = Darwin ]; then
    open "$url" && return 0
  else
    if [ -n "${BROWSER:-}" ]; then
      # BROWSER may carry its own arguments ("firefox --new-window"), so it is split on whitespace
      # into an array and run directly: never through a shell, and xdg-open still gets its turn.
      read -r -a browser <<< "${BROWSER}"
      "${browser[@]}" "$url" && return 0
    fi
    if command -v xdg-open >/dev/null 2>&1; then
      xdg-open "$url" && return 0
    fi
  fi
  echo "No browser could be opened; the docs are at $url."
}

cd "$(dirname "$0")/../docs"

# The built site names itself in every page, so an answer that does not carry the name belongs to
# another program on the port: reusing that would open the wrong page and call it the docs.
docs_served() {
  local body
  body=$(curl -fs --max-time 1 "$url" 2>/dev/null) || return 1
  case $body in
    *ArchAI*) return 0 ;;
  esac
  return 1
}

# A preview that still runs is this site already on that address, and a second server cannot bind
# the port: open the running one instead of rebuilding. The probes are silent: a refused
# connection is the normal answer until the preview starts.
if curl -fs -o /dev/null --max-time 1 "$url"; then
  if docs_served; then
    echo "ArchAI docs are already served at $url; opening them in a browser."
    open_docs
    exit 0
  fi
  echo "Port $port answers, but it does not serve the ArchAI docs; stop that program or free the port." >&2
  exit 1
fi

# docs/node_modules is gitignored, so a fresh clone installs the locked toolchain first.
if [ ! -d node_modules ]; then
  bun install --frozen-lockfile
fi

bun run build

# The browser opens only once the preview answers, so the page never lands on a refused connection.
# The waiter is this shell's child and is stopped when the preview ends, so a preview that fails to
# start leaves no loop behind to open a tab later, and the wait is a real thirty seconds.
echo "ArchAI docs served at $url; press Ctrl+C to stop the server."
bun run preview --host "$host" --port "$port" &
preview=$!
(
  deadline=$((SECONDS + 30))
  while [ "$SECONDS" -lt "$deadline" ]; do
    if docs_served; then
      open_docs
      exit 0
    fi
    sleep 0.2
  done
  echo "The docs preview did not answer at $url within 30 seconds." >&2
) &
waiter=$!

# Ctrl+C reaches the preview through this trap, and the waiter goes with it.
trap 'kill "$preview" 2>/dev/null || true' INT TERM
status=0
wait "$preview" || status=$?
kill "$waiter" 2>/dev/null || true
wait "$waiter" 2>/dev/null || true
exit "$status"
