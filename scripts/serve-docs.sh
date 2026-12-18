#!/usr/bin/env bash
# Build the documentation site and open it in a browser on this computer (`just docs`).
#
# `docs/` is its own bun toolchain, like `presentation/`, and the two 08 Architecture buttons of
# the web demo already link to http://127.0.0.1:4400/ through window.ARCH_DOCS_BASE in
# static/site/index.html, so the local preview has to answer on exactly that host and port.
# Astro's preview server runs in the foreground on purpose: the pages stay served for as long as
# the terminal is left open, and Ctrl+C stops them.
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
  if [ -n "${ARCH_DOCS_BROWSER:-}" ] && [ "$os" = Darwin ]; then
    open -a "$ARCH_DOCS_BROWSER" "$url" && return 0
  elif [ -n "${ARCH_DOCS_BROWSER:-}" ]; then
    "$ARCH_DOCS_BROWSER" "$url" && return 0
  elif [ "$os" = Darwin ]; then
    open "$url" && return 0
  elif [ -n "${BROWSER:-}" ]; then
    "$BROWSER" "$url" && return 0
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$url" && return 0
  fi
  echo "No browser could be opened; the docs are at $url."
}

cd "$(dirname "$0")/../docs"

# A preview that still runs is the site already on that address, and a second server cannot bind
# the port: open the running one instead of rebuilding or failing on the address. The probe is
# silent: a refused connection here is the normal answer until the preview starts.
if curl -fs -o /dev/null --max-time 1 "$url"; then
  echo "ArchAI docs are already served at $url; opening them in a browser."
  open_docs
  exit 0
fi

# docs/node_modules is gitignored, so a fresh clone installs the locked toolchain first.
if [ ! -d node_modules ]; then
  bun install --frozen-lockfile
fi

bun run build

# The browser opens only once the preview answers, so the page never lands on a refused connection.
# The wait is bounded: a preview that dies must not leave this loop behind.
(
  for _ in $(seq 1 150); do
    if curl -fs -o /dev/null --max-time 1 "$url"; then
      open_docs
      exit 0
    fi
    sleep 0.2
  done
  echo "The docs preview did not answer at $url within 30 seconds." >&2
) &

echo "ArchAI docs served at $url; press Ctrl+C to stop the server."
exec bun run preview --host "$host" --port "$port"
