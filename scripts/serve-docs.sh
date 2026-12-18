#!/usr/bin/env bash
# Build the documentation site and open it in Zen on this computer (`just docs`).
#
# `docs/` is its own bun toolchain, like `presentation/`, and the two 08 Architecture buttons of
# the web demo already link to http://127.0.0.1:4400/ through window.ARCH_DOCS_BASE in
# static/site/index.html, so the local preview has to answer on exactly that host and port.
# Astro's preview server runs in the foreground on purpose: the pages stay served for as long as
# the terminal is left open, and Ctrl+C stops them.
#
# Requires: bun, and Zen on macOS for the window. The server runs without Zen too; the message
# then names the address instead.
set -euo pipefail

host=127.0.0.1
port=4400
url="http://$host:$port/"

cd "$(dirname "$0")/../docs"

# A preview that still runs is the site already on that address, and a second server cannot bind
# the port: open the running one instead of rebuilding or failing on the address. The probe is
# silent: a refused connection here is the normal answer until the preview starts.
if curl -fs -o /dev/null --max-time 1 "$url"; then
  echo "ArchAI docs are already served at $url; opening them in Zen."
  open -a Zen "$url" || echo "Zen could not be opened; the docs are at $url."
  exit 0
fi

# docs/node_modules is gitignored, so a fresh clone installs the locked toolchain first.
if [ ! -d node_modules ]; then
  bun install --frozen-lockfile
fi

bun run build

# Zen opens only once the preview answers, so the page never lands on a refused connection. The
# wait is bounded: a preview that dies must not leave this loop behind.
(
  for _ in $(seq 1 150); do
    if curl -fs -o /dev/null --max-time 1 "$url"; then
      open -a Zen "$url" || echo "Zen could not be opened; the docs are at $url."
      exit 0
    fi
    sleep 0.2
  done
  echo "The docs preview did not answer at $url within 30 seconds." >&2
) &

echo "ArchAI docs served at $url; press Ctrl+C to stop the server."
exec bun run preview --host "$host" --port "$port"
