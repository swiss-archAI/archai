#!/usr/bin/env python3
"""Resolve and persist the staging Ricochet content.id.

`resolve` reads `ricochet app list -F json` from stdin and writes the matching item's
id into the staging toml when the file has none yet. `save` copies the deployed toml
back to the staging toml after a first deploy created the item, or prints the
existing id. Usage: staging_id.py resolve <staging_toml> | save <staging_toml> <deployed_toml>
"""
import json
import pathlib
import re
import sys

SLUG = "archai-demo-staging"
NAME = "ArchAI demo (staging)"
ID_RE = re.compile(r'^[ \t]*id[ \t]*=[ \t]*"([^"]+)"', re.M)


def content_id(text):
    match = ID_RE.search(text)
    return match.group(1) if match else ""


def resolve(path):
    toml_path = pathlib.Path(path)
    text = toml_path.read_text(encoding="utf-8")
    if content_id(text):
        print("staging content.id already committed")
        return 0
    raw = sys.stdin.read()
    try:
        items = json.loads(raw) if raw.strip() else []
    except Exception:
        items = []
    if not isinstance(items, list):
        items = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("slug") == SLUG or item.get("name") == NAME:
            item_id = item.get("id")
            if not item_id:
                continue
            toml_path.write_text(text.replace("[content]\n", f'[content]\nid = "{item_id}"\n', 1), encoding="utf-8")
            print(f"resolved existing staging content.id {item_id}")
            return 0
    print("no existing staging item; first deploy will create it")
    return 0


def save(staging_path, deployed_path):
    staging = pathlib.Path(staging_path)
    text = staging.read_text(encoding="utf-8")
    existing = content_id(text)
    if existing:
        print(existing)
        return 0
    deployed = pathlib.Path(deployed_path).read_text(encoding="utf-8")
    created = content_id(deployed)
    if not created:
        print("deployed _ricochet.toml has no content.id", file=sys.stderr)
        return 1
    staging.write_text(deployed, encoding="utf-8")
    print(f"created:{created}")
    return 0


def main(argv):
    if len(argv) == 3 and argv[1] == "resolve":
        return resolve(argv[2])
    if len(argv) == 4 and argv[1] == "save":
        return save(argv[2], argv[3])
    print("usage: staging_id.py resolve <staging_toml> | save <staging_toml> <deployed_toml>", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
