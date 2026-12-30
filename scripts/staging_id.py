#!/usr/bin/env python3
"""Resolve and persist a Ricochet content.id for a target toml.

`resolve` reads `ricochet app list -F json` from stdin and writes the matching
item's id into the target toml when the file has none yet. `save` copies the
deployed toml back to the target toml after a first deploy created the item,
or prints the existing id.
Usage:
  staging_id.py resolve <target_toml> <slug> <name>
  staging_id.py save <target_toml> <deployed_toml>
"""
import json
import pathlib
import re
import sys

ID_RE = re.compile(r'^[ \t]*id[ \t]*=[ \t]*"([^"]+)"', re.M)


def content_id(text: str) -> str:
    match = ID_RE.search(text)
    return match.group(1) if match else ""


def resolve(path: str, slug: str, name: str) -> int:
    toml_path = pathlib.Path(path)
    text = toml_path.read_text(encoding="utf-8")
    if content_id(text):
        print(f"content.id already committed in {path}")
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
        if item.get("slug") == slug or item.get("name") == name:
            item_id = item.get("id")
            if not item_id:
                continue
            toml_path.write_text(text.replace("[content]\n", f'[content]\nid = "{item_id}"\n', 1), encoding="utf-8")
            print(f"resolved existing content.id {item_id}")
            return 0
    print("no existing content item; first deploy will create it")
    return 0


def save(target_path: str, deployed_path: str) -> int:
    target = pathlib.Path(target_path)
    text = target.read_text(encoding="utf-8")
    existing = content_id(text)
    if existing:
        print(existing)
        return 0
    deployed = pathlib.Path(deployed_path).read_text(encoding="utf-8")
    created = content_id(deployed)
    if not created:
        print(f"deployed {deployed_path} has no content.id", file=sys.stderr)
        return 1
    target.write_text(deployed, encoding="utf-8")
    print(f"created:{created}")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) == 5 and argv[1] == "resolve":
        return resolve(argv[2], argv[3], argv[4])
    if len(argv) == 4 and argv[1] == "save":
        return save(argv[2], argv[3])
    print("usage: staging_id.py resolve <target_toml> <slug> <name> | save <target_toml> <deployed_toml>", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
