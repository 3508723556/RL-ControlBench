#!/usr/bin/env python3
"""Validate local links, embedded JSON and accidental path/secret leaks in docs."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINK_PATTERN = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
HTML_LINK_PATTERN = re.compile(r'(?:href|src)="([^"]+)"')
_PRIVATE_HOME = "/" + "home/" + "dai" + "wf"
_PRIVATE_WIN = "C:" + r"[/\\]+Users[/\\]+" + "cow" + "ard&"
LEAK_PATTERN = re.compile(
    "(" + _PRIVATE_HOME + "|" + _PRIVATE_WIN + "|" + "E:" + r"\\\\" + "|" + "ghp" + "_[A-Za-z0-9]{20,})"
)


def check() -> list[str]:
    errors: list[str] = []
    markdown_files = [ROOT / "README.md", ROOT / "README_EN.md", *sorted((ROOT / "docs").glob("*.md"))]
    for md in markdown_files:
        if not md.exists():
            continue
        text = md.read_text(encoding="utf-8")
        for match in LINK_PATTERN.finditer(text):
            target = match.group(1).strip()
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            target = target.split("#")[0].strip("<>")
            if not (md.parent / target).resolve().exists():
                errors.append(f"missing markdown target: {md.relative_to(ROOT)} -> {target}")
        if LEAK_PATTERN.search(text):
            errors.append(f"potential path/secret leak in {md.relative_to(ROOT)}")
    for html in sorted((ROOT / "docs").rglob("*.html")):
        text = html.read_text(encoding="utf-8")
        if html.name == "robustness_interactive.html":
            continue
        for match in HTML_LINK_PATTERN.finditer(text):
            target = match.group(1)
            if target.startswith(("http", "#", "data:")):
                continue
            if not (html.parent / target).resolve().exists():
                errors.append(f"missing html target: {html.relative_to(ROOT)} -> {target}")
        if LEAK_PATTERN.search(text):
            errors.append(f"potential path/secret leak in {html.relative_to(ROOT)}")
    for path in sorted((ROOT / "docs").rglob("*.json")):
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"invalid json: {path.relative_to(ROOT)}: {exc}")
    return errors


def main() -> int:
    errors = check()
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print("docs check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
