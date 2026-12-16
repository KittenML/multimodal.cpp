#!/usr/bin/env python3
"""Check that every model page has the shape of the others: catalog commands only, no build steps."""

import argparse
import json
from pathlib import Path
import re
import sys

# Source builds, conversions and developer tools belong in docs/build.md.
FORBIDDEN = ("cmake ", "multimodal-cli", "--pack")
PULL = re.compile(r"\bmultimodal pull ([A-Za-z0-9._-]+)")


def catalog_names(root):
    names = set()
    for path in sorted((root / "models/catalog").glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        names.update((manifest["id"], *manifest["aliases"]))
    return names


def check_page(root, path, names):
    text = path.read_text(encoding="utf-8")
    errors = []
    pulled = PULL.findall(text)
    if not pulled:
        errors.append("has no `multimodal pull <model>` command")
    for name in pulled:
        if name not in names:
            errors.append(f"pulls {name!r}, which is not a catalog ID or alias")
    for token in FORBIDDEN:
        if token in text:
            errors.append(f"contains {token.strip()!r}; put source builds and developer tools in docs/build.md")
    return [f"{path.relative_to(root).as_posix()}: {error}" for error in errors]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    names = catalog_names(root)
    pages = sorted((root / "docs/models").glob("*.md"))
    if not pages:
        print("error: docs/models contains no model pages", file=sys.stderr)
        return 1
    errors = [error for page in pages for error in check_page(root, page, names)]
    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    if errors:
        return 1
    print(f"Checked {len(pages)} model pages for catalog pull commands and no build steps.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
