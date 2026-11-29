#!/usr/bin/env python3
"""Fail if the published page points at a file that is not there.

The site is served straight out of `docs/` by GitHub Pages, so a renamed video
or poster is a 404 in production and nothing else notices. This checks every
local `src` / `href` / `poster` in `docs/index.html` against the disk, and that
every media file under `docs/img/` is actually referenced (an orphan is dead
weight in a repo where the promo alone is 21 MB).

    python tools/check_pages.py
"""
from __future__ import annotations

import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")
INDEX = os.path.join(DOCS, "index.html")


def main() -> int:
    pages = sorted(glob.glob(os.path.join(DOCS, "*.html")))
    refs = []
    for page in pages:
        refs += re.findall(r'(?:src|href|poster)="([^"]+)"',
                           open(page, encoding="utf-8").read())
    local = [r for r in refs if not r.startswith(("http", "#", "mailto", "data:"))]

    missing = [r for r in local
               if not os.path.exists(os.path.join(DOCS, r.split("?")[0].split("#")[0]))]
    for r in missing:
        print(f"missing: docs/{r}")
    print(f"{len(pages)} pages, {len(local)} local references, {len(missing)} missing")

    media = sorted(f for f in os.listdir(os.path.join(DOCS, "img"))
                   if f.endswith((".mp4", ".jpg", ".png")))
    used = {os.path.basename(r) for r in local}
    orphans = [f for f in media if f not in used]
    for f in orphans:
        print(f"unreferenced: docs/img/{f}")

    total = sum(os.path.getsize(os.path.join(DOCS, "img", f)) for f in media) / 1e6
    print(f"{len(media)} media files, {total:.1f} MB under docs/img")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
