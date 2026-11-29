"""Turn a raw drawing (photo or page) into a 128 px working image.

The repo's drawings are committed at the resolution the model trains on, so a
5 MB phone photo never enters git. This tool does the crop, the flattening and
the resize once, and writes what it did to `drawings/art.json` so the step can
be re-run or audited later.

    # crop by hand: centre and side as fractions, same convention as data.CROPS
    python tools/prep_art.py --src ~/art/20180413_155011.jpg --name star-8-mandala \
        --crop 0.42,0.44,0.30 --drive-id 1YAlK8uSKqtsm6jlpjhQSYYi7zY3FTNdU

    # let the ink decide the crop (paper on a plain background)
    python tools/prep_art.py --src ~/art/20180413_154942.jpg --name diamond-mandala --auto

    # look at the crop before committing to it
    python tools/prep_art.py --src ... --name ... --auto --preview .scratch/x.png

`--auto` finds the ink's bounding box from row/column ink profiles at 512 px
and squares it with `--margin`. Thin shapes (a single star) crop fine; a page of
scattered motifs crops to the motifs' extent, which is usually what you want.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = "drawings/art.json"


def load_gray(src: str) -> Image.Image:
    """RGB or RGBA -> 8-bit grey on white. Pages arrive with a transparent
    background, which would otherwise read as black."""
    im = Image.open(src)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        im = bg
    return im.convert("L")


def ink_box(img: Image.Image, thr: int = 28, frac: float = 0.02) -> tuple[float, float, float, float]:
    """Bounding box of the ink, in normalised (l, t, r, b) coordinates.

    Local contrast, not a global threshold: these are photos of paper on a wall,
    so the paper is not pure white and a fixed cutoff either misses the drawing
    or takes the whole frame. A pixel counts as ink when it is `thr` levels
    darker than its own blurred surroundings, which ignores shadows, the wall
    and vignetting.

    Profiles rather than connected components: a dust speck or a strip of tape
    contributes too few dark pixels to move a row over `frac` of the maximum,
    which is enough to ignore them without a labelling pass.
    """
    small = img.resize((512, int(512 * img.height / img.width)), Image.LANCZOS)
    a = np.asarray(small, dtype=np.float32)
    bg = np.asarray(small.filter(ImageFilter.GaussianBlur(radius=max(4, small.width // 40))),
                    dtype=np.float32)
    dark = ((bg - a) > thr).astype(np.float32)
    rows, cols = dark.sum(1), dark.sum(0)
    ys = np.nonzero(rows > frac * max(rows.max(), 1))[0]
    xs = np.nonzero(cols > frac * max(cols.max(), 1))[0]
    if not len(ys) or not len(xs):
        raise SystemExit("prep_art: found no ink; pass --crop instead")
    h, w = a.shape
    return xs[0] / w, ys[0] / h, (xs[-1] + 1) / w, (ys[-1] + 1) / h


def auto_crop(img: Image.Image, margin: float, frac: float = 0.25) -> tuple[float, float, float]:
    """Squarest possible crop around the ink, as (cx, cy, side) like data.CROPS.
    `side` is a fraction of the image *width*, and `cy` of the height."""
    l, t, r, b = ink_box(img, frac=frac)
    w, h = img.size
    side_px = max((r - l) * w, (b - t) * h) * (1.0 + margin)
    side_px = min(side_px, w)
    cx = (l + r) / 2.0 * w
    cy = (t + b) / 2.0 * h
    # keep the square inside the frame
    cx = min(max(cx, side_px / 2), w - side_px / 2)
    cy = min(max(cy, side_px / 2), h - side_px / 2)
    return cx / w, cy / h, side_px / w


def apply_crop(img: Image.Image, cx: float, cy: float, side: float) -> Image.Image:
    w, h = img.size
    s = side * w
    left, top = cx * w - s / 2, cy * h - s / 2
    return img.crop((int(round(left)), int(round(top)),
                     int(round(left + s)), int(round(top + s))))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, help="raw image (photo or page)")
    p.add_argument("--name", required=True, help="output stem, e.g. star-8-mandala")
    p.add_argument("--crop", default="", help="cx,cy,side as fractions (see data.CROPS)")
    p.add_argument("--auto", action="store_true", help="crop to the ink's bounding box")
    p.add_argument("--margin", type=float, default=0.06,
                   help="padding added by --auto, as a fraction of the ink box")
    p.add_argument("--ink-frac", type=float, default=0.25,
                   help="a row/column counts as ink when its dark-pixel count is "
                        "above this fraction of the busiest row/column; lower picks "
                        "up fainter strokes, higher ignores stray marks")
    p.add_argument("--size", type=int, default=128, help="working resolution")
    p.add_argument("--hi", type=int, default=0,
                   help="also write a large version at this size (e.g. 512)")
    p.add_argument("--out", default="drawings", help="where the drawing goes")
    p.add_argument("--preview", default="", help="write a side-by-side crop preview here")
    p.add_argument("--drive-id", default="", help="source file id, for provenance")
    p.add_argument("--source-url", default="", help="where the source came from")
    p.add_argument("--note", default="", help="what the drawing is")
    a = p.parse_args()

    img = load_gray(a.src)
    if a.crop:
        cx, cy, side = (float(v) for v in a.crop.split(","))
        how = "manual"
    elif a.auto:
        cx, cy, side = auto_crop(img, a.margin, a.ink_frac)
        how = "auto"
    else:
        cx, cy, side = 0.5, 0.5, 1.0
        how = "none"

    crop = apply_crop(img, cx, cy, side)
    crop = ImageOps.autocontrast(crop, cutoff=1)
    out_img = crop.resize((a.size, a.size), Image.LANCZOS)

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.name}.png")
    out_img.save(path, optimize=True)
    sha = hashlib.sha256(out_img.tobytes()).hexdigest()[:16]

    if a.hi:
        hi_dir = os.path.join(a.out, "hi")
        os.makedirs(hi_dir, exist_ok=True)
        crop.resize((a.hi, a.hi), Image.LANCZOS).save(
            os.path.join(hi_dir, f"{a.name}-{a.hi}.png"), optimize=True)

    if a.preview:
        os.makedirs(os.path.dirname(a.preview) or ".", exist_ok=True)
        big = out_img.resize((out_img.width * 3, out_img.height * 3), Image.NEAREST)
        flat = img.copy()
        w, h = flat.size
        s = side * w
        left, top = cx * w - s / 2, cy * h - s / 2
        frame = flat.copy()
        ImageDraw.Draw(frame).rectangle(
            [left, top, left + s, top + s], outline=0, width=max(2, w // 200))
        frame.thumbnail((big.height * 3 // 2, big.height))
        sheet = Image.new("L", (frame.width + big.width, max(frame.height, big.height)), 255)
        sheet.paste(frame, (0, 0))
        sheet.paste(big, (frame.width, 0))
        sheet.save(a.preview)

    arr = np.asarray(out_img, dtype=np.float32) / 255.0
    entry = {
        "source": os.path.basename(a.src),
        "drive_id": a.drive_id,
        "source_url": a.source_url,
        "crop": {"cx": round(cx, 4), "cy": round(cy, 4), "side": round(side, 4), "how": how},
        "size": a.size,
        "ink_mean": round(float(1.0 - arr.mean()), 4),
        "sha256": sha,
        "note": a.note,
    }
    mpath = os.path.join(a.out, "art.json")
    manifest = {}
    if os.path.exists(mpath):
        with open(mpath) as f:
            manifest = json.load(f)
    manifest[a.name] = entry
    with open(mpath, "w") as f:
        json.dump(dict(sorted(manifest.items())), f, indent=2)

    print(f"{path}: {a.size}x{a.size}, ink {entry['ink_mean']:.3f}, "
          f"crop ({cx:.3f}, {cy:.3f}, {side:.3f}) via {how}")
    if a.preview:
        print(f"preview: {a.preview}")


if __name__ == "__main__":
    sys.exit(main())
