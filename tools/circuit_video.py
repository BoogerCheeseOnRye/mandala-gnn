"""The circuit loop, filmed as an exploded stack of every level at once.

The first cut walked the pyramid one level at a time: mesh, then L1, then L2,
each replacing the last. This one keeps all of them on screen together -- L0 in
front, L1 raised and back, L2 further still, with struts from every cell to the
pooled cell it feeds -- so a single frame shows the whole circuit rather than a
tour of it. Attention then lights all three levels at the same time.

Everything drawn is read off a real forward pass and the run's `metrics.json`:
edges, per-level attention, assignments, node counts, gates, the patches, the
wedge r. Nothing is authored. The last act runs one checkpoint more than once,
feeding the finest node states back through the same weights, and shows the
wedge closing over those passes.

    python tools/circuit_video.py --out runs/circuit-explode.mp4
    python tools/circuit_video.py --preview 0.35      # one PNG, one beat
    python tools/circuit_video.py --frames 240 --out /tmp/probe.mp4

The music bed is the promo's own track, time-stretched to this cut's length by
`tools/film_audio.sh`, so the two pieces share an ear.

Fonts are not bundled: pass --font-dir with Archivo Black, Inter and Space Mono
(URLs in docs/circuit-video.md); without them Pillow's default face is used.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mandalanet.data import patches_to_image, recon_example, with_mask  # noqa: E402
from mandalanet.graph import Graph, pool_graph  # noqa: E402
from mandalanet.model import masked_corr  # noqa: E402
from mandalanet.train import Config, build  # noqa: E402

W, H = 1920, 1080
FPS = 60
GLOW_DOWN = 4          # the bloom is accumulated at a quarter res, then blurred

# ---- palette, measured from the promo (docs/promo-style.md) ----------------
BG = (2, 1, 4)
CREAM = (242, 240, 230)
GOLD = (182, 154, 35)
GOLD_LIGHT = (240, 216, 192)
TEAL = (174, 214, 223)
GREY = (122, 128, 142)
DIM = (96, 100, 114)
HEAD_COLORS = [(240, 216, 192), (174, 214, 223), (217, 138, 149), (201, 162, 39)]

# ---- the exploded stack ----------------------------------------------------
# (centre x, centre y, side px, wire alpha, label)
GEOM = [
    (395, 690, 560, 1.00, "L0"),
    (760, 500, 330, 0.78, "L1"),
    (1040, 350, 190, 0.62, "L2"),
]
# a smaller plate needs a brighter wire to read at all, or the back levels
# disappear the moment attention stops lighting them
WIRE = [0.30, 0.46, 0.58]
RADII = [2.5, 2.7, 3.0]

# three checkpoints, one per geometry, so each filmed pass is the one the
# published numbers came from
ACTS = [
    ("hex", "drawings/hex-tessellation.jpg", "runs/main-hex",
     "honeycomb", "203 cells, 6-fold radial edges"),
    ("rings", "drawings/star-mandala.jpg", "runs/main-rings",
     "12 spokes x 5 rings", "concentric rings + radial spokes"),
    ("chart", "drawings/hub-chart.jpg", "runs/main-chart",
     "hub + 4 arms", "hub, long spokes, lens ribs"),
]

SEGS = [("title", 2.2), ("hex", 5.2), ("rings", 5.2), ("chart", 5.2),
        ("loop", 3.8), ("end", 2.4)]


# ---- model side ----------------------------------------------------------
def load_act(kind: str, drawing: str, ckpt: str) -> dict:
    meta = json.load(open(os.path.join(ckpt, "metrics.json")))
    cfg = Config(**{k: v for k, v in meta.get("config", {}).items()
                    if k in Config.__dataclass_fields__})
    model = build(cfg, 17, 16)
    ck = torch.load(os.path.join(ckpt, "model.pt"), map_location="cpu",
                    weights_only=False)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    ex = recon_example(drawing, mesh=kind, mask_ratio=cfg.mask_ratio,
                       n_sectors=cfg.n_sectors, val_sector=cfg.val_sector, seed=0)
    with torch.no_grad():
        out = model(with_mask(ex, ex.wedge_mask))
        passes = out.get("loops") or [out]
        # every pass through the same head, so pass t is what the network would
        # answer if it stopped there
        preds = [model.recon_head(p["node"]).clone() for p in passes]
        rs = [float(masked_corr(p, ex.target, ex.wedge_mask)) for p in preds]

    # the level graphs the pyramid actually built: same pool_graph, same cell
    # schedule as ChaosPyramid.forward, so the sizes here are the model's own
    levels = [{"graph": Graph(torch.zeros(ex.mesh.pos.shape[0], 1), ex.mesh.pos,
                              ex.mesh.edge_index, ex.mesh.edge_type),
               "assign": None}]
    for l in range(out["depth_used"] - 1):
        pooled = pool_graph(levels[l]["graph"], cell=min(0.5, cfg.cell * (2 ** l)))
        if pooled is None:
            break
        coarse, assign = pooled
        levels.append({"graph": coarse, "assign": assign})

    # per-level attention, averaged over that level's blocks: (E_l, heads)
    attn = []
    for l in range(len(levels)):
        ts = [a for a in out["level_alphas"][l] if a.numel()] if \
            l < len(out["level_alphas"]) else []
        attn.append(torch.stack(ts, 0).mean(0) if ts else None)

    wedge = patches_to_image(ex.wedge_mask.float().unsqueeze(-1), ex.mesh.pos_px, 128)
    paper = float(ex.target.mean()) > 0.5      # bright field, dark lines
    fulls = [torch.where(wedge > 0.5, patch_image(p, ex), ex.img) for p in preds]
    errs = [patches_to_image(((p - ex.target).abs()
                              * ex.wedge_mask.float().unsqueeze(-1)),
                             ex.mesh.pos_px, 128) for p in preds]
    cover = patch_image(torch.ones(ex.target.shape[0], 1), ex)
    cover = np.clip((cover.squeeze().numpy() * 255), 0, 255).astype(np.uint8)

    return {"kind": kind, "ex": ex, "model": model, "out": out, "levels": levels,
            "attn": attn, "preds": preds, "pass_r": rs, "fulls": fulls,
            "cover": cover, "wedge": wedge, "paper": paper, "errs": errs,
            "config": cfg, "metrics": meta["metrics"],
            "loop": int(getattr(cfg, "loop", 1))}


def patch_image(patches: torch.Tensor, ex) -> torch.Tensor:
    return patches_to_image(patches, ex.mesh.pos_px, 128)


def level_px(g, idx: int) -> np.ndarray:
    """Each level is normalised by its own extent, so every level fills its
    plate in the stack regardless of how hard pooling shrank it."""
    cx, cy, side = GEOM[idx][0], GEOM[idx][1], GEOM[idx][2]
    p = g.pos.detach().numpy().astype(np.float32)
    s = float(np.abs(p).max()) + 1e-6
    return np.stack([cx + p[:, 0] / s * side / 2, cy + p[:, 1] / s * side / 2], 1)


# ---- frame ---------------------------------------------------------------
def dim(color, a):
    return tuple(int(max(0, min(255, v * a))) for v in color)


def radial_bg() -> Image.Image:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # two warm pools: one behind the stack, a fainter one behind the rail
    g = np.zeros((H, W), np.float32)
    for cx, cy, rad, amp in ((470, 610, 620, 1.0), (1400, 420, 700, 0.42)):
        r = np.sqrt(((xx - cx) / rad) ** 2 + ((yy - cy) / rad) ** 2)
        g += amp * np.clip(1.0 - r, 0.0, 1.0) ** 3.4
    img = np.zeros((H, W, 3), np.float32)
    img[..., 0] = BG[0] + g * 52
    img[..., 1] = BG[1] + g * 21
    img[..., 2] = BG[2] + g * 8
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def vignette_mask() -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H / 2) / (H * 0.62)) ** 2)
    return np.clip(1.16 - r ** 2.1 * 0.85, 0.0, 1.0)[..., None]


class Film:
    def __init__(self, font_dir: str = ""):
        self.bg = radial_bg()
        self.vig = vignette_mask()
        self.grain = (np.random.default_rng(7).standard_normal((H, W, 1))
                      * 3.0).astype(np.float32)
        self.f_mark = self._font(font_dir, "ArchivoBlack-Regular.ttf", 92)
        self.f_h = self._font(font_dir, "ArchivoBlack-Regular.ttf", 40)
        self.f_semi = self._font(font_dir, "Inter%5Bopsz,wght%5D.ttf", 30)
        self.f_body = self._font(font_dir, "Inter%5Bopsz,wght%5D.ttf", 23)
        self.f_label = self._font(font_dir, "SpaceMono-Regular.ttf", 18)
        self.f_num = self._font(font_dir, "SpaceMono-Regular.ttf", 52)

    @staticmethod
    def _font(font_dir: str, name: str, size: int):
        for d in ([font_dir] if font_dir else []) + ["/tmp/fonts"]:
            p = os.path.join(d, name)
            if os.path.exists(p):
                try:
                    return ImageFont.truetype(p, size)
                except OSError:
                    pass
        return ImageFont.load_default(size=size)


class Frame:
    """One frame: an opaque plate plus a quarter-res bloom accumulator."""

    def __init__(self, film: Film):
        self.film = film
        self.im = film.bg.copy()
        self.d = ImageDraw.Draw(self.im)
        self.glow = Image.new("RGB", (W // GLOW_DOWN, H // GLOW_DOWN), (0, 0, 0))
        self.g = ImageDraw.Draw(self.glow)

    def line(self, p0, p1, color, alpha, width=1):
        if alpha <= 0.012:
            return
        box = [float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])]
        self.d.line(box, fill=dim(color, alpha), width=width)
        s = GLOW_DOWN
        self.g.line([box[0] / s, box[1] / s, box[2] / s, box[3] / s],
                    fill=dim(color, min(1.0, alpha * 1.15)), width=max(1, width))

    def dot(self, p, r, color, alpha):
        if alpha <= 0.012:
            return
        x, y = float(p[0]), float(p[1])
        self.d.ellipse([x - r * 2.4, y - r * 2.4, x + r * 2.4, y + r * 2.4],
                       fill=dim(color, alpha * 0.22))
        self.d.ellipse([x - r, y - r, x + r, y + r], fill=dim(color, alpha))
        s = GLOW_DOWN
        self.g.ellipse([(x - r) / s, (y - r) / s, (x + r) / s, (y + r) / s],
                       fill=dim(color, min(1.0, alpha * 1.2)))

    def text(self, xy, s, font, fill, alpha=1.0, tracking=0.0, anchor="la"):
        if alpha <= 0.02:
            return
        if tracking == 0.0:
            self.d.text(xy, s, font=font, fill=dim(fill, alpha), anchor=anchor)
            return
        x, y = xy
        for ch in s:
            self.d.text((x, y), ch, font=font, fill=dim(fill, alpha), anchor=anchor)
            x += font.getlength(ch) + tracking

    def tracked(self, s, font, tracking):
        return sum(font.getlength(c) for c in s) + tracking * max(0, len(s) - 1)

    def ink(self, img128: torch.Tensor, alpha: float, color=GOLD_LIGHT, cover=None):
        """The drawing's ink, tinted, inside the L0 plate -- gold line work on
        black, not the photograph's grey paper."""
        cx, cy, side = GEOM[0][0], GEOM[0][1], GEOM[0][2]
        small = Image.fromarray(
            (img128.clamp(0, 1).squeeze().numpy() * 255).astype(np.uint8)
        ).resize((side, side), Image.LANCZOS)
        ink = 1.0 - np.asarray(small, dtype=np.float32) / 255.0
        ink = np.clip(ink - np.percentile(ink, 12) * 0.7, 0.0, 1.0)
        if cover is not None:
            ink *= np.asarray(Image.fromarray(cover).resize((side, side),
                                                           Image.BILINEAR),
                              np.float32) / 255.0
        ink *= _vig(side)
        x0, y0 = int(cx - side / 2), int(cy - side / 2)
        arr = np.asarray(self.im, dtype=np.float32).copy()
        reg = arr[y0:y0 + side, x0:x0 + side]
        reg += ink[..., None] * np.array(color, np.float32) * alpha
        np.clip(arr, 0, 255, out=arr)
        self.im = Image.fromarray(arr.astype(np.uint8))
        self.d = ImageDraw.Draw(self.im)

    def done(self) -> Image.Image:
        g = self.glow.filter(ImageFilter.GaussianBlur(1.8))
        g = g.resize((W, H), Image.BILINEAR)
        a = np.asarray(self.im, dtype=np.float32)
        out = a + np.asarray(g, dtype=np.float32) * 0.75
        out += self.film.grain
        out *= self.film.vig
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


    def print_plate(self, img128, alpha, cx, cy, side, cover=None, focus=None):
        """The reconstruction as a light plate, the way recon.png shows it.

        Ink-on-black is the film's language, but at tile size two passes of a
        sparse drawing are indistinguishable in it; paper and pencil are not.
        """
        box = (side, side)
        val = np.asarray(Image.fromarray(
            (img128.clamp(0, 1).squeeze().numpy() * 255).astype(np.uint8)
        ).resize(box, Image.LANCZOS), dtype=np.float32) / 255.0
        msk = np.ones_like(val)
        if cover is not None:
            msk = np.asarray(Image.fromarray(cover).resize(box, Image.BILINEAR),
                             dtype=np.float32) / 255.0
        if focus is not None:
            # everything outside the held-out wedge goes quiet: the difference
            # between two passes only exists inside it
            f = np.asarray(Image.fromarray(
                (focus.clamp(0, 1).squeeze().numpy() * 255).astype(np.uint8)
            ).resize(box, Image.BILINEAR), dtype=np.float32) / 255.0
            val = val * (0.16 + 0.84 * f)
        x0, y0 = int(cx - side / 2), int(cy - side / 2)
        arr = np.asarray(self.im, dtype=np.float32).copy()
        reg = arr[y0:y0 + side, x0:x0 + side]
        reg += (val * 0.94)[..., None] * np.array(CREAM, np.float32) * (msk * alpha)[..., None]
        np.clip(arr, 0, 255, out=arr)
        self.im = Image.fromarray(arr.astype(np.uint8))
        self.d = ImageDraw.Draw(self.im)

    def error_plate(self, img128, scale, alpha, cx, cy, side, cover=None):
        """Error inside the wedge, gold on black, on one scale for every pass."""
        box = (side, side)
        v = np.asarray(Image.fromarray(
            (img128.clamp(min=0, max=1).squeeze().numpy() * 255).astype(np.uint8)
        ).resize(box, Image.LANCZOS), dtype=np.float32) / 255.0
        v = np.clip(v / max(scale, 1e-6), 0.0, 1.0) ** 0.62
        msk = np.ones_like(v)
        if cover is not None:
            msk = np.asarray(Image.fromarray(cover).resize(box, Image.BILINEAR),
                             dtype=np.float32) / 255.0
        x0, y0 = int(cx - side / 2), int(cy - side / 2)
        arr = np.asarray(self.im, dtype=np.float32).copy()
        reg = arr[y0:y0 + side, x0:x0 + side]
        reg += (v * msk * alpha)[..., None] * np.array(GOLD_LIGHT, np.float32)
        np.clip(arr, 0, 255, out=arr)
        self.im = Image.fromarray(arr.astype(np.uint8))
        self.d = ImageDraw.Draw(self.im)

    def panel(self, img128, mask128, alpha, cx, cy, side, paper=True):
        """A reconstruction inside its mask, contrast-stretched.

        Ink-on-black at low alpha is right for a backdrop, but the loop tiles
        are the one place where the *difference* between two passes has to be
        legible, so this one clips the field away and keeps the strokes.
        """
        box = (side, side)
        val = np.asarray(Image.fromarray(
            (img128.clamp(0, 1).squeeze().numpy() * 255).astype(np.uint8)
        ).resize(box, Image.LANCZOS), dtype=np.float32) / 255.0
        msk = np.asarray(Image.fromarray(
            (mask128.clamp(0, 1).squeeze().numpy() * 255).astype(np.uint8)
        ).resize(box, Image.BILINEAR), dtype=np.float32) / 255.0
        ink = (1.0 - val) if paper else val
        ink = np.clip((ink - 0.10) * 2.3, 0.0, 1.0) ** 0.85
        x0, y0 = int(cx - side / 2), int(cy - side / 2)
        arr = np.asarray(self.im, dtype=np.float32).copy()
        reg = arr[y0:y0 + side, x0:x0 + side]
        reg += ink[..., None] * np.array(CREAM, np.float32) * (msk * alpha)[..., None]
        np.clip(arr, 0, 255, out=arr)
        self.im = Image.fromarray(arr.astype(np.uint8))
        self.d = ImageDraw.Draw(self.im)


_VIG: dict[int, np.ndarray] = {}


def _vig(n: int) -> np.ndarray:
    if n not in _VIG:
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        c = (n - 1) / 2.0
        r = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / (n / 2.0)
        _VIG[n] = np.clip(1.16 - r * 1.5, 0.0, 1.0) ** 1.15
    return _VIG[n]


# ---- the stack -----------------------------------------------------------
def draw_level(fr: Frame, act: dict, idx: int, wire=1.0, nodes=0.9,
               attn_alpha: float = 0.0, grow: float = 1.0, tint=None):
    """One level of the exploded stack. Plain wire shows the graph; with
    `attn_alpha` the edges this level's own blocks routed are lit instead, so
    attention can be seen on all three plates at the same moment."""
    lv = act["levels"][idx]
    px = level_px(lv["graph"], idx)
    tint = tint or GOLD_LIGHT
    ei = lv["graph"].edge_index
    src, dst = ei[0].numpy(), ei[1].numpy()

    if attn_alpha <= 0.0:
        a = WIRE[idx] * GEOM[idx][3] * wire
        for k in range(len(src)):
            fr.line(px[src[k]], px[dst[k]], tint, a)
    else:
        al = act["attn"][idx]
        if al is None:
            return px
        share = al / al.sum(-1, keepdim=True).clamp(min=1e-12)
        head = share.argmax(1).numpy()
        w = (al.mean(1) / (al.mean(1).max() + 1e-8)).numpy()
        order = np.argsort(-w)
        keep = order[: max(1, int(len(order) * grow))]
        for k in keep:
            ww = float(w[k])
            col = HEAD_COLORS[int(head[k])]
            if ww > 0.55:                      # a wide, faint pass reads as bloom
                fr.line(px[src[k]], px[dst[k]], col, attn_alpha * 0.15, width=7)
            fr.line(px[src[k]], px[dst[k]], col, attn_alpha * (0.34 + 0.66 * ww),
                    width=2 if ww > 0.60 else 1)

    if nodes > 0.02:
        r = RADII[idx]
        for i in range(len(px)):
            fr.dot(px[i], r * (0.75 + 0.25 * nodes), tint,
                   nodes * (0.95 if idx == 0 else 0.80))
    return px


def struts(fr: Frame, act: dict, idx: int, alpha: float, progress: float = 1.0):
    """Every cell of level idx-1 to the pooled cell it feeds: the spine of the
    exploded view, and the thing that makes the arrow of pooling visible."""
    if idx == 0 or idx >= len(act["levels"]):
        return
    assign = act["levels"][idx]["assign"]
    if assign is None:
        return
    fine = level_px(act["levels"][idx - 1]["graph"], idx - 1)
    coarse = level_px(act["levels"][idx]["graph"], idx)
    par = assign.numpy()
    for i in range(0, len(fine), 2):
        if (i * 0.618) % 1.0 > progress:      # struts grow in a scattered order
            continue
        fr.line(fine[i], coarse[par[i]], TEAL, alpha * 0.5)


def particles(fr: Frame, act: dict, t: float, alpha: float, idx: int = 0):
    """Sparks running the edges of one level, deterministic per edge."""
    lv = act["levels"][idx]
    px = level_px(lv["graph"], idx)
    src, dst = lv["graph"].edge_index[0].numpy(), lv["graph"].edge_index[1].numpy()
    n = len(src)
    step = max(1, n // 150)
    for k in range(0, n, step):
        ph = ((t * 0.55) + (k * 0.137) % 1.0) % 1.0
        f = ph * ph * (3 - 2 * ph)                     # ease in/out along the edge
        p = px[src[k]] * (1 - f) + px[dst[k]] * f
        fade = 0.55 + 0.45 * float(np.sin(ph * np.pi))
        fr.dot(p, 2.0, HEAD_COLORS[k % 4], alpha * fade * 0.55)


def pulse_up(fr: Frame, act: dict, t: float, alpha: float):
    """The gated climb: light travelling from the coarsest plate back down to
    the finest, one hop per level."""
    for idx in range(len(act["levels"]) - 1, 0, -1):
        assign = act["levels"][idx]["assign"]
        if assign is None:
            continue
        fine = level_px(act["levels"][idx - 1]["graph"], idx - 1)
        coarse = level_px(act["levels"][idx]["graph"], idx)
        par = assign.numpy()
        for i in range(0, len(fine), 3):
            ph = ((t * 1.1 + idx * 0.22) + (i * 0.31) % 1.0) % 1.0
            p = coarse[par[i]] * (1 - ph) + fine[i] * ph
            fr.dot(p, 2.6, GOLD_LIGHT, alpha * (0.35 + 0.65 * float(np.sin(ph * np.pi))))


def labels(fr: Frame, act: dict, alpha: float = 1.0):
    """Each plate names itself, so the stack reads without the rail."""
    for i, lv in enumerate(act["levels"]):
        cx, cy, side = GEOM[i][0], GEOM[i][1], GEOM[i][2]
        ly = cy + side / 2 + 14 if i == 0 else cy - side / 2 - 34
        fr.text((cx - side / 2, ly),
                f"{GEOM[i][4]}  {lv['graph'].num_nodes} cells",
                fr.film.f_label, GOLD if i == 0 else GREY,
                alpha=alpha * 0.9, tracking=2)


def spine(fr: Frame, alpha: float = 1.0):
    """The axis of the explosion: the plates are one stack, not three graphs."""
    for i in range(len(GEOM) - 1):
        ax, ay = GEOM[i][0], GEOM[i][1]
        bx, by = GEOM[i + 1][0], GEOM[i + 1][1]
        for t in np.linspace(0.0, 1.0, 22):
            fr.dot((ax * (1 - t) + bx * t, ay * (1 - t) + by * t), 1.3, GOLD,
                   alpha * 0.16)


# ---- rail ----------------------------------------------------------------
def rail(fr: Frame, act: dict, beat: str, note: str = "", extra=None):
    x = 1200
    y = 208
    kind = act["kind"].upper()
    fr.text((x, y), kind, fr.film.f_label, GOLD, tracking=6)
    fr.text((x, y + 36), act["label"], fr.film.f_semi, CREAM)
    fr.text((x, y + 74), act["desc"], fr.film.f_body, GREY)
    fr.line((x, y + 116), (x + 664, y + 116), GREY, 0.28)

    fr.text((x, y + 142), beat.upper(), fr.film.f_label, TEAL, tracking=4)
    if note:
        fr.text((x, y + 170), note, fr.film.f_body, DIM)

    # the ladder: every level on screen is one row here, sizes as built
    ly = y + 246
    fr.text((x, ly - 34), "STACK", fr.film.f_label, GREY, tracking=4)
    for i, lv in enumerate(act["levels"]):
        yy = ly + i * 40
        fr.text((x, yy), GEOM[i][4] if i < len(GEOM) else f"L{i}",
                fr.film.f_label, GOLD if i == 0 else GREY)
        fr.text((x + 58, yy), f"{lv['graph'].num_nodes:>4} cells",
                fr.film.f_body, CREAM)
        fr.text((x + 230, yy), f"{lv['graph'].num_edges:>5} edges",
                fr.film.f_body, GREY)

    m = act["metrics"]
    by = 700
    fr.line((x, by - 28), (x + 664, by - 28), GREY, 0.22)
    fr.text((x, by), "HELD-OUT WEDGE r", fr.film.f_label, GREY, tracking=3)
    fr.text((x, by + 26), f"{m['wedge_corr']:.3f}", fr.film.f_num, CREAM)
    fr.text((x + 300, by), "WEDGE MSE", fr.film.f_label, GREY, tracking=3)
    fr.text((x + 300, by + 30), f"{m['wedge_mse']:.5f}", fr.film.f_num, TEAL)
    fr.text((x, by + 106), f"gate {m['gate_mean']:.3f}", fr.film.f_body, GREY)
    fr.text((x + 200, by + 106), f"{m['params']:,} params", fr.film.f_body, GREY)
    if extra:
        fr.text((x, by + 146), extra, fr.film.f_body, DIM)


# ---- shots ---------------------------------------------------------------
def shot_title(film: Film, p: float) -> Image.Image:
    fr = Frame(film)
    a = min(1.0, p * 2.4)
    s = "THE CIRCUIT LOOP"
    tw = fr.tracked(s, film.f_mark, 5)
    fr.text(((W - tw) / 2, 396), s, film.f_mark, CREAM, alpha=a, tracking=5)
    sub = "every layer, on screen at once"
    fr.text(((W - film.f_semi.getlength(sub)) / 2, 520), sub, film.f_semi, GREY,
            alpha=max(0.0, min(1.0, p * 2.4 - 0.7)))
    line = "one forward pass per geometry, its pyramid exploded"
    fr.text(((W - film.f_body.getlength(line)) / 2, 566), line, film.f_body, DIM,
            alpha=max(0.0, min(1.0, p * 2.4 - 1.3)))
    # a thin band of the three plates, as a signpost for the acts to come
    fr.line((620, 660), (1300, 660), GOLD, 0.25 * a)
    return fr.done()


def _shot_act(fr: Frame, act: dict, p: float) -> Frame:
    lv0 = act["levels"][0]
    px0 = level_px(lv0["graph"], 0)

    if p < 0.20:                                     # the exploded stack assembles
        q = p / 0.20
        fr.ink(act["ex"].img, 0.30 * min(1.0, q * 1.6), cover=act["cover"])
        draw_level(fr, act, 0, wire=min(1.0, q * 1.7), nodes=min(1.0, q * 1.9))
        struts(fr, act, 1, 0.30 * max(0.0, q - 0.35))
        draw_level(fr, act, 1, wire=max(0.0, q - 0.45), nodes=max(0.0, q * 1.2 - 0.4))
        struts(fr, act, 2, 0.30 * max(0.0, q - 0.7))
        draw_level(fr, act, 2, wire=max(0.0, q - 0.75), nodes=max(0.0, q * 1.2 - 0.7))
        particles(fr, act, p * 4.0, 0.5 * q, idx=0)
        rail(fr, act, "the pyramid, exploded", "each plate is a pooled level")
        return fr

    if p < 0.44:                                     # attention, all levels at once
        q = (p - 0.20) / 0.24
        fr.ink(act["ex"].img, 0.16, cover=act["cover"])
        grow = 0.18 + 0.82 * q
        for idx in range(len(act["levels"])):
            draw_level(fr, act, idx, attn_alpha=0.95, grow=grow,
                       nodes=0.55 + 0.35 * q)
        for idx in (1, 2):
            struts(fr, act, idx, 0.12)
        particles(fr, act, p * 6.0, 0.45, idx=0)
        rail(fr, act, "attention, every level at once",
             "edge colour = the head carrying it",
             extra=f"{grow:.0%} of edges lit, L0 through L2 at once")
        return fr

    if p < 0.60:                                     # pooling, plate to plate
        q = (p - 0.44) / 0.16
        fr.ink(act["ex"].img, 0.12, cover=act["cover"])
        draw_level(fr, act, 0, wire=0.55, nodes=0.55)
        struts(fr, act, 1, 0.75 * q, progress=min(1.0, q * 1.5))
        draw_level(fr, act, 1, wire=0.5 + 0.5 * q, nodes=0.5 + 0.5 * q)
        struts(fr, act, 2, 0.55 * max(0.0, q - 0.3))
        draw_level(fr, act, 2, wire=max(0.0, q - 0.25), nodes=max(0.0, q - 0.2))
        rail(fr, act, "pooling: cells to cells",
             "every fine cell points at the coarse cell it feeds")
        return fr

    if p < 0.78:                                     # the gated climb
        q = (p - 0.60) / 0.18
        fr.ink(act["ex"].img, 0.12, cover=act["cover"])
        for idx in range(len(act["levels"])):
            draw_level(fr, act, idx, wire=0.45, nodes=0.6 + 0.3 * q)
        for idx in (1, 2):
            struts(fr, act, idx, 0.16)
        pulse_up(fr, act, q, 1.0)
        gates = act["out"].get("gates") or []
        gtxt = f"{float(gates[-1].mean()):.2f}" if len(gates) and gates[-1].numel() else "--"
        rail(fr, act, "the gated climb",
             "h_fine + sigmoid(gate) * h_up, L2 back down to L0",
             extra=f"finest gate {gtxt}")
        return fr

    q = (p - 0.78) / 0.22                              # the patches
    fr.ink(act["ex"].img, 0.10, cover=act["cover"])
    fr.ink(act["fulls"][-1], 0.95 * min(1.0, q * 1.7), color=CREAM, cover=act["cover"])
    draw_level(fr, act, 0, wire=0.30, nodes=0.5)
    draw_level(fr, act, 1, wire=0.18, nodes=0.3)
    draw_level(fr, act, 2, wire=0.12, nodes=0.2)
    rail(fr, act, "the patch head", "the wedge it never trained on")
    return fr


def shot_act(film: Film, act: dict, p: float) -> Image.Image:
    fr = Frame(film)
    _shot_act(fr, act, p)
    labels(fr, act, alpha=min(1.0, p * 3.0))
    spine(fr, alpha=min(1.0, p * 3.0))
    return fr.done()


def shot_loop(film: Film, act: dict, p: float) -> Image.Image:
    """One checkpoint, run three times: the wedge it returns after each pass."""
    fr = Frame(film)
    fr.text((150, 116), "THE CIRCUIT LOOPS", film.f_label, GOLD, tracking=6)
    fr.text((150, 148), "same weights, fed their own output", film.f_semi, CREAM)
    fr.text((150, 190),
            "the finest node states go back through the pyramid; no new parameters",
            film.f_body, DIM)
    fr.text((150, 232), "error inside the held-out wedge, one scale across the three passes",
            film.f_body, DIM, alpha=0.9)

    n = min(3, len(act["fulls"]))
    side = 360
    # one scale across the tiles: pass 1 and pass 3 are read against each other
    scale = max(float(e.max()) for e in act["errs"]) or 1.0
    for i in range(n):
        a = max(0.0, min(1.0, (p - i * 0.17) * 5.0))
        if a <= 0.0:
            continue
        cx, cy = 330 + i * 500, 545
        fr.text((cx - side / 2, cy - side / 2 - 54), f"PASS {i + 1}",
                film.f_label, GOLD if i == 0 else TEAL, tracking=4, alpha=a)
        fr.print_plate(act["fulls"][i], 0.16 * a, cx, cy, side, cover=act["cover"],
                       focus=act["wedge"])
        fr.error_plate(act["errs"][i], scale, a, cx, cy, side, cover=act["cover"])
        fr.text((cx - side / 2, cy + side / 2 + 16),
                f"wedge r {act['pass_r'][i]:.3f}", film.f_semi,
                CREAM if i == 0 else TEAL, alpha=a)
        if i < n - 1:
            fr.dot((cx + side / 2 + 56, cy), 2.2, GREY, 0.8 * a)

    fr.text((150, 806), "TRAINED LOOP DEPTH, HONEYCOMB, TWO SEEDS, 400 STEPS",
            film.f_label, GREY, tracking=3)
    fr.text((150, 836), "loop 1   0.896      loop 2   0.936      loop 3   0.931",
            film.f_semi, CREAM, alpha=min(1.0, max(0.0, (p - 0.30) * 3.0)))
    fr.text((150, 898),
            "a second training pass buys +0.040 r; a third sits inside the seed spread",
            film.f_body, GREY, alpha=min(1.0, max(0.0, (p - 0.45) * 3.0)))
    fr.text((150, 932),
            "on the 25-cell diamond the head is already at 0.99, so looping has nothing to win",
            film.f_body, DIM, alpha=min(1.0, max(0.0, (p - 0.62) * 3.0)))
    return fr.done()


def shot_end(film: Film, acts: list[dict], p: float) -> Image.Image:
    fr = Frame(film)
    a = min(1.0, p * 2.6)
    s = "MANDALA-GNN"
    tw = fr.tracked(s, film.f_mark, 6)
    fr.text(((W - tw) / 2, 380), s, film.f_mark, CREAM, alpha=a, tracking=6)
    sub = "one 405,342-parameter network, three geometries, no retraining per drawing"
    fr.text(((W - film.f_semi.getlength(sub)) / 2, 500), sub, film.f_semi, GREY,
            alpha=max(0.0, min(1.0, p * 2.6 - 0.6)))
    xs = [460, 960, 1460]
    for i, act in enumerate(acts[:3]):
        x = xs[i]
        fr.text((x, 600), act["kind"].upper(), film.f_label, GOLD, tracking=4,
                anchor="ma", alpha=a)
        fr.text((x, 628), f"r {act['metrics']['wedge_corr']:.3f}", film.f_num,
                CREAM, anchor="ma", alpha=a)
    url = "boogercheeseonrye.github.io/mandala-gnn"
    fr.text(((W - film.f_body.getlength(url)) / 2, 810), url, film.f_body, GOLD,
            alpha=max(0.0, min(1.0, p * 2.6 - 1.1)))
    return fr.done()


def shot_loop_fallback(film: Film, p: float) -> Image.Image:
    fr = Frame(film)
    fr.text((150, 500), "no loop checkpoint found", film.f_semi, CREAM)
    return fr.done()


# the loop act needs a plate painter at arbitrary position; the frame's own
# `ink` is pinned to the L0 plate, so this one takes the box
def _ink_at(self, img128, alpha, cover, cx, cy, side):
    small = Image.fromarray(
        (img128.clamp(0, 1).squeeze().numpy() * 255).astype(np.uint8)
    ).resize((side, side), Image.LANCZOS)
    ink = 1.0 - np.asarray(small, dtype=np.float32) / 255.0
    ink = np.clip(ink - np.percentile(ink, 12) * 0.7, 0.0, 1.0)
    ink *= np.asarray(Image.fromarray(cover).resize((side, side), Image.BILINEAR),
                      np.float32) / 255.0
    ink *= _vig(side)
    x0, y0 = int(cx - side / 2), int(cy - side / 2)
    arr = np.asarray(self.im, dtype=np.float32).copy()
    reg = arr[y0:y0 + side, x0:x0 + side]
    reg += ink[..., None] * np.array(CREAM, np.float32) * alpha
    np.clip(arr, 0, 255, out=arr)
    self.im = Image.fromarray(arr.astype(np.uint8))
    self.d = ImageDraw.Draw(self.im)


Frame.ink_at = _ink_at


# ---- render --------------------------------------------------------------
def render(args) -> None:
    film = Film(args.font_dir)
    acts = {k: load_act(k, d, c) for k, d, c, _, _ in ACTS}
    for k, act in acts.items():
        act["label"] = next(a[3] for a in ACTS if a[0] == k)
        act["desc"] = next(a[4] for a in ACTS if a[0] == k)

    loop_act = None
    if os.path.exists(os.path.join(args.loop_ckpt, "model.pt")):
        loop_act = load_act("hex", "drawings/hex-tessellation.jpg", args.loop_ckpt)
        print(f"loop act: {args.loop_ckpt} passes={len(loop_act['fulls'])} "
              f"r={[round(r, 3) for r in loop_act['pass_r']]}")

    def at(t: float):
        acc = 0.0
        for name, secs in SEGS:
            if t < acc + secs or name == SEGS[-1][0]:
                p = max(0.0, min(1.0, (t - acc) / secs))
                if name == "title":
                    return shot_title(film, p)
                if name == "loop":
                    return shot_loop(film, loop_act, p) if loop_act else shot_loop_fallback(film, p)
                if name == "end":
                    return shot_end(film, [acts[k] for k, *_ in ACTS], p)
                return shot_act(film, acts[name], p)
            acc += secs
        raise ValueError(t)

    if args.preview:
        for t in [float(v) for v in args.preview.split(",")]:
            path = os.path.join(args.out.rsplit("/", 1)[0], f"prev-{t:05.2f}.png")
            at(t).save(path)
            print("preview ->", path)
        return

    segs = [x for x in SEGS if not args.only or x[0] == args.only]
    total = int(sum(s for _, s in segs) * args.fps)
    print(f"{total} frames at {args.fps} fps -> {args.out}")
    cmd = [args.ffmpeg, "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(args.fps), "-i", "-", "-an",
           "-c:v", "libx264", "-preset", args.preset, "-crf", str(args.crf),
           "-pix_fmt", "yuv420p", "-profile:v", "high", "-level", "4.2",
           "-movflags", "+faststart", args.out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    written = 0
    for name, secs in segs:
        n = int(secs * args.fps)
        for i in range(n):
            p = i / max(1, n - 1)
            t = (written + i) / args.fps
            if name == "title":
                img = shot_title(film, p)
            elif name == "loop":
                img = shot_loop(film, loop_act, p) if loop_act else shot_loop_fallback(film, p)
            elif name == "end":
                img = shot_end(film, [acts[k] for k, *_ in ACTS], p)
            else:
                img = shot_act(film, acts[name], p)
            proc.stdin.write(img.tobytes())
            written += 1
            if args.frames and written >= args.frames:
                break
        if args.frames and written >= args.frames:
            break
    proc.stdin.close()
    proc.wait()
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB, "
          f"{written} frames)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="runs/circuit-explode.mp4")
    ap.add_argument("--fps", type=int, default=FPS)
    ap.add_argument("--crf", type=int, default=21)
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--font-dir", default=os.environ.get("MANDALA_FONTS", "/tmp/fonts"))
    ap.add_argument("--loop-ckpt", default="runs/loop-hex/loop3-s0")
    ap.add_argument("--frames", type=int, default=0, help="stop after N frames")
    ap.add_argument("--only", default="", help="render just one segment, e.g. loop")
    ap.add_argument("--preview", default="",
                    help="comma-separated seconds; writes one PNG per time and exits")
    ap.add_argument("--ffmpeg", default=os.environ.get(
        "MANDALA_FFMPEG",
        "/workspace/chats/629a7279c76888d770b5fe28/.venv/lib/python3.12/"
        "site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2"))
    render(ap.parse_args())


if __name__ == "__main__":
    main()
