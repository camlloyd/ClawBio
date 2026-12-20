#!/usr/bin/env python3
"""figure-forensics: find duplicated (copied or mirrored) regions inside one figure image."""
from __future__ import annotations

import argparse
import base64
import html
import io
import itertools
import json
import warnings
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, UnidentifiedImageError
from scipy import ndimage

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from clawbio.common.checksums import sha256_file  # noqa: E402
from clawbio.common.report import generate_report_footer, skill_version, write_result_json  # noqa: E402
from clawbio.common.reproducibility import (  # noqa: E402
    ReproCommand,
    ReproPath,
    write_checksums,
    write_environment_yml,
    write_portable_commands_sh,
)
from clawbio.common.textio import write_text_lf  # noqa: E402

SKILL_DIR = Path(__file__).resolve().parent
DEMO = SKILL_DIR / "demo" / "synthetic_blot.png"
# Reported kinds. "rot90" covers a quarter turn either way: which region is the original is unknowable.
TRANSFORMS = ("shift", "hflip", "vflip", "rot180", "rot90")
# Block transforms on the last two axes; index 5 (rot270) is only a lookup key, folded into rot90.
OPS = (
    lambda a: a, lambda a: a[..., ::-1], lambda a: a[..., ::-1, :], lambda a: a[..., ::-1, ::-1],
    lambda a: np.rot90(a, 1, axes=(-2, -1)), lambda a: np.rot90(a, -1, axes=(-2, -1)),
)
# Distinguishable with common colour-vision deficiencies.
# Okabe-Ito orange, blue, reddish purple, bluish green
COLOURS = ((230, 159, 0), (0, 114, 178), (204, 121, 167), (0, 158, 115))
VIEW_MAX = 1600  # longest side of the comparison views and the grain check, in pixels


def load_grey(path: Path | str) -> np.ndarray:
    try:
        with Image.open(path) as im:
            return np.asarray(im.convert("L"))
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"{Path(path).name}: not a readable image") from exc


def _box_mean(a: np.ndarray, k: int) -> np.ndarray:
    """Mean of every k x k window (valid positions only)."""
    c = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def _self_mad(g: np.ndarray, block: int) -> np.ndarray:
    """Per block, the smallest mean |difference| between the block and itself moved 1 px
    across, down or diagonally. Low means edge, gradient or flat fill, which match anywhere along them."""
    h, w = g.shape
    best = np.full((h - block + 1, w - block + 1), np.inf)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        d = np.full_like(g, 255.0)  # a shift that leaves the image counts as different
        a = (slice(0, h - dy), slice(max(0, -dx), w - max(0, dx)))
        b = (slice(dy, h), slice(max(0, dx), w - max(0, -dx)))
        d[a] = np.abs(g[a] - g[b])
        best = np.minimum(best, _box_mean(d, block))
    return best


def scan(img: np.ndarray, block: int = 16, cell: int = 4, quant: int = 8, min_std: float = 4.0,
         max_group: int = 6, max_mad: float = 2.0, min_blocks: int = 30) -> list[dict]:
    """Block-matching copy-move detection (Fridrich et al. 2003), plus mirrored and
    quarter/half-turn rotated copies."""
    g = img.astype(np.float64)
    if min(g.shape) < block:
        return []
    ny, nx = g.shape[0] - block + 1, g.shape[1] - block + 1
    n = block // cell
    cm = _box_mean(g, cell)
    feats = np.stack([cm[i * cell:i * cell + ny, j * cell:j * cell + nx]
                      for i in range(n) for j in range(n)], axis=-1)
    std = np.sqrt(np.maximum(_box_mean(g * g, block) - _box_mean(g, block) ** 2, 0))
    # Flat blocks match everywhere. Blocks touching page white are labels, text or panel frames:
    # rendered without noise, two drawings of them are identical, so a match there means nothing.
    on_page = _box_mean((g >= 250).astype(np.float64), block) > 0
    ys, xs = np.nonzero((std >= min_std) & ~on_page)
    if ys.size < 2:
        return []
    q = np.floor(feats[ys, xs] / quant).astype(np.uint8).reshape(-1, n, n)
    keys = np.concatenate([op(q).reshape(len(ys), -1) for op in OPS])
    tags = np.repeat(np.arange(len(OPS)), len(ys))
    idx = np.tile(np.arange(len(ys)), len(OPS))
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    # Big groups are gradients, text or texture, not a copy.
    keep = np.nonzero((counts[inv] >= 2) & (counts[inv] <= max_group))[0]
    keep = keep[np.argsort(inv[keep], kind="stable")]
    cand = set()
    for grp in np.split(keep, np.nonzero(np.diff(inv[keep]))[0] + 1):
        for e1, e2 in itertools.combinations(grp, 2):
            t1, t2, i1, i2 = tags[e1], tags[e2], idx[e1], idx[e2]
            if (t1 and t2) or i1 == i2:
                continue  # two transformed entries repeat a pair found through an untransformed one
            if t1:
                t1, t2, i1, i2 = t2, t1, i2, i1
            # Now block i1 equals OPS[t2] applied to block i2.
            if t2 == 5:  # i1 = rot270(i2) means i2 = rot90(i1)
                cand.add((4, int(i2), int(i1)))
            elif t2 == 4:
                cand.add((4, int(i1), int(i2)))
            else:
                # Symmetric kinds: vflip pairs are ordered by x, others by y, so one copy
                # never splits into two clusters.
                order = (lambda i: (xs[i], ys[i])) if t2 == 2 else (lambda i: (ys[i], xs[i]))
                a, b = sorted((i1, i2), key=order)
                cand.add((int(t2), int(a), int(b)))
    if not cand:
        return []
    t, a, b = np.array(sorted(cand)).T
    ya, xa, yb, xb = ys[a], xs[a], ys[b], xs[b]
    blocks = np.lib.stride_tricks.sliding_window_view(img.astype(np.float32), (block, block))
    # shortcut: holds every candidate pair's pixels at once; chunk this if huge figures run out of memory.
    pa, pb = blocks[ya, xa], blocks[yb, xb].copy()
    for k in range(1, len(TRANSFORMS)):
        pb[t == k] = OPS[k](pb[t == k])  # block a should equal OPS[t] of block b
    mad = np.abs(pa - pb).mean(axis=(1, 2))
    selfm = _self_mad(g, block)
    # Two drawings of one shape (edge, corner, band end) differ by the image's noise; a real copy
    # carries its noise along. So a pair must match clearly better than the noise floor (median
    # 1 px self-difference) and than either block matches itself moved 1 px.
    floor = np.minimum(selfm[ya, xa], selfm[yb, xb])
    noise = np.median(selfm)
    if noise >= 0.5:  # a noise-free (rendered or cleaned) image has no noise to fingerprint a copy
        floor = np.minimum(floor, noise)
    ok = ((mad <= max_mad) & (2 * mad < floor)
          & (np.maximum(abs(yb - ya), abs(xb - xa)) >= block))
    # Each kind keeps two numbers constant over every block pair of one copy: an offset for a
    # shift, a mirror axis (sum) for a flip, both sums for a half turn, mixed for a quarter turn.
    g1 = np.select([t == 2, t == 3, t == 4], [ya + yb, ya + yb, ya + xb], yb - ya)
    g2 = np.select([t == 1, t == 3, t == 4], [xa + xb, xa + xb, xa - yb], xb - xa)
    geom = np.stack([t, g1, g2], axis=1)[ok]
    t, ya, xa, yb, xb = t[ok], ya[ok], xa[ok], yb[ok], xb[ok]
    findings = []
    groups, ginv, gcount = np.unique(geom, axis=0, return_inverse=True, return_counts=True)
    for k in np.nonzero(gcount >= min_blocks)[0]:
        m = np.nonzero(ginv.ravel() == k)[0]
        if groups[k][0] == 3:
            # Half-turn pairs share only a centre, so no fixed order puts each end in its own
            # region. Split along the axis the two regions lie on instead.
            d = np.stack([ya[m] - yb[m], xa[m] - xb[m]], axis=1).astype(np.float64)
            u = np.linalg.svd(d, full_matrices=False)[2][0]
            u = -u if (u[0], u[1]) < (0, 0) else u
            s = m[d @ u > 0]  # put the end nearer -u in region a
            ya[s], yb[s], xa[s], xb[s] = yb[s], ya[s].copy(), xb[s], xa[s].copy()
        findings.append({
            "transform": TRANSFORMS[groups[k][0]],
            "pairs": int(gcount[k]),
            "region_a": [int(xa[m].min()), int(ya[m].min()), int(xa[m].max()) + block, int(ya[m].max()) + block],
            "region_b": [int(xb[m].min()), int(yb[m].min()), int(xb[m].max()) + block, int(yb[m].max()) + block],
        })
    return sorted(findings, key=lambda f: (-f["pairs"], f["region_a"], f["region_b"]))


def draw_overlay(path: Path, findings: list[dict], dest: Path, patches: list[dict] = (),
                 seams: list[dict] = ()) -> None:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
    draw = ImageDraw.Draw(rgb)
    width = max(2, max(rgb.size) // 800)
    boxes = [(f"{n}{label}", box, colour) for n, f in enumerate(findings, start=1)
             for label, box, colour in (("a", f["region_a"], COLOURS[0]), ("b", f["region_b"], COLOURS[1]))]
    boxes += [(f"S{n}", p["region"], COLOURS[2]) for n, p in enumerate(patches, start=1)]
    boxes += [(f"L{n}", s["region"], COLOURS[3]) for n, s in enumerate(seams, start=1)]
    for label, box, colour in boxes:
        draw.rectangle([box[0], box[1], box[2] - 1, box[3] - 1], outline=colour, width=width)
        draw.text((box[0] + 3, box[1] + 2), label, fill=colour)
    dest.parent.mkdir(parents=True, exist_ok=True)
    rgb.save(dest)


def views(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """For comparing by eye: the original (scaled to VIEW_MAX); high-pass, the pixel minus its 5x5
    median (painted areas lose the film's grain); and starting black and white points for a levels
    stretch, the 1st/99th percentile of the non-white pixels (shows faint smears and brush strokes)."""
    original, dev = _scaled(img, VIEW_MAX)
    content = original[original < 250]
    lo, hi = (round(v) for v in np.percentile(content, [1, 99])) if content.size else (0, 255)
    lo = min(lo, 254)
    highpass = np.clip(128 + dev * 8, 0, 255).astype(np.uint8)
    return original, highpass, (lo, max(hi, lo + 1))


def _scaled(img: np.ndarray, longest: int) -> tuple[np.ndarray, np.ndarray]:
    """The image shrunk so its longest side is at most `longest`, and each pixel minus its 5x5 median."""
    im = Image.fromarray(img)
    if max(img.shape) > longest:
        s = longest / max(img.shape)
        im = im.resize((max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))), Image.LANCZOS)
    g = np.asarray(im)
    return g, g.astype(np.float64) - np.asarray(im.filter(ImageFilter.MedianFilter(5)), np.float64)


def _page(g: np.ndarray) -> np.ndarray:
    """The page around the figure: near-white pixels, plus perfectly flat areas of any shade that touch the
    image border on at least 3 sides, within 8 px (some figures sit on a grey page). A retouch, even at the panel's
    edge, does not span the image like that."""
    flat = (ndimage.maximum_filter(g, 3).astype(np.int16) - ndimage.minimum_filter(g, 3)) <= 1
    lab, _ = ndimage.label(flat, np.ones((3, 3), bool))
    # Within one JPEG block (8 px) of each side: a figure's edge often rings a few grey levels.
    sides = [set(np.unique(s)) for s in (lab[:8], lab[-8:], lab[:, :8], lab[:, -8:])]
    sizes = np.bincount(lab.ravel())
    border = [k for k in set.union(*sides) if k]
    keep = [k for k in border if sizes[k] >= 0.01 * g.size and sum(k in s for s in sides) >= 3]
    # Text labels cut the page into pieces that touch only one side: same shade as the page, so page too.
    shades = ndimage.median(g, lab, keep) if keep else []
    shades = np.atleast_1d(shades)
    keep += [k for k in border if k not in keep and np.any(np.abs(ndimage.median(g, lab, k) - shades) <= 2)]
    return (g >= 250) | np.isin(lab, keep)


def _tiles(g: np.ndarray, dev: np.ndarray, tile: int, min_tiles: int):
    """Per tile: grain (mean |pixel - 5x5 median|), usable (no page, not saturated), the figure's median
    grain, and inside the film. None when there is too little to judge or no grain at all (rendered)."""
    ny, nx = g.shape[0] // tile, g.shape[1] // tile
    if ny * nx == 0:
        return None

    def tiles(a):
        return a[:ny * tile, :nx * tile].reshape(ny, tile, nx, tile)

    grain = tiles(np.abs(dev)).mean(axis=(1, 3))
    bright = tiles(g).mean(axis=(1, 3))
    page = _page(g)
    usable = ~tiles(page).any(axis=(1, 3)) & (bright >= 15)
    if usable.sum() < 2 * min_tiles:
        return None
    ref = float(np.median(grain[usable]))
    # A rendered figure has no grain at all (0). A real scan's grain can be well under one grey
    # level (0.33 on a 10k px blot scan), so the floor sits just above zero.
    if ref < 0.1:
        return None
    # Inside the film: boxes around connected stretches of ordinary grain. Text, tick marks and frame
    # lines have far more edge than grain, so a marker-ladder or label column falls outside.
    film_lab, _ = ndimage.label(usable & (grain >= 0.5 * ref) & (grain <= 3 * ref))
    sizes = np.bincount(film_lab.ravel())[1:]
    inside = np.zeros_like(usable)
    for sl, size in zip(ndimage.find_objects(film_lab), sizes):
        if size >= max(min_tiles, 0.1 * sizes.max()):
            inside[sl] = True
    return grain, usable, ref, inside, page, bright


def _expected_grain(grain: np.ndarray, bright: np.ndarray, judged: np.ndarray, ref: float,
                    ratio: float) -> np.ndarray:
    """Grain expected at each tile's brightness. An imager's noise follows the signal (shot noise), so
    lighter and darker background differ in grain on an honest figure. Fit log grain as a quadratic in
    brightness over the judged tiles, then refit without tiles far below the fit, so a smooth patch
    does not pull the expectation down to itself. With under 3 tiles or brightness within 8 grey
    levels, the figure's median grain."""
    x, y = bright[judged], np.log(np.maximum(grain[judged], 0.05 * ref))
    keep = np.ones(x.size, bool)
    for _ in range(3):
        if keep.sum() < 3 or np.ptp(x[keep]) < 8:
            return np.full(grain.shape, ref)
        coef = np.polyfit(x[keep], y[keep], 2)
        keep = y - np.polyval(coef, x) >= np.log(ratio)
    # Outside the fitted brightness range, hold the value at its nearer end.
    return np.exp(np.polyval(coef, np.clip(bright, x[keep].min(), x[keep].max())))


def smooth_patches(img: np.ndarray, tile: int = 16, ratio: float = 0.35, min_tiles: int = 6,
                   longest: int = VIEW_MAX) -> list[dict]:
    """Areas with far less grain than expected for their brightness: film and scans are grainy all
    over, while a brush, healing or fill tool leaves a smooth patch. Grain is the mean |pixel - 5x5
    median| per tile, compared with the grain of tiles of similar brightness (_expected_grain). Page
    white and near-black (saturated) tiles are skipped, being flat on honest figures, and a figure with
    no grain at all (rendered) is not judged."""
    g, dev = _scaled(img, longest)
    scale = img.shape[0] / g.shape[0]
    t = _tiles(g, dev, tile, min_tiles)
    if t is None:
        return []
    grain, usable, ref, inside, _, bright = t
    judged = usable & inside
    expected = _expected_grain(grain, bright, judged, ref, ratio)
    labels, n = ndimage.label(judged & (grain < ratio * expected))
    found = []
    for k in range(1, n + 1):
        r, c = np.nonzero(labels == k)
        if r.size < min_tiles:
            continue
        box = [c.min() * tile, r.min() * tile, (c.max() + 1) * tile, (r.max() + 1) * tile]
        box = [min(round(v * scale), lim) for v, lim in zip(box, (img.shape[1], img.shape[0]) * 2)]
        found.append({"region": box, "tiles": int(r.size),
                      "grain_ratio": round(float(grain[r, c].mean() / expected[r, c].mean()), 3)})
    return sorted(found, key=lambda p: (-p["tiles"], p["region"]))


def _column_seams(g: np.ndarray, page: np.ndarray, block: int, win: int, ratio: float, min_step: float,
                  min_blocks: int, reach: int) -> list[tuple[int, int, int, float]]:
    """Columns x whose step to x+1 stays large down at least `min_blocks` blocks of rows:
    (x, first row, last row, mean |step|)."""
    g = g.astype(np.float64)
    h, w = g.shape
    nb = h // block
    if nb < min_blocks or w < 16:
        return []
    step = np.abs(ndimage.uniform_filter1d(g[:, 1:] - g[:, :-1], win, axis=0))  # |mean step| over win rows
    # Page white (the blot's own edge against the page) and saturated bands have no background to judge.
    # Flat areas only: single bright or dark grains on noisy film are not page or band.
    flat = (ndimage.minimum_filter(g, 5) >= 235) | (ndimage.maximum_filter(g, 5) <= 20) | page
    bad = ndimage.maximum_filter(flat, size=(win, 25))
    bad = bad[:, 1:] | bad[:, :-1]
    ok = ~bad[:nb * block].reshape(nb, block, w - 1)
    cnt = ok.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        S = np.where(cnt >= 0.75 * block, (step[:nb * block].reshape(nb, block, w - 1) * ok).sum(1) / cnt, np.nan)
    def shifted(a, k):
        """a shifted along columns by k (out[:, j] = a[:, j + k]), NaN where that falls off the edge."""
        out = np.full_like(a, np.nan)
        if k >= 0:
            out[:, :a.shape[1] - k] = a[:, k:]
        else:
            out[:, -k:] = a[:, :a.shape[1] + k]
        return out

    # JPEG codes 8x8 blocks, so each column's baseline is the median of columns at the same phase of
    # that grid within `reach`, computed for all columns of one phase at once.
    B = np.full_like(S, np.nan)
    hops = [k for k in range(-(reach // 8), reach // 8 + 1) if k]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN blocks
        for p in range(min(8, w - 1)):
            Sp = S[:, p::8]
            B[:, p::8] = np.nanmedian(np.stack([shifted(Sp, k) for k in hops]), axis=0)
        near = np.nanmax(np.stack([shifted(S, k) for k in range(-4, 5) if k]), axis=0)
    with np.errstate(invalid="ignore"):
        hit = (S >= min_step) & (S > ratio * np.maximum(B, 0.05)) & (S > 1.2 * near) & ~np.isnan(B)
    found = []
    for x in range(w - 1):
        lab, n = ndimage.label(ndimage.binary_closing(hit[:, x], np.ones(3, bool)) | hit[:, x])
        for k in range(1, n + 1):
            bs = np.flatnonzero(lab == k)
            size = float(np.nanmean(S[bs, x]))
            # Gap-filling joins runs, so the run as a whole must still pass, not just its hits: on grainy
            # film a noise column can step over min_step by chance, but not ratio x its neighbours throughout.
            if bs.size >= min_blocks and size >= max(min_step, ratio * float(np.nanmean(B[bs, x]))):
                found.append((x, int(bs[0] * block), int((bs[-1] + 1) * block), size))
    # A seam smeared over neighbouring columns: keep the strongest of overlapping runs within 3 px.
    found.sort(key=lambda f: -f[3])
    kept: list[tuple[int, int, int, float]] = []
    for f in found:
        if not any(abs(f[0] - k[0]) <= 3 and f[1] < k[2] and k[1] < f[2] for k in kept):
            kept.append(f)
    return kept


def straight_seams(img: np.ndarray, block: int = 48, win: int = 16, ratio: float = 2.5,
                   min_step: float = 2.0, min_blocks: int = 4, reach: int = 48,
                   longest: int = VIEW_MAX) -> list[dict]:
    """Straight vertical or horizontal lines where the background steps in brightness for a long way:
    the join of two pieces of film, as when a lane is cut from another blot and pasted in. The step
    may flip between darker and brighter along the line; only its size counts. A column must step at
    least `ratio` times as much as nearby columns at the same phase of the JPEG 8 px grid, by at least
    `min_step` grey levels, for `min_blocks` blocks of `block` rows."""
    g, dev = _scaled(img, longest)
    scale = img.shape[0] / g.shape[0]
    args = (block, win, ratio, min_step, min_blocks, reach)
    found = []
    t = _tiles(g, dev, 16, 6)
    if t is None:  # no film grain (rendered) or too little to judge: edges there are drawing, not joins
        return []
    # Outside the film (page, ladder and label columns) counts as page: its edges are not joins.
    film = np.zeros(g.shape, bool)
    film[:t[3].shape[0] * 16, :t[3].shape[1] * 16] = np.kron(t[3], np.ones((16, 16), bool))
    page = t[4] | ~film
    for axis, a, pg in (("vertical", g, page), ("horizontal", np.ascontiguousarray(g.T), page.T)):
        for at, s0, s1, size in _column_seams(a, pg, *args):
            at_o, s0_o, s1_o = round((at + 0.5) * scale), round(s0 * scale), min(round(s1 * scale), a.shape[0] * scale)
            s1_o = round(s1_o)
            region = [at_o - 2, s0_o, at_o + 2, s1_o] if axis == "vertical" else [s0_o, at_o - 2, s1_o, at_o + 2]
            found.append({"axis": axis, "at": at_o, "span": [s0_o, s1_o], "step": round(size, 1), "region": region})
    return sorted(found, key=lambda s: -s["step"])


def _png_uri(a: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


VIEW_LABELS = {"original": "Original", "levels": "Levels", "highpass": "High-pass (grain)"}
PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Figure Forensics: {name}</title>
<style>
body{{font:15px/1.5 system-ui,sans-serif;margin:20px auto;max-width:1200px;padding:0 16px;color:#222}}
.cmp{{position:relative;display:inline-block;max-width:100%;cursor:ew-resize;user-select:none;touch-action:none}}
.cmp img{{display:block;max-width:100%;height:auto;pointer-events:none;-webkit-user-drag:none}}
.cmp .top{{position:absolute;inset:0;width:100%;height:100%;clip-path:inset(0 0 0 50%)}}
.cmp .bar{{position:absolute;top:0;bottom:0;left:50%;width:2px;margin-left:-1px;background:#d55e00}}
.cmp .knob{{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);width:44px;height:28px;border-radius:14px;
background:#d55e00;color:#fff;font:bold 15px/28px system-ui,sans-serif;text-align:center;box-shadow:0 1px 4px rgba(0,0,0,.4)}}
.cmp:focus{{outline:2px solid #0072b2}}
.cmp svg{{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}}
.ctl{{margin:8px 0 12px}} .ctl label{{margin-right:14px}} .note{{color:#555}}
.stage{{display:flex;flex-wrap:wrap;gap:16px;align-items:flex-start}} .stage .cmp{{flex:0 1 auto;min-width:0;max-width:calc(100% - 256px)}}
@media (max-width:640px){{.stage .cmp{{max-width:100%}}}}
.curvebox{{flex:0 0 240px}} .curvebox .note{{font-size:13px}} #curve{{touch-action:none;cursor:crosshair;flex:none}}
#curve *{{pointer-events:none}}
</style></head><body>
<h1>Figure Forensics</h1>
<p><b>{name}</b>: {verdict}. Drag across the image (or focus it and use the arrow keys) to move the
curtain; the left choice shows left of it, the right choice right of it. Each box needs further investigation by a person;
it is not proof of manipulation.</p>
<div class="ctl"><label>Left <select id="left">{options}</select></label>
<label>Right <select id="right">{options}</select></label>
<label><input type="checkbox" id="boxes" checked> Boxes</label></div>
<svg width="0" height="0" style="position:absolute" aria-hidden="true"><filter id="lv" color-interpolation-filters="sRGB">
<feComponentTransfer><feFuncR type="table"/><feFuncG type="table"/><feFuncB type="table"/></feComponentTransfer>
</filter></svg>
<div class="stage"><div class="cmp" tabindex="0" aria-label="Curtain comparison of the whole figure"><img id="li" alt="left view" draggable="false">
<img class="top" id="ri" alt="right view" draggable="false"><svg viewBox="0 0 {w} {h}" preserveAspectRatio="none" id="svg">{rects}</svg>
<div class="bar"><div class="knob" aria-hidden="true">&#9664;&#9654;</div></div></div>
<div class="curvebox"><svg id="curve" viewBox="-6 -6 268 268" width="240" height="240"
 aria-label="Levels curve: input grey level across, output grey level up">
<rect width="256" height="256" fill="#fafafa" stroke="#bbb"/><path id="hist" fill="#d8d8d8"/>
<line x1="0" y1="255" x2="255" y2="0" stroke="#e4e4e4"/>
<polyline id="cline" fill="none" stroke="#0072b2" stroke-width="2"/><g id="pts"></g></svg></div></div>
<p class="note">Orange and blue boxes: the two regions of a candidate copy. Purple: smooth patches. Green: straight seams.</p>
<script>
const V = {views};
function curtain(el) {{
  const top = el.querySelector(".top"), bar = el.querySelector(".bar");
  let p = 50, down = false;
  const set = v => {{ p = Math.min(100, Math.max(0, v)); top.style.clipPath = `inset(0 0 0 ${{p}}%)`; bar.style.left = p + "%"; }};
  const at = x => {{ const r = el.getBoundingClientRect(); set((x - r.left) / r.width * 100); }};
  // preventDefault stops the browser starting a native image drag or text selection, which would
  // steal the pointer after a few pixels.
  el.addEventListener("pointerdown", e => {{ e.preventDefault(); down = true; el.setPointerCapture(e.pointerId); el.focus(); at(e.clientX); }});
  el.addEventListener("pointermove", e => {{ if (down) at(e.clientX); }});
  const up = () => {{ down = false; }};
  el.addEventListener("pointerup", up);
  el.addEventListener("pointercancel", up);
  el.addEventListener("dragstart", e => e.preventDefault());
  el.addEventListener("keydown", e => {{
    const d = {{ArrowLeft: -5, ArrowRight: 5, Home: -100, End: 100}}[e.key];
    if (d !== undefined) {{ set(p + d); e.preventDefault(); }}
  }});
}}
document.querySelectorAll(".cmp").forEach(curtain);
// "Levels" is the original through the #lv filter: a 256-entry lookup table read off the curve.
const paint = (img, view) => {{ img.src = V[view === "levels" ? "original" : view]; img.style.filter = view === "levels" ? "url(#lv)" : ""; }};
const show = () => {{ paint(li, left.value); paint(ri, right.value); }};
const START = {start};
const HIST = {hist};
const P = START.map(p => p.slice());  // the black and white points: [input, output]
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
// A straight line between the two points, flat beyond them.
const curveAt = x => P[0][1] + (P[1][1] - P[0][1]) * clamp((x - P[0][0]) / (P[1][0] - P[0][0]), 0, 1);
const hmax = Math.log1p(Math.max(...HIST));
hist.setAttribute("d", "M0,255 " + HIST.map((c, i) => `L${{i}},${{255 - 255 * Math.log1p(c) / hmax}}`).join(" ") + " L255,255 Z");
function draw() {{
  const table = Array.from({{length: 256}}, (_, i) => clamp(curveAt(i), 0, 255));
  cline.setAttribute("points", table.map((y, i) => `${{i}},${{255 - y}}`).join(" "));
  pts.innerHTML = P.map(([x, y]) => `<circle cx="${{x}}" cy="${{255 - y}}" r="5" fill="#fff" stroke="#0072b2" stroke-width="2"/>`).join("");
  const tv = table.map(v => (v / 255).toFixed(4)).join(" ");
  for (const f of document.querySelectorAll("#lv feFuncR, #lv feFuncG, #lv feFuncB")) f.setAttribute("tableValues", tv);
}}
const toCurve = e => {{
  const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(curve.getScreenCTM().inverse());
  return [Math.round(p.x), Math.round(255 - p.y)];
}};
let drag = -1;
const move = e => {{
  const [x, y] = toCurve(e);
  // The black point stays left of the white one.
  P[drag] = [drag ? clamp(x, P[0][0] + 1, 255) : clamp(x, 0, P[1][0] - 1), clamp(y, 0, 255)];
  draw();
}};
curve.addEventListener("pointerdown", e => {{  // grab whichever point is nearer
  e.preventDefault();
  const [x, y] = toCurve(e);
  drag = +(Math.hypot(P[1][0] - x, P[1][1] - y) < Math.hypot(P[0][0] - x, P[0][1] - y));
  curve.setPointerCapture(e.pointerId); move(e);
}});
curve.addEventListener("pointermove", e => {{ if (drag >= 0) move(e); }});
curve.addEventListener("pointerup", () => {{ drag = -1; }});
curve.addEventListener("pointercancel", () => {{ drag = -1; }});
draw(); left.value = "original"; right.value = "levels"; show();
left.onchange = right.onchange = show;
boxes.onchange = () => {{ svg.style.display = boxes.checked ? "" : "none"; }};
</script></body></html>
"""


def write_compare_page(img: np.ndarray, name: str, verdict: str, findings: list[dict],
                       patches: list[dict], dest: Path, seams: list[dict] = ()) -> None:
    write_text_lf(dest, compare_page(img, name, verdict, findings, patches, seams))


def compare_page(img: np.ndarray, name: str, verdict: str, findings: list[dict],
                 patches: list[dict], seams: list[dict] = ()) -> str:
    """One self-contained HTML page (images inline, no server, no network): a curtain over the figure
    between any two views, with the findings' boxes on top."""
    original, highpass, (black, white) = views(img)
    h, w = img.shape
    sw = max(1, w // 400)
    rects = [(f["region_a"], COLOURS[0]) for f in findings] + [(f["region_b"], COLOURS[1]) for f in findings]
    rects += [(p["region"], COLOURS[2]) for p in patches] + [(s["region"], COLOURS[3]) for s in seams]
    svg = "".join(f'<rect x="{b[0]}" y="{b[1]}" width="{b[2] - b[0]}" height="{b[3] - b[1]}" fill="none" '
                  f'stroke="rgb{c}" stroke-width="{sw}"/>' for b, c in rects)
    options = "".join(f'<option value="{k}">{v}</option>' for k, v in VIEW_LABELS.items())
    return PAGE.format(name=html.escape(name), verdict=verdict, options=options, w=w, h=h, rects=svg,
                       start=json.dumps([[black, 0], [white, 255]]).replace("],[", "], ["),
                       hist=json.dumps(np.bincount(original.ravel(), minlength=256).tolist()),
                       views=json.dumps({"original": _png_uri(original), "highpass": _png_uri(highpass)}))


def examine(img: np.ndarray, params: dict | None = None, *, grain_ratio: float = 0.35,
            seam_step: float = 2.0, seam_ratio: float = 2.5, duplications: bool = True) -> dict:
    """All three checks on one image, with the verdict. `duplications=False` skips the block scan,
    the slow one, when screening a folder."""
    findings = scan(img, **(params or {})) if duplications else []
    patches = smooth_patches(img, ratio=grain_ratio)
    seams = straight_seams(img, min_step=seam_step, ratio=seam_ratio)
    verdict = "needs_human_review" if findings or patches or seams else "none_found"
    return {"verdict": verdict, "findings": findings, "smooth_patches": patches, "straight_seams": seams}


def examine_file(path: str, **kwargs) -> dict:
    """examine() on an image file: a module-level function, so a process pool can run it."""
    return examine(load_grey(Path(path)), **kwargs)


def write_outputs(path: Path, out: Path, demo: bool, params: dict) -> list[dict]:
    img = load_grey(path)
    r = examine(img, params)
    verdict, findings, patches, seams = r["verdict"], r["findings"], r["smooth_patches"], r["straight_seams"]
    version = skill_version(__file__)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    draw_overlay(path, findings, out / "figures" / "overlay.png", patches, seams)
    write_compare_page(img, path.name, verdict, findings, patches, out / "compare.html", seams)

    # No date in report.md or the table: a rerun must be byte-identical.
    lines = ["# Figure Forensics", "", f"**Skill**: figure-forensics {version}",
             f"**Input**: {path.name}", f"**Verdict**: {verdict} ({len(findings)} duplications, "
             f"{len(patches)} smooth patches, {len(seams)} straight seams)", "", "## Duplications", ""]
    if findings:
        lines += ["| # | Kind | Pairs | Region a (x0,y0,x1,y1) | Region b (x0,y0,x1,y1) |", "|---|---|---|---|---|"]
        lines += [f"| {n} | {f['transform']} | {f['pairs']} | {','.join(map(str, f['region_a']))} | "
                  f"{','.join(map(str, f['region_b']))} |" for n, f in enumerate(findings, start=1)]
        lines += ["", "![Overlay](figures/overlay.png)", "",
                  "Each row needs further investigation by a person; it is not proof of manipulation. "
                  "`shift` means region b repeats region a; `hflip`/`vflip` mean it repeats it mirrored "
                  "left-right/top-bottom; `rot180` turned half round; `rot90` turned a quarter turn "
                  "(either way). Which region is the original cannot be told."]
    else:
        lines += ["No duplicated region was found. This does not mean the figure is unedited: copies "
                  "turned by other than a quarter turn, rescaled, recoloured or heavily compressed, and copies under "
                  f"{params['block']} px, are not detected."]
    lines += ["", "## Smooth patches", ""]
    if patches:
        lines += ["Areas with far less grain than expected for their brightness (purple `S` boxes on the overlay). "
                  "Film and scans are grainy all over; a brush, healing or fill tool leaves a smooth patch. "
                  "Needs further investigation, not proof: compare it in the high-pass view below.", "",
                  "| # | Region (x0,y0,x1,y1) | Grain vs expected |", "|---|---|---|"]
        lines += [f"| S{n} | {','.join(map(str, p['region']))} | {p['grain_ratio']:.2f} |"
                  for n, p in enumerate(patches, start=1)]
        if not findings:
            lines += ["", "![Overlay](figures/overlay.png)"]
    else:
        lines += ["None found. Figures with no grain at all (drawn, or exported clean) are not judged, and "
                  "patches under about 40 px across (more on figures over 1600 px) are missed."]
    lines += ["", "## Straight seams", ""]
    if seams:
        lines += ["Straight lines where the background steps in brightness for a long way (green `L` boxes "
                  "on the overlay), as where two pieces of film are joined, such as a lane pasted in from "
                  "another blot. Needs further investigation, not proof: blots cut into strips and laid side by "
                  "side show the same, and should then say so in the legend.", "",
                  "| # | Axis | At (px) | Span (px) | Mean step (grey levels) |", "|---|---|---|---|---|"]
        lines += [f"| L{n} | {s['axis']} | {s['at']} | {s['span'][0]}-{s['span'][1]} | {s['step']} |"
                  for n, s in enumerate(seams, start=1)]
        if not findings and not patches:
            lines += ["", "![Overlay](figures/overlay.png)"]
    else:
        lines += ["None found. Seams that step under 2 grey levels, run under about 190 px (more on figures "
                  "over 1600 px), lie at an angle, or blend over several pixels are missed."]
    lines += ["", "## Compare", "",
              "Open [compare.html](compare.html) in a browser (no server needed). A curtain slides between "
              "any two views of the figure: original, levels stretched to its own range, and high-pass "
              "(only fine grain kept). Look for smears or brush strokes that show only once stretched, and "
              "for areas that are flat in high-pass while the rest of the film is grainy."]
    lines += ["", "## Parameters", "", *[f"- `{k}`: {v}" for k, v in params.items()]]
    write_text_lf(out / "report.md", "\n".join(lines) + "\n" + generate_report_footer())

    rows = ["n\ttransform\tpairs\ta_x0\ta_y0\ta_x1\ta_y1\tb_x0\tb_y0\tb_x1\tb_y1"]
    rows += ["\t".join(map(str, [n, f["transform"], f["pairs"], *f["region_a"], *f["region_b"]]))
             for n, f in enumerate(findings, start=1)]
    write_text_lf(out / "tables" / "findings.tsv", "\n".join(rows) + "\n")

    write_result_json(out, "figure-forensics", version,
                      summary={"verdict": verdict, "findings": len(findings), "smooth_patches": len(patches),
                               "straight_seams": len(seams)},
                      data={"file": path.name, "parameters": params, "findings": findings,
                            "smooth_patches": patches, "straight_seams": seams},
                      input_checksum=sha256_file(path))
    args = ["--demo"] if demo else ["--input", ReproPath(path.resolve())]
    args += [x for k, v in params.items() for x in (f"--{k.replace('_', '-')}", str(v))]
    write_portable_commands_sh(
        out,
        ReproCommand(script_path=Path("skills/figure-forensics/figure_forensics.py"),
                     args=[*args, "--output", ReproPath(out, anchor="output_dir")]),
        repo_root=_ROOT,
    )
    write_environment_yml(out, env_name="clawbio-figure-forensics", pip_deps=["numpy", "pillow"])
    # result.json carries a timestamp, so it is left out of the checksums.
    write_checksums([out / "report.md", out / "tables" / "findings.tsv", out / "figures" / "overlay.png",
                     out / "compare.html"], out, anchor=out)
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="figure image (PNG, JPEG, TIFF)")
    source.add_argument("--demo", action="store_true", help="scan the bundled synthetic blot")
    parser.add_argument("--output", type=Path, required=True, help="output directory")
    parser.add_argument("--block", type=int, default=16, help="block size in pixels (multiple of 4)")
    parser.add_argument("--min-blocks", type=int, default=30, help="matching block pairs needed for a finding")
    parser.add_argument("--min-std", type=float, default=4.0, help="skip blocks flatter than this (grey levels)")
    args = parser.parse_args(argv)
    if args.block < 4 or args.block % 4:
        parser.error("--block must be a positive multiple of 4")

    params = {"block": args.block, "min_blocks": args.min_blocks, "min_std": args.min_std}
    path = DEMO if args.demo else args.input
    try:
        findings = write_outputs(path, args.output, args.demo, params)
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(f"{path.name}: {len(findings)} candidate duplication(s). Report: {args.output / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
