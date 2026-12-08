"""MSA-GraphNet overall methodology figure (Fig. 1), journal overview style (v10).

Layout follows the convention of overview figures in Q1 medical-imaging
journals: one left-to-right pipeline, three labeled stage groups
((a) data curation, (b) model, (c) evaluation), real images instead of icons,
no title banner (the caption carries it), muted palette, minimal text.
Detailed counts and settings live in Table 2, Fig. 3 and the appendix table.
Every number shown comes from the JournalPaperNew notebook outputs.

Usage: python methodology_portrait.py <image_dir> <out_dir>
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Polygon, Circle
from PIL import Image
import numpy as np

IMG = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("thumbnails")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("out")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "Liberation Sans", "pdf.fonttype": 42,
                     "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
                     "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold"})

W, H = 9.0, 3.75
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

INK, MUTE, LINE = "#1f2937", "#5b6472", "#374151"
BLUE, GREEN, ORANGE, RED, PURP = "#2f6db5", "#2e8b57", "#d9822b", "#c0392b", "#6d4fb3"
FS, FS_S, FS_G = 8.6, 7.8, 9.2


def rbox(x, y, w, h, fc="white", ec=LINE, lw=0.9, r=0.05, ls="-", z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def txt(x, y, s, fs=FS, w="normal", c=INK, ha="center", va="center", st="normal", z=6):
    ax.text(x, y, s, fontsize=fs, fontweight=w, color=c, ha=ha, va=va, style=st, zorder=z,
            linespacing=1.15)


def arr(p0, p1, c=LINE, lw=1.1, ms=8, ls="-", cs="arc3", z=5):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw,
                                 ls=ls, connectionstyle=cs, zorder=z, shrinkA=0, shrinkB=0))


def line(xs, ys, c=LINE, lw=1.1, ls="-", z=5):
    ax.plot(xs, ys, color=c, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")


def thumb(name, x, y, w, h=None, ec="#6b7280"):
    im = Image.open(IMG / name).convert("RGB")
    if h is None:
        h = w * im.height / im.width
    ax.imshow(np.asarray(im), extent=(x, x + w, y, y + h), zorder=4, interpolation="lanczos")
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=ec, lw=0.6, zorder=5))
    return h


def group(x, w, label):
    rbox(x, 0.08, w, H - 0.16, fc="#f6f8fb", ec="#9aa5b1", lw=0.9, r=0.10, ls=(0, (4, 2.5)), z=1)
    txt(x + 0.12, H - 0.25, label, fs=FS_G, w="bold", ha="left")


def vec(x, y, h, c, n=6):
    """Feature vector drawn as a stack of cells."""
    ch = h / n
    for i in range(n):
        ax.add_patch(Rectangle((x, y + i * ch), 0.11, ch, fc=c, ec="white", lw=0.6, alpha=0.35 + 0.1 * (i % 3),
                               zorder=4))


# ------------------------------------------------------------------ groups
GA, GB, GC = (0.06, 2.20), (2.38, 4.95), (7.45, 1.49)
group(GA[0], GA[1], "(a) Leakage-controlled curation")
group(GB[0], GB[1], "(b) MSA-GraphNet")
group(GC[0], GC[1], "(c) Evaluation")

# ================================================================== (a)
x0, wA = GA[0] + 0.14, GA[1] - 0.28
chips = [("Center A  (BUS_UC + BUSI)", BLUE, "-"), ("Center B  (BUS-BRA)", ORANGE, "-")]
cy = H - 0.82
for k, (s, c, ls) in enumerate(chips):
    y = cy - k * 0.33
    rbox(x0, y - 0.14, wA, 0.28, fc="white", ec=c, lw=1.0, r=0.06, ls=ls)
    txt(x0 + wA / 2, y, s, fs=FS_S, c=c, w="bold")
arr((x0 + wA / 2, cy - 0.33 - 0.15), (x0 + wA / 2, 2.20))
# cross-class near-duplicate pair
tw = 0.58
ty = 1.40
th = thumb("pairA.png", x0 + 0.20, ty, tw)
thumb("pairB.png", x0 + wA - 0.20 - tw, ty, tw, th)
txt(x0 + wA / 2, ty + th / 2, "≈", fs=13, w="bold", c=PURP)
txt(x0 + 0.20 + tw / 2, ty - 0.10, "benign", fs=FS_S - 0.6, c=GREEN, w="bold")
txt(x0 + wA - 0.20 - tw / 2, ty - 0.10, "malignant", fs=FS_S - 0.6, c=RED, w="bold")
txt(x0 + wA / 2, ty + th + 0.13, "QC and de-duplication (Center A)", fs=FS_S, c=INK)
arr((x0 + wA / 2, ty - 0.20), (x0 + wA / 2, 1.02))
# group-level split bar
tot = 2320 + 484 + 489
bx, bw, by, bh = x0, wA, 0.42, 0.30
cur = bx
for n, lab, c in [(2320, "train", BLUE), (484, "val", "#b8860b"), (489, "test", "#b0306a")]:
    w = bw * n / tot
    ax.add_patch(Rectangle((cur, by), w, bh, fc=c, ec="white", lw=1.0, alpha=0.85, zorder=4))
    txt(cur + w / 2, by + bh / 2, lab, fs=FS_S - 0.6, c="white", w="bold")
    cur += w
txt(x0 + wA / 2, by + bh + 0.13, "group-level split, no subject overlap", fs=FS_S, c=INK)
txt(x0 + wA / 2, by - 0.14, "Center A alone, or A + B pooled", fs=FS_S - 0.6, c=MUTE)

# ================================================================== (b)
# input image
ix, iw, iyc = GB[0] + 0.14, 0.66, 1.95
thumb("a_img.png", ix, iyc - iw / 2, iw, iw)
txt(ix + iw / 2, iyc - iw / 2 - 0.12, "B-mode image", fs=FS_S - 0.4, c=MUTE)
# global branch (top)
ty_ = 2.95
tx0, tx1 = ix + iw + 0.37, ix + iw + 1.17
ax.add_patch(Polygon([(tx0, ty_ - 0.32), (tx0, ty_ + 0.32), (tx1, ty_ + 0.18), (tx1, ty_ - 0.18)],
                     closed=True, fc="#e3edf8", ec=BLUE, lw=1.0, zorder=3))
txt((tx0 + tx1) / 2, ty_, "CNN", fs=FS, c=BLUE, w="bold")
txt((tx0 + tx1) / 2, ty_ - 0.44, "EfficientNet-B0", fs=FS_S - 0.6, c=MUTE)
vg = tx1 + 0.22
vec(vg, ty_ - 0.27, 0.54, BLUE)
txt(vg + 0.06, ty_ + 0.40, "global", fs=FS_S - 0.6, c=BLUE)
arr((tx1 + 0.02, ty_), (vg - 0.02, ty_), c=BLUE)
# local graph branch (bottom)
gy = 1.15
s1 = ix + iw + 0.30
gw = 0.58
thumb("graph1.png", s1, gy - gw / 2, gw, gw)
txt(s1 + gw / 2, gy - gw / 2 - 0.11, "superpixels", fs=FS_S - 0.6, c=MUTE)
s2 = s1 + gw + 0.18
thumb("graph2.png", s2, gy - gw / 2, gw, gw)
txt(s2 + gw / 2, gy - gw / 2 - 0.11, "graph", fs=FS_S - 0.6, c=MUTE)
txt(s2 + gw / 2, gy + gw / 2 + 0.17, "node features:\nfrozen EfficientNet-B0", fs=FS_S - 1.2, c=MUTE)
arr((s1 + gw + 0.02, gy), (s2 - 0.02, gy), c=GREEN)
gx = s2 + gw + 0.20
gwid = 0.62
rbox(gx, gy - 0.30, gwid, 0.60, fc="#e4f3ea", ec=GREEN, lw=1.0)
txt(gx + gwid / 2, gy + 0.07, "GATv2", fs=FS, c=GREEN, w="bold")
txt(gx + gwid / 2, gy - 0.14, "× 3 layers", fs=FS_S - 0.6, c=GREEN)
arr((s2 + gw + 0.02, gy), (gx - 0.02, gy), c=GREEN)
vl = gx + gwid + 0.16
vec(vl, gy - 0.27, 0.54, GREEN)
txt(vl + 0.06, gy + 0.40, "mean+max", fs=FS_S - 0.6, c=GREEN)
arr((gx + gwid + 0.02, gy), (vl - 0.02, gy), c=GREEN)
# input -> branches
jx = ix + iw + 0.14
line([ix + iw + 0.02, jx], [iyc, iyc])
line([jx, jx], [gy, ty_])
arr((jx, ty_), (tx0 - 0.02, ty_), c=BLUE)
arr((jx, gy), (s1 - 0.02, gy), c=GREEN)
# fusion + classifier
fx, fy = vl + 0.42, iyc
ax.add_patch(Circle((fx, fy), 0.13, fc="white", ec=LINE, lw=1.0, zorder=4))
line([fx - 0.08, fx + 0.08], [fy, fy], lw=1.2, z=6)
line([fx, fx], [fy - 0.08, fy + 0.08], lw=1.2, z=6)
line([vg + 0.13, fx], [ty_, ty_], c=BLUE)
arr((fx, ty_), (fx, fy + 0.14), c=BLUE)
line([vl + 0.13, fx], [gy, gy], c=GREEN)
arr((fx, gy), (fx, fy - 0.14), c=GREEN)
cx = fx + 0.26
cw = GB[0] + GB[1] - 0.14 - cx
rbox(cx, fy - 0.36, cw, 0.72, fc="#f3e8f0", ec="#8a1f52", lw=1.0)
txt(cx + cw / 2, fy + 0.13, "MLP", fs=FS, c="#8a1f52", w="bold")
txt(cx + cw / 2, fy - 0.14, "benign /\nmalignant", fs=FS_S - 0.9, c="#8a1f52")
arr((fx + 0.14, fy), (cx - 0.02, fy))
# training-only mask supervision
my = 0.17
mw = 0.36
thumb("a_mask.png", s1 + (gw - mw) / 2, my, mw, mw)
txt(s1 - 0.08, my + mw / 2, "mask", fs=FS_S - 0.6, c=ORANGE, ha="right")
kx = gx - 0.06
kw = gwid + 0.12
rbox(kx, my + 0.02, kw, 0.36, fc="#fdf1e4", ec=ORANGE, lw=1.0, ls=(0, (3, 2)))
txt(kx + kw / 2, my + 0.20, "KL(m′ ‖ a)", fs=FS_S - 0.3, c=ORANGE, w="bold")
arr((s1 + (gw + mw) / 2 + 0.02, my + mw / 2), (kx - 0.02, my + 0.20), c=ORANGE, ls=(0, (3, 2)))
txt((s1 + (gw + mw) / 2 + kx) / 2, my + mw / 2 + 0.11, "node target m′", fs=FS_S - 1.0, c=ORANGE)
arr((gx + gwid / 2, gy - 0.31), (gx + gwid / 2, my + 0.39), c=ORANGE, ls=(0, (3, 2)))
txt(gx + gwid / 2 + 0.06, (gy - 0.31 + my + 0.39) / 2, "attention a", fs=FS_S - 1.0, c=ORANGE, ha="left")
txt(kx + kw + 0.10, my + 0.20, "training only; no mask at test", fs=FS_S - 0.9, c=ORANGE, st="italic", ha="left")

# ================================================================== (c)
ex, ew = GC[0] + 0.12, GC[1] - 0.24
evals = [("Internal test", "held-out test partition", "#b0306a"),
         ("Zero-shot transfer", "A-only model → BUS-BRA", ORANGE),
         ("Sealed external", "BUS-UCLM, both models", GREEN)]
eh, eg = 0.62, 0.20
top = H - 0.55
for k, (a, b, c) in enumerate(evals):
    y = top - k * (eh + eg) - eh
    rbox(ex, y, ew, eh, fc="white", ec=c, lw=1.0, r=0.06)
    txt(ex + ew / 2, y + eh * 0.64, a, fs=FS_S, c=c, w="bold")
    txt(ex + ew / 2, y + eh * 0.30, b, fs=FS_S - 0.8, c=INK)
txt(ex + ew / 2, 0.36, "AUROC, subgroup\nanalysis, calibration", fs=FS_S - 0.9, c=MUTE)

# ------------------------------------------------------------------ between groups
arr((GA[0] + GA[1] + 0.01, iyc), (GB[0] - 0.01, iyc), c=INK, lw=1.6, ms=10)
arr((GB[0] + GB[1] + 0.01, iyc), (GC[0] - 0.01, iyc), c=INK, lw=1.6, ms=10)

fig.savefig(OUT / "fig00_methodology.pdf")
fig.savefig(OUT / "fig00_methodology.png", dpi=220)
print("saved")
