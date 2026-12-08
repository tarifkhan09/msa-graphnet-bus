"""MSA-GraphNet methodology figure (Figure 1), MDPI version drawn at its printed
width (5.40 in = MDPI text block), same content as methodology_compact.py.

Original notes (methodology_compact.py):

Layout follows the convention of overview figures in Q1 medical-imaging
journals: one left-to-right pipeline, three labeled stage groups
((a) data curation, (b) model, (c) evaluation), real images instead of icons,
no title banner (the caption carries it), muted palette, minimal text.
Detailed counts and settings live in Table 2, Fig. 3 and the appendix table.
Every number shown comes from the JournalPaperNew notebook outputs.

Compact version (v12): panel (b) reduced to a block diagram, details in Fig. 3.

Usage: python methodology_compact.py <image_dir> <out_dir>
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

plt.rcParams.update({"font.family": ["Liberation Sans", "Arial"], "pdf.fonttype": 42,
                     "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
                     "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold"})


W, H = 5.40, 2.12
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
INK, MUTE, LINE = "#1f2937", "#5b6472", "#374151"
BLUE, GREEN, ORANGE, RED, PURP = "#2f6db5", "#2e8b57", "#d9822b", "#c0392b", "#6d4fb3"
FS, FS_S, FS_G = 7.0, 6.6, 7.3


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
    rbox(x, 0.03, w, H - 0.06, fc="#f6f8fb", ec="#9aa5b1", lw=0.9, r=0.10, ls=(0, (4, 2.5)), z=1)
    txt(x + 0.08, H - 0.15, label, fs=FS_G, w="bold", ha="left")


def vec(x, y, h, c, n=6):
    """Feature vector drawn as a stack of cells."""
    ch = h / n
    for i in range(n):
        ax.add_patch(Rectangle((x, y + i * ch), 0.11, ch, fc=c, ec="white", lw=0.6, alpha=0.35 + 0.1 * (i % 3),
                               zorder=4))



GA, GB, GC = (0.02, 1.66), (1.82, 2.28), (4.24, 1.14)
group(GA[0], GA[1], "(a) Leakage-controlled curation")
group(GB[0], GB[1], "(b) MSA-GraphNet (Figure 3)")
group(GC[0], GC[1], "(c) Evaluation")
iyc = 1.02

# ================================================================== (a)
x0, wA = GA[0] + 0.09, GA[1] - 0.18
chips = [("Center A  (BUS_UC + BUSI)", BLUE), ("Center B  (BUS-BRA)", ORANGE)]
cy = H - 0.42
for k, (s, c) in enumerate(chips):
    y = cy - k * 0.23
    rbox(x0, y - 0.095, wA, 0.19, fc="white", ec=c, lw=0.9, r=0.05)
    txt(x0 + wA / 2, y, s, fs=FS_S, c=c, w="bold")
arr((x0 + wA / 2, cy - 0.23 - 0.10), (x0 + wA / 2, 1.30), ms=6)
txt(x0 + wA / 2, 1.22, "QC and de-duplication (Center A)", fs=FS_S - 0.2, c=INK)
tw, ty = 0.36, 0.76
th = thumb("pairA.png", x0 + 0.22, ty, tw)
thumb("pairB.png", x0 + wA - 0.22 - tw, ty, tw, th)
txt(x0 + wA / 2, ty + th / 2, "≈", fs=10, w="bold", c=PURP)
txt(x0 + 0.22 + tw / 2, ty - 0.07, "benign", fs=FS_S - 0.4, c=GREEN, w="bold")
txt(x0 + wA - 0.22 - tw / 2, ty - 0.07, "malignant", fs=FS_S - 0.4, c=RED, w="bold")
tot = 2320 + 484 + 489
bx, bw, by, bh = x0, wA, 0.20, 0.17
cur = bx
for n, lab, c in [(2320, "train", BLUE), (484, "val", "#b8860b"), (489, "test", "#b0306a")]:
    w = bw * n / tot
    ax.add_patch(Rectangle((cur, by), w, bh, fc=c, ec="white", lw=0.8, alpha=0.85, zorder=4))
    txt(cur + w / 2, by + bh / 2, lab, fs=FS_S - 0.6, c="white", w="bold")
    cur += w
txt(x0 + wA / 2, by + bh + 0.09, "group-level split, no subject overlap", fs=FS_S - 0.4, c=INK)
txt(x0 + wA / 2, by - 0.085, "Center A alone, or A + B pooled", fs=FS_S - 0.6, c=MUTE)

# ================================================================== (b)
ix, iw = GB[0] + 0.08, 0.40
thumb("a_img.png", ix, iyc - iw / 2 + 0.05, iw, iw)
txt(ix + iw / 2, iyc - iw / 2 - 0.03, "image", fs=FS_S - 0.6, c=MUTE)
bx0, bwid, bh2 = ix + iw + 0.20, 0.86, 0.36
yt, yb = 1.52, 0.80
rbox(bx0, yt - bh2 / 2, bwid, bh2, fc="#e3edf8", ec=BLUE, lw=0.9)
txt(bx0 + bwid / 2, yt + 0.07, "Global branch", fs=FS_S, c=BLUE, w="bold")
txt(bx0 + bwid / 2, yt - 0.09, "EfficientNet-B0", fs=FS_S - 0.6, c=BLUE)
rbox(bx0, yb - bh2 / 2, bwid, bh2, fc="#e4f3ea", ec=GREEN, lw=0.9)
txt(bx0 + bwid / 2, yb + 0.07, "Graph branch", fs=FS_S, c=GREEN, w="bold")
txt(bx0 + bwid / 2, yb - 0.09, "superpixels + GATv2", fs=FS_S - 0.6, c=GREEN)
jx = ix + iw + 0.10
line([ix + iw + 0.01, jx], [iyc + 0.05, iyc + 0.05], lw=0.9)
line([jx, jx], [yb, yt], lw=0.9)
arr((jx, yt), (bx0 - 0.01, yt), c=BLUE, lw=0.9, ms=6)
arr((jx, yb), (bx0 - 0.01, yb), c=GREEN, lw=0.9, ms=6)
fx = bx0 + bwid + 0.15
ax.add_patch(Circle((fx, iyc + 0.14), 0.08, fc="white", ec=LINE, lw=0.9, zorder=4))
fyc = iyc + 0.14
line([fx - 0.05, fx + 0.05], [fyc, fyc], lw=1.0, z=6)
line([fx, fx], [fyc - 0.05, fyc + 0.05], lw=1.0, z=6)
line([bx0 + bwid + 0.01, fx], [yt, yt], c=BLUE, lw=0.9)
arr((fx, yt), (fx, fyc + 0.09), c=BLUE, lw=0.9, ms=6)
line([bx0 + bwid + 0.01, fx], [yb, yb], c=GREEN, lw=0.9)
arr((fx, yb), (fx, fyc - 0.09), c=GREEN, lw=0.9, ms=6)
cx = fx + 0.14
cw = GB[0] + GB[1] - 0.07 - cx
rbox(cx, fyc - 0.25, cw, 0.50, fc="#f3e8f0", ec="#8a1f52", lw=0.9)
txt(cx + cw / 2, fyc + 0.10, "MLP", fs=FS_S, c="#8a1f52", w="bold")
txt(cx + cw / 2, fyc - 0.09, "benign /\nmalignant", fs=FS_S - 0.8, c="#8a1f52")
arr((fx + 0.09, fyc), (cx - 0.01, fyc), lw=0.9, ms=6)
ky = 0.22
kx, kw = bx0 - 0.30, bwid + 0.60
rbox(kx, ky - 0.11, kw, 0.22, fc="#fdf1e4", ec=ORANGE, lw=0.9, ls=(0, (3, 2)))
txt(kx + kw / 2, ky, "mask → KL(m′ ‖ a), training only", fs=FS_S - 0.4, c=ORANGE, w="bold")
arr((bx0 + bwid / 2, yb - bh2 / 2 - 0.01), (bx0 + bwid / 2, ky + 0.12), c=ORANGE, ls=(0, (3, 2)),
    lw=0.9, ms=6)

# ================================================================== (c)
ex, ew = GC[0] + 0.07, GC[1] - 0.14
evals = [("Internal test", "held-out test partition", "#b0306a"),
         ("Zero-shot transfer", "A-only model → BUS-BRA", ORANGE),
         ("Sealed external", "BUS-UCLM, both models", GREEN)]
eh, eg = 0.38, 0.08
top = H - 0.29
for k, (a, b, c) in enumerate(evals):
    y = top - k * (eh + eg) - eh
    rbox(ex, y, ew, eh, fc="white", ec=c, lw=0.9, r=0.05)
    txt(ex + ew / 2, y + eh * 0.66, a, fs=FS_S, c=c, w="bold")
    txt(ex + ew / 2, y + eh * 0.28, b, fs=FS_S - 0.8, c=INK)
txt(ex + ew / 2, 0.20, "AUROC, subgroup\nanalysis, calibration", fs=FS_S - 0.6, c=MUTE)

arr((GA[0] + GA[1] + 0.005, iyc), (GB[0] - 0.005, iyc), c=INK, lw=1.3, ms=8)
arr((GB[0] + GB[1] + 0.005, iyc), (GC[0] - 0.005, iyc), c=INK, lw=1.3, ms=8)

fig.savefig(OUT / "fig00_methodology.pdf")
fig.savefig(OUT / "fig00_methodology.png", dpi=600)
print("saved")
