"""Regenerate every figure of MSA-GraphNet paper v10 in one consistent style.

All numbers are copied from the JournalPaperNew notebook outputs (cell noted
beside each block) so the figures and the tables cannot drift apart.

Usage:  python make_figures.py <output_dir>
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("figures")
OUT.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ style
plt.rcParams.update({
    "font.family": ["Liberation Sans", "Arial"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#e3e7ec",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "pdf.fonttype": 42,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})

SINGLE, DOUBLE = 3.5, 7.16
INK, MUTE, GRID = "#1b2333", "#5a6575", "#e3e7ec"
BLUE, ORANGE, GREEN, RED, PURPLE, GREY = "#1f6fb2", "#d9731a", "#2e8b4e", "#c62828", "#7b3fa8", "#8a94a3"
# one color per architecture, used in every figure
MODEL = {"EfficientNet-B0": "#1f6fb2", "Multi-scale + GCN": "#2e8b4e",
         "GATv2, unsupervised": "#d9731a", "MSA-GraphNet": "#7b3fa8"}


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=600)
    plt.close(fig)
    print("saved", name)


def bar_labels(ax, bars, vals, fmt="{:.4f}", dy=0.004, fs=7, color=INK, bold=False):
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + dy, fmt.format(v),
                ha="center", va="bottom", fontsize=fs, color=color,
                fontweight="bold" if bold else "normal")


# ------------------------------------------------------------------ diagram helpers
def dbox(ax, x, y, w, h, fc, ec, lw=0.9, r=0.03, ls="-", z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def darrow(ax, p0, p1, c=INK, lw=1.0, ms=8, ls="-", z=3):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=c,
                                 lw=lw, ls=ls, zorder=z, shrinkA=0, shrinkB=0))


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


# ================================================================== Fig. 1
# Pipeline overview (four stages). Counts live in Fig. 3 and Table III; this
# figure only names the stages. Thumbnails: real cohort images (thumbnails/).
def fig_architecture():
    W_, H_ = DOUBLE, 3.55
    fig, ax = canvas(W_, H_)
    FROZ, FROZ_E = "#eef0f3", "#8a94a3"
    TO = "#e07b00"

    def box(x, y, w, h, text, fc, ec, bold=False, ls="-", fs=6.9, col=INK):
        dbox(ax, x, y, w, h, fc=fc, ec=ec, ls=ls)
        ax.text(x + w / 2, y + h / 2, text, fontsize=fs, ha="center", va="center",
                linespacing=1.1, fontweight="bold" if bold else "normal", color=col)

    # input
    box(0.05, 1.72, 0.80, 0.56, "Ultrasound\nimage\n(no mask)", "white", INK, bold=True, fs=7.0)

    # global branch (trainable)
    gy = 2.78
    ax.text(1.05, gy + 0.55, "Global branch (trainable)", fontsize=7.4, fontweight="bold", color=BLUE)
    g = [("EfficientNet-B0\nImageNet init.;\nfrozen epochs 1-15", 1.05, 1.30),
         ("Global average\npool", 2.55, 1.00), ("Linear 256\n+ ReLU", 3.75, 0.95)]
    for t, x, w in g:
        box(x, gy, w, 0.50, t, "#eaf3fb", BLUE, bold=("Efficient" in t))
    for (t, x, w), (t2, x2, w2) in zip(g[:-1], g[1:]):
        darrow(ax, (x + w + 0.02, gy + 0.25), (x2 - 0.02, gy + 0.25), c=BLUE)

    # local branch: fixed preprocessing + cached features (gray), GATv2 (trainable)
    ly = 1.30
    ax.text(1.05, ly + 0.58, "Local branch (superpixel graph)", fontsize=7.4, fontweight="bold",
            color=GREEN)
    box(1.05, ly, 1.10, 0.50, "SLIC, 200 seg.\n~193 nodes,\ntop-6 kNN", FROZ, FROZ_E)
    box(2.30, ly, 1.35, 0.50, "Node features\nB0 stages 1-4, 496-D\nfrozen, cached", FROZ, FROZ_E)
    box(3.80, ly, 1.45, 0.50, "GATv2 × 3\n320 / 160 / 96, 4 heads\nReLU after each", "#e9f6ee", GREEN,
        bold=True)
    box(5.40, ly, 0.95, 0.50, "Mean + max\nreadout\n192-D", "#e9f6ee", GREEN)
    darrow(ax, (2.17, ly + 0.25), (2.28, ly + 0.25), c=FROZ_E)
    darrow(ax, (3.67, ly + 0.25), (3.78, ly + 0.25), c=GREEN)
    darrow(ax, (5.27, ly + 0.25), (5.38, ly + 0.25), c=GREEN)

    # input to branches
    ax.plot([0.85, 0.95, 0.95], [2.00, 2.00, gy + 0.25], color=INK, lw=1.0, zorder=3)
    ax.plot([0.95, 0.95], [2.00, ly + 0.25], color=INK, lw=1.0, zorder=3)
    darrow(ax, (0.95, gy + 0.25), (1.03, gy + 0.25))
    darrow(ax, (0.95, ly + 0.25), (1.03, ly + 0.25))

    # fusion and head
    fx, fy = 5.40, 2.05
    box(fx, fy, 0.95, 0.46, "Concatenate\n256 + 192 = 448", "#efeafa", PURPLE, bold=True, fs=6.6,
        col="#4a2f93")
    ax.plot([4.72, 5.875, 5.875], [gy + 0.25, gy + 0.25, fy + 0.48], color=BLUE, lw=1.0, zorder=3)
    darrow(ax, (5.875, gy + 0.10), (5.875, fy + 0.47), c=BLUE)
    darrow(ax, (5.875, ly + 0.52), (5.875, fy - 0.01), c=GREEN)
    hx = 6.48
    box(hx, 1.72, 0.62, 0.36, "Linear 128\n+ ReLU", "#fbe9f1", "#b0306a", fs=6.3, col="#8a1f52")
    box(hx, 2.24, 0.62, 0.30, "Linear 2", "#fbe9f1", "#b0306a", fs=6.3, col="#8a1f52")
    box(hx - 0.02, 2.70, 0.66, 0.42, "softmax\nbenign /\nmalignant", "#8a1f52", "#8a1f52", fs=6.1,
        col="white", bold=True)
    darrow(ax, (fx + 0.97, fy + 0.15), (hx - 0.02, 1.90))
    darrow(ax, (hx + 0.31, 2.10), (hx + 0.31, 2.22), c="#8a1f52", ms=6)
    darrow(ax, (hx + 0.31, 2.56), (hx + 0.31, 2.68), c="#8a1f52", ms=6)

    # training-only alignment path
    ty, th = 0.10, 0.88
    dbox(ax, 1.05, ty, 5.30, th, fc="#fff6ea", ec=TO, lw=1.0, ls=(0, (4, 2)))
    ax.text(1.13, ty + th - 0.12, "Training only (not used at inference)", fontsize=7.1,
            fontweight="bold", color="#c05f00", va="center")
    box(1.15, ty + 0.12, 0.95, 0.46, "Lesion mask", "white", TO, ls=(0, (3, 2)), fs=6.6)
    box(2.25, ty + 0.12, 1.25, 0.46, "Node overlap $m$\nsmoothed $m'$ (ε = 0.05)", "white", TO,
        ls=(0, (3, 2)), fs=6.3)
    box(3.65, ty + 0.12, 1.30, 0.46, "Attention $a$: final layer,\nby source node, softmax", "white",
        TO, ls=(0, (3, 2)), fs=6.3)
    box(5.10, ty + 0.12, 1.15, 0.46, "$\\mathrm{KL}(m' \\,\\|\\, a)$\n× λ = 1", "white", TO,
        ls=(0, (3, 2)), fs=6.6)
    darrow(ax, (2.12, ty + 0.35), (2.23, ty + 0.35), c=TO)
    ax.plot([2.875, 2.875, 5.675], [ty + 0.11, ty + 0.03, ty + 0.03], color=TO, lw=1.0, zorder=3)
    darrow(ax, (5.675, ty + 0.03), (5.675, ty + 0.10), c=TO, ms=6)
    darrow(ax, (4.97, ty + 0.35), (5.08, ty + 0.35), c=TO)
    ax.plot([4.52, 4.52], [ly - 0.01, ty + 0.60], color=TO, lw=1.0, ls=(0, (3, 2)), zorder=3)
    darrow(ax, (4.52, ty + 0.66), (4.52, ty + 0.59), c=TO, ms=6)
    ax.text(6.45, ty + 0.62, "$L = L_{\\mathrm{cls}}$\n(class-weighted CE)\n$+\\,\\lambda\\,\\mathrm{KL}$",
            fontsize=6.5, color="#c05f00", va="center", linespacing=1.15)

    # legend and notes
    lx, lyy = 0.05, 0.98
    for i, (fc, ec, ls, t) in enumerate([(FROZ, FROZ_E, "-", "fixed / frozen, cached"),
                                         ("#e9f6ee", GREEN, "-", "trainable"),
                                         ("white", TO, (0, (3, 2)), "training only")]):
        dbox(ax, lx, lyy - i * 0.22, 0.16, 0.12, fc=fc, ec=ec, ls=ls)
        ax.text(lx + 0.21, lyy - i * 0.22 + 0.06, t, fontsize=6.0, va="center")
    ax.text(W_ - 0.05, H_ - 0.06, "Dropout 0.5 in every branch and the head\n"
            "4,846,078 parameters (excl. cached extractor)", fontsize=6.2, color=MUTE, ha="right",
            va="top", linespacing=1.15)
    save(fig, "fig02_architecture")


# ================================================================== Fig. 4
# Ablation. Numbers: Cells 27, 28, 29, 30b, 33, 34, 37 (Center-A test AUROC,
# mean and SD over 3 seeds, np.std ddof = 0; re-read in Cell 67).
E6_SD = 0.0013   # Cell 67, from results/E6_lambda_sweep_3seed.csv (lambda = 1)


def fig_ablation():
    ids = ["E2", "E3", "E4", "E5b", "E6", "E7", "E7c"]
    lab = ["Ref.", "+ graph\nreadout", "+ multi-\nscale", "+ GATv2", "+ mask\nalign.",
           "+ fusion", "+ train.\nrecipe"]
    val = [0.7121, 0.7943, 0.8930, 0.8695, 0.8941, 0.9044, 0.9435]
    sd = [0.0126, 0.0099, 0.0138, 0.0091, E6_SD if E6_SD is not None else 0.0, 0.0112, 0.0011]
    fig, ax = plt.subplots(figsize=(SINGLE, 2.45))
    x = np.arange(len(ids))
    cols = [GREY] + [BLUE if v > p else ORANGE for v, p in zip(val[1:6], val[:5])] + [BLUE]
    bars = ax.bar(x, val, width=0.62, color=cols, edgecolor="white", linewidth=0.5, zorder=3)
    bars[-1].set_hatch("////"); bars[-1].set_edgecolor("white")
    ax.errorbar(x, val, yerr=sd, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2.2, zorder=4)
    for i, (b, v) in enumerate(zip(bars, val)):
        d = "" if i == 0 else f"\n{v - val[i - 1]:+.4f}"
        ax.text(b.get_x() + b.get_width() / 2, v + sd[i] + 0.006, f"{v:.4f}{d}", ha="center",
                va="bottom", fontsize=5.8, linespacing=1.05, zorder=5,
                bbox=dict(fc="white", ec="none", pad=0.2, alpha=0.95))
    ax.axhline(0.9124, color=MUTE, lw=0.9, ls=(0, (4, 2)), zorder=2)
    ax.text(-0.45, 0.9124 - 0.005, "E1 baseline 0.9124", fontsize=5.9, color=MUTE, va="top")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{i}\n{l}" for i, l in zip(ids, lab)], fontsize=6.2, linespacing=1.05)
    ax.set_ylim(0.6, 1.02)
    ax.set_ylabel("Center-A test AUROC\n(mean ± SD, 3 seeds)")
    ax.tick_params(axis="x", length=0)
    from matplotlib.patches import Patch
    h = [Patch(fc=GREY, label="reference"), Patch(fc=BLUE, label="gain (+)"),
         Patch(fc=ORANGE, label="loss (−)"), Patch(fc=BLUE, hatch="////", ec="white", label="recipe only")]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=6.0,
              handlelength=1.2, columnspacing=0.8)
    save(fig, "fig04_ablation")


# ================================================================== Fig. 5
# Alignment weight. Numbers: Cell 33 (val AUROC, 3 seeds), Cell 32 (attention ratio, seed 42).
def fig_alignment():
    lam = ["0", "0.1", "0.3", "1.0", "2.0"]
    auc = [0.8984, 0.8984, 0.9055, 0.9122, 0.9007]
    sd = [0.0212, 0.0125, 0.0057, 0.0025, 0.0091]
    ratio = [1.047, 9.091, 15.028, 14.633, np.nan]
    fig, ax = plt.subplots(figsize=(SINGLE, 2.2))
    x = np.arange(len(lam))
    ax.errorbar(x, auc, yerr=sd, fmt="o-", color=BLUE, ms=4, lw=1.2, capsize=2.5, zorder=4,
                label="Validation AUROC (mean ± SD, 3 seeds)")
    ax.set_ylabel("Validation AUROC", color=BLUE)
    ax.tick_params(axis="y", colors=BLUE)
    ax.set_ylim(0.86, 0.94)
    ax2 = ax.twinx()
    ax2.plot(x[:4], ratio[:4], "s--", color=ORANGE, ms=4, lw=1.1, zorder=3,
             label="Lesion attention ratio (seed 42)")
    ax2.set_ylabel("In/out-of-lesion attention ratio", color=ORANGE)
    ax2.tick_params(axis="y", colors=ORANGE)
    ax2.set_ylim(0, 18)
    ax2.spines["right"].set_visible(True); ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax.axvspan(2.7, 3.3, color="#efeafa", zorder=0)
    ax.text(3, 0.935, "selected", fontsize=6.6, ha="center", color=PURPLE, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([f"λ = {l}" for l in lam])
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, fontsize=6.6)
    save(fig, "fig05_alignment_weight")


# ================================================================== Fig. 7
# Zero-shot transfer. Numbers: Cell 51.
def fig_transfer():
    names = list(MODEL)
    # Both columns are three-seed ensembles (Cell 38 output), v11.
    internal = [0.9341, 0.9060, 0.8931, 0.9610]
    external = [0.6686, 0.6940, 0.6574, 0.6941]
    fig, ax = plt.subplots(figsize=(SINGLE, 2.3))
    x = np.arange(len(names)); w = 0.36
    b1 = ax.bar(x - w / 2, internal, w, color=BLUE, label="Center-A test (ensemble)", zorder=3)
    b2 = ax.bar(x + w / 2, external, w, color=ORANGE, label="BUS-BRA, zero-shot (ensemble)", zorder=3)
    bar_labels(ax, b1, internal, fmt="{:.3f}", fs=6.4)
    bar_labels(ax, b2, external, fmt="{:.3f}", fs=6.4)
    for xi, a, b in zip(x, internal, external):
        ax.text(xi, 0.555, f"gap {a - b:.3f}", ha="center", fontsize=6.2, color=INK, fontweight="bold",
                zorder=5, bbox=dict(fc="white", ec=MUTE, lw=0.5, pad=1.2, boxstyle="round,pad=0.2"))
    ax.axhline(0.5, color=MUTE, lw=0.8, ls=(0, (4, 2)), zorder=2)
    ax.text(3.95, 0.505, "chance", fontsize=5.8, color=MUTE, ha="right", va="bottom")
    ax.set_xticks(x); ax.set_xticklabels(["E1\nEfficientNet-\nB0", "E4\nMulti-scale\n+ GCN",
                                          "E5b\nGATv2\n(unsup.)", "E7c\nMSA-\nGraphNet"], fontsize=6.4,
                       linespacing=1.05)
    ax.set_ylim(0.45, 1.02); ax.set_xlim(-0.6, 3.98); ax.set_ylabel("AUROC")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.4)
    save(fig, "fig06_transfer_failure")


# ================================================================== Fig. 8
# Lesion family accuracy with 95% Wilson CI. Numbers: Cell 53 accuracies,
# CIs from Cell 67 (results/family_accuracy_ci.csv).
FAM = ["Benign,\ncystic", "Fibro-\nadenoma", "Benign,\nother solid", "Benign,\nother", "Malignant"]
FAM_N = [250, 835, 121, 62, 607]
FAM_ACC = {"EfficientNet-B0": [(0.640, 0.579, 0.697), (0.556, 0.522, 0.589), (0.446, 0.361, 0.535),
                               (0.677, 0.554, 0.780), (0.676, 0.637, 0.711)],
           "Multi-scale + GCN": [(0.664, 0.603, 0.720), (0.521, 0.487, 0.555), (0.471, 0.384, 0.560),
                                 (0.613, 0.488, 0.724), (0.705, 0.668, 0.740)],
           "GATv2, unsupervised": [(0.388, 0.330, 0.450), (0.278, 0.249, 0.309), (0.281, 0.209, 0.367),
                                   (0.290, 0.192, 0.413), (0.893, 0.866, 0.915)],
           "MSA-GraphNet": [(0.508, 0.446, 0.569), (0.401, 0.368, 0.435), (0.264, 0.194, 0.349),
                            (0.371, 0.262, 0.495), (0.847, 0.816, 0.873)]}
IDS = {"EfficientNet-B0": "E1", "Multi-scale + GCN": "E4", "GATv2, unsupervised": "E5b",
       "MSA-GraphNet": "E7c"}


def fig_lesion_family():
    fig, ax = plt.subplots(figsize=(SINGLE, 2.45))
    x = np.arange(len(FAM)); w = 0.19
    for k, (m, v) in enumerate(FAM_ACC.items()):
        acc = np.array([t[0] for t in v]); lo = acc - np.array([t[1] for t in v])
        hi = np.array([t[2] for t in v]) - acc
        ax.bar(x + (k - 1.5) * w, acc, w * 0.92, color=MODEL[m], label=f"{IDS[m]} {m}", zorder=3)
        ax.errorbar(x + (k - 1.5) * w, acc, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.6,
                    capsize=1.3, zorder=4)
    ax.axvline(3.5, color=MUTE, lw=0.6, ls=":")
    ax.text(1.5, 1.0, "specificity (benign families)", fontsize=6.0, color=MUTE, ha="center")
    ax.text(4.0, 1.0, "sensitivity", fontsize=6.0, color=MUTE, ha="center")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{f}\n(n = {n})" for f, n in zip(FAM, FAM_N)], fontsize=6.2, linespacing=1.05)
    ax.set_ylim(0, 1.06); ax.set_ylabel("Accuracy on BUS-BRA\n(95% Wilson CI)")
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.2)
    save(fig, "fig07_lesion_family")


# ================================================================== ROC curves
# Numbers: results/roc_points.csv written by Cell 67 (three-seed ensembles).
DATA = Path(__file__).resolve().parent / "data"


def fig_roc():
    import pandas as pd
    roc = pd.read_csv(DATA / "roc_points.csv")
    auc = {"E7c, Center A test": 0.9610, "E10, merged test": 0.9293,
           "E7c, BUS-BRA test": 0.7005, "E10, BUS-BRA test": 0.9175,
           "E7c, BUS-UCLM": 0.7907, "E10, BUS-UCLM": 0.8747}
    panels = [("(a) Internal test sets", ["E7c, Center A test", "E10, merged test"],
               ["E7c, Center-A (n = 215)", "E10, pooled (n = 489)"]),
              ("(b) BUS-BRA test partition (n = 280)", ["E7c, BUS-BRA test", "E10, BUS-BRA test"],
               ["E7c, single-center", "E10, two-center"]),
              ("(c) BUS-UCLM, sealed (n = 264)", ["E7c, BUS-UCLM", "E10, BUS-UCLM"],
               ["E7c, single-center", "E10, two-center"])]
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.85), sharey=True)
    for ax, (title, keys, labs) in zip(axes, panels):
        for k, lab, c, ls in zip(keys, labs, [ORANGE, BLUE], ["--", "-"]):
            d = roc[roc.curve == k]
            ax.plot(d.fpr, d.tpr, color=c, ls=ls, lw=1.3, label=f"{lab}\nAUROC {auc[k]:.4f}")
        ax.plot([0, 1], [0, 1], color=MUTE, lw=0.7, ls=":")
        ax.set_title(title, fontsize=8.4)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect("equal")
        ax.set_xlabel("1 − specificity")
        ax.grid(axis="both", color=GRID)
        ax.legend(loc="lower right", fontsize=6.6, handlelength=1.6)
    axes[0].set_ylabel("Sensitivity")
    save(fig, "fig17_roc")


# ================================================================== Calibration + reliability
# Numbers: Cell 66 (ECE, Brier before/after T = 2.9271); reliability bins of
# the uncalibrated ensembles from results/reliability_bins.csv (Cell 67).
def fig_calibration():
    import pandas as pd
    rel = pd.read_csv(DATA / "reliability_bins.csv")
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.3),
                             gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    ax = axes[0]
    for k, lab, c, m in [("E10, merged test", "Pooled internal test", BLUE, "o"),
                         ("E10, BUS-UCLM", "BUS-UCLM", ORANGE, "s")]:
        d = rel[rel.curve == k]
        ax.plot(d.mean_prob, d.frac_malignant, marker=m, ms=3.5, color=c, lw=1.1, label=lab)
    ax.plot([0, 1], [0, 1], color=MUTE, lw=0.7, ls=":")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xlabel("Mean predicted p(malignant)"); ax.set_ylabel("Observed fraction malignant")
    ax.set_title("(a) Reliability, uncalibrated", fontsize=7.6)
    ax.grid(axis="both", color=GRID); ax.legend(loc="upper left", fontsize=6.0)
    vals = {"ECE": ([0.0771, 0.1203], [0.0532, 0.0989]), "Brier": ([0.1088, 0.1675], [0.1029, 0.1493])}
    for ax, (name, (b, a)), t in zip(axes[1:], vals.items(), ["(b) Expected calibration error",
                                                             "(c) Brier score"]):
        x = np.arange(2); w = 0.36
        b1 = ax.bar(x - w / 2, b, w, color=GREY, label="Before", zorder=3)
        b2 = ax.bar(x + w / 2, a, w, color=BLUE, label="After (T = 2.9271)", zorder=3)
        bar_labels(ax, b1, b, fmt="{:.3f}", fs=6.0, dy=0.002)
        bar_labels(ax, b2, a, fmt="{:.3f}", fs=6.0, dy=0.002)
        ax.set_xticks(x); ax.set_xticklabels(["Pooled\ninternal test", "BUS-UCLM"], fontsize=6.6)
        ax.set_title(t, fontsize=7.6); ax.set_ylim(0, max(b + a) * 1.25)
        ax.legend(loc="upper left", fontsize=5.8)
    save(fig, "fig10_calibration")


# ================================================================== Attention overlays
# Data: results/attention_overlay.npz from Cell 67 (seed-42 E6 checkpoints,
# lambda = 0 and 1; four Center-A test images drawn with random_state 0).
def fig_attention(ids=("Benign_595", "Benign_593", "Malignant_216", "Malignant_634"),
                  name="fig16_attention_overlay"):
    from matplotlib import cm
    z = np.load(DATA / "attention_overlay.npz")
    VMAX = 10.0
    cmap = plt.get_cmap("inferno")
    nr = len(ids)
    fig, axes = plt.subplots(nr, 3, figsize=(SINGLE, 0.35 + 1.05 * nr), squeeze=False)
    for r, sid in enumerate(ids):
        img, msk, seg = z[sid + "_img"], z[sid + "_mask"] > 127, z[sid + "_seg"]
        segids = np.unique(seg)
        lut = np.searchsorted(segids, seg)
        lesion = np.array([msk[seg == i].mean() for i in segids]) > 0.5
        axes[r, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[r, 0].contour(msk, levels=[0.5], colors=["#ffd400"], linewidths=0.7)
        axes[r, 0].set_ylabel(("Benign" if sid.startswith("Benign") else "Malignant"), fontsize=7)
        for c, lam in [(1, 0), (2, 1)]:
            a = z[f"{sid}_att{lam}"]
            rel = np.clip(a * len(a) / VMAX, 0, 1)[lut]
            rgba = cmap(rel); rgba[..., 3] = 0.15 + 0.75 * rel
            axes[r, c].imshow(img, cmap="gray", vmin=0, vmax=255)
            axes[r, c].imshow(rgba)
            axes[r, c].contour(msk, levels=[0.5], colors=["#22d3ee"], linewidths=0.6)
            axes[r, c].text(0.03, 0.04, f"lesion share {a[lesion].sum():.2f}", transform=axes[r, c].transAxes,
                            fontsize=5.8, color="white", bbox=dict(fc="black", ec="none", alpha=0.6, pad=1.2))
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    for c, t in enumerate(["Image and lesion mask", "λ = 0", "λ = 1"]):
        axes[0, c].set_title(t, fontsize=7.2)
    fig.subplots_adjust(left=0.07, right=0.88, top=1 - 0.22 / (0.35 + 1.05 * nr), bottom=0.02,
                        wspace=0.04, hspace=0.06)
    cax = fig.add_axes([0.9, 0.2, 0.025, 0.6])
    sm = cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, VMAX))
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("Attention relative to uniform (×)", fontsize=6.2)
    cb.ax.tick_params(labelsize=5.8)
    cb.set_ticks([0, 2, 4, 6, 8, 10]); cb.set_ticklabels(["0", "2", "4", "6", "8", "≥10"])
    save(fig, name)


# ================================================================== Confusion matrices
# Counts derived from Cell 65 (frozen threshold 0.6873, raw operating point):
# internal 188 malignant / 301 benign, sens 0.7553, spec 0.9103;
# BUS-UCLM 90 malignant / 174 benign, sens 0.6667, spec 0.8276.
def fig_confusion():
    mats = [("Pooled internal test (n = 489)", np.array([[274, 27], [46, 142]])),
            ("BUS-UCLM external (n = 264)", np.array([[144, 30], [30, 60]]))]
    fig, axs = plt.subplots(1, 2, figsize=(SINGLE, 1.85))
    for ax, (t, m) in zip(axs, mats):
        rowsum = m.sum(axis=1, keepdims=True)
        frac = m / rowsum
        ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{m[i, j]}\n({frac[i, j]:.1%})", ha="center", va="center", fontsize=7,
                        color="white" if frac[i, j] > 0.55 else INK, fontweight="bold" if i == j else "normal")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Benign", "Malignant"], fontsize=6.8)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Benign", "Malignant"], fontsize=6.8, rotation=90, va="center")
        ax.set_xlabel("Predicted", fontsize=7); ax.set_title(t, fontsize=7.2)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    axs[0].set_ylabel("True", fontsize=7)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig14_confusion")


# ================================================================== Dataset samples
# Images exported by Cell 68 (random_state 0 per cohort and lesion type).
C68 = DATA / "cell68"


def _show(ax, folder, stem, color):
    from PIL import Image as _Im
    img = np.asarray(_Im.open(C68 / folder / f"{stem}_img.png").convert("L"))
    msk = np.asarray(_Im.open(C68 / folder / f"{stem}_mask.png").convert("L")) > 127
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    if msk.any():
        ax.contour(msk, levels=[0.5], colors=[color], linewidths=0.8)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def fig_samples():
    import pandas as pd
    meta = pd.read_csv(C68 / "samples" / "samples.csv").set_index("stem")
    rows = [("Center A\n(BUS_UC + BUSI)", [("A_benign0", "Benign"), ("A_benign1", "Benign"),
                                            ("A_malignant0", "Malignant")]),
            ("Center B\n(BUS-BRA)", [("B_cystic", "Benign, cystic\n(fibrocystic change)"),
                                     ("B_fibroadenoma", "Benign, fibroadenoma"),
                                     ("B_malignant", "Malignant (IDC)")]),
            ("BUS-UCLM\n(sealed external)", [("U_benign0", "Benign"), ("U_benign1", "Benign"),
                                              ("U_malignant0", "Malignant")])]
    fig, axes = plt.subplots(3, 3, figsize=(SINGLE, 3.75))
    for r, (cohort, items) in enumerate(rows):
        for c, (stem, lab) in enumerate(items):
            ax = axes[r, c]
            _show(ax, "samples", stem, "#e53935")
            ax.set_title(lab, fontsize=6.0, pad=2, linespacing=1.0)
        axes[r, 0].set_ylabel(cohort, fontsize=6.6, linespacing=1.05)
    fig.subplots_adjust(left=0.13, right=0.995, top=0.95, bottom=0.01, wspace=0.05, hspace=0.32)
    save(fig, "fig15_samples")


# ================================================================== Error gallery
# Pooled-internal-test images misclassified by all three E10 seeds (31 in
# Cell 60); eight drawn by Cell 68 (random_state 0: six BUS-BRA, two Center A).
def fig_errors(stems=None, name="fig18_error_gallery"):
    import pandas as pd
    e = pd.read_csv(C68 / "errors" / "errors.csv")
    if stems is not None:
        e = e.set_index("stem").loc[list(stems)].reset_index()
    nr = (len(e) + 3) // 4
    fig, axes = plt.subplots(nr, 4, figsize=(DOUBLE, 1.95 * nr - 0.05 * (nr - 1)), squeeze=False)
    for ax, r in zip(axes.ravel(), e.itertuples()):
        _show(ax, "errors", r.stem, "#22d3ee")
        truth = "Malignant" if r.label == 1 else "Benign"
        cen = "BUS-BRA" if r.cohort == "bus_bra" else "Center A"
        hist = "" if pd.isna(r.histology) else f"\n{r.histology}"
        bir = "" if pd.isna(r.birads) else f", BI-RADS {int(float(r.birads))}"
        ax.set_title(f"{cen}: true {truth}{bir}{hist}\np(malignant) = {r.p_ensemble:.3f}", fontsize=6.4,
                     pad=3, linespacing=1.1)
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.27 / (1.95 * nr - 0.05 * (nr - 1)) * nr / nr,
                        bottom=0.01, wspace=0.05, hspace=0.42)
    save(fig, name)


# Main-text versions (v12): two attention rows (the failure case discussed in
# the text and one malignant image) and four of the eight error images (one
# false positive and one false negative per cohort). Full versions: Supplementary.
def fig_attention_main():
    fig_attention(ids=("Benign_593", "Malignant_216"), name="fig16_attention_overlay_main")


def fig_errors_main():
    fig_errors(stems=("E0", "E1", "E6", "E7"), name="fig18_error_gallery_main")


if __name__ == "__main__":
    for f in [fig_architecture, fig_ablation, fig_alignment,
              fig_transfer, fig_lesion_family, fig_calibration, fig_roc, fig_attention, fig_confusion, fig_samples, fig_errors,
              fig_attention_main, fig_errors_main]:
        f()
