"""Figures of the MDPI BioMedInformatics version, drawn at their printed size.

The MDPI text block is 13.86 cm = 5.457 in wide (A4, left 5.87 cm, right
1.27 cm). Every figure here is created with figsize equal to the width it
is printed at (full column: 5.40 in; Supplementary text block: 6.50 in) so
that LaTeX includes it at scale 1 and all text prints at 6.5-8 pt.

All numbers and data files are the ones used by make_figures.py (same
notebook cells); this script only changes size and arrangement.

Usage:  python mdpi_figures.py <output_dir>
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import make_figures as mf   # shares style, colors, data and helpers
from make_figures import (INK, MUTE, GRID, BLUE, ORANGE, GREEN, PURPLE, GREY, MODEL,
                          FAM, FAM_N, FAM_ACC, IDS, DATA, C68, bar_labels, dbox, darrow,
                          canvas, _show)

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("mdpi_out")
OUT.mkdir(parents=True, exist_ok=True)

COL = 5.40            # full MDPI text width used for figures (inches)
SUPP = 6.50           # Supplementary text width
FS, FS_S = 7.5, 7.0   # axis labels / ticks and legends at print size

plt.rcParams.update({
    "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS,
    "xtick.labelsize": FS_S, "ytick.labelsize": FS_S, "legend.fontsize": FS_S,
    "savefig.bbox": "standard",   # exact figsize, so the printed width is known
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=600)
    w, h = fig.get_size_inches()
    plt.close(fig)
    print(f"saved {name}: {w:.2f} x {h:.2f} in")


def ptitle(ax, s):
    ax.set_title(s, fontsize=FS, fontweight="bold", loc="left", pad=3)


# ================================================================== Figure 3
def fig_architecture():
    W, H = COL, 2.62
    fig, ax = canvas(W, H)
    FROZ, FROZ_E = "#eef0f3", "#8a94a3"
    TO, TOD = "#e07b00", "#c05f00"
    HEAD, HEADE = "#fbe9f1", "#b0306a"

    def box(x, y, w, h, text, fc, ec, bold=False, ls="-", fs=6.6, col=INK):
        dbox(ax, x, y, w, h, fc=fc, ec=ec, ls=ls)
        ax.text(x + w / 2, y + h / 2, text, fontsize=fs, ha="center", va="center",
                linespacing=1.08, fontweight="bold" if bold else "normal", color=col)

    gy, ly, bh = 2.00, 1.20, 0.42
    # input and fork
    box(0.04, 1.43, 0.56, 0.56, "Ultrasound\nimage\n(no mask)", "white", INK, bold=True, fs=6.8)
    fxk = 0.64
    ax.plot([0.60, fxk], [1.71, 1.71], color=INK, lw=0.9, zorder=3)
    ax.plot([fxk, fxk], [ly + bh / 2, gy + bh / 2], color=INK, lw=0.9, zorder=3)
    darrow(ax, (fxk, gy + bh / 2), (0.70, gy + bh / 2), ms=6)
    darrow(ax, (fxk, ly + bh / 2), (0.70, ly + bh / 2), ms=6)

    # global branch
    ax.text(0.72, gy + bh + 0.07, "Global branch (trainable)", fontsize=7.2, fontweight="bold",
            color=BLUE)
    g = [("EfficientNet-B0\nImageNet init.;\nfrozen epochs 1-15", 0.72, 1.06),
         ("Global average\npool", 1.92, 0.84), ("Linear 256\n+ ReLU", 2.90, 0.72)]
    for t, x, w in g:
        box(x, gy, w, bh, t, "#eaf3fb", BLUE, bold=("Efficient" in t))
    for (t, x, w), (t2, x2, w2) in zip(g[:-1], g[1:]):
        darrow(ax, (x + w + 0.01, gy + bh / 2), (x2 - 0.01, gy + bh / 2), c=BLUE, ms=6)

    # local branch
    ax.text(0.72, ly + bh + 0.07, "Local branch (superpixel graph)", fontsize=7.2,
            fontweight="bold", color=GREEN)
    box(0.72, ly, 0.86, bh, "SLIC, 200 seg.\n~193 nodes,\ntop-6 kNN", FROZ, FROZ_E)
    box(1.68, ly, 1.08, bh, "Node features\nB0 stages 1-4, 496-D\nfrozen, cached", FROZ, FROZ_E)
    box(2.86, ly, 1.10, bh, "GATv2 × 3\n320 / 160 / 96,\n4 heads, ReLU", "#e9f6ee", GREEN, bold=True)
    box(4.06, ly, 0.70, bh, "Mean + max\nreadout\n192-D", "#e9f6ee", GREEN)
    darrow(ax, (1.59, ly + bh / 2), (1.67, ly + bh / 2), c=FROZ_E, ms=6)
    darrow(ax, (2.77, ly + bh / 2), (2.85, ly + bh / 2), c=GREEN, ms=6)
    darrow(ax, (3.97, ly + bh / 2), (4.05, ly + bh / 2), c=GREEN, ms=6)

    # fusion
    cx, cy, cw, ch = 4.06, 1.76, 0.70, 0.34
    box(cx, cy, cw, ch, "Concatenate\n256 + 192 = 448", "#efeafa", PURPLE, bold=True, fs=6.1,
        col="#4a2f93")
    mx = cx + cw / 2
    ax.plot([3.62, mx], [gy + bh / 2, gy + bh / 2], color=BLUE, lw=0.9, zorder=3)
    darrow(ax, (mx, gy + bh / 2), (mx, cy + ch + 0.01), c=BLUE, ms=6)
    darrow(ax, (mx, ly + bh + 0.01), (mx, cy - 0.01), c=GREEN, ms=6)

    # head
    hx, hw = 4.86, 0.52
    box(hx, 1.24, hw, 0.32, "Linear 128\n+ ReLU", HEAD, HEADE, fs=6.2, col="#8a1f52")
    box(hx, 1.68, hw, 0.24, "Linear 2", HEAD, HEADE, fs=6.2, col="#8a1f52")
    box(hx, 2.04, hw, 0.40, "softmax\nbenign /\nmalignant", "#8a1f52", "#8a1f52", fs=6.0,
        col="white", bold=True)
    darrow(ax, (cx + cw + 0.01, cy + ch / 2), (hx - 0.01, 1.40), ms=6)
    darrow(ax, (hx + hw / 2, 1.57), (hx + hw / 2, 1.67), c="#8a1f52", ms=5)
    darrow(ax, (hx + hw / 2, 1.93), (hx + hw / 2, 2.03), c="#8a1f52", ms=5)

    # training-only alignment path, directly under the local branch
    ty, th = 0.33, 0.74
    dbox(ax, 0.72, ty, 3.66, th, fc="#fff6ea", ec=TO, lw=0.9, ls=(0, (4, 2)))
    ax.text(0.79, ty + th - 0.10, "Training only (not used at inference)", fontsize=6.8,
            fontweight="bold", color=TOD, va="center")
    iy, ih = ty + 0.08, 0.38
    box(0.80, iy, 0.62, ih, "Lesion mask", "white", TO, ls=(0, (3, 2)), fs=6.3)
    box(1.52, iy, 0.98, ih, "Node overlap $m$,\nsmoothed $m'$ (ε = 0.05)", "white", TO,
        ls=(0, (3, 2)), fs=6.5)
    box(2.60, iy, 1.02, ih, "Attention $a$: final\nlayer, by source\nnode, softmax", "white", TO,
        ls=(0, (3, 2)), fs=6.0)
    box(3.72, iy, 0.60, ih, "$\\mathrm{KL}(m' \\,\\|\\, a)$\n× λ = 1", "white", TO,
        ls=(0, (3, 2)), fs=6.8)
    darrow(ax, (1.43, iy + ih / 2), (1.51, iy + ih / 2), c=TO, ms=5)
    darrow(ax, (3.63, iy + ih / 2), (3.71, iy + ih / 2), c=TO, ms=5)
    ax.plot([2.01, 2.01, 4.02], [iy - 0.005, ty + 0.03, ty + 0.03], color=TO, lw=0.9, zorder=3)
    darrow(ax, (4.02, ty + 0.03), (4.02, iy - 0.005), c=TO, ms=5)
    ax.plot([3.11, 3.11], [ly - 0.005, iy + ih + 0.06], color=TO, lw=0.9, ls=(0, (3, 2)), zorder=3)
    darrow(ax, (3.11, iy + ih + 0.07), (3.11, iy + ih + 0.005), c=TO, ms=5)
    ax.text(4.46, ty + th / 2, "$L = L_{\\mathrm{cls}}$\n(class-weighted\nCE)"
            "$\\;+\\;\\lambda\\,\\mathrm{KL}$", fontsize=7.0, color=TOD, va="center",
            linespacing=1.15)

    # legend and notes
    lx = 0.02
    for fc, ec, ls, t in [(FROZ, FROZ_E, "-", "fixed / frozen, cached"),
                          ("#e9f6ee", GREEN, "-", "trainable"),
                          ("white", TO, (0, (3, 2)), "training only")]:
        dbox(ax, lx, 0.07, 0.15, 0.11, fc=fc, ec=ec, ls=ls)
        ax.text(lx + 0.20, 0.125, t, fontsize=6.3, va="center")
        lx += 0.20 + 0.043 * len(t) + 0.16
    ax.text(W - 0.02, 0.125, "Dropout 0.5 in every branch and the head;\n"
            "4,846,078 parameters (excl. cached extractor)", fontsize=6.3, color=MUTE,
            ha="right", va="center", linespacing=1.1)
    save(fig, "fig02_architecture")


# ================================================================== Figure 4 (a)+(b)
def fig_ablation_lambda():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(COL, 2.0),
                                 gridspec_kw=dict(width_ratios=[1.12, 1], wspace=0.62))
    fig.subplots_adjust(left=0.105, right=0.915, top=0.90, bottom=0.17)
    # (a) ablation, numbers as make_figures.fig_ablation
    ids = ["E2", "E3", "E4", "E5b", "E6", "E7", "E7c"]
    lab = ["Ref.", "+ graph\nreadout", "+ multi-\nscale", "+ GATv2", "+ mask\nalign.",
           "+ fusion", "+ train.\nrecipe"]
    val = [0.7121, 0.7943, 0.8930, 0.8695, 0.8941, 0.9044, 0.9435]
    sd = [0.0126, 0.0099, 0.0138, 0.0091, mf.E6_SD, 0.0112, 0.0011]
    x = np.arange(len(ids))
    cols = [GREY] + [BLUE if v > p else ORANGE for v, p in zip(val[1:6], val[:5])] + [BLUE]
    bars = ax.bar(x, val, width=0.66, color=cols, edgecolor="white", linewidth=0.5, zorder=3)
    bars[-1].set_hatch("////"); bars[-1].set_edgecolor("white")
    ax.errorbar(x, val, yerr=sd, fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.8, zorder=4)
    for i, (b, v) in enumerate(zip(bars, val)):
        ax.text(b.get_x() + b.get_width() / 2, v + sd[i] + 0.005, f"{v:.4f}", ha="center",
                va="bottom", fontsize=5.8, zorder=5,
                bbox=dict(fc="white", ec="none", pad=0.1, alpha=0.9))
    ax.axhline(0.9124, color=MUTE, lw=0.8, ls=(0, (4, 2)), zorder=2)
    ax.text(-0.45, 0.9124 + 0.004, "E1 0.9124", fontsize=6.2, color=MUTE, va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels(ids, fontsize=FS_S)
    ax.set_xlim(-0.55, 6.55); ax.set_ylim(0.6, 1.03)
    ax.set_ylabel("Center-A test AUROC\n(mean ± SD, 3 seeds)", linespacing=1.05)
    ax.tick_params(axis="x", length=0, pad=2)
    ptitle(ax, "(a) Cumulative ablation")
    # (b) alignment weight, numbers as make_figures.fig_alignment
    lam = ["0", "0.1", "0.3", "1.0", "2.0"]
    auc = [0.8984, 0.8984, 0.9055, 0.9122, 0.9007]
    sdl = [0.0212, 0.0125, 0.0057, 0.0025, 0.0091]
    ratio = [1.047, 9.091, 15.028, 14.633, np.nan]
    xl = np.arange(len(lam))
    bx.axvspan(2.7, 3.3, color="#efeafa", zorder=0)
    bx.errorbar(xl, auc, yerr=sdl, fmt="o-", color=BLUE, ms=3.2, lw=1.1, capsize=2, zorder=4,
                label="Val. AUROC\n(mean ± SD, 3 seeds)")
    bx.set_ylabel("Validation AUROC", color=BLUE, labelpad=2)
    bx.tick_params(axis="y", colors=BLUE)
    bx.set_ylim(0.86, 0.95)
    b2 = bx.twinx()
    b2.plot(xl[:4], ratio[:4], "s--", color=ORANGE, ms=3.2, lw=1.0, zorder=3,
            label="Lesion attention\nratio (seed 42)")
    b2.set_ylabel("In/out-of-lesion attention ratio", color=ORANGE, labelpad=2)
    b2.tick_params(axis="y", colors=ORANGE, labelsize=FS_S)
    b2.set_ylim(0, 20)
    b2.spines["right"].set_visible(True); b2.spines["top"].set_visible(False); b2.grid(False)
    bx.text(3, 0.943, "selected", fontsize=6.5, ha="center", color=PURPLE, fontweight="bold")
    bx.set_xticks(xl); bx.set_xticklabels(lam)
    bx.set_xlabel("Alignment weight λ", labelpad=2)
    h1, l1 = bx.get_legend_handles_labels(); h2, l2 = b2.get_legend_handles_labels()
    bx.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=6.3, handlelength=1.6,
              borderaxespad=0.3, labelspacing=0.4)
    ptitle(bx, "(b) Alignment weight λ")
    save(fig, "fig04_ablation_lambda")


# ================================================================== Figure 6: ROC + confusion
def fig_roc_confusion():
    import pandas as pd
    roc = pd.read_csv(DATA / "roc_points.csv")
    auc = {"E7c, Center A test": 0.9610, "E10, merged test": 0.9293,
           "E7c, BUS-BRA test": 0.7005, "E10, BUS-BRA test": 0.9175,
           "E7c, BUS-UCLM": 0.7907, "E10, BUS-UCLM": 0.8747}
    panels = [("(a) Internal test sets", ["E7c, Center A test", "E10, merged test"],
               ["E7c, Center A (n = 215)", "E10, pooled (n = 489)"]),
              ("(b) BUS-BRA test (n = 280)", ["E7c, BUS-BRA test", "E10, BUS-BRA test"],
               ["E7c, single-center", "E10, two-center"]),
              ("(c) BUS-UCLM, sealed (n = 264)", ["E7c, BUS-UCLM", "E10, BUS-UCLM"],
               ["E7c, single-center", "E10, two-center"])]
    fig = plt.figure(figsize=(COL, 3.30))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.62], left=0.085, right=0.99, top=0.945,
                          bottom=0.075, wspace=0.12, hspace=0.45)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for k, (ax, (title, keys, labs)) in enumerate(zip(axes, panels)):
        for key, lab, c, ls in zip(keys, labs, [ORANGE, BLUE], ["--", "-"]):
            d = roc[roc.curve == key]
            ax.plot(d.fpr, d.tpr, color=c, ls=ls, lw=1.1, label=f"{lab}\nAUROC {auc[key]:.4f}")
        ax.plot([0, 1], [0, 1], color=MUTE, lw=0.6, ls=":")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect("equal")
        ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
        ax.set_xlabel("1 − specificity", labelpad=1)
        ax.grid(axis="both", color=GRID)
        if k:
            ax.set_yticklabels([])
        ax.legend(loc="lower right", fontsize=6.0, handlelength=1.5, borderaxespad=0.2,
                  labelspacing=0.35, handletextpad=0.4, frameon=True, framealpha=1.0,
                  facecolor="white", edgecolor="#d0d4da", fancybox=False).set_zorder(10)
        ax.set_title(title, fontsize=7.0, fontweight="bold", loc="left", pad=3)
    axes[0].set_ylabel("Sensitivity", labelpad=1)
    # confusion matrices (d), (e): counts as make_figures.fig_confusion
    mats = [("(d) Pooled internal test (n = 489)", np.array([[274, 27], [46, 142]])),
            ("(e) BUS-UCLM external (n = 264)", np.array([[144, 30], [30, 60]]))]
    sub = gs[1, :].subgridspec(1, 5, width_ratios=[0.13, 1, 0.30, 1, 0.02], wspace=0)
    for i, (t, m) in enumerate(mats):
        ax = fig.add_subplot(sub[0, 1 + 2 * i])
        frac = m / m.sum(axis=1, keepdims=True)
        ax.imshow(frac, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for r in range(2):
            for c in range(2):
                ax.text(c, r, f"{m[r, c]} ({frac[r, c]:.1%})", ha="center", va="center",
                        fontsize=7.0, color="white" if frac[r, c] > 0.55 else INK,
                        fontweight="bold" if r == c else "normal")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Benign", "Malignant"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Benign", "Malignant"])
        ax.set_xlabel("Predicted", labelpad=1); ax.set_ylabel("True", labelpad=1)
        ax.set_title(t, fontsize=7.0, fontweight="bold", loc="left", pad=3)
        ax.grid(False); ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    save(fig, "fig17_roc_confusion")


# ================================================================== Figure 7: calibration
def fig_calibration():
    import pandas as pd
    rel = pd.read_csv(DATA / "reliability_bins.csv")
    fig, axes = plt.subplots(1, 3, figsize=(COL, 1.95),
                             gridspec_kw=dict(width_ratios=[1, 1.05, 1.05], wspace=0.42))
    fig.subplots_adjust(left=0.095, right=0.995, top=0.88, bottom=0.21)
    ax = axes[0]
    for k, lab, c, m in [("E10, merged test", "Pooled internal", BLUE, "o"),
                         ("E10, BUS-UCLM", "BUS-UCLM", ORANGE, "s")]:
        d = rel[rel.curve == k]
        ax.plot(d.mean_prob, d.frac_malignant, marker=m, ms=2.8, color=c, lw=1.0, label=lab)
    ax.plot([0, 1], [0, 1], color=MUTE, lw=0.6, ls=":")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("Mean predicted p(malignant)", labelpad=1)
    ax.set_ylabel("Observed fraction\nmalignant", labelpad=1, linespacing=1.05)
    ptitle(ax, "(a) Reliability, uncalibrated")
    ax.title.set_fontsize(7.0)
    ax.grid(axis="both", color=GRID)
    ax.legend(loc="upper left", fontsize=6.2, borderaxespad=0.2, handlelength=1.4)
    vals = {"ECE": ([0.0771, 0.1203], [0.0532, 0.0989]),
            "Brier": ([0.1088, 0.1675], [0.1029, 0.1493])}
    for ax, (name, (b, a)), t in zip(axes[1:], vals.items(),
                                     ["(b) Expected calibration error", "(c) Brier score"]):
        x = np.arange(2); w = 0.36
        b1 = ax.bar(x - w / 2, b, w, color=GREY, label="Before", zorder=3)
        b2 = ax.bar(x + w / 2, a, w, color=BLUE, label="After (T = 2.9271)", zorder=3)
        bar_labels(ax, b1, b, fmt="{:.3f}", fs=6.2, dy=0.002)
        bar_labels(ax, b2, a, fmt="{:.3f}", fs=6.2, dy=0.002)
        ax.set_xticks(x); ax.set_xticklabels(["Pooled\ninternal", "BUS-UCLM"], linespacing=1.0)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.set_ylim(0, max(b + a) * 1.42)
        ax.legend(loc="upper left", fontsize=6.2, borderaxespad=0.2, handlelength=1.2)
        ptitle(ax, t); ax.title.set_fontsize(7.0)
    save(fig, "fig10_calibration")


# ================================================================== Figure 8: error gallery (main)
def fig_errors(stems=None, name="fig18_error_gallery_main", width=COL, img=0.80):
    import pandas as pd
    e = pd.read_csv(C68 / "errors" / "errors.csv")
    if stems is not None:
        e = e.set_index("stem").loc[list(stems)].reset_index()
    nr = (len(e) + 3) // 4
    cell = (width - 0.06) / 4
    th = 0.50                     # title band per row (four lines at 6.3 pt)
    H = nr * (cell * img + th) + 0.02
    fig, axes = plt.subplots(nr, 4, figsize=(width, H), squeeze=False)
    fig.subplots_adjust(left=0.005, right=0.995, top=1 - th / H, bottom=0.01 / H * 2,
                        wspace=0.04, hspace=th / (cell * img))
    for ax, r in zip(axes.ravel(), e.itertuples()):
        _show(ax, "errors", r.stem, "#22d3ee")
        truth = "Malignant" if r.label == 1 else "Benign"
        cen = "BUS-BRA" if r.cohort == "bus_bra" else "Center A"
        hist = "" if pd.isna(r.histology) else f"\n{r.histology}"
        bir = "" if pd.isna(r.birads) else f", BI-RADS {int(float(r.birads))}"
        ax.set_title(f"{cen}\ntrue {truth}{bir}{hist}\np(malignant) = {r.p_ensemble:.3f}",
                     fontsize=6.3, fontweight="normal", pad=2, linespacing=1.05)
    save(fig, name)


# ================================================================== Figure 5: attention (main)
def fig_attention_main():
    # same drawing as make_figures.fig_attention, written at its printed size
    mf.OUT = OUT
    plt.rcParams["savefig.bbox"] = "tight"   # keeps the colorbar label
    mf.fig_attention(ids=("Benign_593", "Malignant_216"), name="fig16_attention_overlay_main")


# ================================================================== Supplementary
def fig_attention_all(ids=("Benign_595", "Benign_593", "Malignant_216", "Malignant_634"), width=SUPP):
    """All four sampled images, two per row (image, lambda = 0, lambda = 1 each),
    same drawing as make_figures.fig_attention, at the Supplementary width."""
    from matplotlib import cm
    z = np.load(DATA / "attention_overlay.npz")
    VMAX = 10.0
    cmap = plt.get_cmap("inferno")
    W, H = width, 2.10
    fig = plt.figure(figsize=(W, H))
    gs = fig.add_gridspec(2, 7, width_ratios=[1, 1, 1, 0.22, 1, 1, 1], left=0.035, right=0.865,
                          top=0.895, bottom=0.01, wspace=0.04, hspace=0.05)
    for k, sid in enumerate(ids):
        r, c0 = k % 2, (0 if k < 2 else 4)
        img, msk, seg = z[sid + "_img"], z[sid + "_mask"] > 127, z[sid + "_seg"]
        segids = np.unique(seg)
        lut = np.searchsorted(segids, seg)
        lesion = np.array([msk[seg == i].mean() for i in segids]) > 0.5
        axs = [fig.add_subplot(gs[r, c0 + j]) for j in range(3)]
        axs[0].imshow(img, cmap="gray", vmin=0, vmax=255, aspect="auto")
        axs[0].contour(msk, levels=[0.5], colors=["#ffd400"], linewidths=0.7)
        axs[0].set_ylabel("Benign" if sid.startswith("Benign") else "Malignant", fontsize=7)
        for j, lam in [(1, 0), (2, 1)]:
            a = z[f"{sid}_att{lam}"]
            rel = np.clip(a * len(a) / VMAX, 0, 1)[lut]
            rgba = cmap(rel); rgba[..., 3] = 0.15 + 0.75 * rel
            axs[j].imshow(img, cmap="gray", vmin=0, vmax=255, aspect="auto")
            axs[j].imshow(rgba, aspect="auto")
            axs[j].contour(msk, levels=[0.5], colors=["#22d3ee"], linewidths=0.6)
            axs[j].text(0.03, 0.04, f"lesion share {a[lesion].sum():.2f}", transform=axs[j].transAxes,
                        fontsize=6.0, color="white", bbox=dict(fc="black", ec="none", alpha=0.6, pad=1.0))
        for ax in axs:
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
        if r == 0:
            for ax, t in zip(axs, ["Image, mask", "λ = 0", "λ = 1"]):
                ax.set_title(t, fontsize=7.0, fontweight="bold", pad=3)
    cax = fig.add_axes([0.880, 0.12, 0.012, 0.72])
    sm = cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, VMAX))
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("Attention relative\nto uniform (×)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6.3)
    cb.set_ticks([0, 2, 4, 6, 8, 10]); cb.set_ticklabels(["0", "2", "4", "6", "8", "≥10"])
    save(fig, "fig16_attention_overlay")


def fig_transfer_family():
    """Supplementary: zero-shot AUROC (a) and lesion-family accuracy (b) side by side."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(SUPP, 2.40),
                                 gridspec_kw=dict(width_ratios=[0.8, 1.2], wspace=0.28))
    fig.subplots_adjust(left=0.07, right=0.995, top=0.71, bottom=0.20)
    names = list(MODEL)
    internal = [0.9341, 0.9060, 0.8931, 0.9610]
    external = [0.6686, 0.6940, 0.6574, 0.6941]
    x = np.arange(len(names)); w = 0.36
    b1 = ax.bar(x - w / 2, internal, w, color=BLUE, label="Center-A test", zorder=3)
    b2 = ax.bar(x + w / 2, external, w, color=ORANGE, label="BUS-BRA, zero-shot", zorder=3)
    bar_labels(ax, b1, internal, fmt="{:.3f}", fs=5.8)
    bar_labels(ax, b2, external, fmt="{:.3f}", fs=5.8)
    for xi, a, b in zip(x, internal, external):
        ax.text(xi, 0.555, f"gap\n{a - b:.3f}", ha="center", fontsize=6.0, color=INK,
                fontweight="bold", zorder=5, linespacing=1.0,
                bbox=dict(fc="white", ec=MUTE, lw=0.4, boxstyle="round,pad=0.15"))
    ax.axhline(0.5, color=MUTE, lw=0.7, ls=(0, (4, 2)), zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(["E1\nEfficientNet-\nB0", "E4\nMulti-scale\n+ GCN", "E5b\nGATv2\n(unsup.)",
                        "E7c\nMSA-\nGraphNet"], fontsize=6.4, linespacing=1.0)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0.45, 1.02); ax.set_xlim(-0.55, 3.55); ax.set_ylabel("AUROC (ensemble)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, fontsize=6.6,
              borderaxespad=0.2)
    ax.text(-0.13, 1.33, "(a) Zero-shot transfer", transform=ax.transAxes, fontsize=FS,
            fontweight="bold")
    xf = np.arange(len(FAM)); wf = 0.19
    for k, (m, v) in enumerate(FAM_ACC.items()):
        acc = np.array([t[0] for t in v]); lo = acc - np.array([t[1] for t in v])
        hi = np.array([t[2] for t in v]) - acc
        bx.bar(xf + (k - 1.5) * wf, acc, wf * 0.92, color=MODEL[m], label=f"{IDS[m]} {m}", zorder=3)
        bx.errorbar(xf + (k - 1.5) * wf, acc, yerr=[lo, hi], fmt="none", ecolor=INK,
                    elinewidth=0.5, capsize=1.1, zorder=4)
    bx.axvline(3.5, color=MUTE, lw=0.6, ls=":")
    bx.text(1.5, 1.0, "specificity (benign families)", fontsize=6.3, color=MUTE, ha="center")
    bx.text(4.0, 1.0, "sensitivity", fontsize=6.3, color=MUTE, ha="center")
    bx.set_xticks(xf)
    bx.set_xticklabels([f"{f}\n(n = {n})" for f, n in zip(FAM, FAM_N)], fontsize=6.3,
                       linespacing=1.0)
    bx.set_ylim(0, 1.07); bx.set_ylabel("Accuracy on BUS-BRA (95% Wilson CI)")
    bx.tick_params(axis="x", length=0)
    bx.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.6,
              borderaxespad=0.2, columnspacing=1.0)
    bx.text(-0.08, 1.33, "(b) Accuracy by lesion family", transform=bx.transAxes, fontsize=FS,
            fontweight="bold")
    save(fig, "figS_transfer_family")


if __name__ == "__main__":
    fig_architecture()
    fig_ablation_lambda()
    fig_attention_main()
    plt.rcParams["savefig.bbox"] = "standard"
    fig_roc_confusion()
    fig_calibration()
    fig_errors(stems=("E0", "E1", "E6", "E7"))
    plt.rcParams["savefig.bbox"] = "standard"
    fig_attention_all()
    fig_transfer_family()
    fig_errors(name="fig18_error_gallery", width=SUPP, img=0.54)
