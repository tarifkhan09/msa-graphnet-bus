"""Column-width (5.40 in) versions of the five figures of the 3-Dec MDPI
version that extended past the text column. Same data and drawings as
mdpi_figures.py; usage: python mdpi30.py <outdir>"""
import numpy as np
import matplotlib.pyplot as plt
import mdpi_figures as M
from mdpi_figures import COL, ORANGE, BLUE, MUTE, GRID

def fig_roc():
    import pandas as pd
    roc = pd.read_csv(M.DATA / "roc_points.csv")
    auc = {"E7c, Center A test": 0.9610, "E10, merged test": 0.9293,
           "E7c, BUS-BRA test": 0.7005, "E10, BUS-BRA test": 0.9175,
           "E7c, BUS-UCLM": 0.7907, "E10, BUS-UCLM": 0.8747}
    panels = [("(a) Internal test sets", ["E7c, Center A test", "E10, merged test"],
               ["E7c, Center A (n = 215)", "E10, pooled (n = 489)"]),
              ("(b) BUS-BRA test (n = 280)", ["E7c, BUS-BRA test", "E10, BUS-BRA test"],
               ["E7c, single-center", "E10, two-center"]),
              ("(c) BUS-UCLM (n = 264)", ["E7c, BUS-UCLM", "E10, BUS-UCLM"],
               ["E7c, single-center", "E10, two-center"])]
    fig, axes = plt.subplots(1, 3, figsize=(COL, 2.02))
    fig.subplots_adjust(left=0.085, right=0.975, top=0.90, bottom=0.17, wspace=0.17)
    for k, (ax, (title, keys, labs)) in enumerate(zip(axes, panels)):
        for key, lab, c, ls in zip(keys, labs, [ORANGE, BLUE], ["--", "-"]):
            d = roc[roc.curve == key]
            ax.plot(d.fpr, d.tpr, color=c, ls=ls, lw=1.1, label=f"{lab}\nAUROC {auc[key]:.4f}")
        ax.plot([0, 1], [0, 1], color=MUTE, lw=0.6, ls=":")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect("equal")
        ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_xlabel("1 − specificity", labelpad=1)
        ax.grid(axis="both", color=GRID)
        if k:
            ax.set_yticklabels([])
        ax.legend(loc="lower right", fontsize=6.0, handlelength=1.5, borderaxespad=0.2,
                  labelspacing=0.35, handletextpad=0.4, frameon=True, framealpha=1.0,
                  facecolor="white", edgecolor="#d0d4da", fancybox=False).set_zorder(10)
        ax.set_title(title, fontsize=7.0, fontweight="bold", loc="left", pad=3)
    axes[0].set_ylabel("Sensitivity", labelpad=1)
    M.save(fig, "fig17_roc")

if __name__ == "__main__":
    plt.rcParams["savefig.bbox"] = "standard"
    M.fig_architecture()
    fig_roc()
    M.fig_calibration()
    M.fig_errors(name="fig18_error_gallery", width=COL, img=0.86)
