import csv, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
d = "results/final"; nd = "results/ablation_tmwm_no_idf"; out = sys.argv[1] if len(sys.argv) > 1 else "figures/fig_curves.pdf"
runs = [("attr_mw", "attr_mw (proposed)", "#257de0", "o"),
        ("msmp_plus", "MSMP+ model words (baseline)", "#f47230", "s"),
        ("attr", "attr (ablation)", "#00b894", "^"),
        ("attr_words", "attr_words (robustness)", "#f2a600", "v")]
def load(name, folder=None): return list(csv.DictReader(open(f"{folder or d}/{name}.csv")))
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
                     "axes.edgecolor": "#888888", "xtick.color": "#444444", "ytick.color": "#444444"})
fig, axes = plt.subplots(2, 2, figsize=(4.8, 3.0))
panels = [("PC", "Pair completeness (PC)", (0, 1.02)), ("PQ", "Pair quality (PQ)", None),
          ("F1*", r"F$_1^*$ (LSH stage)", None), ("F1", r"F$_1$ (after MSM)", (0, 0.65))]
for ax, (col, lab, ylim) in zip(axes.flat, panels):
    for r, name, c, m in runs:
        rows = load(f"curve_{r}")
        ax.plot([float(v["fraction"]) for v in rows], [float(v[col]) for v in rows],
                color=c, marker=m, ls="-", lw=1.2, ms=2.8, label=name, zorder=3)
    if col == "F1":
        for r, name, c, m in runs[:2]:
            rows = load(f"curve_{r}", nd)
            ax.plot([float(v["fraction"]) for v in rows], [float(v[col]) for v in rows],
                    color=c, marker=m, ls="--", lw=1.0, ms=2.6, mfc="white", zorder=3)
        ax.axhline(0.542, color="#555555", lw=0.8, ls=":", zorder=2)
        ax.axhline(0.389, color="#555555", lw=0.9, zorder=2)
        ax.text(3e-5, 0.556, "MSM-IDF 0.542", color="#333333", fontsize=5.8)
        ax.text(3e-5, 0.403, "MSM 0.389", color="#333333", fontsize=5.8)
    ax.set_xscale("log"); ax.set_xlim(2.5e-5, 1.1)
    if ylim: ax.set_ylim(*ylim)
    else: ax.set_ylim(bottom=0)
    ax.set_ylabel(lab); ax.tick_params(length=2)
for ax in axes[1]: ax.set_xlabel("Fraction of comparisons (log scale)")
h, l = axes[0, 0].get_legend_handles_labels()
h += [Line2D([], [], color="#555555", ls="-", lw=1.2), Line2D([], [], color="#555555", ls="--", lw=1.0, marker="o", mfc="white", ms=2.6)]
l += [r"F$_1$: with IDF title similarity", r"F$_1$: without IDF (TMWM)"]
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, 1.01))
fig.tight_layout(rect=(0, 0, 1, 0.9), h_pad=0.6, w_pad=1.0)
fig.savefig(out); fig.savefig(out.replace(".pdf", ".png"), dpi=200)
