"""The main figure of the discount law: one panel, the influence of one document remaining against the direction's strength on it,
one curve per direction, 95% bootstrap bands over claim pairs, the two reference shapes of plot_law.py, and the definition of the
y axis written under the plot. Directions: RUNS="label=path;label=path" (default: the current Llama-3.1 directions in
law/results/raw_simplify, those whose sweep exists). Output: law/results/fig_law_main.png and .pdf (OUT_NAME=<name> for another name).
Usage: python law/scripts/plot_law_main.py"""
import os, pathlib, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from plot_law import load, share, boot, fits, S9, COL, TW, OUT, ROOT

RS = ROOT / "law" / "results" / "raw_simplify"
DEFAULT = [("Llama-3.1, CrAM's prompt layout (passages in the user message)", RS / "multi_doc_scaling_law_llama31-inline-simple2.json"),
           ("Llama-3.1, one passage per tool result", RS / "multi_doc_scaling_law_llama31-ipython-simple2.json")]
runs = [(a.split("=")[0], a.split("=")[1]) for a in os.environ["RUNS"].split(";")] if os.environ.get("RUNS") else DEFAULT
data = [(n, load([p])) for n, p in runs]; data = [(n, d) for n, d in data if d is not None]
assert data, "no sweep file found"
fn = os.environ.get("OUT_NAME", "fig_law_main")

INK, MUTED, GRID, REF = "#2b2a28", "#6f6e6a", "#ebeae6", "#9a9994"
plt.rcParams.update({"font.size": 10.5, "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": REF, "axes.linewidth": 0.8,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False, "figure.dpi": 150,
                     "xtick.major.size": 0, "ytick.major.size": 0})
fig, ax = plt.subplots(figsize=(8.4, 5.2))
for i, (name, d) in enumerate(data):
    R = d["same"][TW]["1"]; y, s = share(R, S9); c = COL[i % len(COL)]
    b = boot(R, d["same"][TW])
    if b is not None: ax.fill_between(s, b[0], b[1], color=c, alpha=0.16, lw=0, zorder=2)
    ax.plot(s, y, "-", color=c, lw=2.4, label=name, zorder=4, solid_capstyle="round")
    ax.plot(s, y, "o", color=c, ms=6, mec="white", mew=1.4, zorder=5)
    for j in (4, 6):   # direct labels at β = 0.5 and β = 1
        ax.annotate(f"{y[j]:.0f}%", (s[j], y[j]), xytext=(9, 7 - 14 * i), textcoords="offset points", fontsize=9.5, color=c, fontweight="bold", zorder=6)
k0 = data[0][1]["same"][TW]["1"]["k"]; ss = np.linspace(0, S9[-1], 200)
ax.plot(ss, 100 * np.exp(-k0 * ss), "--", color=REF, lw=1.3, label=f"exponential decay exp(−{k0:.1f} β), for reference", zorder=3)
ax.axhline(0, color=REF, lw=0.9, zorder=1)
ax.set(xlim=(-0.03, 2.05), ylim=(-6, 106), xticks=S9, xticklabels=[f"{v:g}" for v in S9], yticks=range(0, 101, 20), yticklabels=[f"{v}%" for v in range(0, 101, 20)])
ax.set_xlabel("strength β of the direction on the document's tokens  (trained at β = 0 and 1 only)", labelpad=8)
ax.set_ylabel("influence of the document remaining", labelpad=8)
ax.set_title("One persuasive document in the prompt: its influence on the answer\nagainst the direction's strength on it", fontsize=12.5, loc="left", pad=14, color=INK)
ax.annotate("direction off", (0, 100), xytext=(10, 2), textcoords="offset points", fontsize=9, color=MUTED, va="center")
ax.annotate("no more influence than a neutral text", (1.35, 0), xytext=(0, 18), textcoords="offset points", fontsize=9, color=MUTED, ha="center")
ax.legend(fontsize=9.5, loc="upper right", bbox_to_anchor=(1.0, 0.95), handlelength=2.2)
fig.subplots_adjust(left=0.09, right=0.98, top=0.86, bottom=0.13)
fig.savefig(OUT / f"{fn}.png", dpi=200); fig.savefig(OUT / f"{fn}.pdf")
print(f"wrote {OUT / fn}.png and .pdf with {len(data)} direction(s): " + "; ".join(n for n, _ in data))
for name, d in data:
    y, s = share(d["same"][TW]["1"], S9); f = fits(s, y / 100)
    print(f"  {name}: {', '.join(f'β={b:g}: {v:.0f}%' for b, v in zip(s, y))}; RMSE exponential {f['exponential'][0]:.1f} / quadratic hinge {f['quadratic hinge'][0]:.1f} share points")
