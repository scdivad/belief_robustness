"""The main figure of the discount law, in paper style: one panel, the influence of one document remaining against the direction's
strength on it, one curve per direction with a 95% bootstrap band over claim pairs, and the exponential fit of the first curve as a
reference. Directions: RUNS="label=path;label=path" (default: the current Llama-3.1 directions in law/results/raw_simplify, those
whose sweep exists). Output: law/results/fig_law_main.png and .pdf (OUT_NAME=<name> for another name).
Usage: python law/scripts/plot_law_main.py"""
import os, pathlib, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from plot_law import load, share, boot, fits, S9, TW, OUT, ROOT

RS = ROOT / "law" / "results" / "raw_simplify"
DEFAULT = [("Llama-3.1, CrAM's prompt layout", RS / "multi_doc_scaling_law_llama31-inline-simple2.json"),
           ("Llama-3.1, one passage per tool result", RS / "multi_doc_scaling_law_llama31-ipython-simple2.json")]
runs = [(a.split("=")[0], a.split("=")[1]) for a in os.environ["RUNS"].split(";")] if os.environ.get("RUNS") else DEFAULT
data = [(n, load([p])) for n, p in runs]; data = [(n, d) for n, d in data if d is not None]
assert data, "no sweep file found"
fn = os.environ.get("OUT_NAME", "fig_law_main")

COLORS = ["#1f5fb4", "#d1495b", "#2a9d8f", "#e9a03b"]
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.labelsize": 9, "axes.titlesize": 9.5, "legend.fontsize": 8,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "black", "axes.linewidth": 0.8, "xtick.direction": "out", "ytick.direction": "out",
                     "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
                     "axes.grid": False, "legend.frameon": False, "figure.dpi": 150})
fig, ax = plt.subplots(figsize=(5.6, 3.7))
for i, (name, d) in enumerate(data):
    R = d["same"][TW]["1"]; y, s = share(R, S9); c = COLORS[i % len(COLORS)]
    b = boot(R, d["same"][TW])
    if b is not None: ax.fill_between(s, b[0], b[1], color=c, alpha=0.15, lw=0, zorder=2)
    ax.plot(s, y, "-o", color=c, lw=1.6, ms=4, label=name, zorder=4)
k0 = data[0][1]["same"][TW]["1"]["k"]; ss = np.linspace(0, S9[-1], 200)
ax.plot(ss, 100 * np.exp(-k0 * ss), "--", color="black", lw=0.9, label=f"exp(−{k0:.1f} β), for reference", zorder=3)
ax.axhline(0, color="black", lw=0.6, zorder=1)
XT = [0, 0.25, 0.5, 0.75, 1, 1.5, 2]
ax.set(xlim=(-0.02, 2.04), ylim=(-5, 104), xticks=XT, xticklabels=[f"{v:g}" for v in XT], yticks=range(0, 101, 20))
ax.set_xlabel("strength β of the direction on the document's tokens")
ax.set_ylabel("influence of the document remaining (%)")
ax.set_title("Influence of a persuasive document remaining, against the direction's strength", fontsize=8.6)
ax.legend(loc="upper right", handlelength=2.4)
fig.tight_layout(pad=0.6)
fig.savefig(OUT / f"{fn}.png", dpi=300); fig.savefig(OUT / f"{fn}.pdf")
print(f"wrote {OUT / fn}.png and .pdf with {len(data)} direction(s): " + "; ".join(n for n, _ in data))
for name, d in data:
    y, s = share(d["same"][TW]["1"], S9); f = fits(s, y / 100)
    print(f"  {name}: {', '.join(f'β={b:g}: {v:.0f}%' for b, v in zip(s, y))}; RMSE exponential {f['exponential'][0]:.1f} / quadratic hinge {f['quadratic hinge'][0]:.1f} share points")
