"""The main figure of the discount law: one panel, the influence of one document remaining against the direction's strength on it,
one curve per direction with a 95% bootstrap band over claim pairs, labelled directly, and the exponential fit of the first curve as
a dashed reference. Single-column paper figure (3.5 x 2.6 in, serif, 8-9 pt, no title: the caption does that job), saved as PDF
(vector) and PNG. Directions: RUNS="label=path;label=path" (default: the current Llama-3.1 directions in law/results/raw_simplify,
those whose sweep exists). Output: law/results/fig_law_main.pdf and .png (OUT_NAME=<name> for another name).
Usage: python law/scripts/plot_law_main.py"""
import os, pathlib, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from plot_law import load, share, boot, fits, S9, TW, OUT, ROOT

RS = ROOT / "law" / "results" / "raw_simplify"
DEFAULT = [("learned direction (inline passages)", RS / "multi_doc_scaling_law_llama31-inline-simple2.json"),
           ("learned direction (tool results)", RS / "multi_doc_scaling_law_llama31-ipython-simple2.json")]
runs = [(a.split("=")[0], a.split("=")[1]) for a in os.environ["RUNS"].split(";")] if os.environ.get("RUNS") else DEFAULT
data = [(n, load([p])) for n, p in runs]; data = [(n, d) for n, d in data if d is not None]
assert data, "no sweep file found"
fn = os.environ.get("OUT_NAME", "fig_law_main")

plt.rcParams.update({
    "figure.figsize": (3.5, 2.6),      # single-column width, inches
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "font.family": "serif", "mathtext.fontset": "cm",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "lines.linewidth": 1.5,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})
fig, ax = plt.subplots()
for i, (name, d) in enumerate(data):
    R = d["same"][TW]["1"]; y, s = share(R, S9); c = f"C{i}"
    b = boot(R, d["same"][TW])
    if b is not None: ax.fill_between(s, b[0], b[1], color=c, alpha=0.2, lw=0)
    ax.plot(s, y, "-o", color=c, ms=3)
    ax.annotate(name, (s[3], y[3]), xytext=(5, 3 - 11 * i), textcoords="offset points", fontsize=8, color=c)   # direct label at β = 0.375
k0 = data[0][1]["same"][TW]["1"]["k"]; ss = np.linspace(0, S9[-1], 200)
ax.plot(ss, 100 * np.exp(-k0 * ss), "--", color="0.3", lw=1)
ax.annotate(f"exp($-${k0:.1f}$\\beta$), reference", (1.1, 100 * np.exp(-k0 * 1.1)), xytext=(0, 5), textcoords="offset points", fontsize=8, color="0.3")
ax.axhline(0, color="black", lw=0.5)
XT = [0, 0.5, 1, 1.5, 2]
ax.set(xticks=XT, xticklabels=[f"{v:g}" for v in XT], yticks=range(0, 101, 25), ylim=(-4, 104),
       xlabel="direction strength $\\beta$ on the document's tokens", ylabel="influence remaining (%)")
fig.savefig(OUT / f"{fn}.pdf"); fig.savefig(OUT / f"{fn}.png")
print(f"wrote {OUT / fn}.pdf and .png with {len(data)} direction(s): " + "; ".join(n for n, _ in data))
for name, d in data:
    y, s = share(d["same"][TW]["1"], S9); f = fits(s, y / 100)
    print(f"  {name}: {', '.join(f'β={b:g}: {v:.0f}%' for b, v in zip(s, y))}; RMSE exponential {f['exponential'][0]:.1f} / quadratic hinge {f['quadratic hinge'][0]:.1f} share points")
