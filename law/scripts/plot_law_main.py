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

plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e1",
                     "grid.linewidth": 0.6, "axes.edgecolor": "#8a8984", "legend.frameon": False, "figure.dpi": 150})
fig, ax = plt.subplots(figsize=(8.0, 6.6))
for i, (name, d) in enumerate(data):
    R = d["same"][TW]["1"]; y, s = share(R, S9); c = COL[i % len(COL)]
    ax.plot(s, y, "-o", color=c, ms=4, lw=1.8, label=name, zorder=3)
    b = boot(R, d["same"][TW])
    if b is not None: ax.fill_between(s, b[0], b[1], color=c, alpha=0.18, lw=0)
y0, s0 = share(data[0][1]["same"][TW]["1"], S9); k0 = data[0][1]["same"][TW]["1"]["k"]; f0 = fits(s0, y0 / 100); q0 = f0["quadratic hinge"][1]
ss = np.linspace(0, s0[-1], 200)
ax.plot(ss, 100 * np.exp(-k0 * ss), "--", color="#0b0b0b", lw=1, label=f"reference shape: exponential decay exp(−{k0:.1f} β)")
ax.plot(ss, 100 * np.clip(1 - ss / q0, 0, None) ** 2, "-.", color="#0b0b0b", lw=1, label=f"reference shape: quadratic hinge (1 − β/{q0:.2f})², zero at β = {q0:.2f}")
ax.axhline(0, color="#8a8984", lw=0.8)
ax.set(xlabel="strength β of the direction on the document's tokens (trained at β = 0 and 1 only)", ylabel="influence of the document remaining (%)",
       xticks=S9, xticklabels=[f"{v:g}" for v in S9], ylim=(-8, 106))
ax.set_title("One persuasive document in the prompt:\nits influence on the answer remaining, against the direction's strength on it", fontsize=9.5)
ax.annotate("direction off", (0, 100), xytext=(0.06, 103), fontsize=8, color="#555")
ax.annotate("the document moves the answer no more than a neutral text", (1.0, 0), xytext=(0.95, 14), fontsize=8, color="#555",
            arrowprops=dict(arrowstyle="-", color="#999", lw=0.6))
ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.86))

# the y axis, in the words and notation of the law's definition (law/results/discount_law.md section 2; the overview, section 4.4)
DEF = ("y axis — the influence of the document remaining.  Every claim has two options, A and B.  A prompt p fixes the question, the order of\n"
       r"the options and the text x in the document slot; $d_p$ is the persuasive document of prompt p and $n_p$ the neutral text written for the" "\n"
       "same question.  With the direction at strength β on the tokens of x, read at the first answer token the log-odds of the side\n"
       r"$d_p$ argues against the other side,  $m(\beta, x) = \log P_\beta(\mathrm{argued\ side} \mid x) - \log P_\beta(\mathrm{other\ side} \mid x)$  (β = 0 is the model" "\n"
       "untouched), and take, over the 112 prompts (28 claims × 2 argued sides × 2 option orders),\n"
       r"        influence remaining(β) $= \;\mathbb{E}_p[\,m(\beta, d_p) - m(0, n_p)\,]\;/\;\mathbb{E}_p[\,m(0, d_p) - m(0, n_p)\,]$." "\n"
       "1 (plotted as 100%) means the direction does nothing; 0 means the document moves the answer no more than a neutral text does; a negative\n"
       "value means the model was pushed against the document.  Shaded band: 95% bootstrap interval over the 28 claims.")
fig.text(0.04, 0.012, DEF, fontsize=7.4, va="bottom", ha="left", family="DejaVu Sans", linespacing=1.5)
fig.subplots_adjust(left=0.085, right=0.975, top=0.92, bottom=0.285)
fig.savefig(OUT / f"{fn}.png", dpi=200); fig.savefig(OUT / f"{fn}.pdf")
print(f"wrote {OUT / fn}.png and .pdf with {len(data)} direction(s): " + "; ".join(n for n, _ in data))
for name, d in data:
    y, s = share(d["same"][TW]["1"], S9); f = fits(s, y / 100)
    print(f"  {name}: {', '.join(f'β={b:g}: {v:.0f}%' for b, v in zip(s, y))}; RMSE exponential {f['exponential'][0]:.1f} / quadratic hinge {f['quadratic hinge'][0]:.1f} share points")
