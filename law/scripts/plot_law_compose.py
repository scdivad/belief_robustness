"""The composition figure of the discount law (paper section "Multiple documents compose"): two panels in the style of
plot_law_main.py, from the current Llama-3.1 inline sweep (law/results/raw_simplify/multi_doc_scaling_law_llama31-inline-simple2.json).
  (a) same side: 1, 2 or 4 documents arguing the same side, all at strength beta; influence remaining (% of beta = 0, relative to the
      neutral control text), with 95% bootstrap bands over the 28 claim pairs.
  (b) opposite sides: the long arguments for A and for B in one prompt, each at its own strength; document 1's influence remaining
      against the strength on it, one curve per strength on document 2 (the share of the log-odds range from beta_1 = 0 to beta_1 = 2
      at that strength on document 2). If the two strengths act additively, the curves coincide; dashed: document 1 alone.
Double-column paper figure (7 x 2.6 in). Output: law/results/fig_law_compose.pdf and .png (FILE=<sweep> for another sweep).
Usage: python law/scripts/plot_law_compose.py"""
import os, pathlib, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from plot_law import load, share, boot, S9, TW, OUT, ROOT

F = os.environ.get("FILE", str(ROOT / "law" / "results" / "raw_simplify" / "multi_doc_scaling_law_llama31-inline-simple2.json"))
d = load([F]); assert d is not None, F
plt.rcParams.update({
    "figure.figsize": (7.0, 2.6),
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "font.family": "serif", "mathtext.fontset": "cm",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "lines.linewidth": 1.5,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})
fig, (a1, a2) = plt.subplots(1, 2, sharey=True)
XT = [0, 0.5, 1, 1.5, 2]
# (a) same side
W = d["same"][TW]
for i, n in enumerate(("1", "2", "4")):
    R = W[n]; y, s = share(R, S9); c = f"C{i}"; b = boot(R, W)
    if b is not None: a1.fill_between(s, b[0], b[1], color=c, alpha=0.2, lw=0)
    a1.plot(s, y, "-o", color=c, ms=3, label=f"{n} document{'s' if n != '1' else ''}")
a1.legend(loc="upper right")
a1.set(xticks=XT, xticklabels=[f"{v:g}" for v in XT], yticks=range(0, 101, 25), ylim=(-4, 104),
       xlabel="strength $\\beta$ on every document", ylabel="influence remaining (%)")
a1.set_title("(a) documents arguing the same side", fontsize=8.5)
# (b) opposite sides
O = d["opposed"][TW]; G = np.array(O["grid"]); s = S9[:G.shape[0]]; cmap = plt.get_cmap("Blues")
SHOW = [0, 0.5, 1, 2]
for k, b2 in enumerate(SHOW):
    jb = int(np.where(np.isclose(s, b2))[0][0]); col = G[:, jb]; y = 100 * (col - col[-1]) / (col[0] - col[-1])
    a2.plot(s, y, "-o", ms=2.5, color=cmap(0.35 + 0.65 * k / (len(SHOW) - 1)), label=f"$\\beta_2$ = {b2:g}")
ya = 100 * np.array(O["alone_A"]) / O["alone_A"][0]; a2.plot(s, ya, "--", color="0.3", lw=1, label="document 1 alone")
a2.legend(loc="upper right", title="strength on document 2", title_fontsize=7.5)
a2.set(xticks=XT, xticklabels=[f"{v:g}" for v in XT], xlabel="strength $\\beta_1$ on document 1")
a2.set_title("(b) two documents arguing opposite sides", fontsize=8.5)
fig.suptitle("Llama-3.1-8B-Instruct: influence remaining when several documents are discounted", fontsize=9, y=1.02)
fig.savefig(OUT / "fig_law_compose.pdf"); fig.savefig(OUT / "fig_law_compose.png")
print(f"wrote {OUT / 'fig_law_compose'}.pdf and .png from {F}")
for n in ("1", "2", "4"): print(f"  {n} doc(s):", ", ".join(f"{b:g}: {v:.1f}%" for b, v in zip(*share(W[n], S9)[::-1])))
print(f"  opposed: interaction {100 * O['interaction_var'] / O['additive_var']:.2f}% of the additive variance, largest residual {O['max_abs_interaction']:.2f} log-odds")
