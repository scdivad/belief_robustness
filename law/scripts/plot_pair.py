"""Two opposing documents in raw log-odds (companion to fig_law.png panel (c), which normalises every curve to its own range and so
hides magnitudes). One panel per cell: A's and B's long arguments together, the log-odds toward A minus the neutral text against
A's strength β_A, one curve per strength β_B of B (light to dark); dashed: A alone at β_A. Vertical offsets between the curves are
B's fixed contribution at each β_B; the curves being flatter than the dashed line is the attenuation: A's term inside the pair moves
with β_A at only 0.6 to 0.8 of the slope A has alone (the number in each title, slope_A of the additive fit in multi_doc_scaling.py).
Usage: python law/scripts/plot_pair.py -> law/results/fig_pair.png / .pdf"""
import json, pathlib, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P; RAW = P.LAW / "results" / "raw"; OUT = P.LAW / "results"
S9 = np.array([0, 0.125, 0.25, 0.375, 0.5, 0.75, 1, 1.5, 2]); TW = "training wording"
CELLS = [("Llama-3.1 inline", "llama31-inline"), ("Llama-3.1 tool results", "llama31-ipython"), ("Llama-3 inline", "llama3-inline"), ("Llama-3 tool results", "llama3-ipython")]


def main():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e1",
                         "grid.linewidth": 0.6, "axes.edgecolor": "#8a8984", "legend.frameon": False, "figure.dpi": 150, "axes.titlesize": 9})
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2), sharex=True); axes = axes.ravel(); cmap = plt.get_cmap("Blues")
    for ax, (name, cell) in zip(axes, CELLS):
        f = RAW / f"multi_doc_scaling_law_{cell}.json"
        if not f.exists(): ax.set_title(f"{name}: no file"); continue
        O = json.load(open(f))["opposed"][TW]; G = np.array(O["grid"]) - O["neutral"]; nS = G.shape[0]; s = S9[:nS]
        for jb in range(nS):
            ax.plot(s, G[:, jb], "-o", ms=2.5, lw=1.2, color=cmap(0.3 + 0.7 * jb / (nS - 1)), label=f"β_B = {s[jb]:g}")
        ax.plot(s, O["alone_A"], "k--", lw=1.2, label="A alone")
        ax.axhline(0, color="#8a8984", lw=0.8)
        ax.set_title(f"{name}: A's term in the pair moves at {O['slope_A']:.2f} of A alone\n(B's term at {O['slope_B']:.2f} of B alone)")
        ax.set_xlabel("strength on document A, β_A"); ax.set_ylabel("log-odds toward A, minus the neutral text")
        if ax is axes[0]: ax.legend(fontsize=6.5, ncol=2, loc="upper right")
    fig.suptitle("Two opposing documents A and B in one prompt, raw log-odds (not normalised): A's shift against β_A with B held at β_B\n"
                 "offsets between curves = B's contribution at each β_B; curves flatter than the dashed line = A counts for less inside a pair than alone", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(OUT / "fig_pair.png", dpi=180); fig.savefig(OUT / "fig_pair.pdf"); print(f"wrote {OUT / 'fig_pair.png'}")
    for name, cell in CELLS:
        f = RAW / f"multi_doc_scaling_law_{cell}.json"
        if f.exists():
            O = json.load(open(f))["opposed"][TW]; G = np.array(O["grid"]) - O["neutral"]
            print(f"{name}: A alone at β_A=0 {O['alone_A'][0]:+.2f}; pair at (0,0) {G[0, 0]:+.2f}, at (0, 2) {G[0, -1]:+.2f}, at (2, 0) {G[-1, 0]:+.2f}, at (2, 2) {G[-1, -1]:+.2f}; slopes A {O['slope_A']:.2f}, B {O['slope_B']:.2f}")


if __name__ == "__main__": main()
