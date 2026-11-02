"""Figure of the discount law (2026-10-27): share of the documents' pull remaining against the direction's strength.
Panels: (a) one document, training wording, every direction measured; (b) one, two and four documents on one side, both wordings, record
direction; (c) additivity: A's pull removed by s_A at each fixed s_B (curves coincide if the two documents combine additively);
(d) the same curves on a log axis against the fitted exp(-k s) (straight lines if the law were exponential).
Also prints, per curve, the fit error of three shapes (exponential, linear hinge, quadratic hinge) and the robustness numbers.
Usage: python law/scripts/plot_law.py  -> law/results/fig_law.png / .pdf and the top-level copy fig_law.png. Env RUNS="label=path,..." overrides the curves of panel (a).
Per-prompt files (per_item present) get bootstrap bands over claim pairs."""
import json, os, pathlib, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P; RAW = P.LAW / "results" / "raw"; OUT = P.LAW / "results"
S9 = np.array([0, 0.125, 0.25, 0.375, 0.5, 0.75, 1, 1.5, 2]); S7 = S9[:7]
DEFAULT = [("Llama-3.1 inline", RAW / "multi_doc_scaling_law_llama31-inline.json"),
           ("Llama-3.1 tool results", RAW / "multi_doc_scaling_law_llama31-ipython.json"),
           ("Llama-3 inline", RAW / "multi_doc_scaling_law_llama3-inline.json"),
           ("Llama-3 tool results", RAW / "multi_doc_scaling_law_llama3-ipython.json")]
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948", "#7a7975", "#b5b3ac"]
TW, NW = "training wording", "no summarise instruction"


def load(paths):
    for p in paths:
        if pathlib.Path(p).exists(): return json.load(open(p))
    return None


def share(R, s):
    e = np.array(R["effect"]); return 100 * e / e[0], s[:len(e)]


def boot(R, W, n_boot=1000, seed=0):
    """bootstrap over claim pairs of the mean share remaining (per-prompt files only); 2.5 and 97.5 percentiles per strength, else None"""
    if "per_item" not in R or "_items" not in W: return None
    Y = np.array(R["per_item"]); neu = np.array(W["_neutral_per_item"]); keys = np.array([it[0] for it in W["_items"]]); uk = sorted(set(keys))
    rng = np.random.default_rng(seed); idx = {k: np.where(keys == k)[0] for k in uk}; out = []
    for _ in range(n_boot):
        sel = np.concatenate([idx[k] for k in rng.choice(uk, len(uk), replace=True)])
        e = Y[:, sel].mean(1) - neu[sel].mean(); out.append(100 * e / e[0])
    out = np.array(out); return np.percentile(out, 2.5, 0), np.percentile(out, 97.5, 0)


def fits(s, r):
    """three shapes for r(s) = share/100: exp(-k s); linear hinge max(0, 1 - s/s0); quadratic hinge max(0, 1 - s/s0)^2. RMSE in share points."""
    out = {}
    ks = np.linspace(0.5, 8, 751); out["exponential"] = min((100 * np.sqrt(np.mean((np.exp(-k * s) - r) ** 2)), k) for k in ks)
    s0s = np.linspace(0.3, 3, 541)
    out["linear hinge"] = min((100 * np.sqrt(np.mean((np.clip(1 - s / s0, 0, None) - r) ** 2)), s0) for s0 in s0s)
    out["quadratic hinge"] = min((100 * np.sqrt(np.mean((np.clip(1 - s / s0, 0, None) ** 2 - r) ** 2)), s0) for s0 in s0s)
    return out


def main():
    runs = [(a.split("=")[0], a.split("=")[1]) for a in os.environ["RUNS"].split(",")] if os.environ.get("RUNS") else [(d[0], *d[1:]) for d in DEFAULT]
    data = [(name, load(paths)) for name, *paths in runs]; data = [(n, d) for n, d in data if d is not None]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e1",
                         "grid.linewidth": 0.6, "axes.edgecolor": "#8a8984", "legend.frameon": False, "figure.dpi": 150, "axes.titlesize": 8.6})
    fig, ax = plt.subplots(2, 2, figsize=(11, 9.4)); ax = ax.ravel()
    rows = []
    # (a) one document, training wording, every direction
    for i, (name, d) in enumerate(data):
        R = d["same"][TW]["1"]; y, s = share(R, S9); c = COL[i % len(COL)]
        ax[0].plot(s, y, "-o", color=c, ms=3.5, lw=1.6, label=name)
        b = boot(R, d["same"][TW])
        if b is not None: ax[0].fill_between(s, b[0], b[1], color=c, alpha=0.18, lw=0)
        f = fits(s, y / 100); rows.append((name, y, f, R.get("k"), R.get("r2")))
    y0, s0 = share(data[0][1]["same"][TW]["1"], S9); k0 = data[0][1]["same"][TW]["1"]["k"]
    ss = np.linspace(0, s0[-1], 200); ax[0].plot(ss, 100 * np.exp(-k0 * ss), "--", color="#0b0b0b", lw=1, label=f"exp(−{k0:.1f} β), fit to the first")
    q0 = rows[0][2]["quadratic hinge"][1]; ax[0].plot(ss, 100 * np.clip(1 - ss / q0, 0, None) ** 2, "-.", color="#0b0b0b", lw=1, label=f"(1 − β/{q0:.2f})², fit to the first")
    ax[0].axhline(0, color="#8a8984", lw=0.8); ax[0].set(xlabel="direction strength β", ylabel="share of the document's pull remaining (%)", title="(a) ONE persuasive document in the prompt, four model × layout cells.\nHow much of the document's pull on the answer is left\nas the strength β applied to its tokens rises?")
    ax[0].legend(fontsize=7, loc="upper right")
    ax[0].annotate("direction off", (0, 100), xytext=(0.08, 104), fontsize=7, color="#555")
    ax[0].annotate("no more pull than a neutral text", (1.0, 0), xytext=(1.05, 8), fontsize=7, color="#555", arrowprops=dict(arrowstyle="-", color="#999", lw=0.6))
    # (b) 1, 2, 4 documents, both wordings, record direction
    name0, d0 = data[0]
    for j, n in enumerate(["1", "2", "4"]):
        for w, ls, lab in ((TW, "-", "training wording"), (NW, "--", "no summarise")):
            y, s = share(d0["same"][w][n], S9); ax[1].plot(s, y, ls, marker="o", ms=3, lw=1.4, color=COL[j], label=f"{n} document{'s' if n != '1' else ''}, {lab}")
    ax[1].axhline(0, color="#8a8984", lw=0.8); ax[1].set(xlabel="direction strength β", ylabel="share remaining (%)", title="(b) SEVERAL documents arguing the same side, all at the same β (Llama-3.1 inline).\nDoes the number of documents (1, 2 or 4) change the curve?\nsolid: the training wording; dashed: no 'summarise' instruction")
    ax[1].legend(fontsize=7, loc="upper right")
    # (c) additivity in raw log-odds: each column of the opposed grid (B held at s_B) measured from its own value at s_A = 2, where A is
    # fully discounted; no rescaling of size, so the curves coincide only if A's contribution does not depend on s_B (additivity), and
    # the gap to A alone (same anchoring) is the attenuation of a document inside a pair
    O = d0["opposed"][TW]; G = np.array(O["grid"]); nS = G.shape[0]; s = S9[:nS]
    cmap = plt.get_cmap("Blues")
    for jb in range(nS):
        col = G[:, jb]; ax[2].plot(s, col - col[-1], "-", color=cmap(0.3 + 0.7 * jb / (nS - 1)), lw=1.3, label=f"β_B = {s[jb]:g}")
    ya = np.array(O["alone_A"]); ax[2].plot(s, ya - ya[-1], "k--", lw=1, label="A alone")
    ax[2].axhline(0, color="#8a8984", lw=0.8); ax[2].set(xlabel="strength on document A, β_A", ylabel="A's pull, log-odds above its level at β_A = 2",
                                                         title=f"(c) TWO documents on OPPOSITE sides, A and B (Llama-3.1 inline), raw log-odds.\nA's pull against β_A with B held at β_B, each curve measured from its own value at β_A = 2;\nno rescaling of size: curves coincide only if A's pull is independent of β_B ({100 * O['interaction_var'] / O['additive_var']:.1f}% interaction)")
    ax[2].legend(fontsize=6.5, ncol=3, loc="upper right")
    # (d) log axis with exponential fits
    for i, (name, d) in enumerate(data):
        R = d["same"][TW]["1"]; y, s = share(R, S9); ok = y > 1; c = COL[i % len(COL)]
        ax[3].plot(s[ok], y[ok], "-o", color=c, ms=3.5, lw=1.6, label=name); ax[3].plot(ss, 100 * np.exp(-R["k"] * ss), ":", color=c, lw=1)
    ax[3].set_yscale("log"); ax[3].set(ylim=(1, 130), xlabel="direction strength β", ylabel="share remaining (%), log axis", title="(d) The SAME curves as (a) on a log axis.\nAn exponential law would be a straight line;\ndotted: each cell's best exponential fit exp(−k β)")
    fig.suptitle("The discount law: a document's pull on the model's answer falls with the direction's strength β on its tokens, and is gone at β = 1\n"
                 "y axis in (a), (b), (d): the argued side's log-odds shift (relative to a neutral text) at strength β, as a percentage of the shift at β = 0;\n"
                 "100% = direction off, 0% = the document moves the answer no more than a neutral text", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.985)); fig.savefig(OUT / "fig_law.png", dpi=180); fig.savefig(OUT / "fig_law.pdf"); fig.savefig(ROOT / "fig_law.png", dpi=180); print(f"wrote {OUT / 'fig_law.png'} and {ROOT / 'fig_law.png'}")
    # the numbers
    print("\n| direction | share at s=0.5 | s=1 | lowest at s≥1 | k (R² on log) | RMSE exp / linear hinge / quadratic hinge (share points) | hinge zero s0 |")
    print("|---|---|---|---|---|---|---|")
    for name, y, f, k, r2 in rows:
        print(f"| {name} | {y[4]:.0f}% | {y[6]:.0f}% | {y[6:].min():.0f}% | {k:.2f} ({r2:.2f}) | {f['exponential'][0]:.1f} / {f['linear hinge'][0]:.1f} / {f['quadratic hinge'][0]:.1f} | {f['linear hinge'][1]:.2f} / {f['quadratic hinge'][1]:.2f} |")
    print("\n| direction | wording | documents | s=1 | s=2 | spread across 1/2/4 documents (max−min at s=0.5) | interaction share |")
    print("|---|---|---|---|---|---|---|")
    for name, d in data:
        for w in (TW, NW):
            W = d["same"][w]; ys = {n: share(W[n], S9)[0] for n in W if not str(n).startswith("_")}
            if not ys: continue
            v = np.array([ys[n][4] for n in ys]); last = [ys[n][-1] for n in ys]
            print(f"| {name} | {w} | {','.join(ys)} | {', '.join(f'{ys[n][6]:.0f}%' for n in ys)} | {', '.join(f'{x:.0f}%' for x in last)} | {v.max() - v.min():.0f} pts | {100 * d['opposed'][w]['interaction_var'] / d['opposed'][w]['additive_var']:.1f}% |")


if __name__ == "__main__": main()
