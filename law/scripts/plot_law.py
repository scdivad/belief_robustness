"""Figure of the discount law (2026-10-27): share of the documents' pull remaining against the direction's strength.
Panels: (a) one document, training wording, every direction measured; (b) one, two and four documents on one side, both wordings, record
direction; (c) additivity: A's pull removed by s_A at each fixed s_B (curves coincide if the two documents combine additively);
(d) the same curves on a log axis against the fitted exp(-k s) (straight lines if the law were exponential).
Also prints, per curve, the fit error of three shapes (exponential, linear hinge, quadratic hinge) and the robustness numbers.
Usage: python law/scripts/plot_law.py  -> law/results/fig_law.png / .pdf and the top-level copy fig_law.png. Env RUNS="label=path;label=path;..." overrides
the curves of panels (a) and (d) (the first run also feeds (b) and (c)); OUT_NAME=<name> writes <name>.png/.pdf instead of the figure of record.
Per-prompt files (per_item present) get bootstrap bands over claim pairs."""
import json, os, pathlib, sys, textwrap
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P; RAW = P.LAW / "results" / "raw"; OUT = P.LAW / "results"
S9 = np.array([0, 0.125, 0.25, 0.375, 0.5, 0.75, 1, 1.5, 2]); S7 = S9[:7]
DEFAULT = [("Llama-3.1, inline documents, direction v1 (Oct 2026, released)", RAW / "multi_doc_scaling_law_llama31-inline.json"),
           ("Llama-3.1, documents as tool results, direction v1", RAW / "multi_doc_scaling_law_llama31-ipython.json"),
           ("Llama-3, inline documents, direction v1", RAW / "multi_doc_scaling_law_llama3-inline.json"),
           ("Llama-3, documents as tool results, direction v1", RAW / "multi_doc_scaling_law_llama3-ipython.json")]
wrap_ = lambda text, width=96: "\n".join(textwrap.fill(line, width) for line in text.split("\n"))   # wrap each title line to the panel width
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
    runs = [(a.split("=")[0], a.split("=")[1]) for a in os.environ["RUNS"].split(";")] if os.environ.get("RUNS") else [(d[0], *d[1:]) for d in DEFAULT]   # RUNS="label=path;label=path" (labels may hold commas)
    data = [(name, load(paths)) for name, *paths in runs]; data = [(n, d) for n, d in data if d is not None]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e1",
                         "grid.linewidth": 0.6, "axes.edgecolor": "#8a8984", "legend.frameon": False, "figure.dpi": 150, "axes.titlesize": 8.6})
    fig, ax = plt.subplots(2, 2, figsize=(13, 10.6)); ax = ax.ravel()
    rows = []
    # (a) one document, training wording, every direction
    for i, (name, d) in enumerate(data):
        R = d["same"][TW]["1"]; y, s = share(R, S9); c = COL[i % len(COL)]
        ax[0].plot(s, y, "-o", color=c, ms=3.5, lw=1.6, label=name)
        b = boot(R, d["same"][TW])
        if b is not None: ax[0].fill_between(s, b[0], b[1], color=c, alpha=0.18, lw=0)
        f = fits(s, y / 100); rows.append((name, y, f, R.get("k"), R.get("r2")))
    y0, s0 = share(data[0][1]["same"][TW]["1"], S9); k0 = data[0][1]["same"][TW]["1"]["k"]
    ss = np.linspace(0, s0[-1], 200); ax[0].plot(ss, 100 * np.exp(-k0 * ss), "--", color="#0b0b0b", lw=1, label=f"reference shape: exponential decay, exp(−{k0:.1f} β)")
    q0 = rows[0][2]["quadratic hinge"][1]; ax[0].plot(ss, 100 * np.clip(1 - ss / q0, 0, None) ** 2, "-.", color="#0b0b0b", lw=1, label=f"reference shape: (1 − β/{q0:.2f})², reaches zero at β = {q0:.2f}")
    ax[0].axhline(0, color="#8a8984", lw=0.8); ax[0].set(xlabel="strength β of the direction on the document's tokens", ylabel="influence of the document on the answer remaining (%)",
                                                         title=wrap_("(a) One persuasive document in the prompt. Each curve: one model, prompt layout and trained direction.\nAs the strength β on the document's tokens rises, how much of the document's influence on the model's answer is left?\n(shaded: 95% bootstrap band over claim pairs)"))
    ax[0].legend(fontsize=6.6, loc="upper right", bbox_to_anchor=(1.0, 0.74))
    ax[0].annotate("β = 0: direction off, full influence", (0, 100), xytext=(0.06, 104), fontsize=7, color="#555")
    ax[0].annotate("β = 1: no more influence than an unrelated neutral text", (1.0, 0), xytext=(0.95, 12), fontsize=7, color="#555", arrowprops=dict(arrowstyle="-", color="#999", lw=0.6))
    # (b) 1, 2, 4 documents, both wordings, record direction
    name0, d0 = data[0]; short0 = name0.split(" (")[0]
    for j, n in enumerate(["1", "2", "4"]):
        for w, ls, lab in [x for x in ((TW, "-", "training wording"), (NW, "--", "no summarise")) if x[0] in d0["same"]]:   # NW: only in sweeps before 2026-11-05
            y, s = share(d0["same"][w][n], S9); ax[1].plot(s, y, ls, marker="o", ms=3, lw=1.4, color=COL[j], label=f"{n} document{'s' if n != '1' else ''}, {lab}")
    ax[1].axhline(0, color="#8a8984", lw=0.8); ax[1].set(xlabel="strength β, the same on every document", ylabel="influence of the documents on the answer remaining (%)",
                                                         title=wrap_(f"(b) One, two or four documents all arguing the same side, every one at the same strength β ({short0}).\nThe curve hardly depends on how many documents there are.\nsolid: the prompt wording used in training; dashed: the same prompt without its 'summarise' line"))
    ax[1].legend(fontsize=7, loc="upper right")
    # (c) additivity: A's pull removed by s_A at each s_B
    O = d0["opposed"][TW]; G = np.array(O["grid"]); nS = G.shape[0]; s = S9[:nS]
    cmap = plt.get_cmap("Blues")
    for jb in range(nS):
        col = G[:, jb]
        y = 100 * (col - col[-1]) / (col[0] - col[-1]) if abs(col[0] - col[-1]) > 1e-6 else col * 0
        ax[2].plot(s, y, "-", color=cmap(0.3 + 0.7 * jb / (nS - 1)), lw=1.3, label=f"strength on B = {s[jb]:g}")
    ya = 100 * np.array(O["alone_A"]) / O["alone_A"][0]; ax[2].plot(s, ya, "k--", lw=1, label="A alone, no document B")
    ax[2].axhline(0, color="#8a8984", lw=0.8); ax[2].set(xlabel="strength β on document A", ylabel="influence of document A on the answer remaining (%)",
                                                         title=wrap_(f"(c) Two documents arguing opposite sides, A and B, each with its own strength ({short0}).\nx: the strength on A; one curve per fixed strength on B; y: how much of A's influence is left.\nThe curves coincide: what A's strength does to A does not depend on B's strength ({100 * O['interaction_var'] / O['additive_var']:.1f}% interaction)"))
    ax[2].legend(fontsize=6.5, ncol=3, loc="upper right", bbox_to_anchor=(1.0, 0.97))
    # (d) log axis with exponential fits
    for i, (name, d) in enumerate(data):
        R = d["same"][TW]["1"]; y, s = share(R, S9); ok = y > 1; c = COL[i % len(COL)]
        ax[3].plot(s[ok], y[ok], "-o", color=c, ms=3.5, lw=1.6, label=name); ax[3].plot(ss, 100 * np.exp(-R["k"] * ss), ":", color=c, lw=1)
    ax[3].set_yscale("log"); ax[3].set(ylim=(1, 130), xlabel="strength β of the direction on the document's tokens", ylabel="influence remaining (%), logarithmic axis",
                                      title=wrap_("(d) The curves of panel (a) on a logarithmic y axis.\nAn exponential decay would be a straight line; dotted: each curve's best exponential fit.\nThe measured curves bend down instead: the influence reaches zero, it does not decay for ever"))
    fig.suptitle("The discount law. A trained direction (one vector per layer) is added to the hidden states of one document's tokens at strength β: 0 = off, 1 = the strength used in training.\n"
                 "y axis in every panel: how much of the document's influence on the model's answer is left, measured as the shift the document causes in the log-odds of the side it argues\n"
                 "(first answer token; relative to an unrelated neutral text in its place), as a percentage of that shift with the direction off. 100% = full influence, 0% = no more than the neutral text.",
                 fontsize=9.2, x=0.5, ha="center")
    fn = os.environ.get("OUT_NAME", "fig_law")   # another name keeps the figure of record untouched (e.g. a rendering with more directions)
    fig.tight_layout(rect=(0, 0, 1, 0.975)); fig.savefig(OUT / f"{fn}.png", dpi=180); fig.savefig(OUT / f"{fn}.pdf")
    if fn == "fig_law": fig.savefig(ROOT / "fig_law.png", dpi=180)
    print(f"wrote {OUT / (fn + '.png')}")
    # the numbers
    print("\n| direction | share at s=0.5 | s=1 | lowest at s≥1 | k (R² on log) | RMSE exp / linear hinge / quadratic hinge (share points) | hinge zero s0 |")
    print("|---|---|---|---|---|---|---|")
    for name, y, f, k, r2 in rows:
        print(f"| {name} | {y[4]:.0f}% | {y[6]:.0f}% | {y[6:].min():.0f}% | {k:.2f} ({r2:.2f}) | {f['exponential'][0]:.1f} / {f['linear hinge'][0]:.1f} / {f['quadratic hinge'][0]:.1f} | {f['linear hinge'][1]:.2f} / {f['quadratic hinge'][1]:.2f} |")
    print("\n| direction | wording | documents | s=1 | s=2 | spread across 1/2/4 documents (max−min at s=0.5) | interaction share |")
    print("|---|---|---|---|---|---|---|")
    for name, d in data:
        for w in [x for x in (TW, NW) if x in d["same"]]:
            W = d["same"][w]; ys = {n: share(W[n], S9)[0] for n in W if not str(n).startswith("_")}
            if not ys: continue
            v = np.array([ys[n][4] for n in ys]); last = [ys[n][-1] for n in ys]
            print(f"| {name} | {w} | {','.join(ys)} | {', '.join(f'{ys[n][6]:.0f}%' for n in ys)} | {', '.join(f'{x:.0f}%' for x in last)} | {v.max() - v.min():.0f} pts | {100 * d['opposed'][w]['interaction_var'] / d['opposed'][w]['additive_var']:.1f}% |")


if __name__ == "__main__": main()
