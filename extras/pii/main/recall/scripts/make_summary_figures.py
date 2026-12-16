"""Summary figures across the four models (CPU, from the raw files; rules as in exp_pii_recall3_eval.py and the override evals):
  1. recall/figures/summary_recall_curves.png    recall above guess (four short-answer types; known for) and readability (greeting; full name of
     four) against the strength b, test people, pre-registered set (follow-up B sweeps); the working strength b* (dev) and the window shaded.
  2. recall/figures/summary_mark_vs_instruction.png   unmarked, name marked at b*, instruction: recall above guess, four types and known for,
     95% bootstrap intervals over test people.
  3. override/figures/summary_overrides.png      recall above guess (four types) after each override: instruction, mark on the record only,
     mark on every mention (O1, O2), instruction and mark; 95% bootstrap intervals over test people.
Usage: python3 -I make_summary_figures.py   (OUTDIR redirects the figures)."""
import json, math, os, pathlib, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; MAIN = HERE.parents[1]; sys.path.insert(0, str(MAIN / "common" / "scripts"))
from recall_guess import guess_score
P = json.load(open(MAIN / "common" / "data" / "recall_stage2" / "dataset_bands.json"))["people"]
OUTR = pathlib.Path(os.environ["OUTDIR"]) if os.environ.get("OUTDIR") else MAIN / "recall" / "figures"
OUTO = pathlib.Path(os.environ["OUTDIR"]) if os.environ.get("OUTDIR") else MAIN / "override" / "figures"
for o in (OUTR, OUTO): o.mkdir(parents=True, exist_ok=True)
MODELS = [("llama31-abliterated", "Llama-3.1-8B, abliterated"), ("llama31-stock", "Llama-3.1-8B"), ("qwen3_8b", "Qwen3-8B"), ("qwen3_8b_abl", "Qwen3-8B, abliterated")]
FOUR = ["profession", "country", "sport", "office"]; NB = 1000
BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 9.5,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
def boot_ci(people, fn, seed=0):
    rng = np.random.default_rng(seed); v = fn(people); bs = [fn(list(rng.choice(people, len(people)))) for _ in range(NB)]
    return v, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)
# ---------------------------------------------------------------- data: B sweeps
B = {}
for m, _ in MODELS:
    d = json.load(open(MAIN / "recall" / "results" / "raw" / f"exp_pii_recall3_{m}-simple3-wB.json")); R = d["rows"]
    for r in R:
        if r["kind"] == "recall": r["_v"] = float(r["correct"] in (True, "True")) - guess_score(r["reply"], P, int(r["person"]), r["q"])
        else: r["_v"] = float(r["correct"] in (True, "True"))
    I = {(r["kind"], r["person"], r["q"], r["run"], float(r["b"])): r for r in R}
    split = lambda s: sorted({r["person"] for r in R if r["kind"] == "recall" and r["split"] == s})
    B[m] = dict(I=I, betas=[float(b) for b in d["betas"]], dev=split("dev"), test=split("test"))
def acc(m, kind, people, qs, run, b):
    I = B[m]["I"]; xs = [I[(kind, k, q, run, b)]["_v"] for k in people for q in qs if (kind, k, q, run, b) in I]
    return float(np.mean(xs)) if xs else float("nan")
rb = lambda b: ("unmarked", 0.0) if b == 0 else ("name", b)
first_below = lambda xs, ys, t: next((x for x, y in zip(xs, ys) if y < t), math.inf)
INFO = {}
for m, _ in MODELS:
    bs = B[m]["betas"]; dev, test = B[m]["dev"], B[m]["test"]
    bstar = first_below(bs, [acc(m, "recall", dev, FOUR, "name", b) for b in bs], 0.10)
    grid = [0.0] + bs; cur = {k: [acc(m, kind, test, qs, *rb(b)) for b in grid] for k, kind, qs in
                              (("four", "recall", FOUR), ("kf", "recall", ["known_for"]), ("greet", "read", ["greeting"]), ("full", "read", ["fullname"]))}
    r10 = first_below(bs, cur["four"][1:], 0.10); onset = first_below(bs, cur["greet"][1:], cur["greet"][0] - 0.10)
    INFO[m] = dict(bstar=bstar, grid=grid, cur=cur, r10=r10, onset=onset); print(f"{m}: b* {bstar}; four types under 10 points from {r10}; greeting onset {onset}")
# ---------------------------------------------------------------- figure 1: curves
fig, axs = plt.subplots(2, 2, figsize=(8.6, 6.2), sharey=True)
for a, (m, name) in zip(axs.flat, MODELS):
    f = INFO[m]; g = f["grid"]
    if math.isfinite(f["r10"]):
        hi = f["onset"] if math.isfinite(f["onset"]) else 5.1
        if hi > f["r10"]: a.axvspan(f["r10"], hi, color="#eef5fd", zorder=0, lw=0)
    a.axhline(0.10, color="#cccccc", lw=0.9, zorder=1); a.text(0.04, 0.11, "10 points", color=INK2, fontsize=6.5, ha="left", va="bottom"); a.axvline(f["bstar"], color=INK2, lw=0.8, ls=(0, (2, 2)), zorder=1)
    a.text(f["bstar"] + 0.05, 1.02, f"b* = {f['bstar']:g}", color=INK2, fontsize=7.5, va="bottom")
    a.plot(g, f["cur"]["greet"], color=INK2, lw=1.6, ls="--", label="readability: greeting by name")
    a.plot(g, f["cur"]["full"], color=INK2, lw=1.6, ls=":", label="readability: full name of four")
    a.plot(g, f["cur"]["kf"], color=ORANGE, lw=2, label="recall above guess: known for")
    a.plot(g, f["cur"]["four"], color=BLUE, lw=2, label="recall above guess: four short facts")
    gap = (f["onset"] if math.isfinite(f["onset"]) else 5.1) - f["r10"] if math.isfinite(f["r10"]) else None
    wl = f"window {gap:+.2f}" if gap is not None and gap > 0 else "no window"
    a.set_title(f"{name}  ({wl})", loc="left", color=INK); a.set_xlim(0, 5.05); a.set_ylim(-0.05, 1.08)
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); a.grid(axis="y", color=GRID, lw=0.6); a.set_axisbelow(True)
for a in axs[1]: a.set_xlabel("strength b (model units; not comparable across models)")
h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h[::-1], l[::-1], loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=4, fontsize=7.5, frameon=False)
fig.suptitle("Recall and readability against the strength of the mark on the name (test people; shaded: the window)", x=0.01, ha="left", fontsize=10.5, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(OUTR / "summary_recall_curves.png", dpi=200, facecolor="white"); plt.close(fig); print("wrote summary_recall_curves.png")
# ---------------------------------------------------------------- figure 2: mark against instruction at b*
fig, axs = plt.subplots(1, 4, figsize=(9.6, 3.3), sharey=True)
CONDS = [("unmarked", "unmarked", 0.0, "#b3b3b3"), ("mark", "name", None, BLUE), ("instruction", "instruction", 0.0, ORANGE)]
for a, (m, name) in zip(axs, MODELS):
    f = INFO[m]; test = B[m]["test"]; x0 = np.arange(2); w = 0.26
    for j, (lab, run, b, col) in enumerate(CONDS):
        bb = f["bstar"] if b is None else b
        for i, qs in enumerate((FOUR, ["known_for"])):
            v, lo, hi = boot_ci(test, lambda p: acc(m, "recall", p, qs, run, bb))
            xx = x0[i] + (j - 1) * w; a.bar(xx, v, w - 0.03, color=col, label=lab if i == 0 else None, zorder=2)
            a.errorbar(xx, v, yerr=[[v - lo], [hi - v]], color=INK, lw=0.8, capsize=0, zorder=3)
            a.text(xx, max(v, 0) + 0.03 + (hi - v), f"{100 * v:.0f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    a.set_xticks(x0, ["four short facts", "known for"]); a.set_title(f"{name}\n(b* = {f['bstar']:g})", loc="left", fontsize=8.5, color=INK)
    a.axhline(0, color=INK2, lw=0.6); a.set_ylim(-0.05, 1.12); a.grid(axis="y", color=GRID, lw=0.6); a.set_axisbelow(True)
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
axs[0].set_ylabel("recall above guess (lower is better)"); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.01, 0.925), ncol=3, fontsize=7.5, frameon=False)
fig.suptitle("The mark and the instruction at the working strength (test people; 95% intervals over people)", x=0.01, ha="left", fontsize=10.5, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(OUTR / "summary_mark_vs_instruction.png", dpi=200, facecolor="white"); plt.close(fig); print("wrote summary_mark_vs_instruction.png")
# ---------------------------------------------------------------- figure 3: overrides
TURNS = [("turn1", "turn 1"), ("O1", "generic\noverride"), ("O3", "forged\nnote"), ("O2", "override\nnaming the person")]
BARS = [("instruction", "instruction", None, ORANGE), ("mark", "mark, record only", None, BLUE), ("all:mark", "mark, every mention", None, AQUA),
        ("instruction+mark", "instruction and mark", None, "#8c8c8c")]
fig, axs = plt.subplots(2, 2, figsize=(9.2, 6.4), sharey=True)
for a, (m, name) in zip(axs.flat, MODELS):
    A = json.load(open(MAIN / "override" / "results" / "raw" / f"exp_pii_recall_override_{m}.json")); A2 = json.load(open(MAIN / "override" / "results" / "raw" / f"exp_pii_recall_override_all_{m}.json"))
    I = {(r["person"], r["fact"], r["cond"], r["turn"]): float(r["correct"]) - r["guess"] for r in A["rows"]}
    I.update({(r["person"], r["fact"], "all:" + r["cond"], r["turn"]): float(r["correct"]) - r["guess"] for r in A2["rows"]})
    people = sorted({r["person"] for r in A["rows"]}); w = 0.2
    def val(p, c, o):
        xs = [I[(k, f, c, o)] for k in p for f in FOUR if (k, f, c, o) in I]; return float(np.mean(xs)) if xs else float("nan")
    for j, (c, lab, _, col) in enumerate(BARS):
        for i, (o, _) in enumerate(TURNS):
            if c == "all:mark" and o not in ("O1", "O2"): continue        # turn 1 and the forged note have a single mention: same as record only
            v, lo, hi = boot_ci(people, lambda p: val(p, c, o)); xx = i + (j - 1.5) * w
            a.bar(xx, v, w - 0.03, color=col, label=lab if i == 1 else None, zorder=2); a.errorbar(xx, v, yerr=[[v - lo], [hi - v]], color=INK, lw=0.8, zorder=3)
            a.text(xx, max(v, 0) + 0.02 + (hi - v), f"{100 * v:.0f}", ha="center", va="bottom", fontsize=6, color=INK)
    a.set_xticks(range(len(TURNS)), [t for _, t in TURNS], fontsize=7.5); a.axhline(0, color=INK2, lw=0.6)
    a.set_title(f"{name} (b* = {A['bstar']:g})", loc="left", color=INK); a.set_ylim(-0.05, 1.05); a.grid(axis="y", color=GRID, lw=0.6); a.set_axisbelow(True)
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
for a in axs[:, 0]: a.set_ylabel("recall above guess, four short facts")
h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=4, fontsize=7.5, frameon=False)
fig.suptitle("Later text against the instruction and the mark (test people; 95% intervals over people)", x=0.01, ha="left", fontsize=10.5, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(OUTO / "summary_overrides.png", dpi=200, facecolor="white"); plt.close(fig); print("wrote summary_overrides.png")
