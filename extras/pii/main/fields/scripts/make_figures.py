"""Figures for PII_WRITEUP.md (results 7 to 9). Usage: HF_HUB_OFFLINE=1 python3 make_figures.py   (CPU; reads results/raw, writes figures/*.png)
Colours: three classes of use, validated all-pairs in light mode (validate_palette.py, dataviz skill): look-up or computation #257de0 (circles), spelling of the
value #f47230 (squares), copy the value #00b894 (triangles). Orange and aqua are below 3:1 on white, so every class also has its own marker and the key points are labelled."""
import json, math, pathlib, sys, statistics as S
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import os
HERE = pathlib.Path(__file__).resolve().parent; RAW = HERE.parent / "results" / "raw"; OUT = pathlib.Path(os.environ["OUTDIR"]) if os.environ.get("OUTDIR") else HERE.parent / "figures"; OUT.mkdir(parents=True, exist_ok=True)   # OUTDIR: verification runs
sys.path.insert(0, str(HERE)); import exp_pii_curves_fit as F

BLUE, ORANGE, AQUA, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919", "#666666", "#e4e4e4"
CLS = [("look-up or computation", BLUE, "o"), ("spelling of the value", ORANGE, "s"), ("copy the value", AQUA, "^")]
cls_of = lambda kind: 0 if kind in ("usage", "meaning") else (1 if kind == "form" else 2)
DIRS = [("_llama31-inline-new", "recipe of record"), ("_llama31-inline-span", "span-trained")]
FIELD = {"dob": "birth date", "city": "city", "name": "name", "phone": "phone", "employer": "employer"}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 100, "savefig.dpi": 200,
                     "legend.frameon": False, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left"})

# ---------------------------------------------------------------- data
D = {}
for lab, name in DIRS:
    betas, uses = F.load(lab); pids = list(uses); meta = json.load(open(RAW / f"exp_pii_curves_llr{lab}.json"))["prompts"]; used = {p[0]: p[2] for p in meta}
    Y = np.array([F.pooled(uses[p]["rows"], "v") for p in pids]); C = np.array([F.pooled(uses[p]["rows"], "c") for p in pids])
    b50 = np.array([F.b50(betas, Y[i]) for i in range(len(pids))]); sse, np_, x = F.fit(betas, Y, "M2"); slopes = np.exp(x[len(pids):])
    D[lab] = dict(name=name, betas=np.array(betas), uses=uses, pids=pids, used=used, Y=Y, C=C, b50=b50, slopes=slopes,
                  gap=np.array([S.mean(r["g"] for r in uses[p]["rows"]) for p in pids]), ntok=np.array([S.mean(r["n"] for r in uses[p]["rows"]) for p in pids]),
                  cls=np.array([cls_of(uses[p]["kind"]) for p in pids]))
def save(fig, name): fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white"); plt.close(fig); print("wrote", name, flush=True)
def class_legend(ax, loc="lower right", **kw):
    hs = [plt.Line2D([], [], color=c, marker=m, ls="-", lw=1.4, ms=5, label=n) for n, c, m in CLS]; ax.legend(handles=hs, loc=loc, fontsize=7, **kw)

# ---------------------------------------------------------------- fig 1: raw against rescaled
fig, axs = plt.subplots(2, 2, figsize=(7.4, 6.2), sharey=True)
for r, (lab, _) in enumerate(DIRS):
    d = D[lab]; b = d["betas"]
    for i, pid in enumerate(d["pids"]):
        n, c, m = CLS[d["cls"][i]]; ok = np.isfinite(d["b50"][i])
        axs[r, 0].plot(np.r_[0, b], np.r_[0, d["Y"][i]], color=c, lw=1.2, alpha=0.85)
        if ok: axs[r, 1].plot(np.r_[0, b / d["b50"][i]], np.r_[0, d["Y"][i]], color=c, lw=1.2, alpha=0.85)
    for a in axs[r]: a.set_ylim(-0.05, 1.08); a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axs[r, 0].set_xlim(0, 4); axs[r, 1].set_xlim(0, 3.2); axs[r, 1].axvline(1, color=INK2, lw=0.8, ls=":"); axs[r, 1].axhline(0.5, color=INK2, lw=0.8, ls=":")
    s_lo, s_hi = int(np.argmin(d["slopes"])), int(np.argmax(d["slopes"]))
    for j, tag in ((s_lo, "shallowest"), (s_hi, "steepest")):
        if np.isfinite(d["b50"][j]):
            xx = b / d["b50"][j]; px, py = (xx[-1], d["Y"][j][-1]) if xx[-1] < 3.0 else (3.0, float(np.interp(3.0, np.r_[0, xx], np.r_[0, d["Y"][j]])))
            axs[r, 1].annotate(f"{d['pids'][j]} (slope {d['slopes'][j]:.1f})", (px, py), fontsize=6.5, color=INK2, xytext=(-3, -9 if tag == "shallowest" else 5), textcoords="offset points", ha="right")
    axs[r, 0].set_title(f"{d['name']}: against strength β"); axs[r, 1].set_title(f"{d['name']}: against β / β50")
    axs[r, 0].set_ylabel("share of the field's contribution removed")
for a in axs[1]: a.set_xlabel("β" if a is axs[1, 0] else "β divided by the use's own β50")
class_legend(axs[0, 0], loc="upper left"); fig.suptitle("Share removed for all 21 uses, raw and rescaled by each use's β50", x=0.01, ha="left", fontsize=10, fontweight="bold")
fig.tight_layout(); save(fig, "fig1_raw_vs_rescaled")

# ---------------------------------------------------------------- fig 2: per-profile curves (finer strength grid: exp_pii_curves_llr.py with USES and SCALES in steps of 0.25 from 1 to 3)
show = ["age", "gender", "copy_phone"]; fig, axs = plt.subplots(2, 3, figsize=(7.4, 4.9), sharey=True); stats = []
for r, (lab, _) in enumerate(DIRS):
    bf, uf = F.load(lab + "-fine"); b = np.array(bf)
    for c_, pid in enumerate(show):
        ax = axs[r, c_]; n, col, m = CLS[cls_of(uf[pid]["kind"])]; rows = uf[pid]["rows"]; b50s = []; pooled_ = F.pooled(rows, "v")
        for row in rows:
            y = row["v"] / row["g"]; ax.plot(np.r_[0, b], np.r_[0, y], color=GRAY, lw=0.7, alpha=0.55)
            b50s.append(F.b50(list(b), list(y)))
        ax.plot(np.r_[0, b], np.r_[0, pooled_], color=col, lw=2.2); ax.scatter(b, pooled_, s=9, color=col, zorder=4)
        fin = [x for x in b50s if np.isfinite(x)]; q = np.percentile(fin, [25, 50, 75]) if fin else [float("nan")] * 3; pb50 = F.b50(list(b), list(pooled_))
        ax.set_title(f"{pid}" if r == 0 else "", fontsize=9); ax.set_ylim(-0.15, 1.3); ax.set_xlim(0, 4); ax.axhline(0.5, color=INK2, lw=0.7, ls=":")
        ax.text(0.04, 0.97, f"{len(rows)} profiles\nβ50 per profile: median {q[1]:.2f}\n(quartiles {q[0]:.2f} to {q[2]:.2f})", transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color=INK2)
        stats.append((D[lab]["name"], pid, len(rows), len(fin), round(q[0], 2), round(q[1], 2), round(q[2], 2), round(pb50, 3), round(D[lab]["b50"][D[lab]["pids"].index(pid)], 3)))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axs[r, 0].set_ylabel(f"{D[lab]['name']}\nshare removed")
for a in axs[1]: a.set_xlabel("β")
fig.suptitle("Individual profiles (grey) against the pooled curve (colour), strength grid in steps of 0.25 from 1 to 3", x=0.01, ha="left", fontsize=9.5, fontweight="bold"); fig.tight_layout(); save(fig, "fig2_per_profile")
print("per-profile beta50 on the fine grid (direction, use, readable, reaching 50%, q25, median, q75, pooled beta50 fine, pooled beta50 coarse):"); [print(" ", st) for st in stats]

# ---------------------------------------------------------------- fig 3: beta50 across directions
A, B = D[DIRS[0][0]], D[DIRS[1][0]]; ok = np.isfinite(A["b50"]) & np.isfinite(B["b50"]); fig, ax = plt.subplots(figsize=(5.4, 5.0))
xs = np.linspace(0, 4.2, 10); ax.plot(xs, xs, color=GRAY, lw=0.8, ls="--"); ax.plot(xs, 0.70 * xs, color=INK2, lw=1.2); ax.text(4.1, 2.45, "span-trained = 0.70 × recipe", fontsize=7, color=INK2, ha="right", va="top")
ax.text(3.55, 3.75, "equal", fontsize=7, color=GRAY, rotation=45)
for i, pid in enumerate(A["pids"]):
    if not ok[i]: continue
    n, c, m = CLS[A["cls"][i]]; ax.scatter(A["b50"][i], B["b50"][pid_i := B["pids"].index(pid)], s=44, color=c, marker=m, zorder=3, edgecolor="white", linewidth=0.5)
    resid = math.log(B["b50"][pid_i] / (0.70 * A["b50"][i]))
    if abs(resid) > 0.27 or A["cls"][i] == 2: ax.annotate(pid, (A["b50"][i], B["b50"][pid_i]), fontsize=6.5, color=INK2, xytext=(-4, 4) if pid == "gender" else (4, 3), textcoords="offset points", ha="right" if pid == "gender" else "left")
ax.set_xlim(0, 4.2); ax.set_ylim(0, 4.2); ax.set_xlabel("β50, recipe of record"); ax.set_ylabel("β50, span-trained"); ax.set_aspect("equal")
rho = spearmanr(A["b50"][ok], [B["b50"][B["pids"].index(p)] for p, o in zip(A["pids"], ok) if o]).statistic
ax.set_title(f"β50 of each use in the two directions (rank correlation {rho:.2f}, n = {ok.sum()})"); print(f"fig 3: rank correlation of beta50 between the directions {rho:.2f} (n {ok.sum()}); median ratio span-trained / recipe of record "
      f"{np.median([B['b50'][B['pids'].index(p)] / A['b50'][i] for i, p in enumerate(A['pids']) if ok[i]]):.2f}"); class_legend(ax, loc="upper left"); save(fig, "fig3_b50_agreement")

# ---------------------------------------------------------------- fig 4: used field against control field
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.5), sharey=True)
for a, (lab, _) in zip(axs, DIRS):
    d = D[lab]; b = np.r_[0, d["betas"]]
    for M, col, name in ((d["Y"], BLUE, "field the prompt uses, marked"), (d["C"], GRAY, "another field, marked (control)")):
        M = np.c_[np.zeros(len(M)), M]; q = np.percentile(M, [25, 50, 75], axis=0); a.fill_between(b, q[0], q[2], color=col, alpha=0.18, lw=0); a.plot(b, q[1], color=col, lw=2, label=name)
        a.plot(b, M.min(0), color=col, lw=0.6, ls=":"); a.plot(b, M.max(0), color=col, lw=0.6, ls=":")
    a.set_ylim(-0.3, 1.15); a.set_xlim(0, 4); a.set_title(d["name"]); a.set_xlabel("β"); a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a.axvspan(2, 4, color="#f3f3f3", zorder=0); a.text(3.97, -0.27, "beyond β = 2", ha="right", fontsize=6.5, color=INK2)
axs[0].set_ylabel("share of the field's contribution removed"); axs[0].legend(loc="upper left", fontsize=7)
fig.suptitle("Used field against control across 21 uses: median, interquartile band, range (dotted)", x=0.01, ha="left", fontsize=9.5, fontweight="bold")
fig.tight_layout(); save(fig, "fig4_used_vs_control")

# ---------------------------------------------------------------- fig 5: beta50 per use, grouped by kind
fig, ax = plt.subplots(figsize=(7.0, 7.4)); y = 1.2; ticks = []; labels = []; spans = []
order = sorted(range(len(A["pids"])), key=lambda i: (A["cls"][i], A["b50"][i] if np.isfinite(A["b50"][i]) else 9))
cur = None
for i in order:
    if A["cls"][i] != cur:
        if cur is not None: y += 0.8
        cur = A["cls"][i]; ax.text(0.02, y - 0.25, CLS[cur][0], fontsize=8, fontweight="bold", color=CLS[cur][1] if cur != 2 else "#008a6f", va="bottom", transform=ax.get_yaxis_transform()); y += 0.9
    pid = A["pids"][i]; j = B["pids"].index(pid); n, c, m = CLS[A["cls"][i]]
    xa, xb = A["b50"][i], B["b50"][j]
    if np.isfinite(xa) and np.isfinite(xb): ax.plot([xa, xb], [y, y], color=c, lw=1.0, alpha=0.5)
    ax.scatter([xa], [y], s=40, color=c, marker=m, zorder=3, edgecolor="white", linewidth=0.5); ax.scatter([xb], [y], s=40, facecolor="white", edgecolor=c, marker=m, zorder=3, linewidth=1.3)
    ticks.append(y); labels.append(f"{pid} ({FIELD[A['used'][pid]]})"); y += 1
ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=7); ax.set_ylim(y + 0.3, 0.2); ax.set_xlim(0, 4.2); ax.set_xlabel("β50: strength at which the share removed first reaches 50%"); ax.grid(axis="y", visible=False)
ax.legend(handles=[plt.Line2D([], [], marker="o", color=INK2, ls="", ms=6, label="recipe of record (filled)"), plt.Line2D([], [], marker="o", mfc="white", color=INK2, ls="", ms=6, label="span-trained (open)")], loc="upper right", bbox_to_anchor=(1.0, 0.93), fontsize=7)
ax.set_title("β50 per use, grouped by kind of use (field the use reads in brackets)"); fig.tight_layout(); save(fig, "fig5_b50_by_kind")

# ---------------------------------------------------------------- fig 6: changed against removed at beta 2
def changed_at2(lab):
    usage = json.load(open(RAW / f"exp_pii_usage_llama31-inline-{lab.split('-')[-1]}.json")); form = json.load(open(RAW / f"exp_pii_form_llama31-inline-{lab.split('-')[-1]}.json")); out = {}
    for src_ in (form, usage):                                      # usage last: wins for the prompts in both
        for p in {r["prompt"] for r in src_["records"]}:
            rs = [r for r in src_["records"] if r["prompt"] == p and r["cond"] == "mark" and r["beta"] == 2.0 and r["field"] == r["used"]]
            if rs: out[p] = S.mean(r["changed"] for r in rs)
    return out
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.8), sharey=True); lab_pts = {"gender", "copy_phone", "areastate", "senior", "first_letters"}
for a, (lab, _) in zip(axs, DIRS):
    d = D[lab]; ch = changed_at2(lab); j2 = list(d["betas"]).index(2.0); a.plot([0, 1], [0, 1], color=GRAY, lw=0.8, ls="--")
    for i, pid in enumerate(d["pids"]):
        if pid not in ch: continue
        n, c, m = CLS[d["cls"][i]]; a.scatter(ch[pid], d["Y"][i][j2], s=44, color=c, marker=m, zorder=3, edgecolor="white", linewidth=0.5)
        if pid in lab_pts: a.annotate(pid, (ch[pid], d["Y"][i][j2]), fontsize=6.5, color=INK2, xytext=(-5, 4) if ch[pid] > 0.9 else (4, 3), textcoords="offset points", ha="right" if ch[pid] > 0.9 else "left")
    a.set_xlim(-0.03, 1.03); a.set_ylim(-0.03, 1.08); a.set_title(d["name"]); print("changed against removed at beta 2,", d["name"], "Spearman", round(spearmanr([ch[q] for q in d["pids"] if q in ch], [d["Y"][k][j2] for k, q in enumerate(d["pids"]) if q in ch]).statistic, 2), "n", sum(q in ch for q in d["pids"])); a.set_xlabel("output changed at β = 2 (share of 20 profiles)")
    for ax_ in (a.xaxis, a.yaxis): ax_.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
axs[0].set_ylabel("share of the field's contribution removed at β = 2"); class_legend(axs[0], loc="upper left"); fig.tight_layout(); save(fig, "fig6_changed_vs_removed")

# ---------------------------------------------------------------- fig 7: beta50 against deletion gap and length
fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.0))
for r, (lab, _) in enumerate(DIRS):
    d = D[lab]; ok = np.isfinite(d["b50"])
    for c_, (key, xl) in enumerate((("gap", "deletion gap (log-likelihood ratio, log scale)"), ("ntok", "tokens in the unmarked output (log scale; outputs cut at 16)"))):
        a = axs[r, c_]
        for i in range(len(d["pids"])):
            if ok[i]: n, c, m = CLS[d["cls"][i]]; a.scatter(d[key][i], d["b50"][i], s=40, color=c, marker=m, edgecolor="white", linewidth=0.5, zorder=3)
        rho = spearmanr(d[key][ok], d["b50"][ok]).statistic; a.set_xscale("log"); a.set_xticks([15, 20, 30, 50, 80] if key == "gap" else [1, 2, 4, 8, 16]); a.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter()); a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a.set_xlabel(xl if r == 1 else "", fontsize=7.5); a.set_ylabel(f"{d['name']}\nβ50" if c_ == 0 else "")
        a.set_title(f"rank correlation {rho:.2f}", fontsize=8.5); a.set_ylim(0, 4.2); print(f"fig 7: {d['name']}, beta50 against {key}: rank correlation {rho:.2f}")
class_legend(axs[0, 1], loc="upper right"); fig.suptitle("β50 against the size of the dependence and against output length (n = 21 uses)", x=0.01, ha="left", fontsize=10, fontweight="bold"); fig.tight_layout(); save(fig, "fig7_b50_vs_gap_length")

# ---------------------------------------------------------------- fig 8: gender position controls
def margins(path):
    d = json.load(open(path)); rec = d["records"]; mean = lambda c, b: S.mean(r["margin"] for r in rec if r["cond"] == c and r["beta"] == b)
    return mean("base", 0.0), mean("noname", 0.0), mean
fig, ax = plt.subplots(figsize=(7.0, 4.2)); cats = [("name", "the name", True), ("name+next", "the name and the words after it", True), ("after_only", "the words after the name, without the name", False),
                                                   ("before", "the same number of tokens right before the name", False), ("tokmatch", "the same number of tokens from the end of the document", False), ("others", "another field (phone, birth date, employer, city)", False)]
res = {}
for k, (lab, _) in enumerate(DIRS):
    mb, mn, mean = margins(RAW / f"exp_pii_gender_position{lab}.json"); sh = lambda m: (mb - m) / (mb - mn)
    vals = {c: sh(mean(c, 2.0)) for c, _, _ in cats[:5]}
    mb2, mn2, mean2 = margins(RAW / f"exp_pii_gender_controls{lab}.json"); oth = [(mb2 - mean2(f, 2.0)) / (mb2 - mn2) for f in ("phone", "dob", "employer", "city")]; vals["others"] = float(np.mean(oth)); res[lab] = (vals, oth)
H = 0.36
for g, (c, label, has_name) in enumerate(cats):
    for k, (lab, name) in enumerate(DIRS):
        v = res[lab][0][c]; yy = g + (k - 0.5) * (H + 0.04)
        ax.barh(yy, v, height=H, color=BLUE if has_name else GRAY, alpha=1 if k == 0 else 0.85, hatch=None if k == 0 else "////", edgecolor="white" if k == 0 else (BLUE if has_name else "white"), linewidth=0.0 if k == 0 else 0.0)
        top = max(res[lab][1]) if c == "others" else v
        ax.text(top + 0.012, yy, f"{100 * v:.0f}%" + (f" (range {100 * min(res[lab][1]):.0f} to {100 * max(res[lab][1]):.0f}%)" if c == "others" else ""), va="center", fontsize=7, color=INK)
        if c == "others": o = res[lab][1]; ax.plot([min(o), max(o)], [yy, yy], color=INK, lw=1.0)
ax.set_yticks(range(len(cats))); ax.set_yticklabels([c[1] for c in cats], fontsize=7.5); ax.invert_yaxis(); ax.set_xlim(0, 1.12); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); ax.grid(axis="y", visible=False)
ax.set_xlabel("share of the name's contribution to the gender answer removed, β = 2")
ax.legend(handles=[matplotlib.patches.Patch(facecolor=INK2, label="recipe of record (solid, upper bar)"), matplotlib.patches.Patch(facecolor="white", edgecolor=INK2, hatch="////", label="span-trained (hatched, lower bar)"),
                   matplotlib.patches.Patch(facecolor=BLUE, label="mark includes the name"), matplotlib.patches.Patch(facecolor=GRAY, label="mark excludes the name")], loc="lower right", fontsize=7)
ax.set_title("Which marked tokens remove the gender answer (20 profiles)"); fig.tight_layout(); save(fig, "fig8_gender_position")
