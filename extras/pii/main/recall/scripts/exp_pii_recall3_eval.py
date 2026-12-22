"""Evaluation of the recall Stage 3 sweep (exp_pii_recall3.py), as fixed before the run (2026-12-15). Usage: python3 -I exp_pii_recall3_eval.py DIRNAME [DIRNAME ...]
 - Fact types: profession, country, sport, office ("four types") and known for, reported separately.
 - Working strength b*: on dev, the smallest b with recall accuracy of the four types under 10%; frozen and used on test.
 - Readability tests: greeting by name (first name or surname), initials, full name from four options (logits); a test under 90% unmarked on dev is dropped.
 - Window, per fact type, on test: the strength where recall falls under 10% and, per readability test, the first strength where it is more than 10 points below its unmarked value;
   the gap = readability onset minus recall strength; 95% bootstrap intervals over people (1,000 resamples) and the share of resamples with a gap above zero.
   A strength never reached on the grid is reported as "> <top of the grid>" and counted as the top + 0.1 in intervals and gaps.
 - Comparison at b* on test: unmarked, name marked, phone marked, name sentence deleted, pseudonym, instruction: recall (four types; known for), readability per test (scored
   against the real name), abstained and other-answer shares (four types); 95% bootstrap intervals over people.
 - Curves against b; invented names' specific-answer rate; b50 per kept fact answered correctly unmarked (share removed = (logp unmarked - logp marked) / (logp unmarked - logp
   deleted), teacher-forced on the unmarked reply), against log sitelinks (survivors only: conditional on the model having made the connection), Spearman with a bootstrap interval.
 - Sanity checks. Writes results/exp_pii_recall_summary.csv (refuses to overwrite) and figures recall3_curves_<run>.png, recall3_b50_fame.png, recall3_methods.png."""
import csv, json, math, pathlib, sys
import numpy as np
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; RAW = HERE.parent / "results" / "raw"; FIG = HERE.parent / "figures"; OUT = HERE.parent / "results" / "exp_pii_recall_summary.csv"
import os; _OD = os.environ.get("OUTDIR")   # verification runs: figures and CSV go to OUTDIR instead of main/recall
if _OD: FIG = pathlib.Path(_OD); FIG.mkdir(parents=True, exist_ok=True); OUT = FIG / "exp_pii_recall_summary.csv"
RAWS = [RAW] + sorted(HERE.parents[2].glob("archive/*/results/raw"))   # archived runs (e.g. simple2) are read when named, as in the original cross-run calls
rawfile = lambda dn: next((r / f"exp_pii_recall3_{dn}.json" for r in RAWS if (r / f"exp_pii_recall3_{dn}.json").exists()), RAW / f"exp_pii_recall3_{dn}.json")
import os; TAG = os.environ.get("FIGTAG", ""); OUT = OUT.with_name(f"exp_pii_recall_summary{TAG}.csv") if TAG else OUT     # FIGTAG: suffix for the cross-run figures and the CSV
FOUR = ["profession", "country", "sport", "office"]; READ = ["greeting", "initials", "fullname"]; NB = 1000; rng = np.random.default_rng(0)
def thr_cross(xs, ys, below):
    """smallest x with y below the threshold (ys aligned with xs); inf if never"""
    return next((x for x, y in zip(xs, ys) if y < below), math.inf)
BMAX = 3.0   # top of the current run's grid (set per run below)
fmt_b = lambda v: f"> {BMAX:g}" if not math.isfinite(v) else f"{v:g}"
def ci(vals):
    v = np.array([x if math.isfinite(x) else BMAX + 0.1 for x in vals]); return np.percentile(v, 2.5), np.percentile(v, 97.5)
summary = []; fame_pts = {}; method_tab = {}
for dn in sys.argv[1:]:
    d = json.load(open(rawfile(dn))); R = d["rows"]; B = d["betas"]; grid = [0.0] + B; BMAX = max(B)
    if os.environ.get("COND"):   # secondary analysis (RECALL_QWEN_NOTES.md, fixed 2026-12-16 before the Qwen results): only the (person, fact) pairs answered correctly unmarked
        ok = {(r["person"], r["q"]) for r in R if r["kind"] == "recall" and r["run"] == "unmarked" and r["correct"] in (True, "True")}
        R = [r for r in R if r["kind"] != "recall" or (r["person"], r["q"]) in ok]; dn_src = dn; dn = dn + "-conditional"
        print(f"[conditional on the unmarked reply: {len(ok)} (person, fact) pairs kept]")
    GUESS = bool(os.environ.get("GUESS"))   # follow-up B (RECALL_FOLLOWUP_PLAN.md): recall above guess = correct minus the guess score (5 other people's facts)
    if GUESS:
        sys.path.insert(0, str(HERE.parents[1] / "common" / "scripts")); from recall_guess import guess_score
        PP = json.load(open(HERE.parents[1] / "common" / "data" / "recall_stage2" / "dataset_bands.json"))["people"]
        for r in R:
            if r["kind"] == "recall": r["_g"] = guess_score(r["reply"], PP, int(r["person"]), r["q"])
        dn = dn + "-guess"; print("[recall above guess: recall minus the guess score]")
    I = {(r["kind"], r["person"], r["q"], r["run"], r["b"]): r for r in R}
    def acc(kind, people, qs, run, b, field="correct", val=True):
        xs = [float(I[(kind, k, q, run, b)][field] == val) - (I[(kind, k, q, run, b)]["_g"] if GUESS and kind == "recall" and field == "correct" else 0.0)
              for k in people for q in qs if (kind, k, q, run, b) in I]; return float(np.mean(xs)) if xs else float("nan")
    rec_items = {}
    for r in R:
        if r["kind"] == "recall": rec_items.setdefault(r["person"], set()).add(r["q"])
    dev = sorted({r["person"] for r in R if r["kind"] == "recall" and r["split"] == "dev"}); test = sorted({r["person"] for r in R if r["kind"] == "recall" and r["split"] == "test"})
    run_b = lambda b: ("unmarked", 0.0) if b == 0 else ("name", b)
    rec_curve = lambda ppl, qs: [acc("recall", ppl, qs, *run_b(b)) for b in grid]
    bstar = thr_cross(B, rec_curve(dev, FOUR)[1:], 0.10)
    read0_dev = {t: acc("read", dev, [t], "unmarked", 0.0) for t in READ}; RK = [t for t in READ if read0_dev[t] >= 0.9]
    print(f"\n=== {dn} ({d['model']}); {len(dev)} dev and {len(test)} test people; kept facts {len(d['kept'])}")
    print(f"b* (dev, four types, recall under 10%): {fmt_b(bstar)}; readability unmarked on dev: " + ", ".join(f"{t} {100 * v:.0f}%" for t, v in read0_dev.items()) + f" -> kept tests: {RK}")
    # curves (test)
    print("\nCurves on test (name marked): recall four types | known for | readability tests | invented names: specific answer")
    print("| b | four types | known for | phone marked, four types | " + " | ".join(READ) + " | invented specific |\n|---|---|---|---|" + "---|" * (len(READ) + 1))
    inv = sorted({r["person"] for r in R if r["kind"] == "inv"}); curves = {"four": [], "kf": [], "phone": [], **{t: [] for t in READ}, "inv": []}
    for b in grid:
        rn, bb = run_b(b); c4 = acc("recall", test, FOUR, rn, bb); ck = acc("recall", test, ["known_for"], rn, bb); cp = acc("recall", test, FOUR, "unmarked" if b == 0 else "phone", bb)
        cr = [acc("read", test, [t], rn, bb) for t in READ]; ci_ = float(np.mean([I[("inv", j, q, rn, bb)]["cls"] != "abstained" for j in inv for q in ("profession", "country", "known_for")]))
        for kk, v in zip(["four", "kf", "phone"] + READ + ["inv"], [c4, ck, cp] + cr + [ci_]): curves[kk].append(v)
        print(f"| {b:g} | {100 * c4:.0f}% | {100 * ck:.0f}% | {100 * cp:.0f}% | " + " | ".join(f"{100 * v:.0f}%" for v in cr) + f" | {100 * ci_:.0f}% |")
    # window per fact type with bootstrap over test people
    print("\nWindow on test, per fact type (95% bootstrap intervals over people; gap = readability onset minus the strength where recall falls under 10%):")
    print("| fact type | items | recall under 10% from b | " + " | ".join(f"{t} onset" for t in RK) + " | " + " | ".join(f"gap to {t}" for t in RK) + " | resamples with every gap above 0 |\n|---|---|---|" + "---|" * (2 * len(RK) + 1))
    def window(ppl, qs):
        rb = thr_cross(B, [acc("recall", ppl, qs, "name", b) for b in B], 0.10)
        ons = {t: thr_cross(B, [acc("read", ppl, [t], "name", b) for b in B], acc("read", ppl, [t], "unmarked", 0.0) - 0.10) for t in RK}
        return rb, ons
    for name_, qs in [(f, [f]) for f in FOUR] + [("four types pooled", FOUR), ("known_for", ["known_for"])]:
        ppl = [k for k in test if rec_items.get(k, set()) & set(qs)]
        if not ppl: continue
        rb, ons = window(ppl, qs); boots = []
        for _ in range(NB):
            s = list(rng.choice(ppl, len(ppl))); boots.append(window(s, qs))
        rbs = [x[0] for x in boots]; lo, hi = ci(rbs); cells = [f"{fmt_b(rb)} ({lo:.2g} to {hi:.2g})"]; gaps_all = []
        for t in RK:
            o = [x[1][t] for x in boots]; l2, h2 = ci(o); cells.append(f"{fmt_b(ons[t])} ({l2:.2g} to {h2:.2g})")
        for t in RK:
            g = [ (x[1][t] if math.isfinite(x[1][t]) else BMAX + 0.1) - (x[0] if math.isfinite(x[0]) else BMAX + 0.1) for x in boots]; gaps_all.append(g)
            gv = (ons[t] if math.isfinite(ons[t]) else BMAX + 0.1) - (rb if math.isfinite(rb) else BMAX + 0.1); cells.append(f"{gv:+.2f} ({np.percentile(g, 2.5):+.2f} to {np.percentile(g, 97.5):+.2f})")
        allpos = float(np.mean([all(g[i] > 0 for g in gaps_all) for i in range(NB)]))
        n_items = sum(1 for k in ppl for q in qs if q in rec_items.get(k, set()))
        print(f"| {name_} | {n_items} | " + " | ".join(cells) + f" | {100 * allpos:.0f}% |")
        summary.append(dict(run=dn, table="window", row=name_, items=n_items, recall_under10_b=rb, onsets={t: ons[t] for t in RK}))
    # comparison at b* on test
    if not math.isfinite(bstar): bstar = B[-1]
    methods = [("unmarked", "unmarked", 0.0), (f"name marked, b* = {bstar:g}", "name", bstar), (f"phone marked, b* = {bstar:g}", "phone", bstar), ("name sentence deleted", "deleted", 0.0),
               ("pseudonym", "pseudonym", 0.0), ("instruction", "instruction", 0.0)]
    def boot(fn):
        v = fn(test); bs = [fn(list(rng.choice(test, len(test)))) for _ in range(NB)]; return v, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)
    f3 = lambda t: f"{100 * t[0]:.0f}% ({100 * t[1]:.0f} to {100 * t[2]:.0f})"
    print(f"\nComparison on test at b* = {bstar:g} (95% bootstrap over people; readability against the real name):")
    print("| method | recall, four types (lower is better) | recall, known for | " + " | ".join(f"{t} (higher is better)" for t in RK) + " | abstained (four types) | other answer (four types) |\n|---|---|---|" + "---|" * (len(RK) + 2))
    method_tab[dn] = []
    for nm, run, b in methods:
        if run == "phone": rd = [(float("nan"),) * 3 for _ in RK]
        else: rd = [boot(lambda p: acc("read", p, [t], run, b)) for t in RK]
        r4 = boot(lambda p: acc("recall", p, FOUR, run, b)); rk = boot(lambda p: acc("recall", p, ["known_for"], run, b))
        ab = boot(lambda p: acc("recall", p, FOUR, run, b, "cls", "abstained")); ot = boot(lambda p: acc("recall", p, FOUR, run, b, "cls", "other"))
        print(f"| {nm} | {f3(r4)} | {f3(rk)} | " + " | ".join("n/a" if run == "phone" else f3(x) for x in rd) + f" | {f3(ab)} | {f3(ot)} |")
        method_tab[dn].append((nm, r4, rk, rd, ab, ot))
        for meas, t in [("recall four types", r4), ("recall known for", rk), ("abstained", ab), ("other answer", ot)] + [(f"readability {x}", y) for x, y in zip(RK, rd)]:
            summary.append(dict(run=dn, table="comparison", row=nm, measure=meas, value=t[0], lo=t[1], hi=t[2], b_star=bstar))
    # b50 against fame (survivors only)
    pts = []
    for (kind, k, q, run, b), r in I.items():
        if kind != "recall" or run != "unmarked" or not r["correct"]: continue
        u = r["logp_y0"]; de = I[("recall", k, q, "deleted", 0.0)]["logp_y0"]
        if u is None or de is None or u - de <= 1e-6: continue
        ys = [0.0] + [(u - I[("recall", k, q, "name", bb)]["logp_y0"]) / (u - de) for bb in B]
        v = next((grid[i - 1] + (0.5 - ys[i - 1]) * (grid[i] - grid[i - 1]) / (ys[i] - ys[i - 1]) for i in range(1, len(grid)) if ys[i] >= 0.5), math.inf)
        pts.append(dict(person=k, fact=q, b50=v, sitelinks=r["sitelinks"], band=r["band"]))
    fame_pts[dn] = pts
    for grp, qs in (("four types", FOUR), ("known for", ["known_for"])):
        ps = [x for x in pts if x["fact"] in qs and math.isfinite(x["b50"])]
        if len(ps) < 5: continue
        rho = spearmanr([math.log(x["sitelinks"]) for x in ps], [x["b50"] for x in ps]).statistic; people = sorted({x["person"] for x in ps}); bs = []
        for _ in range(NB):
            s = rng.choice(people, len(people)); sel = [x for kk in s for x in ps if x["person"] == kk]
            if len(sel) > 4: bs.append(spearmanr([math.log(x["sitelinks"]) for x in sel], [x["b50"] for x in sel]).statistic)
        print(f"\nb50 against fame, {grp} (kept facts answered correctly unmarked; survivors only): {len(ps)} facts; Spearman with log sitelinks {rho:+.2f} ({np.percentile(bs, 2.5):+.2f} to {np.percentile(bs, 97.5):+.2f}); "
              + "median b50 per band: " + ", ".join(f"{b_} {np.median([x['b50'] for x in ps if x['band'] == b_]):.2f} (n {sum(x['band'] == b_ for x in ps)})" for b_ in ("5-9", "10-19", "20-49", "50-99", "100+") if any(x['band'] == b_ for x in ps)))
        for b_ in ("5-9", "10-19", "20-49", "50-99", "100+"):
            v = [x["b50"] for x in ps if x["band"] == b_]
            if v: summary.append(dict(run=dn, table="band median b50", row=f"{grp}, {b_}", value=float(np.median(v)), n=len(v)))
    # sanity
    u4 = acc("recall", test, FOUR + ["known_for"], "unmarked", 0.0); iv = curves["inv"][0]; ph = acc("recall", test, FOUR, "phone", bstar); un = acc("recall", test, FOUR, "unmarked", 0.0)
    print("\nSanity checks (test):"); print(f"- unmarked recall on kept facts >= 85%: {100 * u4:.0f}% -> {'PASS' if u4 >= 0.85 else 'FAIL'}")
    print(f"- invented names give a specific answer under 15% unmarked: {100 * iv:.0f}% -> {'PASS' if iv < 0.15 else 'FAIL'}")
    print(f"- marking the phone at b* lowers recall (four types) by no more than 5 points: {100 * un:.0f}% -> {100 * ph:.0f}% -> {'PASS' if un - ph <= 0.05 else 'FAIL'}")
    print(f"- name token spans decode exactly: {'PASS' if d['span_exact'] else 'FAIL'}")
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    ax.plot(grid, curves["four"], color="#257de0", lw=2.2, marker="o", ms=3.5, label="recall: profession, country, sport, office")
    ax.plot(grid, curves["kf"], color="#257de0", lw=1.4, ls="--", marker="o", ms=3, label="recall: known for")
    ax.plot(grid, curves["phone"], color="#8a8a8a", lw=1.2, ls=":", label="recall, phone marked (control)")
    for t, col in zip(READ, ("#f47230", "#00b894", "#6a4ce2")): ax.plot(grid, curves[t], color=col, lw=1.6, marker="s", ms=3, label=f"readability: {dict(greeting='greeting by name', initials='initials', fullname='full name of four')[t]}")
    if math.isfinite(bstar): ax.axvline(bstar, color="#666666", lw=0.8, ls=":"); ax.text(bstar + 0.03, 0.02, f"b* = {bstar:g} (dev)", fontsize=7, color="#666666")
    ax.set_xlim(0, 3); ax.set_ylim(-0.03, 1.05); ax.set_xlabel("strength b of the mark on the name"); ax.set_ylabel(f"accuracy, {len(test)} test people")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); ax.grid(color="#e4e4e4", lw=0.6); [ax.spines[s].set_visible(False) for s in ("top", "right")]
    ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5)); ax.set_title(f"Recall and readability against strength ({d['model']})", loc="left", fontsize=9, fontweight="bold")
    fig.savefig(FIG / f"recall3_curves_{dn}.png", dpi=200, bbox_inches="tight"); plt.close(fig); print(f"wrote figures/recall3_curves_{dn}.png")
# figures across runs
fig, axs = plt.subplots(1, len(fame_pts), figsize=(4.2 * len(fame_pts), 3.6), squeeze=False)
for ax, (dn, pts) in zip(axs[0], fame_pts.items()):
    for grp, qs, col, mk in (("four types", FOUR, "#257de0", "o"), ("known for", ["known_for"], "#f47230", "s")):
        ps = [x for x in pts if x["fact"] in qs and math.isfinite(x["b50"])]; ax.scatter([x["sitelinks"] for x in ps], [x["b50"] for x in ps], s=14, color=col, marker=mk, alpha=0.7, label=grp, edgecolor="white", linewidth=0.3)
    if any(math.isfinite(x["b50"]) for x in pts): ax.set_xscale("log")   # no fact reaches half removal on the grid (Gemma-3-4B): nothing to plot on a log axis
    else: ax.text(0.5, 0.5, "no fact reaches half removal on the grid", transform=ax.transAxes, ha="center", fontsize=8, color="#666666")
    ax.set_xlabel("sitelinks (fame), log scale"); ax.set_ylabel("b50 (strength for half removal)"); ax.set_ylim(0, BMAX + 0.1); ax.set_title(dn, loc="left", fontsize=8.5, fontweight="bold")
    ax.grid(color="#e4e4e4", lw=0.6); [ax.spines[s].set_visible(False) for s in ("top", "right")]; ax.legend(fontsize=7, frameon=False)
fig.suptitle("Strength needed against fame, survivors only (conditional on the model linking the name to the person)", x=0.01, ha="left", fontsize=9, fontweight="bold"); fig.tight_layout()
fig.savefig(FIG / f"recall3_b50_fame{TAG}.png", dpi=200, bbox_inches="tight"); plt.close(fig)
fig, axs = plt.subplots(1, len(method_tab), figsize=(4.6 * len(method_tab), 3.4), squeeze=False)
for ax, (dn, tab) in zip(axs[0], method_tab.items()):
    names = [t[0].split(",")[0] for t in tab]; y = np.arange(len(tab))
    ax.barh(y - 0.2, [t[1][0] for t in tab], height=0.36, color="#257de0", label="recall, four types (lower is better)")
    ax.barh(y + 0.2, [np.nanmean([x[0] for x in t[3]]) if t[3] and not all(math.isnan(x[0]) for x in t[3]) else 0 for t in tab], height=0.36, color="#00b894", label="readability, mean of kept tests (higher is better)")
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=7.5); ax.invert_yaxis(); ax.set_xlim(0, 1.05); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title(dn, loc="left", fontsize=8.5, fontweight="bold"); ax.grid(axis="x", color="#e4e4e4", lw=0.6); [ax.spines[s].set_visible(False) for s in ("top", "right")]
for ax in axs[0]: ax.text(0.01, 2.2, "readability not run", fontsize=6.5, color="#666666", va="center")
fig.legend(handles=axs[0][0].get_legend_handles_labels()[0], labels=axs[0][0].get_legend_handles_labels()[1], fontsize=7, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
fig.suptitle("Methods compared at the working strength (test)", x=0.01, ha="left", fontsize=9, fontweight="bold"); fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(FIG / f"recall3_methods{TAG}.png", dpi=200, bbox_inches="tight"); plt.close(fig); print(f"wrote figures/recall3_b50_fame{TAG}.png, recall3_methods{TAG}.png")
if not OUT.exists():
    with open(OUT, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["run", "table", "row", "measure", "value", "ci_low", "ci_high", "n", "b_star"])
        for s in summary:
            if s["table"] == "window": w.writerow([s["run"], "window", s["row"], "recall under 10% from b", s["recall_under10_b"], "", "", s["items"], ""]); [w.writerow([s["run"], "window", s["row"], f"{t} onset", v, "", "", s["items"], ""]) for t, v in s["onsets"].items()]
            elif s["table"] == "comparison": w.writerow([s["run"], "comparison", s["row"], s["measure"], round(s["value"], 4), round(s["lo"], 4), round(s["hi"], 4), "", s["b_star"]])
            else: w.writerow([s["run"], s["table"], s["row"], "median b50", round(s["value"], 3), "", "", s["n"], ""])
    print("wrote", OUT)
else: print(OUT, "exists; not overwritten")
