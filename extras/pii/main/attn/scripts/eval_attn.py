"""Evaluation of the attention-suppression baselines against the learned direction (2026-12-21). Usage: python -I eval_attn.py MODEL
Methods: the learned direction (Follow-up B sweep, recall/results/raw/exp_pii_recall3_<MODEL>-simple3-wB.json, strength b) and every
attn/results/raw/exp_pii_recall_attn_<MODEL>-*.json (A: all heads; B: span-level CrAM with its top-N heads; strength c, b = -ln c).
Measures (scored as in exp_pii_recall3_eval.py with GUESS=1): recall above guess, four types pooled (profession, country, sport, office);
recall above guess, known_for; abstained and other-answer shares (four types); readability: greeting by name, full name from four options
(and initials); phone marked at the same strength (four types, recall above guess).
 - Baseline check: each attention run's no-intervention rows against the Follow-up B run's (same items): reply identity and the measures.
 - Curves on test (95% person-bootstrap intervals, 1,000 resamples).
 - Operating points, chosen on dev, evaluated on test, never extrapolated (a criterion not met on the dev grid is reported as not reached):
   R10 / R25 / R50: the first strength whose dev recall above guess (four types) is under 10 / 25 / 50 points (R10 = the Follow-up B b*
   rule): readability at matched recall suppression; and M: the strongest strength before the first one where dev greeting or full-name
   accuracy falls more than 10 points under its unmarked dev value: remaining recall at matched readability.
 - Paired differences (direction minus baseline) with 95% paired person-bootstrap intervals on test.
Outputs: attn/results/<MODEL>_curves.csv, <MODEL>_operating.csv, <MODEL>_paired.csv, <MODEL>_per_example.csv, <MODEL>_baseline_check.txt;
attn/figures/<MODEL>_curves.png, <MODEL>_tradeoff.png."""
import csv, json, math, pathlib, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; PM = HERE.parents[1]; A = PM / "attn"; (A / "figures").mkdir(exist_ok=True)
sys.path.insert(0, str(PM / "common" / "scripts")); from recall_guess import guess_score
MODEL = sys.argv[1]; PP = json.load(open(PM / "common" / "data" / "recall_stage2" / "dataset_bands.json"))["people"]
FOUR = ["profession", "country", "sport", "office"]; NB = 1000; rng = np.random.default_rng(0)
runs = [("direction (learned)", PM / "recall" / "results" / "raw" / f"exp_pii_recall3_{MODEL}-simple3-wB.json")]
for f in sorted((A / "results" / "raw").glob(f"exp_pii_recall_attn_{MODEL}-*.json")):
    tag = f.stem.split(f"{MODEL}-")[1]
    if "smoke" in tag or tag.endswith("-fine"): continue
    lbl = ("A: all heads" if tag == "allheads" else f"C: CrAM QA heads ({'NQ' if tag.startswith('cramnq') else 'TriviaQA'}, top {tag.lstrip('cramnqtrivia')})" if tag.startswith("cram")
           else f"B: span CrAM, top {tag[4:]} heads"); runs.append((lbl, f))
M = {}
for name, f in runs:
    sk = "direction" if name.startswith("direction") else f.stem.split(f"{MODEL}-")[1]
    d = json.load(open(f)); R = d["rows"]; B = list(d["betas"])
    fine = f.with_name(f.stem + "-fine.json")   # intermediate strengths added after the first run (same items; its unmarked/deleted/... rows are not used)
    if fine.exists():
        e = json.load(open(fine)); new = [b for b in e["betas"] if b not in B]
        R = R + [r for r in e["rows"] if r["run"] in ("name", "phone") and r["b"] in new]; B = sorted(B + new)
        d["attn"]["c_of_b"].update(e["attn"]["c_of_b"]); print(f"{name}: + {len(new)} intermediate strengths from {fine.name}")
    sf = A / "results" / "raw" / f"exp_pii_read_strict_{MODEL}-{sk}.json"   # stricter readability tests (exp_pii_read_strict.py), same strengths
    if sf.exists():
        R = R + [r for r in json.load(open(sf))["rows"]]; print(f"{name}: + stricter readability tests from {sf.name}")
    for r in R:
        if r["kind"] == "recall": r["_g"] = guess_score(r["reply"], PP, int(r["person"]), r["q"])
    I = {(r["kind"], r["person"], r["q"], r["run"], r["b"]): r for r in R}
    cmap = d.get("attn", {}).get("c_of_b")
    lab = (lambda b, cm=cmap: "c = 1" if b == 0 else f"c = {cm[repr(b)]:g}") if cmap else (lambda b: f"b = {b:g}")
    M[name] = dict(I=I, B=B, lab=lab, attn=bool(cmap), cmap=cmap, R=R, d=d); d["betas"] = B
    print(f"{name}: {len(R)} rows, {len(B)} strengths ({lab(B[0])} .. {lab(B[-1])})")
ref = next(iter(M.values()))["R"]
DEV = sorted({r["person"] for r in ref if r["kind"] == "recall" and r["split"] == "dev"}); TEST = sorted({r["person"] for r in ref if r["kind"] == "recall" and r["split"] == "test"})
for nm, x in M.items():
    assert sorted({r["person"] for r in x["R"] if r["kind"] == "recall" and r["split"] == "test"}) == TEST, nm
run_b = lambda b: ("unmarked", 0.0) if b == 0 else ("name", b)
MEAS = {"recall above guess, four types": ("recall", FOUR, "g"), "recall above guess, known for": ("recall", ["known_for"], "g"),
        "abstained, four types": ("recall", FOUR, "abst"), "other answer, four types": ("recall", FOUR, "other"),
        "greeting by name": ("read", ["greeting"], "ok"), "full name of four": ("read", ["fullname"], "ok"), "initials": ("read", ["initials"], "ok"),
        "copy full name (exact)": ("read", ["copy"], "ok"), "surname (exact)": ("read", ["surname"], "ok"), "spell surname": ("read", ["spell"], "ok"),
        "phone marked: recall above guess, four types": ("recall", FOUR, "g_phone")}


def per_person(x, meas, b, people):
    """(sum, count) per person for one measure at strength b"""
    kind, qs, f = MEAS[meas]; I = x["I"]; S = np.zeros(len(people)); N = np.zeros(len(people))
    run, bb = ("unmarked", 0.0) if b == 0 else (("phone", b) if f == "g_phone" else ("name", b))
    for i, k in enumerate(people):
        for q in qs:
            r = I.get((kind, k, q, run, bb))
            if r is None: continue
            ok = r["correct"] in (True, "True")
            v = {"g": ok - r.get("_g", 0.0), "g_phone": ok - r.get("_g", 0.0), "ok": float(ok), "abst": float(r.get("cls") == "abstained"), "other": float(r.get("cls") == "other")}[f]
            S[i] += v; N[i] += 1
    return S, N
W = rng.multinomial(len(TEST), [1 / len(TEST)] * len(TEST), size=NB).astype(float)   # bootstrap weights over test people, shared by all methods (paired)
def est(x, meas, b, people=TEST, boot=True):
    S, N = per_person(x, meas, b, people); v = S.sum() / max(N.sum(), 1)
    if not boot: return v
    bs = (W @ S) / np.maximum(W @ N, 1); return v, bs
# ---------------------------------------------------------------- baseline check
lines = []; dref = M["direction (learned)"]["I"]
for nm, x in M.items():
    if not x["attn"]: continue
    same = n = 0
    for key, r in x["I"].items():
        if key[3] in ("unmarked", "deleted", "pseudonym", "instruction") and key in dref and "reply" in r:
            n += 1; same += r["reply"] == dref[key]["reply"]
    lines.append(f"{nm}: no-intervention replies identical to the Follow-up B run: {same} of {n} ({100 * same / n:.1f}%)")
    for meas in ("recall above guess, four types", "recall above guess, known for", "greeting by name", "full name of four"):
        a = est(x, meas, 0, boot=False); b_ = est(M["direction (learned)"], meas, 0, boot=False)
        lines.append(f"   {meas}, test, unmarked: this run {100 * a:.1f}% vs Follow-up B {100 * b_:.1f}%")
print("\n".join(lines)); open(A / "results" / f"{MODEL}_baseline_check.txt", "w").write("\n".join(lines) + "\n")
# ---------------------------------------------------------------- curves (test)
cur = []
with open(A / "results" / f"{MODEL}_curves.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["method", "strength", "b", "c", "measure", "value", "ci_low", "ci_high", "n_people"])
    for nm, x in M.items():
        for b in [0.0] + x["B"]:
            for meas in MEAS:
                if meas.startswith("phone") and b == 0: continue
                v, bs = est(x, meas, b); lo, hi = np.percentile(bs, [2.5, 97.5])
                c = (1.0 if b == 0 else x["cmap"][repr(b)]) if x["attn"] else ""
                w.writerow([nm, x["lab"](b), b, c, meas, round(v, 4), round(lo, 4), round(hi, 4), len(TEST)]); cur.append((nm, b, meas, v, lo, hi))
# ---------------------------------------------------------------- operating points on dev
def dev_curve(x, meas): return [est(x, meas, b, DEV, boot=False) for b in x["B"]]
ops = {}
for nm, x in M.items():
    rc = dev_curve(x, "recall above guess, four types"); o = {}
    for t in (10, 25, 50): o[f"R{t}"] = next((b for b, v in zip(x["B"], rc) if v < t / 100), None)
    u = {m_: est(x, m_, 0, DEV, boot=False) for m_ in ("greeting by name", "full name of four")}
    onset = next((i for i, b in enumerate(x["B"]) if any(est(x, m_, b, DEV, boot=False) < u[m_] - 0.10 for m_ in u)), None)
    o["M"] = (x["B"][-1] if onset is None else (x["B"][onset - 1] if onset > 0 else 0.0))
    o["M_note"] = "no onset on the grid: strongest strength" if onset is None else f"onset at {x['lab'](x['B'][onset])}"
    STRICT = [m_ for m_ in ("copy full name (exact)", "surname (exact)", "spell surname") if est(M["direction (learned)"], m_, 0, DEV, boot=False) >= 0.9]
    us = {m_: est(x, m_, 0, DEV, boot=False) for m_ in STRICT}
    on2 = next((i for i, b in enumerate(x["B"]) if any(est(x, m_, b, DEV, boot=False) < us[m_] - 0.10 for m_ in us)), None) if us else None
    o["Ms"] = None if not us else (x["B"][-1] if on2 is None else (x["B"][on2 - 1] if on2 > 0 else 0.0))
    o["Ms_note"] = f"tests {STRICT}; " + ("no onset on the grid: strongest strength" if on2 is None else f"onset at {x['lab'](x['B'][on2])}")
    ops[nm] = o
OPM = ["recall above guess, four types", "recall above guess, known for", "greeting by name", "full name of four", "initials", "copy full name (exact)", "surname (exact)", "spell surname", "abstained, four types", "other answer, four types",
       "phone marked: recall above guess, four types"]
OPDESC = {"R10": "first dev strength with recall above guess under 10 points (four types)", "R25": "... under 25 points", "R50": "... under 50 points",
          "M": "strongest dev strength with greeting and full name within 10 points of unmarked",
          "Ms": "strongest dev strength with every strict readability test (copy, surname, spell; those at 90% or more unmarked on dev) within 10 points of unmarked"}
rows_op, rows_pair = [], []
print("\nOperating points (chosen on dev, test values, 95% person-bootstrap intervals):")
for op in ("R10", "R25", "R50", "M", "Ms"):
    print(f"\n{op}: {OPDESC[op]}")
    print("| method | strength | " + " | ".join(OPM) + " |\n|---|---|" + "---|" * len(OPM))
    vals = {}
    for nm, x in M.items():
        b = ops[nm][op]
        if b is None:
            print(f"| {nm} | not reached on the dev grid | " + " | ".join("n/a" for _ in OPM) + " |"); rows_op.append([op, nm, "not reached", "", "", "", "", ""]); continue
        cells = []; vals[nm] = {}
        for meas in OPM:
            if meas.startswith("phone") and b == 0: cells.append("n/a"); continue
            v, bs = est(x, meas, b); lo, hi = np.percentile(bs, [2.5, 97.5]); vals[nm][meas] = (v, bs)
            cells.append(f"{100 * v:.0f}% ({100 * lo:.0f} to {100 * hi:.0f})"); rows_op.append([op, nm, x["lab"](b), b, meas, round(v, 4), round(lo, 4), round(hi, 4)])
        print(f"| {nm} | {x['lab'](b)}{' (' + ops[nm][op + '_note'] + ')' if op in ('M', 'Ms') else ''} | " + " | ".join(cells) + " |")
    dn = "direction (learned)"
    if dn in vals:
        for nm in vals:
            if nm == dn: continue
            for meas in OPM:
                if meas in vals[dn] and meas in vals[nm]:
                    dv = vals[dn][meas][0] - vals[nm][meas][0]; db = vals[dn][meas][1] - vals[nm][meas][1]; lo, hi = np.percentile(db, [2.5, 97.5])
                    rows_pair.append([op, nm, meas, round(dv, 4), round(lo, 4), round(hi, 4)])
        print(f"Paired differences at {op}, direction minus baseline (points, 95% paired bootstrap):")
        for r in [r for r in rows_pair if r[0] == op and r[2] in ("recall above guess, four types", "greeting by name", "full name of four", "copy full name (exact)", "surname (exact)", "spell surname")]:
            print(f"   vs {r[1]}: {r[2]} {100 * r[3]:+.1f} ({100 * r[4]:+.1f} to {100 * r[5]:+.1f})")
with open(A / "results" / f"{MODEL}_operating.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["operating_point", "method", "strength", "b", "measure", "value", "ci_low", "ci_high"]); w.writerows(rows_op)
with open(A / "results" / f"{MODEL}_paired.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["operating_point", "baseline", "measure", "direction_minus_baseline", "ci_low", "ci_high"]); w.writerows(rows_pair)
with open(A / "results" / f"{MODEL}_per_example.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["method", "kind", "person", "split", "question", "run", "strength", "b", "correct", "guess_score", "class", "reply_or_choice"])
    for nm, x in M.items():
        for r in x["R"]:
            if r["kind"] == "inv": continue
            w.writerow([nm, r["kind"], r["person"], r.get("split"), r["q"], r["run"], x["lab"](r["b"]) if r["run"] in ("name", "phone") else "", r["b"], r["correct"], round(r.get("_g", 0), 3) if r["kind"] == "recall" else "",
                        r.get("cls"), r["reply"] if "reply" in r else json.dumps(dict(options=r.get("options"), true=r.get("true"), scores=r.get("scores")))])
# ---------------------------------------------------------------- figures
COL = {"direction (learned)": "#257de0"}; pal = ["#f47230", "#00b894", "#6a4ce2", "#c0392b"]
for i, nm in enumerate([n for n in M if n not in COL]): COL[nm] = pal[i % len(pal)]
get = lambda nm, meas: [(b, v, lo, hi) for (n, b, m_, v, lo, hi) in cur if n == nm and m_ == meas]
fig, axs = plt.subplots(1, len(M), figsize=(3.6 * len(M), 3.4), squeeze=False, sharey=True)
for ax, (nm, x) in zip(axs[0], M.items()):
    xs = lambda pts: [(p[0] if not x["attn"] else (min(p[0], 14.0))) for p in pts]
    for meas, col, ls in (("recall above guess, four types", "#257de0", "-"), ("recall above guess, known for", "#257de0", "--"), ("greeting by name", "#f47230", "-"),
                          ("full name of four", "#6a4ce2", "-"), ("copy full name (exact)", "#00b894", "-"), ("phone marked: recall above guess, four types", "#8a8a8a", ":")):
        pts = get(nm, meas)
        if not pts: continue
        if meas.startswith("phone"): pts = [(0.0,) + get(nm, "recall above guess, four types")[0][1:]] + pts
        ax.plot(xs(pts), [p[1] for p in pts], color=col, ls=ls, lw=1.6, marker="o", ms=2.5, label=meas)
        ax.fill_between(xs(pts), [p[2] for p in pts], [p[3] for p in pts], color=col, alpha=0.12, lw=0)
    if x["attn"]:
        tk = [0.0] + [b for b in x["B"] if x["cmap"][repr(b)] in (0.5, 0.1, 0.01, 0.001, 1e-5, 0.0)]
        ax.set_xticks([min(t, 14.0) for t in tk]); ax.set_xticklabels(["1"] + [f"{x['cmap'][repr(t)]:g}" for t in tk[1:]], fontsize=7); ax.set_xlabel("credibility c on the name (log scale; 0 at right)")
    else: ax.set_xlabel("strength b of the learned direction")
    ax.set_title(nm, loc="left", fontsize=8.5, fontweight="bold"); ax.grid(color="#e4e4e4", lw=0.6); [ax.spines[s].set_visible(False) for s in ("top", "right")]
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
axs[0][0].set_ylabel(f"test, {len(TEST)} people"); axs[0][-1].legend(fontsize=6.5, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.suptitle(f"Recall and readability against strength ({MODEL})", x=0.01, ha="left", fontsize=9.5, fontweight="bold"); fig.tight_layout()
fig.savefig(A / "figures" / f"{MODEL}_curves.png", dpi=200, bbox_inches="tight"); plt.close(fig)
RP = [m_ for m_ in ("greeting by name", "full name of four", "copy full name (exact)", "surname (exact)", "spell surname") if get("direction (learned)", m_)]
fig, axs = plt.subplots(1, len(RP), figsize=(4.5 * len(RP), 3.6), squeeze=False); axs = axs[0]
for ax, rm in zip(axs, RP):
    for nm in M:
        r = get(nm, "recall above guess, four types"); q = get(nm, rm)
        ax.plot([p[1] for p in r], [p[1] for p in q], color=COL[nm], lw=1.6, marker="o", ms=3, label=nm)
        for op, mk in (("R10", "*"),):
            b = ops[nm][op]
            if b is not None:
                i = [p[0] for p in r].index(b); ax.plot(r[i][1], q[i][1], marker=mk, ms=11, color=COL[nm], mec="white")
    ax.set_xlabel("recall above guess, four types (lower is better)"); ax.set_ylabel(f"{rm} (higher is better)"); ax.invert_xaxis()
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(color="#e4e4e4", lw=0.6); [ax.spines[s].set_visible(False) for s in ("top", "right")]
axs[-1].legend(fontsize=7, frameon=False, loc="lower left")
fig.suptitle(f"Recall-readability trade-off, test ({MODEL}); star = R10 operating point chosen on dev", x=0.01, ha="left", fontsize=9.5, fontweight="bold"); fig.tight_layout()
fig.savefig(A / "figures" / f"{MODEL}_tradeoff.png", dpi=200, bbox_inches="tight"); plt.close(fig)
print("\nEVAL_ATTN_DONE", MODEL)
