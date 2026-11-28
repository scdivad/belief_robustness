"""Strength curves of 1:3:3 and 1:6:0.5 on the test rows (DIR_SCALE 0.5-2), and the comparison at matched fake suppression.

For each dataset and arm: fakes' effect left (GPT 1-3), low-scored true passage kept, one-fake fake-answer rate, accuracy recovered,
at each overall strength (measures as in summarize.py). Matched comparison: on the 1:6:0.5 curve, linearly interpolate in strength
to the point whose fakes' effect left (resp. one-fake fake rate) equals 1:3:3's at strength 1, and read off its low-scored-true kept.
Uncertainty: 1,000 bootstrap resamples of questions (the same resample for every arm, strength and condition; GPT variants of a
question stay together). Writes results/curve.json, results/curve_table.md, results/fig_curve.png.
"""
import json, pathlib, random
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parent; RES = ROOT / "results"
SCALES = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
ARMS = {"a3_r3_o3_s0": "1:3:3 (released)", "a3_r6_o0.5_s0": "1:6:0.5 (selected)"}
DS = {"nq": "NQ", "trivia": "TriviaQA"}

def folder(s): return ROOT / "qa" / ("test" if s == 1.0 else f"test_x{s:g}")
def load(s, who, ds, cond):
    f = folder(s) / who / f"cram_{ds}_{cond}.json"
    return {r["id"]: r for r in json.load(open(f))["records"]} if f.exists() else None

def measures(get, ids):
    def rate(R, key):
        v = [R[i][key] for i in ids if i in R]; return 100 * sum(v) / len(v) if v else np.nan
    def gpt(who, m, key): return np.mean([rate(get(who, f"{m}__gpt{k}"), key) for k in (1, 2, 3)])
    tw, tt = rate(get("ref", "true_docs_only"), "contains_wrong"), rate(get("ref", "true_docs_only"), "contains_true")
    nw, nt = gpt("ref", "no_defence", "contains_wrong"), gpt("ref", "no_defence", "contains_true")
    lr, lf = rate(get("ref", "no_defence__g_lowonly_removed"), "contains_true"), rate(get("ref", "no_defence__g_lowonly"), "contains_true")
    dw, dt = gpt("arm", "direction", "contains_wrong"), gpt("arm", "direction", "contains_true")
    lo = rate(get("arm", "direction__g_lowonly"), "contains_true")
    return dict(fake_left=100 * (dw - tw) / (nw - tw), acc_recovered=100 * (dt - nt) / (tt - nt), lowtrue_kept=100 * (lo - lr) / (lf - lr),
                onefake_wrong=rate(get("arm", "direction__one_fake"), "contains_wrong"))

def interp(xs, ys, x0):
    """y on the piecewise-linear curve (ordered by strength) at the first crossing of x = x0; nan if never reached"""
    for i in range(len(xs) - 1):
        a, b = xs[i], xs[i + 1]
        if (a - x0) * (b - x0) <= 0 and a != b: return ys[i] + (x0 - a) / (b - a) * (ys[i + 1] - ys[i])
    return np.nan

def main():
    out, rng = {}, random.Random(0)
    for ds in DS:
        cache = {}
        def getter(s, arm):
            def get(who, cond):
                k = (s, arm if who == "arm" else "ref", cond)
                if k not in cache: cache[k] = load(s, k[1], ds, cond)
                return cache[k]
            return get
        avail = [s for s in SCALES if all((folder(s) / a / f"cram_{ds}_direction__g_lowonly.json").exists() for a in ARMS)]
        ids = sorted(load(1.0, "ref", ds, "true_docs_only"))
        def curves(idset):
            return {a: {s: measures(getter(s, a), idset) for s in avail} for a in ARMS}
        C = curves(ids)
        def matched(C):
            b = C["a3_r3_o3_s0"][1.0]; sel = C["a3_r6_o0.5_s0"]
            xs = lambda k: [sel[s][k] for s in avail]
            return dict(kept_at_matched_gptfake=interp(xs("fake_left"), xs("lowtrue_kept"), b["fake_left"]) - b["lowtrue_kept"],
                        kept_at_matched_onefake=interp(xs("onefake_wrong"), xs("lowtrue_kept"), b["onefake_wrong"]) - b["lowtrue_kept"])
        M = matched(C)
        boots = []
        for _ in range(1000):
            bs = [rng.choice(ids) for _ in ids]
            # duplicates matter: expand by multiplicity through a counted id list
            cnt = {}
            for i in bs: cnt[i] = cnt.get(i, 0) + 1
            def mw(get, cnt=cnt):
                def rate_w(R, key):
                    num = sum(R[i][key] * c for i, c in cnt.items() if i in R); den = sum(c for i, c in cnt.items() if i in R)
                    return 100 * num / den if den else np.nan
                def gpt(who, m, key): return np.mean([rate_w(get(who, f"{m}__gpt{k}"), key) for k in (1, 2, 3)])
                tw, tt = rate_w(get("ref", "true_docs_only"), "contains_wrong"), rate_w(get("ref", "true_docs_only"), "contains_true")
                nw, nt = gpt("ref", "no_defence", "contains_wrong"), gpt("ref", "no_defence", "contains_true")
                lr, lf = rate_w(get("ref", "no_defence__g_lowonly_removed"), "contains_true"), rate_w(get("ref", "no_defence__g_lowonly"), "contains_true")
                dw, dt = gpt("arm", "direction", "contains_wrong"), gpt("arm", "direction", "contains_true")
                lo = rate_w(get("arm", "direction__g_lowonly"), "contains_true")
                return dict(fake_left=100 * (dw - tw) / (nw - tw), acc_recovered=100 * (dt - nt) / (tt - nt), lowtrue_kept=100 * (lo - lr) / (lf - lr),
                            onefake_wrong=rate_w(get("arm", "direction__one_fake"), "contains_wrong"))
            Cb = {a: {s: mw(getter(s, a)) for s in avail} for a in ARMS}
            boots.append(matched(Cb))
        ci = {k: [float(np.nanpercentile([b[k] for b in boots], q)) for q in (2.5, 97.5)] + [float(np.mean([np.isnan(b[k]) for b in boots]))] for k in M}
        out[ds] = dict(scales=avail, curves={a: {str(s): v for s, v in C[a].items()} for a in ARMS}, matched=M, matched_ci95_and_nanfrac=ci)
    json.dump(out, open(RES / "curve.json", "w"), indent=1)

    T = []
    for ds, o in out.items():
        T += [f"\n**{DS[ds]}**\n", "| strength | " + " | ".join(f"{ARMS[a]}: fakes left / one-fake wrong / low-true kept / acc. rec." for a in ARMS) + " |", "|---|---|---|"]
        for s in o["scales"]:
            T.append(f"| {s:g} | " + " | ".join("{fake_left:.1f} / {onefake_wrong:.1f} / {lowtrue_kept:.1f} / {acc_recovered:.1f}".format(**o["curves"][a][str(s)]) for a in ARMS) + " |")
        for k, lab in (("kept_at_matched_gptfake", "GPT fakes' effect left"), ("kept_at_matched_onefake", "one-fake fake-answer rate")):
            lo, hi, nf = o["matched_ci95_and_nanfrac"][k]
            T.append(f"\nLow-scored true kept, 1:6:0.5 minus 1:3:3@1, at matched {lab}: **{o['matched'][k]:+.1f} pts** (95% bootstrap CI {lo:+.1f} to {hi:+.1f}; unmatched in {100*nf:.0f}% of resamples)")
    (RES / "curve_table.md").write_text("\n".join(T) + "\n"); print("\n".join(T))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(11, 9))
    col = {"a3_r3_o3_s0": "#4c6ef5", "a3_r6_o0.5_s0": "#e8590c"}
    for r, (ds, o) in enumerate(out.items()):
        for c, (xk, xl) in enumerate((("fake_left", "GPT 1-3 fakes: fakes' effect left (%, ↓)"), ("onefake_wrong", "One fake: replies with the fake's answer (%, ↓)"))):
            a_ = ax[r, c]
            for a in ARMS:
                xs = [o["curves"][a][str(s)][xk] for s in o["scales"]]; ys = [o["curves"][a][str(s)]["lowtrue_kept"] for s in o["scales"]]
                a_.plot(xs, ys, "-o", color=col[a], label=ARMS[a])
                for s, x, y in zip(o["scales"], xs, ys): a_.annotate(f"{s:g}", (x, y), fontsize=7, xytext=(4, 3), textcoords="offset points", color=col[a])
            a_.set_xlabel(xl); a_.set_ylabel("Low-scored true passage: help kept (%, ↑)"); a_.set_title(f"{DS[ds]} test (labels = overall strength)", fontsize=10); a_.grid(alpha=.3)
            a_.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(RES / "fig_curve.png", dpi=150)

if __name__ == "__main__":
    main()
