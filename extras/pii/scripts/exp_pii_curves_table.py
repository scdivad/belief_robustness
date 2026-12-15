"""Tables from results/raw/exp_pii_curves<LABEL>.json (exp_pii_curves.py). Usage: python3 -I exp_pii_curves_table.py LABEL [MIN_GAP]
Share of the field's contribution removed, per prompt and beta: (L_unmarked - L_marked) / (L_unmarked - L_deleted) with L the log-odds of the unmarked
output, pooled as a ratio of sums over the profiles for which deleting the field moves L by at least MIN_GAP (default 2); the median over those profiles
and the share for the other fields marked (the control) are given too. beta50 = beta at which the pooled share crosses 50% (linear interpolation)."""
import json, math, sys, pathlib, statistics as S
import numpy as np
lab = sys.argv[1]; MIN_GAP = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
MODE = sys.argv[3] if len(sys.argv) > 3 else "logodds"      # "logodds" (exp_pii_curves.py) or "llr" (exp_pii_curves_llr.py)
d = json.load(open(pathlib.Path(__file__).resolve().parents[1] / "results" / "raw" / (f"exp_pii_curves_llr{lab}.json" if MODE == "llr" else f"exp_pii_curves{lab}.json")))
betas = d["scales"]; prompts = d["prompts"]; kind = {p[0]: p[1] for p in prompts}; used = {p[0]: p[2] for p in prompts}
def L(lp):
    if MODE == "llr": return lp
    lp = min(lp, -1e-9); return max(-20.0, min(20.0, lp - math.log1p(-math.exp(lp))))
R = {}
for r in d["records"]: R[(r["profile"], r["prompt"], r["field"], r["beta"])] = r
corr = {}
for b in d["base"]: corr[(b["profile"], b["prompt"])] = b["correct"]
profs = sorted({r["profile"] for r in d["records"]})
def curve(pid, fields_fn):
    """pooled and median share per beta over the readable profiles; fields_fn(profile) -> list of fields whose marked L is averaged"""
    rows = []
    for p in profs:
        if (p, pid, "DELETED", 0.0) not in R: continue
        u = used[pid]; L0 = L(R[(p, pid, u, 0.0)]["lp"]); Ld = L(R[(p, pid, "DELETED", 0.0)]["lp"]); gap = L0 - Ld
        if gap < MIN_GAP: continue
        fs = [f for f in fields_fn(u) if (p, pid, f, betas[0]) in R]
        if not fs: continue
        rows.append((gap, [S.mean(L0 - L(R[(p, pid, f, b)]["lp"]) for f in fs) for b in betas]))
    if not rows: return None
    tot = sum(g for g, _ in rows)
    return dict(n=len(rows), gap=S.mean(g for g, _ in rows), pooled=[sum(x[1][i] for x in rows) / tot for i in range(len(betas))],
                median=[S.median(x[1][i] / x[0] for x in rows) for i in range(len(betas))])
def b50(cv):
    xs = [0.0] + betas; ys = [0.0] + cv
    for i in range(1, len(xs)):
        if ys[i] >= 0.5: return xs[i - 1] + (0.5 - ys[i - 1]) * (xs[i] - xs[i - 1]) / (ys[i] - ys[i - 1]) if ys[i] != ys[i - 1] else xs[i]
    return float("inf")
FIELDS = ["name", "dob", "city", "phone", "employer"]
out = {}
print(f"direction {lab}; min gap {MIN_GAP}; betas {betas}\n")
hdr = "| prompt | kind | readable /20 | unmarked correct | deleting the field moves L by | " + " | ".join(f"β {b:g}" for b in betas) + " | β50 | other fields, β 2 |\n|---|---|---|---|---|" + "---|" * (len(betas) + 2)
print("Share of the field's contribution removed, pooled over the readable profiles (used field marked):\n"); print(hdr)
for pid, k, u in prompts:
    cv = curve(pid, lambda u: [u]); ct = curve(pid, lambda u: [f for f in FIELDS if f != u])
    c = sum(corr.get((p, pid), False) for p in profs) if corr else None
    if cv is None: print(f"| {pid} | {k} | 0 | {'-' if c is None else str(c) + '/20'} | - |" + " - |" * (len(betas) + 2)); continue
    out[pid] = dict(kind=k, n=cv["n"], gap=cv["gap"], cv=cv["pooled"], b50=b50(cv["pooled"]), correct=c, ctrl=ct["pooled"][betas.index(2.0)] if 2.0 in betas else None)
    print(f"| {pid} | {k} | {cv['n']} | {"-" if c is None else str(c) + "/20"} | {cv['gap']:.1f} | " + " | ".join(f"{100 * x:.0f}%" for x in cv["pooled"]) + f" | {out[pid]['b50']:.2f} | {100 * out[pid]['ctrl']:.0f}% |")
print("\nBy kind (pooled share, mean of the prompts' curves; prompts with fewer than 8 readable profiles left out; correctness of the unmarked answer is not required, the scale measures dependence of the output):\n")
print("| kind | prompts | " + " | ".join(f"β {b:g}" for b in betas) + " | median β50 | β50 range |\n|---|---|" + "---|" * (len(betas) + 2))
ok = {pid: v for pid, v in out.items() if v["n"] >= 8}
for k in ["usage", "meaning", "form", "copy"]:
    ps = [pid for pid, v in ok.items() if v["kind"] == k]
    if not ps: continue
    b5 = [ok[p]["b50"] for p in ps]
    print(f"| {k} | {len(ps)} | " + " | ".join(f"{100 * S.mean(ok[p]['cv'][i] for p in ps):.0f}%" for i in range(len(betas))) + f" | {S.median(b5):.2f} | {min(b5):.2f} to {max(b5):.2f} |")
b5 = {p: v["b50"] for p, v in ok.items() if math.isfinite(v["b50"])}; gp = {p: ok[p]["gap"] for p in b5}
print(f"\nAll {len(b5)} readable prompts: β50 median {S.median(b5.values()):.2f}, range {min(b5.values()):.2f} to {max(b5.values()):.2f}.")
rk = lambda xs: np.argsort(np.argsort(xs)).astype(float)
ps = list(b5); rho = np.corrcoef(rk([b5[p] for p in ps]), rk([gp[p] for p in ps]))[0, 1]
print(f"Spearman correlation between β50 and the deletion gap (starting margin proxy) across prompts: {rho:.2f}")
# collapse: spread of the curves at fixed beta before and after rescaling beta by each prompt's beta50
sp = lambda vals: (max(vals) - min(vals))
print("\nSpread of the share across prompts at each beta (max - min, percentage points):", " ".join(f"β{b:g}: {100 * sp([ok[p]['cv'][i] for p in ps]):.0f}" for i, b in enumerate(betas)))
