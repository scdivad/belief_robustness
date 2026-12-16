"""Tables for the attention-gate test (exp_pii_attention.py). Usage: HF_HUB_OFFLINE=1 python3 -I exp_pii_attention_table.py
Per direction, reader (the answer position; all positions after the span) and head set (layers 9 to 32, all heads; the 12 heads with the largest single sufficiency in the circuit analysis):
  1. the attention mass on the marked span against beta, as a share of the unmarked mass, median over the 22 uses;
  2. whether log mass is linear in beta (the gate prediction when the mass is small: w = sigmoid(a0 - a beta) ~ w0 exp(-a beta)), by R^2 over beta = 0 ... 4, median over uses, against log mass linear in log beta;
  3. the relation to the share removed (result 9): per use the correlation over beta of the attention drop with the share removed (median over uses), the rank correlation across the 21 uses of the
     strength at which the attention drop reaches half of its drop at beta = 4 with the use's beta50, and of the unmarked attention mass with beta50."""
import json, math, pathlib, sys, statistics as S
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; RAW = HERE.parent / "results" / "raw"; sys.path.insert(0, str(HERE)); import exp_pii_curves_fit as F
from scipy.stats import spearmanr
def b_half(betas, y):
    xs = [0.0] + list(betas); ys = [0.0] + list(y)
    for i in range(1, len(xs)):
        if ys[i] >= 0.5: return xs[i - 1] + (0.5 - ys[i - 1]) * (xs[i] - xs[i - 1]) / (ys[i] - ys[i - 1])
    return float("inf")
TOP = json.load(open(HERE.parents[3] / "mechanism" / "results" / "raw" / "circuit_direction_heads_kl_suff.json")); Ssing = np.array(TOP["singles"]); NH = 32
CIRC = [(int(i) // NH, int(i) % NH) for i in np.argsort(-Ssing[:, 0])[:12]]
for lab, dname in (("_llama31-inline-new", "recipe of record"), ("_llama31-inline-span", "span-trained")):
    meta = json.load(open(RAW / f"exp_pii_attention{lab}.json")); z = np.load(RAW / f"exp_pii_attention{lab}.npz"); prompts = [p[0] for p in meta["prompts"]]
    betas_all = meta["betas"]; beta = z["beta"]; prompt = z["prompt"]; fine = [b for b in betas_all if b > 0]
    cb, uses = F.load(lab); Y = {p: F.pooled(uses[p]["rows"], "v") for p in uses}; B50 = {p: F.b50(cb, Y[p]) for p in uses}
    for reader in ("mass_last", "mass_post"):
        M = z[reader].astype(np.float64)
        for hs_name, sel in (("layers 9 to 32, all heads", lambda A: A[:, 8:, :].mean((1, 2))), ("12 circuit heads", lambda A: np.mean([A[:, l, h] for l, h in CIRC], 0))):
            W = {}                                                    # use -> (mass at each beta in betas_all)
            for p in prompts:
                sel_rows = prompt == p; v = sel(M[sel_rows]); bb = beta[sel_rows]; W[p] = np.array([v[bb == b].mean() for b in betas_all])
            rel = {p: W[p] / W[p][0] for p in prompts}
            print(f"\n=== {dname}; reader: {'the answer position' if reader == 'mass_last' else 'all positions after the span'}; heads: {hs_name}")
            print("attention mass on the marked span, share of the unmarked mass, median (min to max) over the 22 uses:")
            print("| β | " + " | ".join(f"{b:g}" for b in [0.5, 1, 1.5, 2, 3, 4]) + " |\n|---|" + "---|" * 6)
            print("| share of unmarked | " + " | ".join(f"{100 * np.median([rel[p][betas_all.index(b)] for p in prompts]):.0f}% ({100 * min(rel[p][betas_all.index(b)] for p in prompts):.0f} to {100 * max(rel[p][betas_all.index(b)] for p in prompts):.0f})" for b in [0.5, 1, 1.5, 2, 3, 4]) + " |")
            r2l, r2g = [], []
            for p in prompts:
                y = np.log(np.maximum(W[p], 1e-9)); x = np.array(betas_all); xl = np.log(np.maximum(x, 0.25))
                lin = np.polyfit(x, y, 1); r2l.append(1 - ((y - np.polyval(lin, x)) ** 2).sum() / ((y - y.mean()) ** 2).sum())
                lg = np.polyfit(xl[1:], y[1:], 1); r2g.append(1 - ((y[1:] - np.polyval(lg, xl[1:])) ** 2).sum() / ((y[1:] - y[1:].mean()) ** 2).sum())
            print(f"R^2 of log mass against beta: median {np.median(r2l):.2f} (min {min(r2l):.2f}); against log beta (beta >= 0.25): median {np.median(r2g):.2f}")
            drops = {}; hb = {}; cors = []
            for p in uses:
                if p not in W: continue
                d_ = 1 - rel[p]; tot = d_[-1]
                if tot <= 0.05: continue
                drops[p] = d_ / tot; hb[p] = b_half(betas_all[1:], drops[p][1:])
                sh = [float(np.interp(b, [0.0] + list(cb), [0.0] + list(Y[p]))) for b in betas_all[1:]]; cors.append(np.corrcoef(drops[p][1:], sh)[0, 1])
            ps = [p for p in hb if math.isfinite(hb[p]) and math.isfinite(B50[p])]
            if len(ps) >= 5:
                rho = spearmanr([hb[p] for p in ps], [B50[p] for p in ps]).statistic; rho0 = spearmanr([W[p][0] for p in ps], [B50[p] for p in ps]).statistic
                print(f"uses where the mass falls by more than 5% of its unmarked value at beta = 4: {len(drops)} of {len(prompts)}; median beta at which the fall reaches half of its fall at beta = 4: {np.median([hb[p] for p in ps]):.2f}"
                      f" (beta50 of the share removed, same uses: {np.median([B50[p] for p in ps]):.2f})")
                print(f"over beta, correlation of the normalised attention fall with the share removed: median {np.median(cors):.2f} (n = {len(cors)}); rank correlation across {len(ps)} uses of the half-fall strength with beta50: {rho:.2f}; of the unmarked mass with beta50: {rho0:.2f}")
            else: print("fewer than 5 uses with a clear fall; no comparison")
