"""Which curve family do the share-removed curves of result 9 follow? Each of the 21 uses is fitted separately with each family (no sharing between uses), on the
pooled share at beta = 0.25 ... 4 (the coarse grid). All curves pass through 0 at beta = 0. Families: Hill 1/(1+(c/b)^k) (a logistic in log beta); logistic in beta
(shifted to 0 at 0); Weibull 1-exp(-(b/c)^k) (accumulation of independent effects); capped power law min(1,(b/c)^k) (convex start, then a hard cap, no smooth saturation);
capped linear ramp min(1, b/c) (one parameter). The first four also with a free plateau a (a times the curve). RMSE in percentage points; AIC = n ln(SSE/n) + 2 p.
Usage: python3 -I exp_pii_curves_shape.py (needs the tokenizer cache only through exp_pii_curves_fit's import)."""
import math, sys, pathlib
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); import exp_pii_curves_fit as F
sig = lambda z: 1 / (1 + np.exp(-z))
def hill(b, c, k): return 1 / (1 + (c / b) ** k)
def logi(b, c, w): return (sig((b - c) / w) - sig(-c / w)) / (1 - sig(-c / w))
def weib(b, c, k): return 1 - np.exp(-(b / c) ** k)
def powcap(b, c, k): return np.minimum(1.0, (b / c) ** k)
def ramp(b, c): return np.minimum(1.0, b / c)
FAM = {"Hill (logistic in log β)": (hill, 2), "logistic in β": (logi, 2), "Weibull (accumulation)": (weib, 2), "capped power law": (powcap, 2), "capped linear ramp": (None, 1)}
def fit_one(b, y, fam, free_a):
    f, n = FAM[fam]; best = None
    starts = [(c0, k0) for c0 in (0.8, 1.6, 3.0) for k0 in (1.0, 2.5, 5.0)] if n == 2 else [(c0,) for c0 in (0.8, 1.6, 3.0)]
    for st in starts:
        x0 = [math.log(v) for v in st] + ([2.0] if free_a else [])
        def res(x):
            a = 1 / (1 + math.exp(-x[n])) * 1.1 if free_a else 1.0
            pars = np.exp(x[:n]); g = ramp(b, pars[0]) if fam == "capped linear ramp" else f(b, *pars)
            return a * g - y
        try: r = least_squares(res, x0, max_nfev=2000)
        except Exception: continue
        if best is None or r.cost < best: best = r.cost
    return 2 * best, n + (1 if free_a else 0)
for lab, name in (("_llama31-inline-new", "recipe of record"), ("_llama31-inline-span", "span-trained")):
    betas, uses = F.load(lab); b = np.array(betas); Y = np.array([F.pooled(uses[p]["rows"], "v") for p in uses]); n = Y.size
    print(f"\n=== {name}: {len(Y)} uses x {len(b)} strengths, one fit per use\n| family | plateau | parameters per use | RMSE (pp) | AIC |\n|---|---|---|---|---|")
    for fam in FAM:
        for free_a in (False, True):
            if fam == "capped linear ramp" and free_a: continue
            sse = 0; npar = 0
            for y in Y: s_, p_ = fit_one(b, y, fam, free_a); sse += s_; npar += p_
            print(f"| {fam} | {'free' if free_a else 'fixed at 100%'} | {npar // len(Y)} | {100 * math.sqrt(sse / n):.1f} | {n * math.log(sse / n) + 2 * npar:.0f} |")
