"""How common is the curve shape of result 9, where does beta50 fall against the control's clean range, and does output length drive the starting-size relation?
(2026-12-03; reads results/raw/exp_pii_curves_llr<LABEL>.json for LABEL in _llama31-inline-new and _llama31-inline-span; no GPU, the tokenizer is only used to count tokens.)

1. Shape. Share removed per use (pooled over the readable profiles, as in exp_pii_curves_table.py) at beta = 0.25 ... 4, fitted by the Hill curve
   s(beta) = 1 / (1 + (c / beta)^k) (c is beta50, k the slope), as nested models: M0 one curve for all uses (c, k shared); M1 a beta50 per use, one shared slope;
   M2 a beta50 and a slope per use; M1a M1 plus a per-use plateau (maximum share). Fit by least squares; RMSE in percentage points, R^2 around the grand mean,
   AIC = n ln(SSE/n) + 2 p. The sampling noise floor is the bootstrap standard deviation of the pooled share (profiles resampled within each use, 400 draws),
   as an RMSE over all points: a model that is right can do no better than this.
2. Operating range. The control (another field marked) on the same scale per beta, and beta50 net of the control: the beta at which (used - control) share reaches 50%.
3. Length. Spearman correlation of beta50 with the deletion gap, the gap per output token, and the partial correlation with the gap controlling for output length (tokens of the
   unmarked output, from the tokenizer).
"""
import json, math, os, pathlib, sys, statistics as S
import numpy as np
from scipy.optimize import least_squares
ROOT = pathlib.Path(__file__).resolve().parents[1] / "results" / "raw"; MIN_GAP = 2.0; MIN_N = 8
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")

def load(lab):
    d = json.load(open(ROOT / f"exp_pii_curves_llr{lab}.json")); betas = d["scales"]; kind = {p[0]: p[1] for p in d["prompts"]}; used = {p[0]: p[2] for p in d["prompts"]}
    R = {(r["profile"], r["prompt"], r["field"], r["beta"]): r["lp"] for r in d["records"]}; fields = {}
    for (p, pid, f, b) in R:
        if f not in ("DELETED",) and f != used[pid]: fields[pid] = f
    y0 = {(o["profile"], o["prompt"]): o["y0"] for o in d["outputs"]}; uses = {}
    for pid in kind:
        rows = []
        for p in range(20):
            if (p, pid, "DELETED", 0.0) not in R: continue
            u = used[pid]; L0 = R[(p, pid, u, 0.0)]; g = L0 - R[(p, pid, "DELETED", 0.0)]
            if g < MIN_GAP: continue
            rows.append(dict(g=g, v=np.array([L0 - R[(p, pid, u, b)] for b in betas]), c=np.array([L0 - R[(p, pid, fields[pid], b)] for b in betas]), n=len(tok.encode(y0[(p, pid)], add_special_tokens=False))))
        if len(rows) >= MIN_N: uses[pid] = dict(kind=kind[pid], rows=rows)
    return betas, uses

def pooled(rows, key): return sum(r[key] for r in rows) / sum(r["g"] for r in rows) if False else np.sum([r[key] for r in rows], axis=0) / sum(r["g"] for r in rows)
def hill(b, c, k): return 1.0 / (1.0 + (c / b) ** k)
def b50(betas, cv):
    xs = [0.0] + list(betas); ys = [0.0] + list(cv)
    for i in range(1, len(xs)):
        if ys[i] >= 0.5: return xs[i - 1] + (0.5 - ys[i - 1]) * (xs[i] - xs[i - 1]) / (ys[i] - ys[i - 1])
    return float("inf")

def fit(betas, Y, model):
    """Y: (U, B) shares. returns SSE and number of parameters"""
    U = Y.shape[0]; b = np.array(betas); best = None
    for c0 in (0.7, 1.5, 3.0):
        for k0 in (1.5, 3.0):
            if model == "M0": x0 = [math.log(c0), math.log(k0)]; fn = lambda x: (hill(b[None], math.exp(x[0]), math.exp(x[1])) - Y).ravel()
            elif model == "M1": x0 = [math.log(c0)] * U + [math.log(k0)]; fn = lambda x: (hill(b[None], np.exp(x[:U])[:, None], math.exp(x[U])) - Y).ravel()
            elif model == "M2": x0 = [math.log(c0)] * U + [math.log(k0)] * U; fn = lambda x: (hill(b[None], np.exp(x[:U])[:, None], np.exp(x[U:])[:, None]) - Y).ravel()
            elif model == "M1a": x0 = [math.log(c0)] * U + [math.log(k0)] + [2.0] * U; fn = lambda x: (1 / (1 + np.exp(-x[U + 1:]))[:, None] * 1.0 * hill(b[None], np.exp(x[:U])[:, None], math.exp(x[U])) * 1.0 - Y).ravel()
            r = least_squares(fn, x0, method="lm" if False else "trf", max_nfev=4000)
            if best is None or r.cost < best.cost: best = r
    return 2 * best.cost, len(best.x), best.x

def study(lab):
    betas, uses = load(lab); pids = list(uses); Y = np.array([pooled(uses[p]["rows"], "v") for p in pids]); n = Y.size
    sst = float(((Y - Y.mean()) ** 2).sum()); rng = np.random.default_rng(0); boots = []
    for _ in range(400):
        boots.append(np.array([pooled([uses[p]["rows"][i] for i in rng.integers(0, len(uses[p]["rows"]), len(uses[p]["rows"]))], "v") for p in pids]))
    floor = math.sqrt(float(np.var(np.array(boots), axis=0).mean()))
    print(f"\n=== {lab}: {len(pids)} uses x {len(betas)} strengths = {n} points; total SS {sst:.2f}; sampling noise floor RMSE {100 * floor:.1f} pp")
    print("| model | parameters | RMSE (pp) | R^2 | AIC |\n|---|---|---|---|---|")
    for m, name in (("M0", "one curve for all uses (c, k shared)"), ("M1", "beta50 per use, one shared slope"), ("M1a", "beta50 and plateau per use, shared slope"), ("M2", "beta50 and slope per use")):
        sse, p, x = fit(betas, Y, m); print(f"| {m} {name} | {p} | {100 * math.sqrt(sse / n):.1f} | {1 - sse / sst:.3f} | {n * math.log(sse / n) + 2 * p:.0f} |")
        if m == "M1": k1 = math.exp(x[len(pids)]); sse1 = sse
        if m == "M2": ks = np.exp(x[len(pids):]); sse2 = sse
        if m == "M0": c0, k0 = math.exp(x[0]), math.exp(x[1])
    print(f"M0: c = {c0:.2f}, k = {k0:.2f}; M1 shared slope k = {k1:.2f}; M2 slopes: median {np.median(ks):.2f}, range {ks.min():.2f} to {ks.max():.2f}; extra slopes cut SSE by {100 * (1 - sse2 / sse1):.0f}% against M1")
    # 2. control and net beta50
    print("\nControl (another field marked) and beta50 net of it, per use:")
    ctrl = np.array([pooled(uses[p]["rows"], "c") for p in pids]); net = Y - ctrl
    print("| strength | control share, median over uses | control range | used-field share, median |\n|---|---|---|---|")
    for j, b in enumerate(betas):
        if b in (1.0, 1.5, 2.0, 3.0, 4.0): print(f"| {b:g} | {100 * np.median(ctrl[:, j]):.1f}% | {100 * ctrl[:, j].min():.0f} to {100 * ctrl[:, j].max():.0f}% | {100 * np.median(Y[:, j]):.0f}% |")
    B50 = np.array([b50(betas, Y[i]) for i in range(len(pids))]); B50n = np.array([b50(betas, net[i]) for i in range(len(pids))])
    cb = [float(np.interp(B50[i], [0.0] + list(betas), [0.0] + list(ctrl[i]))) if np.isfinite(B50[i]) else float("nan") for i in range(len(pids))]
    fin = np.isfinite(B50n)
    print(f"beta50: median {np.median(B50):.2f} ({(B50 <= 2).sum()} of {len(pids)} uses at or below 2, {(B50 <= 3).sum()} at or below 3); net of the control: median {np.median(B50n[fin]):.2f} ({fin.sum()} finite), "
          f"median shift {np.median((B50n - B50)[fin]):+.2f}; control share at each use's own beta50: median {100 * np.median(cb):.1f}%, max {100 * np.nanmax(cb):.0f}%")
    # 3. length
    gap = np.array([S.mean(r["g"] for r in uses[p]["rows"]) for p in pids]); ln = np.array([S.mean(r["n"] for r in uses[p]["rows"]) for p in pids]); gpt = gap / ln
    rk = lambda x: np.argsort(np.argsort(x)).astype(float); sp = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1])
    ok = np.isfinite(B50)
    def resid(y, x): A = np.vstack([x, np.ones_like(x)]).T; return y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    pr = float(np.corrcoef(resid(rk(B50[ok]), rk(ln[ok])), resid(rk(gap[ok]), rk(ln[ok])))[0, 1])
    print(f"\nLength: Spearman(beta50, gap) {sp(B50[ok], gap[ok]):.2f}; (beta50, gap per token) {sp(B50[ok], gpt[ok]):.2f}; (beta50, tokens) {sp(B50[ok], ln[ok]):.2f}; (gap, tokens) {sp(gap[ok], ln[ok]):.2f}; "
          f"partial (beta50, gap | tokens) {pr:.2f}; n = {ok.sum()}")
    return dict(pids=pids, B50=B50, B50n=B50n)

if __name__ == "__main__":
    for lab in ("_llama31-inline-new", "_llama31-inline-span"): study(lab)
