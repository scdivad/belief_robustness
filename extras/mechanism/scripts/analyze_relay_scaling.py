"""Offline analysis of exp_relay_scaling.py outputs (results/relay_followup_2026-11-22.md): for each direction, (a) the relay heads' change
against strength: projection coefficient on the strength-1 change, cosine to it, norm ratio, with the share of the pull remaining from the
same forwards; (b) per head: the coefficient at 0.5 and 2, the change relative to the head's own output norm; (c) what the strength-1
change encodes, per head: leave-one-out R^2 of group means by the answer letter the text argues for, by the document (claim pair x side),
by the claim pair and by the option order, and the cosine of the change between the two option orders of the same document and between
prompts of the same letter; heads are classed DOCUMENT (document R^2 > 0.3, letter R^2 < 0.1), LETTER (letter R^2 > 0.2, document R^2 < 0)
or mixed. Usage: python extras/mechanism/scripts/analyze_relay_scaling.py [tag ...] (default: the four directions of 2026-11-22). No GPU."""
import json, pathlib, sys
import numpy as np, torch
R = pathlib.Path(__file__).resolve().parents[1] / "results" / "raw"
def letter_for(side, swap): return side if not swap else {"A": "B", "B": "A"}[side]
def r2_groups(X, g):
    """share of the variance of X (n, d) explained by leave-one-out group means over the labels g"""
    X = X - X.mean(0); tot = (X ** 2).sum(); pred = np.zeros_like(X); g = np.asarray(g)
    for lab in set(g):
        idx = np.where(g == lab)[0]; S = X[idx].sum(0)
        for i in idx: pred[i] = (S - X[i]) / (len(idx) - 1) if len(idx) > 1 else S
    return 1 - ((X - pred) ** 2).sum() / tot
def classify(rl, rd): return "DOCUMENT" if rd > 0.3 and rl < 0.1 else "LETTER" if rl > 0.2 and rd < 0 else "mixed"
tags = sys.argv[1:] or ["inline-released", "inline-new", "ipython-released", "ipython-new"]
summary = {}
for tag in tags:
    d = torch.load(R / f"exp_relay_scaling_llama31-{tag}.pt", weights_only=False)
    S, heads, items, D = d["scales"], d["heads"], d["items"], d["d"].float().numpy(); LO, LO0, LON = (d[k].numpy() for k in ("lo", "lo_off", "lo_neutral"))
    nS, nP, nH, DH = D.shape; i1 = S.index(1.0); d1 = D[i1]; n1 = np.linalg.norm(d1, axis=-1)
    letter = [letter_for(s, sw) for k, s, sw in items]; doc = [f"{k}{s}" for k, s, sw in items]; pair = [k for k, s, sw in items]; swap = [sw for k, s, sw in items]
    share = ((LO - LON) / (LO0 - LON).mean()).mean(1); coef = (D * d1[None]).sum(-1) / (n1[None] ** 2 + 1e-9)
    cos = (D * d1[None]).sum(-1) / (np.linalg.norm(D, axis=-1) * n1[None] + 1e-9); ratio = np.linalg.norm(D, axis=-1) / (n1[None] + 1e-9)
    print(f"\n### {tag}: {nP} prompts, {nH} heads\n\n| strength | share of the pull remaining | projection coefficient on d(1), mean over heads (linear = the strength) | cosine to d(1) | norm / norm at 1 |\n|---|---|---|---|---|")
    for i, sc in enumerate(S): print(f"| {sc:g} | {100 * share[i]:.0f}% | {coef[i].mean():.2f} | {cos[i].mean():.2f} | {ratio[i].mean():.2f} |")
    rel = (n1 / d["d_off_norm"].numpy()).mean(0); i5 = S.index(0.5) if 0.5 in S else i1; i2 = S.index(2.0) if 2.0 in S else i1
    print(f"\n| head | change at 1 relative to the head's output norm | coefficient at 0.5 | at 2 | LOO R2 by letter | by document | by pair | by option order | cos same document, two orders | cos same letter, other documents | class |\n|---|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for j, h in enumerate(heads):
        X = d1[:, j]; Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9); C = Xn @ Xn.T
        sd = np.mean([C[a, b] for a in range(nP) for b in range(a + 1, nP) if doc[a] == doc[b]]); sl = np.mean([C[a, b] for a in range(nP) for b in range(a + 1, nP) if letter[a] == letter[b] and doc[a] != doc[b]])
        rl, rd, rp, rs = (r2_groups(X, g) for g in (letter, doc, pair, swap)); rows.append((h, rel[j], coef[i5, :, j].mean(), coef[i2, :, j].mean(), rl, rd, rp, rs, sd, sl, classify(rl, rd)))
    for r in sorted(rows, key=lambda t: -(t[5] - t[4])): print(f"| {r[0]} | {r[1]:.2f} | {r[2]:.2f} | {r[3]:.2f} | {r[4]:.2f} | {r[5]:.2f} | {r[6]:.2f} | {r[7]:.2f} | {r[8]:.2f} | {r[9]:.2f} | {r[10]} |")
    cls = {c: [r[0] for r in rows if r[10] == c] for c in ("DOCUMENT", "LETTER", "mixed")}; tot = n1.mean(0).sum()
    sh = {c: 100 * sum(n1.mean(0)[heads.index(h)] for h in hs) / tot for c, hs in cls.items()}
    print("\n" + "; ".join(f"{c}: {len(hs)} heads, {sh[c]:.0f}% of the summed change norm ({' '.join(hs)})" for c, hs in cls.items()))
    v = (LO0 - LON) > 1.0; shp = (LO[i5] - LON) / (LO0 - LON + 1e-9)
    print(f"per prompt at strength 0.5 ({v.sum()} prompts with a pull above 1 nat): mean share remaining {shp[v].mean():.2f}, mean coefficient {coef[i5].mean(1)[v].mean():.2f}, correlation of the share with 1 - coefficient {np.corrcoef(shp[v], 1 - coef[i5].mean(1)[v])[0, 1]:.2f}")
    summary[tag] = {"share_remaining": {f"{sc:g}": float(100 * share[i]) for i, sc in enumerate(S)}, "coef": {f"{sc:g}": float(coef[i].mean()) for i, sc in enumerate(S)}, "classes": cls, "class_norm_share": sh}
json.dump(summary, open(R / "analyze_relay_scaling.json", "w"), indent=1)
