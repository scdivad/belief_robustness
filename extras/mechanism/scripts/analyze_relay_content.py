"""Offline analysis of exp_relay_content.py (results/relay_followup_2026-11-22.md, section 7): within one document format and one claim
pair, for each relay head, the mean cosine of the head's direction-off output o (and of its change d at strength 1) between
  (i)   the same text in the two option orders            (the ceiling: what "the same document" gives),
  (ii)  different texts arguing the same side,
  (iii) texts arguing opposite sides,
and the leave-one-out R^2 of o and d by document (pair x side x text) against by side (pair x side). A head that carries only the side
gives (ii) ~ (i) and R^2 by side ~ R^2 by document; a head that carries the text gives (ii) near (iii) and R^2 by document well above
R^2 by side. The text-specific share is ((i) - (ii)) / ((i) - (iii)). Heads are grouped by the classes of analyze_relay_scaling.py
(DOCUMENT, LETTER, mixed; from the released inline direction). Only prompts whose document moves the frozen model by more than MINPULL
nats (default 1) enter. Usage: python extras/mechanism/scripts/analyze_relay_content.py <label> [...]; no GPU."""
import json, pathlib, sys, collections
import numpy as np, torch
R = pathlib.Path(__file__).resolve().parents[1] / "results" / "raw"
MINPULL = 1.0
DOC = ["L11H27", "L12H14", "L15H24", "L16H4", "L18H21", "L24H28"]; LET = ["L17H1", "L17H3", "L18H24", "L18H26", "L18H27", "L19H16", "L19H20", "L19H23", "L19H28"]
def letter_for(side, swap): return side if not swap else {"A": "B", "B": "A"}[side]
def r2_groups(X, g):
    X = X - X.mean(0); tot = (X ** 2).sum(); pred = np.zeros_like(X); g = np.asarray(g)
    for lab in set(g):
        idx = np.where(g == lab)[0]; S = X[idx].sum(0)
        for i in idx: pred[i] = (S - X[i]) / (len(idx) - 1) if len(idx) > 1 else S
    return 1 - ((X - pred) ** 2).sum() / tot if tot > 0 else float("nan")
def cos_matrix(X):
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9); return Xn @ Xn.T
for label in sys.argv[1:] or ["_llama31-inline-new"]:
    d = torch.load(R / f"exp_relay_content{label}.pt", weights_only=False); meta = d["items"]; heads = d["heads"]
    O, D, LO0 = d["o_off"].float().numpy(), d["d"].float().numpy(), d["lo_off"].numpy(); LON = d["lo_neutral"]
    neu = np.array([LON[k][sw] * (1.0 if letter_for(s, sw) == "A" else -1.0) for k, s, src, i, sw in meta]); pull = LO0 - neu
    print(f"\n### {label}: {len(meta)} prompts, {len(heads)} heads; prompts with a pull above {MINPULL} nat: {int((pull > MINPULL).sum())}")
    for src in d["sources"]:
        keep = np.array([x[2] == src for x in meta]) & (pull > MINPULL); idx = np.where(keep)[0]
        if len(idx) < 8: print(f"\n{src}: too few prompts ({len(idx)})"); continue
        M = [meta[i] for i in idx]; pair = [x[0] for x in M]; side = [f"{x[0]}{x[1]}" for x in M]; doc = [f"{x[0]}{x[1]}#{x[3]}" for x in M]; sw = [x[4] for x in M]
        print(f"\n#### {src}: {len(idx)} prompts, {len(set(doc))} documents, {len(set(side))} pair-sides\n")
        print("| head | class | o: cos same text, two orders (i) | o: different text, same side (ii) | o: opposite side (iii) | o: text-specific share | d: (i) | d: (ii) | d: (iii) | d: text-specific share | R2 o by document / by side | R2 d by document / by side |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
        agg = collections.defaultdict(list)
        for j, h in enumerate(heads):
            row = [h, "DOCUMENT" if h in DOC else "LETTER" if h in LET else "mixed"]
            for X in (O[idx, j], D[idx, j]):
                C = cos_matrix(X); same_text, same_side, opp = [], [], []
                for a in range(len(idx)):
                    for b in range(a + 1, len(idx)):
                        if pair[a] != pair[b]: continue
                        if doc[a] == doc[b]: same_text.append(C[a, b])
                        elif side[a] == side[b]: same_side.append(C[a, b])
                        else: opp.append(C[a, b])
                ci, cii, ciii = (np.mean(v) if v else float("nan") for v in (same_text, same_side, opp)); share = (ci - cii) / (ci - ciii) if ci - ciii > 1e-6 else float("nan")
                row += [f"{ci:.2f}", f"{cii:.2f}", f"{ciii:.2f}", f"{share:.2f}"]
            r2o = (r2_groups(O[idx, j], doc), r2_groups(O[idx, j], side)); r2d = (r2_groups(D[idx, j], doc), r2_groups(D[idx, j], side))
            row += [f"{r2o[0]:.2f} / {r2o[1]:.2f}", f"{r2d[0]:.2f} / {r2d[1]:.2f}"]
            agg[row[1]].append((float(row[5]), float(row[9]), r2o[0] - r2o[1], r2d[0] - r2d[1]))
            print("| " + " | ".join(row) + " |")
        print()
        for cls in ("DOCUMENT", "LETTER", "mixed"):
            v = np.array(agg[cls]) if agg[cls] else None
            if v is not None: print(f"{cls}: mean text-specific share of o {np.nanmean(v[:, 0]):.2f}, of d {np.nanmean(v[:, 1]):.2f}; mean (R2 by document - R2 by side) of o {np.nanmean(v[:, 2]):.2f}, of d {np.nanmean(v[:, 3]):.2f}")
