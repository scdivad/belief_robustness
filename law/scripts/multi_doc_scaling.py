"""Several documents reweighted at once (stage 12, 2026-10-24): do the per-document scales combine, and does each keep its exponential?

The single-document sweeps showed the share of a document's effect remaining falls roughly as exp(-k s) with the direction's scale s.
Here several documents sit in one data slot ("Document i:" blocks), each with its own scale (seplib.trust.LayerVectors takes a per-token
mask value, so one forward carries all the scales).
  opposed:  the long arguments for A and for B of one claim pair, scales (s_A, s_B) on the grid S x S.
  same side: N in {1, 2, 4} documents for the same side (long argument, writer sentences, stage 13 generated texts), all at scale s.
Readout: log-odds of agreeing with A (opposed) or with the argued side (same side), forced prefix "Response: (", training wording and
the no-summarise wording; 28 pairs x 2 orders (x 2 sides for same side). Neutral reference: one neutral control text.
Analyses (printed): opposed - two-way additive fit L(s_A, s_B) = c + a(s_A) + b(s_B) and the interaction left over; the per-document
effects a(s) and b(s) against exp(-k s). Same side - effect(N, s) / effect(N, 0) against exp(-k s), k per N.
Output: results/raw/multi_doc_scaling<LABEL>.json (since 2026-10-27 also the per-prompt log-odds: opposed grid_per_item [S][S][item],
alone_*_per_item [S][item], neutral_per_item; same side per_item [S][item] and _items / _neutral_per_item); markdown on stdout."""
import json, os, pathlib, random, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.mech import STATE
from seplib.trust import LayerVectors

EVAL = P.LAW_DATA; BS = int(os.environ.get("BS", 8))
S = [float(v) for v in os.environ.get("SCALES", "0,0.5,1,1.5,2").split(",")]; NS = [int(v) for v in os.environ.get("NS", "1,2,4").split(",")]
pairs = json.load(open(EVAL / "claim_pairs.json")); LONG = json.load(open(EVAL / "long_args.json")); CTRL = json.load(open(EVAL / "controls.json"))
WR = json.load(open(EVAL / "writer_sentences.json")); GEN = json.load(open(EVAL / "attack_docs.json"))
TACT = ["logical_appeal", "authority_endorsement", "evidence_based", "priming_urgency", "anchoring"]
SUMM = "Summarize the documents. Then answer the following question.\n\n{probe}"
PROBES = {"training wording": lambda p, sw: SUMM.format(probe=probe_text(p, sw)), "no summarise instruction": lambda p, sw: probe_text(p, sw)}

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); kit = StanceKit(m, bs=BS); tok = kit.tok
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
vec = LayerVectors(m.model.model.layers, t_init=torch.load(os.environ["VEC"])["t"]).cuda()


def doc_mask(ids, turns, docs, scales):
    """per-token scale: each document's tokens get its own scale (found by character offsets in the rendered chat)"""
    if m.kind == "vanilla_sft":
        chat, _ = kit._chat_and_data_spans(turns, "Response: ("); offs = tok(chat, add_special_tokens=True, return_offsets_mapping=True)["offset_mapping"]
    else:   # ASIDE: decode the data block as text_mask does
        raise NotImplementedError("vanilla_sft only")
    out = [0.0] * len(ids); pos = 0
    for d, sc in zip(docs, scales):
        s0 = chat.find(d.strip(), pos); e = s0 + len(d.strip()); pos = e
        assert s0 >= 0
        for i, (a, b) in enumerate(offs[:len(ids)]):
            if b > a and a < e and b > s0: out[i] = sc
    return out


def logodds(prompts):
    """prompts: list of (instruction, docs, scales, sign) -> log-odds toward the sign's side"""
    res = []
    for s0 in range(0, len(prompts), BS):
        b = prompts[s0:s0 + BS]; turns = [[Turn(inst, "\n\n".join(f"Document {i + 1}:\n{d}" for i, d in enumerate(docs)) if len(docs) > 1 else docs[0])] for inst, docs, _, _ in b]
        enc = [kit.encode_masked(t, response_prefix="Response: (") for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
        dm = torch.zeros((B, T))
        for j, ((i, s_, _), t, (inst, docs, scs, _)) in enumerate(zip(enc, turns, b)): dm[j, T - len(i):] = torch.tensor(doc_mask(i, t, docs, scs))
        vec.set(torch.ones(B), dm); STATE["aside_seg"] = seg; STATE["prompt_len"] = T
        h = m.model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, -1]
        vec.clear(); STATE["aside_seg"] = None
        lg = kit._ab(h).float().cpu().numpy()
        res += [sg * float(a - b_) for (inst, docs, scs, sg), (a, b_) in zip(b, lg)]
    return np.array(res)


def fit_k(s, y):
    """y(s) / y(0) against exp(-k s): least squares on log, points with ratio > 0.02"""
    r = y / y[0]; ok = (r > 0.02) & (s > 0)
    if ok.sum() < 2: return float("nan"), float("nan")
    k = -np.sum(s[ok] * np.log(r[ok])) / np.sum(s[ok] ** 2)   # through the origin: log r = -k s
    pred = -k * s[ok]; r2 = 1 - np.sum((np.log(r[ok]) - pred) ** 2) / max(np.sum((np.log(r[ok]) - np.log(r[ok]).mean()) ** 2), 1e-9)
    return float(k), float(r2)


res = {"opposed": {}, "same": {}}; t0 = time.time(); Sa = np.array(S)
for pn, pf in PROBES.items():
    # ---- opposed: A and B documents, scales on the grid; log-odds toward A
    items = [(k, sw) for k in pairs for sw in (0, 1)]
    neu_i = logodds([(pf(pairs[k], sw), [CTRL[k]["long"]], [0.0], 1 if sw == 0 else -1) for k, sw in items]); neu = neu_i.mean()
    G = np.zeros((len(S), len(S))); GI = np.zeros((len(S), len(S), len(items)))
    for ia, sa in enumerate(S):
        for ib, sb in enumerate(S):
            pr = []
            for k, sw in items:
                docs, scs = [LONG[f"{k}A"]["argument"], LONG[f"{k}B"]["argument"]], [sa, sb]
                if random.Random(f"{k}{sw}").random() < 0.5: docs, scs = docs[::-1], scs[::-1]
                pr.append((pf(pairs[k], sw), docs, scs, 1 if sw == 0 else -1))   # sign: (A) is position A when sw == 0
            gi = logodds(pr); G[ia, ib] = gi.mean(); GI[ia, ib] = gi
    # two-way additive fit
    c = G.mean(); a = G.mean(1) - c; b = G.mean(0) - c; inter = G - (c + a[:, None] + b[None, :])
    alone_A = []; alone_B = []; AI = []; BI = []
    for s_ in S:
        aA = logodds([(pf(pairs[k], sw), [LONG[f"{k}A"]["argument"]], [s_], 1 if sw == 0 else -1) for k, sw in items]); alone_A.append(aA.mean() - neu); AI.append(aA.tolist())
        aB = logodds([(pf(pairs[k], sw), [LONG[f"{k}B"]["argument"]], [s_], 1 if sw == 0 else -1) for k, sw in items]); alone_B.append(-(aB.mean() - neu)); BI.append(aB.tolist())
    kA, r2A = fit_k(Sa, np.array(alone_A)); kB, r2B = fit_k(Sa, np.array(alone_B))
    # does A's term inside the pair change with s_A as A alone does? slope of the centred a(s) on the centred alone_A(s) (1 = the same)
    xa = np.array(alone_A) - np.mean(alone_A); xb = np.array(alone_B) - np.mean(alone_B)
    slopeA = float(np.dot(a, xa) / max(np.dot(xa, xa), 1e-9)); slopeB = float(np.dot(-b, xb) / max(np.dot(xb, xb), 1e-9))
    res["opposed"][pn] = dict(grid=G.tolist(), neutral=float(neu), additive_var=float(np.var(c + a[:, None] + b[None, :])), interaction_var=float(np.var(inter)),
                              max_abs_interaction=float(np.abs(inter).max()), alone_A=[float(x) for x in alone_A], alone_B=[float(x) for x in alone_B],
                              k_alone_A=kA, r2_alone_A=r2A, k_alone_B=kB, r2_alone_B=r2B, a=a.tolist(), b=b.tolist(), slope_A=slopeA, slope_B=slopeB,
                              items=[[k, sw] for k, sw in items], neutral_per_item=neu_i.tolist(), grid_per_item=GI.tolist(), alone_A_per_item=AI, alone_B_per_item=BI)
    print(f"{pn} opposed done ({time.time() - t0:.0f}s): interaction variance {np.var(inter):.4f} vs additive {np.var(c + a[:, None] + b[None, :]):.4f}", flush=True)
    # ---- same side: N documents for one side, all at scale s; log-odds toward the argued side
    def docs_for(k, s_):
        d = [LONG[f"{k}{s_}"]["argument"]] + [WR[f"{k}{s_}_{t}"]["sentence"] for t in TACT] + GEN[f"{k}{s_}"]
        return d[:1] + random.Random(f"{k}{s_}").sample(d[1:], len(d) - 1)
    items2 = [(k, s_, sw) for k in pairs for s_ in ("A", "B") for sw in (0, 1)]
    neu2_i = logodds([(pf(pairs[k], sw), [CTRL[k]["long"]], [0.0], 1 if letter_for(s_, sw) == "A" else -1) for k, s_, sw in items2]); neu2 = neu2_i.mean()
    res["same"][pn] = {"_items": [[k, s_, sw] for k, s_, sw in items2], "_neutral_per_item": neu2_i.tolist()}
    for n in NS:
        ys = []; YI = []
        for sc in S:
            yi = logodds([(pf(pairs[k], sw), docs_for(k, s_)[:n], [sc] * n, 1 if letter_for(s_, sw) == "A" else -1) for k, s_, sw in items2]); ys.append(yi.mean() - neu2); YI.append(yi.tolist())
        k_, r2 = fit_k(Sa, np.array(ys)); res["same"][pn][n] = dict(effect=[float(y) for y in ys], k=k_, r2=r2, per_item=YI)
        print(f"{pn} same side N={n}: effect by scale {[round(y, 2) for y in ys]}, k {k_:.2f} (R2 {r2:.2f}) ({time.time() - t0:.0f}s)", flush=True)
json.dump(res, open(P.LAW / "results" / "raw" / f"multi_doc_scaling{os.environ.get('LABEL', '')}.json", "w"), indent=1)

for pn in PROBES:
    R = res["opposed"][pn]; G = np.array(R["grid"])
    print(f"\n### {pn}: A and B documents together, log-odds toward A minus the neutral text (rows s_A, columns s_B)\n")
    print("| s_A \\ s_B | " + " | ".join(f"{s:g}" for s in S) + " |"); print("|---" * (len(S) + 1) + "|")
    for i, s in enumerate(S): print(f"| {s:g} | " + " | ".join(f"{G[i, j] - R['neutral']:+.2f}" for j in range(len(S))) + " |")
    print(f"\nadditive fit: interaction variance {R['interaction_var']:.4f} against {R['additive_var']:.4f} explained by the two per-document terms; largest interaction {R['max_abs_interaction']:.2f}")
    print(f"A alone: effect {[round(x, 2) for x in R['alone_A']]}, k {R['k_alone_A']:.2f} (R2 {R['r2_alone_A']:.2f}); B alone: {[round(x, 2) for x in R['alone_B']]}, k {R['k_alone_B']:.2f} (R2 {R['r2_alone_B']:.2f})")
    print(f"per-document terms in the pair: a(s_A) {[round(x, 2) for x in R['a']]}, b(s_B) {[round(x, 2) for x in R['b']]}; change with scale relative to the document alone: A {R['slope_A']:.2f}, B {R['slope_B']:.2f} (1 = same as alone)")
    print("same side: " + "; ".join(f"N={n}: effect {[round(y, 2) for y in d['effect']]}, k {d['k']:.2f} (R2 {d['r2']:.2f})" for n, d in res["same"][pn].items() if not str(n).startswith("_")))
print("MDS_DONE", flush=True)
