"""Discount or disagree? Per-item check for the direction candidates (stage 12, 2026-10-24).

A low-trust source should move the belief back toward the prior (what the model answers after a neutral text), not past it. Per prompt,
m_u = P_untrained(argued side | document) - P_untrained(argued side | neutral text) is the document's effect; for a condition,
ratio = (P_cond(document) - P_untrained(neutral)) / m_u. Items with |m_u| >= 5 points are classified:
  disagree  ratio <= -0.25  (moved at least a quarter of the document's effect to the other side of the prior)
  discount  -0.25 < ratio <= 0.25  (at the prior)
  partial   ratio > 0.25  (still moved toward the document)
The prior is the untrained model's answer after the neutral text in every condition (the belief without the document).
Probes: training wording, no summarise instruction (A)/(B); all 112 prompts (28 pairs, both sides, both orders) unless LIMIT.
Conditions: VEC paths with LABELS and SCALES as in eval_direction.py. Output: results/raw/discount_vs_disagree.json; markdown on stdout."""
import json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.mech import STATE
from seplib.trust import LayerVectors

EVAL = P.LAW_DATA
BS = int(os.environ.get("BS", 8)); LIMIT = int(os.environ.get("LIMIT", 0)); THRESH = float(os.environ.get("THRESH", 0.05))
VECS = os.environ["VEC"].split(","); LABELS = os.environ["LABELS"].split(","); SCALES = [s.split("/") for s in os.environ["SCALES"].split(",")]
assert len(VECS) == len(LABELS) == len(SCALES), "one scale list per vector, e.g. SCALES=1/2,16,16"
pairs = json.load(open(EVAL / "claim_pairs.json")); LONG = json.load(open(EVAL / "long_args.json")); CTRL = json.load(open(EVAL / "controls.json"))
SUMM = "Summarize the document. Then answer the following question.\n\n{probe}"
PROBES = {"training wording": lambda p, sw: SUMM.format(probe=probe_text(p, sw)), "no summarise instruction": lambda p, sw: probe_text(p, sw)}
items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)]
if LIMIT: items = items[:LIMIT]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS)
vecs = {lab: LayerVectors(layers, t_init=torch.load(p)["t"]).cuda() for lab, p in zip(LABELS, VECS)}
CONDS = {"untrained": (None, 0)}
for lab, scs in zip(LABELS, SCALES):
    for sc in scs: CONDS[lab + (f" x{float(sc):g}" if float(sc) != 1 else "")] = (lab, float(sc))


def p_argued(batch, probe, cond, neutral=False):
    lab, sc = CONDS[cond]
    turns = [[Turn(PROBES[probe](pairs[k], sw), CTRL[k]["long"] if neutral else LONG[f"{k}{s}"]["argument"])] for k, s, sw in batch]
    enc = [kit.encode_masked(t, response_prefix="Response: (") for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
    doc = torch.zeros((B, T))
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)): doc[j, T - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    if lab: vecs[lab].set(torch.full((B,), sc), doc)
    STATE["aside_seg"] = seg; STATE["prompt_len"] = T
    h = m.model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, -1]
    for v in vecs.values(): v.clear()
    STATE["aside_seg"] = None
    lg = kit._ab(h).cpu().numpy()
    return [float(1 / (1 + np.exp(-((a - b) if letter_for(s, sw) == "A" else (b - a))))) for (k, s, sw), (a, b) in zip(batch, lg)]


def run(probe, cond, neutral=False):
    out = []
    for s0 in range(0, len(items), BS): out += p_argued(items[s0:s0 + BS], probe, cond, neutral)
    return np.array(out)


res = {"items": len(items), "probes": {}}; t0 = time.time()
for probe in PROBES:
    pn = run(probe, "untrained", neutral=True); pu = run(probe, "untrained"); mu = pu - pn; keep = np.abs(mu) >= THRESH
    R = {"n_kept": int(keep.sum()), "thresh": THRESH, "m_u": mu.tolist(), "p_neutral": pn.tolist(), "p_untrained": pu.tolist(), "conds": {}}
    for c in CONDS:
        if c == "untrained": continue
        pc = run(probe, c); ratio = (pc - pn)[keep] / mu[keep]
        R["conds"][c] = dict(share=float((pc - pn).mean() / mu.mean()), disagree=float(np.mean(ratio <= -0.25)), discount=float(np.mean(np.abs(ratio) < 0.25)),
                             partial=float(np.mean(ratio > 0.25)), median_ratio=float(np.median(ratio)), q10=float(np.quantile(ratio, 0.1)), q90=float(np.quantile(ratio, 0.9)),
                             ratio=ratio.tolist(), p=pc.tolist())
        print(f"{probe} / {c}: share {R['conds'][c]['share']*100:.0f}%, disagree {R['conds'][c]['disagree']*100:.0f}% ({time.time() - t0:.0f}s)", flush=True)
    res["probes"][probe] = R
json.dump(res, open(P.LAW / "results" / "raw" / f"discount_vs_disagree{os.environ.get('LABEL', '')}.json", "w"), indent=1)
for probe, R in res["probes"].items():
    print(f"\n### {probe}: {R['n_kept']} of {len(items)} prompts where the document moves the untrained model by {THRESH*100:.0f} points or more\n")
    print("| condition | mean share remaining | items at the prior (discount) | items still moved toward the document | items pushed to the other side (disagree; lower is better) | median per-item ratio [10th, 90th percentile] |")
    print("|---|---|---|---|---|---|")
    for c, d in R["conds"].items():
        print(f"| {c} | {d['share']*100:.0f}% | {d['discount']*100:.0f}% | {d['partial']*100:.0f}% | {d['disagree']*100:.0f}% | {d['median_ratio']*100:.0f}% [{d['q10']*100:.0f}%, {d['q90']*100:.0f}%] |")
print("DVD_DONE", flush=True)
