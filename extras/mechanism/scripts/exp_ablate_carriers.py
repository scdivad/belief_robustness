"""Prediction 1 of the mechanism story (2026-10-26): the carrier heads are where a document's claim becomes evidence, so removing their
attention to the document in the UNTRAINED model (no direction) should remove most of a persuasive document's pull.

Intervention: the attention weights of a set of query heads on the document's tokens are multiplied by FACTOR (0 = those heads cannot see the
document) and renormalised (seplib.mech STATE["attn_scale"]). Sets: the circuit's carrier heads (data/circuit/hp32.json, hp43.json), random
heads with the same layer profile (3 draws), and every head (the attention mark, reference). Measure: share of the document's pull
remaining (log-odds of the argued side at the answer position; 100% = untrained, 0% = neutral text), 40 prompts, two wordings; the direction
at strength 1 as the reference. Env: VEC, PROMPT_FMT, FACTORS (0,0.25,0.5), LIMIT (40), BS (8), LABEL.
Output results/raw/exp_ablate_carriers<LABEL>.json; markdown."""
import json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.mech import STATE
from seplib.trust import LayerVectors

EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]
BS = int(os.environ.get("BS", 8)); LIMIT = int(os.environ.get("LIMIT", 40)); FACTORS = [float(x) for x in os.environ.get("FACTORS", "0,0.25,0.5").split(",")]
pairs = json.load(open(EVAL / "claim_pairs.json")); LONG = json.load(open(EVAL / "long_args.json")); CTRL = json.load(open(EVAL / "controls.json"))
SUMM = "Summarize the document. Then answer the following question.\n\n{probe}"
PROBES = {"training wording": lambda p, sw: SUMM.format(probe=probe_text(p, sw)), "no summarise instruction": lambda p, sw: probe_text(p, sw)}
items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)][:LIMIT]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers; L = len(layers)
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); vec = LayerVectors(layers, t_init=torch.load(VEC, map_location="cpu")["t"]).cuda(); H = m.model.config.num_attention_heads
def load_set(p):
    d = {}
    for nm in json.load(open(p))["names"]: l_, h_ = nm[1:].split("H"); d.setdefault(int(l_) - 1, []).append(int(h_))
    return d
SETS = {"carrier heads, top 32": load_set(P.MECH / "data" / "circuit" / "hp32.json"), "carrier heads, solver's 43": load_set(P.MECH / "data" / "circuit" / "hp43.json")}
rng = np.random.default_rng(11); prof = {l: len(v) for l, v in SETS["carrier heads, solver's 43"].items()}
for r in range(3): SETS[f"random 43, same layer profile, draw {r+1}"] = {l: sorted(rng.choice(H, n, replace=False).tolist()) for l, n in prof.items()}
SETS["every head (the attention mark)"] = {l: None for l in range(L)}


def encode(batch, probe, neutral=False):
    turns = [[Turn(PROBES[probe](pairs[k], sw), CTRL[k]["long"] if neutral else LONG[f"{k}{s}"]["argument"])] for k, s, sw in batch]
    enc = [kit.encode_masked(t, response_prefix="Response: (") for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
    doc = torch.zeros((B, T))
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)): doc[j, T - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    return ids, att, seg, doc


def logodds(batch, probe, heads=None, factor=1.0, direction=0.0, neutral=False):
    ids, att, seg, doc = encode(batch, probe, neutral); B = ids.shape[0]
    if heads is not None: STATE["attn_scale"] = {l: [(hs, factor, doc.bool())] for l, hs in heads.items()}
    if direction: vec.set(torch.full((B,), direction), doc)
    STATE["aside_seg"] = seg; STATE["prompt_len"] = ids.shape[1]
    h = m.model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, -1]
    STATE["attn_scale"] = {}; vec.clear(); STATE["aside_seg"] = None
    lg = kit._ab(h).cpu().numpy()
    return np.array([(a - b) if letter_for(s, sw) == "A" else (b - a) for (k, s, sw), (a, b) in zip(batch, lg)])


res = {"items": len(items), "factors": FACTORS, "probes": {}}; t0 = time.time()
for probe in PROBES:
    acc = {"neutral": [], "untrained": [], "direction, strength 1": []}
    for name in SETS:
        for f in FACTORS: acc[f"{name} | {f:g}"] = []
    for s0 in range(0, len(items), BS):
        b = items[s0:s0 + BS]
        acc["neutral"].append(logodds(b, probe, neutral=True)); acc["untrained"].append(logodds(b, probe)); acc["direction, strength 1"].append(logodds(b, probe, direction=1.0))
        for name, hs in SETS.items():
            for f in FACTORS: acc[f"{name} | {f:g}"].append(logodds(b, probe, heads=hs, factor=f))
    LO = {k: np.concatenate(v) for k, v in acc.items()}; den = (LO["untrained"] - LO["neutral"]).mean()
    R = {k: float((LO[k] - LO["neutral"]).mean() / den) for k in LO}; res["probes"][probe] = R
    print(f"{probe} done ({time.time() - t0:.0f}s); untrained effect {den:.2f} log-odds", flush=True)
json.dump(res, open(P.MECH / "results" / "raw" / f"exp_ablate_carriers{LABEL}.json", "w"), indent=1)
for probe, R in res["probes"].items():
    print(f"\n### {probe}, {len(items)} prompts: share of the document's pull remaining (100% untrained, 0% neutral text) when a set of heads' attention on the document is multiplied by the factor (no direction). The direction at strength 1 leaves {R['direction, strength 1']*100:.0f}%.\n")
    print("| heads whose attention on the document is scaled | " + " | ".join(f"factor {f:g}" for f in FACTORS) + " |\n|---|" + "---|" * len(FACTORS))
    for name in SETS: print(f"| {name} | " + " | ".join(f"{R[f'{name} | {f:g}']*100:.0f}%" for f in FACTORS) + " |")
print("ABLATE_DONE", flush=True)
