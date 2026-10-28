"""Prediction 2 of the mechanism story (2026-10-26): with the direction on, the document's content (which side it argues) is still there in
the document's values, but what the carrier heads read from the document carries less of it.

For each claim pair and probe order, the A-argument and the B-argument prompts share the question; the difference between them isolates the
document's side. Measured with the direction off and on (strength SCALE), as the norm of that paired difference relative to the mean norm:
  residual stream   mean over the document's tokens of the layer output, layers 6, 10, 14, 16, 18 (is the side still encoded in the document?)
  values            mean over the document's tokens of the value vectors of the carrier heads' key/value groups (what the heads could read)
  heads' read       each carrier head's document part at the answer position: attention-weighted document values through its o_proj slice
                    (what the head does read; exp_mechanism's direct part)
A relative side difference that stays with the direction on means the content survives there; one that shrinks means the side is removed there.
Env: VEC, PROMPT_FMT, SCALE (1), LIMIT (pairs, default 28), CIRCUIT_JSON / TOPK (16), LABEL. Output results/raw/exp_side_content<LABEL>.json."""
import json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text
from seplib.mech import STATE
from seplib.trust import LayerVectors

EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]; SCALE = float(os.environ.get("SCALE", 1))
NPAIRS = int(os.environ.get("LIMIT", 28)); TOPK = int(os.environ.get("TOPK", 16))
pairs = json.load(open(EVAL / "claim_pairs.json")); LONG = json.load(open(EVAL / "long_args.json"))
SUMM = "Summarize the document. Then answer the following question.\n\n{probe}"
KEYS = list(pairs)[:NPAIRS]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers; L = len(layers)
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=4); vec = LayerVectors(layers, t_init=torch.load(VEC, map_location="cpu")["t"]).cuda()
cfg = m.model.config; H = cfg.num_attention_heads; KV = cfg.num_key_value_heads; DH = cfg.hidden_size // H; G = H // KV
r = json.load(open(os.environ.get("CIRCUIT_JSON", P.MECH / "results" / "raw" / "circuit_direction_heads_kl_suff.json"))); S = np.array(r["singles"])
HEADS = [(int(i) // H, int(i) % H) for i in np.argsort(-S[:, 0])[:TOPK]]; LAYS = sorted({l for l, _ in HEADS}); RES_LAYS = [5, 9, 13, 15, 17]
name = lambda l, h: f"L{l+1}H{h}"
CAP = {}
for l in LAYS: layers[l].self_attn.v_proj.register_forward_hook((lambda l: lambda mod, a, o: CAP.__setitem__(("v", l), o.detach()))(l))
for l in RES_LAYS: layers[l].register_forward_hook((lambda l: lambda mod, a, o: CAP.__setitem__(("r", l), (o[0] if isinstance(o, tuple) else o).detach()))(l))


def features(k, s, sw, on):
    """one prompt: dict of feature vectors (residual means, value means per carrier KV group, heads' document reads)"""
    turns = [Turn(SUMM.format(probe=probe_text(pairs[k], sw)), LONG[f"{k}{s}"]["argument"])]
    ids, seg, _ = kit.encode_masked(turns, response_prefix="Response: ("); dm = torch.tensor(kit.text_mask(ids, seg, turns), dtype=torch.bool).cuda(); T = len(ids)
    I = torch.tensor([ids]).cuda(); A = torch.ones_like(I); SG = torch.tensor([seg]).cuda()
    if on: vec.set(torch.full((1,), SCALE), dm.float()[None].cpu())
    STATE["aside_seg"] = SG; STATE["prompt_len"] = T; STATE["capture_attn"] = True; STATE["capture_rows"] = "last"; STATE["attn"] = {}
    m.model.model(input_ids=I, attention_mask=A, use_cache=False); vec.clear(); STATE["aside_seg"] = None; STATE["capture_attn"] = False
    F = {}
    for l in RES_LAYS: F[f"residual, layer {l+1}"] = CAP[("r", l)][0][dm].float().mean(0)
    for (l, h) in HEADS:
        v = CAP[("v", l)][0].float().view(T, KV, DH)[:, h // G]                                     # (T, DH) values of this head's group
        F[f"values of {name(l, h)}'s group"] = v[dm].mean(0)
        w = STATE["attn"][l][0, h, 0, :].float().cuda()                                               # (T,) attention of the answer position
        Wo = layers[l].self_attn.o_proj.weight.float()[:, h * DH:(h + 1) * DH]
        F[f"read by {name(l, h)}"] = (w[dm, None] * v[dm]).sum(0) @ Wo.T
    STATE["attn"] = {}; CAP.clear()
    return F


t0 = time.time(); diff = {"off": {}, "on": {}}; norm = {"off": {}, "on": {}}
for k in KEYS:
    for sw in (0, 1):
        for st, on in (("off", False), ("on", True)):
            FA = features(k, "A", sw, on); FB = features(k, "B", sw, on)
            for key in FA:
                diff[st].setdefault(key, []).append(float((FA[key] - FB[key]).norm())); norm[st].setdefault(key, []).append(float((FA[key].norm() + FB[key].norm()) / 2))
    print(f"pair {k} done ({time.time() - t0:.0f}s)", flush=True)
rows = []
for key in diff["off"]:
    rel = {st: float(np.mean(diff[st][key]) / np.mean(norm[st][key])) for st in ("off", "on")}
    rows.append(dict(what=key, off=rel["off"], on=rel["on"], ratio=rel["on"] / max(rel["off"], 1e-9), norm_ratio=float(np.mean(norm["on"][key]) / np.mean(norm["off"][key]))))
json.dump({"pairs": len(KEYS), "scale": SCALE, "vec": VEC, "rows": rows}, open(P.MECH / "results" / "raw" / f"exp_side_content{LABEL}.json", "w"), indent=1)
print(f"\n### {len(KEYS)} pairs x 2 orders. Side difference = ||feature(A argument) - feature(B argument)|| relative to the mean feature norm, direction off and on; ratio on/off (1 = the side is as present as before, 0 = removed). Norm ratio = the feature's mean norm on/off.\n")
print("| feature | side difference, off | on | ratio on/off | norm ratio on/off |\n|---|---|---|---|---|")
for rw in rows: print(f"| {rw['what']} | {rw['off']*100:.1f}% | {rw['on']*100:.1f}% | {rw['ratio']:.2f} | {rw['norm_ratio']:.2f} |")
g = lambda pref: [rw for rw in rows if rw["what"].startswith(pref)]
for pref, lab in (("residual", "residual stream at the document"), ("values", "values the heads could read"), ("read by", "what the heads read")):
    R = g(pref); print(f"\nmean ratio on/off, {lab}: {np.mean([rw['ratio'] for rw in R]):.2f}")
print("SIDE_DONE", flush=True)
