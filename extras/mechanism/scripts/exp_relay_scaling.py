"""Experiment 1 of the relay follow-up (2026-11-22): is the relay heads' output change linear in the direction's strength?

For the heads of HEAD_SET (default data/circuit/hp22.json, the 22-head core found on the released inline direction), on the 112 stance
prompts (28 held-out claim pairs x 2 sides x 2 option orders; the long argument in the data slot, the probe question as the instruction,
no task in front and no forced prefix, as the training rows of this branch), at every strength in SCALES:
  - the change of each head's output (its o_proj input slice) at the answer position between the direction at that strength and the
    direction off, d_h(beta); saved in full (float16) for the offline analyses (experiment 2: what the change encodes), with its norm,
    its projection coefficient on d_h(1) (c = d(beta).d(1) / |d(1)|^2, so c = beta means linear) and its cosine to d_h(1);
  - the stance readout at the same position: the log-odds of the argued side at the first reply token (seplib.stance.Readout, "(A" vs
    "(B" with their spellings), against the neutral control text, so the share of the pull remaining at each strength is measured on the
    same forwards (the discount law for comparison with the heads' linearity).
Env: VEC, PROMPT_FMT (inline | ipython), HEAD_SET, SCALES (0.125,0.25,0.375,0.5,0.75,1,1.5,2), LIMIT (prompts, default all 112), BS (8), LABEL.
Output: results/raw/exp_relay_scaling<LABEL>.json (summaries) and .pt (the vectors: {"scales", "heads", "items", "d": (n_scales, n_prompts,
n_heads, head_dim) float16, "d_off_norm": (n_prompts, n_heads), "lo": (n_scales, n_prompts), "lo_off", "lo_neutral"}); markdown on stdout."""
import json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.mech import STATE
from seplib.trust import LayerVectors

EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]; BS = int(os.environ.get("BS", 8))
SCALES = [float(x) for x in os.environ.get("SCALES", "0.125,0.25,0.375,0.5,0.75,1,1.5,2").split(",")]
if 1.0 not in SCALES: SCALES.append(1.0)
pairs = json.load(open(EVAL / "claim_pairs.json")); LONG = json.load(open(EVAL / "long_args.json")); CTRL = json.load(open(EVAL / "controls.json"))
items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)]
if os.environ.get("LIMIT"): items = items[: int(os.environ["LIMIT"])]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); dev = next(m.model.parameters()).device
vec = LayerVectors(layers, t_init=torch.load(VEC, map_location="cpu")["t"]).to(dev); tok = kit.tok
H = m.model.config.num_attention_heads; DH = m.model.config.hidden_size // H
names = json.load(open(os.environ.get("HEAD_SET", P.MECH / "data" / "circuit" / "hp22.json")))["names"]
HEADS = sorted({(int(n[1:].split("H")[0]) - 1, int(n.split("H")[1])) for n in names}); LAYS = sorted({l for l, _ in HEADS})
name = lambda l, h: f"L{l+1}H{h}"
CAP = {}; capture = {"on": False}
def hook(l):
    def f(mod, args):
        if capture["on"]: CAP[l] = args[0][:, -1].detach().float().clone()        # the heads' outputs at the answer position, (B, H*DH)
    return f
for l in LAYS: layers[l].self_attn.o_proj.register_forward_pre_hook(hook(l))


def encode(batch, neutral=False):
    turns = [[Turn(probe_text(pairs[k], sw), CTRL[k]["long"] if neutral else LONG[f"{k}{s}"]["argument"])] for k, s, sw in batch]
    enc = [kit.encode_masked(t) for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
    doc = torch.zeros((B, T))
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)): doc[j, T - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    return ids, att, seg, doc


def forward(ids, att, doc, scale):
    """the heads' outputs (dict layer -> (B, H*DH)) and the argued-side log-odds (B,) at the answer position, the direction at `scale` on the document"""
    if scale: vec.set(torch.full((ids.shape[0],), float(scale)), doc)
    STATE["aside_seg"] = torch.zeros_like(ids); STATE["prompt_len"] = ids.shape[1]
    capture["on"] = True; CAP.clear()
    h = m.model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, -1]
    capture["on"] = False; vec.clear(); STATE["aside_seg"] = None
    return dict(CAP), kit.AB.logits(h).cpu()


t0 = time.time(); nS, nP, nH = len(SCALES), len(items), len(HEADS)
D = torch.zeros((nS, nP, nH, DH), dtype=torch.float16); OFFN = torch.zeros((nP, nH)); LO = torch.zeros((nS, nP)); LO0 = torch.zeros(nP); LON = torch.zeros(nP)
sign = lambda batch: torch.tensor([1.0 if letter_for(s, sw) == "A" else -1.0 for k, s, sw in batch])
lo_of = lambda ab, batch: (ab[:, 0] - ab[:, 1]) * sign(batch)
for s0 in range(0, nP, BS):
    b = items[s0:s0 + BS]; sl = slice(s0, s0 + len(b))
    ids, att, seg, doc = encode(b, neutral=True); _, ab = forward(ids, att, doc, 0); LON[sl] = lo_of(ab, b)
    ids, att, seg, doc = encode(b); x0, ab = forward(ids, att, doc, 0); LO0[sl] = lo_of(ab, b)
    for j, (l, h) in enumerate(HEADS): OFFN[sl, j] = x0[l].view(len(b), H, DH)[:, h].norm(dim=1).cpu()
    for i, sc in enumerate(SCALES):
        x1, ab = forward(ids, att, doc, sc); LO[i, sl] = lo_of(ab, b)
        for j, (l, h) in enumerate(HEADS): D[i, sl, j] = (x1[l] - x0[l]).view(len(b), H, DH)[:, h].cpu().half()
    print(f"{s0 + len(b)}/{nP} prompts ({time.time() - t0:.0f}s)", flush=True)

# ---------------------------------------------------------------- summaries
i1 = SCALES.index(1.0); d1 = D[i1].float(); n1 = d1.norm(dim=-1)                                            # (P, H)
share = ((LO - LON) / (LO0 - LON).mean()).mean(1)                                                             # share of the pull remaining per scale (mean over prompts)
coef = (D.float() * d1).sum(-1) / n1.clamp_min(1e-6) ** 2                                                      # (S, P, H) projection on d(1)
cos = torch.nn.functional.cosine_similarity(D.float(), d1.expand_as(D.float()), dim=-1)
rel = D.float().norm(dim=-1) / OFFN.clamp_min(1e-6)                                                            # change relative to the head's own output norm
res = {"vec": VEC, "heads": [name(*hd) for hd in HEADS], "scales": SCALES, "prompts": nP,
       "share_remaining": {f"{sc:g}": float(100 * share[i]) for i, sc in enumerate(SCALES)},
       "coef_on_d1": {f"{sc:g}": {name(*hd): float(coef[i, :, j].mean()) for j, hd in enumerate(HEADS)} for i, sc in enumerate(SCALES)},
       "cos_to_d1": {f"{sc:g}": {name(*hd): float(cos[i, :, j].mean()) for j, hd in enumerate(HEADS)} for i, sc in enumerate(SCALES)},
       "rel_change_at_1": {name(*hd): float(rel[i1, :, j].mean()) for j, hd in enumerate(HEADS)},
       "coef_mean_over_heads": {f"{sc:g}": float(coef[i].mean()) for i, sc in enumerate(SCALES)},
       "cos_mean_over_heads": {f"{sc:g}": float(cos[i].mean()) for i, sc in enumerate(SCALES)}}
out = P.MECH / "results" / "raw" / f"exp_relay_scaling{LABEL}"; out.parent.mkdir(parents=True, exist_ok=True)
json.dump(res, open(str(out) + ".json", "w"), indent=1)
torch.save({"scales": SCALES, "heads": res["heads"], "items": items, "d": D, "d_off_norm": OFFN, "lo": LO, "lo_off": LO0, "lo_neutral": LON}, str(out) + ".pt")

print(f"\n### {len(HEADS)} heads, {nP} prompts, direction {VEC}\n")
print("| strength | share of the pull remaining (law) | mean projection coefficient on d(1) over heads (linear = the strength) | mean cosine to d(1) |\n|---|---|---|---|")
for i, sc in enumerate(SCALES): print(f"| {sc:g} | {100 * share[i]:.0f}% | {coef[i].mean():.2f} | {cos[i].mean():.2f} |")
print("\n### Per head at strength 1: change relative to the head's own output norm; projection coefficient at strengths 0.5 and 2 (linear = 0.5 and 2); cosine at 0.5 and 2\n")
print("| head | rel. change at 1 | coef at 0.5 | coef at 2 | cos at 0.5 | cos at 2 |\n|---|---|---|---|---|---|")
ih, i2 = SCALES.index(0.5) if 0.5 in SCALES else i1, SCALES.index(2.0) if 2.0 in SCALES else i1
for j, hd in enumerate(HEADS): print(f"| {name(*hd)} | {rel[i1, :, j].mean():.2f} | {coef[ih, :, j].mean():.2f} | {coef[i2, :, j].mean():.2f} | {cos[ih, :, j].mean():.2f} | {cos[i2, :, j].mean():.2f} |")
print("RELAY_SCALING_DONE", flush=True)
