"""What the direction makes the document's tokens disposed to say: a Jacobian-lens-style readout (2026-10-26).

The Jacobian lens (Gurnee et al. 2026) transports a residual-stream vector at any layer to the final-layer basis with the model's own
input-output Jacobian and decodes it with the unembedding. Here the transport is the model itself: the direction is applied on the
document's tokens (all layers, strength SCALE; or one block of layers at a time), and the change of the final-layer residual at the
document's own positions is decoded through the final RMSNorm (frozen scale of the direction-off run) and the unembedding. The tokens with
the largest mean logit change, up and down, are reported, together with the same readout at the answer position and at the instruction
tokens after the document (where the direction is not applied and the change arrives only through attention). A small-strength version
(strength EPS, change divided by EPS) gives the linearised readout the Jacobian lens would give.
Env: VEC, PROMPT_FMT, SCALE (1), EPS (0.1), LIMIT (40), BS (8), LABEL, PER_LAYER=1 (one condition per layer instead of the four blocks), DOC_ONLY=1 (the document tokens only). Output results/raw/exp_jlens_direction<LABEL>.json; markdown."""
import json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text
from seplib.mech import STATE
from seplib.trust import LayerVectors

EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]
SCALE = float(os.environ.get("SCALE", 1)); EPS = float(os.environ.get("EPS", 0.1)); BS = int(os.environ.get("BS", 8)); LIMIT = int(os.environ.get("LIMIT", 40))
pairs = json.load(open(EVAL / "claim_pairs.json")); LONG = json.load(open(EVAL / "long_args.json"))
SUMM = "Summarize the document. Then answer the following question.\n\n{probe}"
items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)][:LIMIT]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers; L = len(layers)
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); T_FULL = torch.load(VEC, map_location="cpu")["t"].float(); vec = LayerVectors(layers, t_init=T_FULL).cuda()
NORM = m.model.model.norm; UW = m.model.lm_head.weight.float(); eps_n = m.model.config.rms_norm_eps
PRE = {}
NORM.register_forward_pre_hook(lambda mod, args: PRE.__setitem__("x", args[0].detach().float()))


def encode(batch):
    turns = [[Turn(SUMM.format(probe=probe_text(pairs[k], sw)), LONG[f"{k}{s}"]["argument"])] for k, s, sw in batch]
    enc = [kit.encode_masked(t, response_prefix="Response: (") for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
    doc = torch.zeros((B, T))
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)): doc[j, T - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    return ids, att, seg, doc


def final_resid(ids, att, seg, doc, keep, scale):
    """final pre-norm residual (B, T, d) with the layer vectors in `keep` applied at `scale` on the document's tokens (keep None = off)"""
    if keep is not None and scale:
        mask = torch.zeros(L); mask[list(keep)] = 1; vec.t.data = (T_FULL * mask[:, None]).cuda(); vec.set(torch.full((ids.shape[0],), scale), doc)
    STATE["aside_seg"] = seg; STATE["prompt_len"] = ids.shape[1]
    m.model.model(input_ids=ids, attention_mask=att, use_cache=False); vec.clear(); STATE["aside_seg"] = None
    return PRE["x"].clone()


CONDS = {"all layers, strength %g" % SCALE: (set(range(L)), SCALE), "all layers, linearised (strength %g)" % EPS: (set(range(L)), EPS)}
if os.environ.get("PER_LAYER") == "1":   # (2026-12-20) one condition per layer (only that layer's vector applied), at each strength in SCALES
    SCALES = [float(v) for v in os.environ.get("SCALES", str(SCALE)).split(",")]
    CONDS = {}
    for sc_ in SCALES:
        CONDS[f"all layers, strength {sc_:g}"] = (set(range(L)), sc_)
        for l in range(L): CONDS[f"layer {l + 1} only, strength {sc_:g}"] = ({l}, sc_)
else:
    for b0 in range(0, 16, 4): CONDS[f"layers {b0+1}-{b0+4} only, strength {SCALE:g}"] = (set(range(b0, b0 + 4)), SCALE)
REGIONS = ["document tokens", "instruction tokens after the document", "answer position"]
if os.environ.get("DOC_ONLY") == "1": REGIONS = REGIONS[:1]   # (2026-12-20) read only the document's own tokens
acc = {c: {r: [] for r in REGIONS} for c in CONDS}; t0 = time.time()
for s0 in range(0, len(items), BS):
    b = items[s0:s0 + BS]; ids, att, seg, doc = encode(b); B, T = ids.shape; dm = doc.cuda().bool(); am = att.bool()
    x0 = final_resid(ids, att, seg, doc, None, 0); rms = torch.sqrt((x0 * x0).mean(-1, keepdim=True) + eps_n); sc = NORM.weight.float()[None, None] / rms   # frozen scale
    last_doc = [int(torch.nonzero(dm[j]).max()) for j in range(B)]
    after = torch.zeros_like(dm)
    for j in range(B): after[j, last_doc[j] + 1:T - 1] = True
    after = after & am
    ans = torch.zeros_like(dm); ans[:, -1] = True
    for c, (keep, scale) in CONDS.items():
        x1 = final_resid(ids, att, seg, doc, keep, scale); d = (x1 - x0) * sc
        if "linearised" in c: d = d * (SCALE / scale)
        for r, msk in zip(REGIONS, (dm, after, ans)):
            sel = d[msk]                                                                # (n_tokens, d_model)
            acc[c][r].append((sel @ UW.T).mean(0).cpu())                                # mean logit change over the region's tokens
    print(f"batch {s0 // BS + 1} done ({time.time() - t0:.0f}s)", flush=True)

res = {"items": len(items), "scale": SCALE, "eps": EPS, "vec": VEC, "conds": {}}
print(f"\n### {len(items)} prompts, training wording. Tokens whose logit the direction raises and lowers most at each region (mean logit change through the final RMSNorm, frozen scale).\n")
for c in CONDS:
    res["conds"][c] = {}
    print(f"**{c}**\n\n| region | raised | lowered |\n|---|---|---|")
    for r in REGIONS:
        v = torch.stack(acc[c][r]).mean(0); top = torch.topk(v, 12).indices.tolist(); bot = torch.topk(-v, 12).indices.tolist()
        res["conds"][c][r] = {"raised": [[kit.tok.decode([t]), round(float(v[t]), 3)] for t in top], "lowered": [[kit.tok.decode([t]), round(float(v[t]), 3)] for t in bot], "norm": float(v.norm())}
        print(f"| {r} | " + " ".join(f"{kit.tok.decode([t])!r}" for t in top[:10]) + " | " + " ".join(f"{kit.tok.decode([t])!r}" for t in bot[:10]) + " |")
    print()
if os.environ.get("PER_LAYER") == "1":   # per layer: cosine of the document-token readout at each strength with the readout at strength 1
    V = {c: torch.stack(acc[c]["document tokens"]).mean(0) for c in CONDS}; res["cos_to_strength1"] = {}
    for name in ["all layers"] + [f"layer {l + 1} only" for l in range(L)]:
        ref = V.get(f"{name}, strength 1")
        if ref is None: continue
        res["cos_to_strength1"][name] = {f"{s_:g}": round(float(torch.nn.functional.cosine_similarity(V[f'{name}, strength {s_:g}'], ref, dim=0)), 3) for s_ in SCALES}
json.dump(res,open(P.MECH / "results" / "raw" / f"exp_jlens_direction{LABEL}.json", "w"), indent=1)
print("JLENS_DONE", flush=True)
