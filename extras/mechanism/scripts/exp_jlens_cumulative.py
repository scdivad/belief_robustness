"""The official Jacobian lens of what a learned direction actually does to the residual stream, layer by layer (2026-12-20).

For each layer l and strength beta, on the law prompts at the document's tokens:
    dh_l(beta) = h_l(direction on at beta, every layer) - h_l(direction off)       (the residual after block l)
    reading_l(beta) = mean over document tokens and prompts of  lm_head( final_norm( J_l @ dh_l ) )
dh_l holds layer l's own vector plus everything the vectors of layers 1..l-1 have become by layer l (the true cumulative change, not
one layer at a time). J_l is the official average Jacobian (anthropics/jacobian-lens, jlens.JacobianLens.transport) from the pre-fitted
lens for Llama-3.1-8B-Instruct (neuronpedia/jacobian-lens, wikitext), which carries dh_l to the output through an unsteered network,
i.e. it assumes the later layers add nothing. The last layer's residual is the final one (the lens covers layers 0-30): its reading is
the unembedding of dh itself (identity transport). Decoding as jlens.hf: lm_head(final_norm(v)). Unlike the lens of a fixed vector, the
reading depends on beta, because dh_l grows non-proportionally with beta.
Also stored per layer: the cosine of the reading with the lens of the layer's own vector t_l alone (one layer at a time), and across
strengths the cosine of each reading with the one at beta = 1.
Env: VEC, LENS (the .pt of the pre-fitted lens), JLENS_SRC (the reference repo, if jlens is not installed), BASE_PATH, PROMPT_FMT (inline),
BETAS (0.25,0.5,1,1.5,2), LIMIT (40), BS (8), TOK_CHUNK (512), DEVICE (cuda), DTYPE (bfloat16 forward; the lens in float32), LABEL, TOPK (20).
Output: extras/mechanism/results/raw/exp_jlens_cumulative<LABEL>.json and .pt (mean lens logits per beta and layer, float16)."""
import json, os, pathlib, sys, time
import torch
ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
if os.environ.get("JLENS_SRC"): sys.path.insert(0, os.environ["JLENS_SRC"])
import jlens   # the reference implementation: pip install git+https://github.com/anthropics/jacobian-lens
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text
from seplib.trust import LayerVectors

LABEL = os.environ.get("LABEL", ""); LIMIT = int(os.environ.get("LIMIT", 40)); BS = int(os.environ.get("BS", 8)); TOPK = int(os.environ.get("TOPK", 20))
BETAS = [float(v) for v in os.environ.get("BETAS", "0.25,0.5,1,1.5,2").split(",")]; CH = int(os.environ.get("TOK_CHUNK", 512))
DEV = os.environ.get("DEVICE", "cuda"); DT = getattr(torch, os.environ.get("DTYPE", "bfloat16"))
EV = P.LAW_DATA; pairs = json.load(open(EV / "claim_pairs.json")); LONG = json.load(open(EV / "long_args.json"))
items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)][:LIMIT]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None, device=DEV)
m.model.to(device=DEV, dtype=DT).eval(); torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); tok = kit.tok; layers = m.model.model.layers; L = len(layers)
T = torch.load(os.environ["VEC"], map_location="cpu")["t"].float()
vec = LayerVectors(layers, t_init=T).to(DEV)                                          # registered first: the capture below sees its addition
lens = jlens.JacobianLens.load(os.environ["LENS"]); print(lens, flush=True)
NW = m.model.model.norm.weight.float(); UW = m.model.lm_head.weight.float(); EPS_N = m.model.config.rms_norm_eps
def unembed(v):   # jlens.hf: lm_head(final_norm(v)), float32; v (n, d)
    return (NW * v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + EPS_N)) @ UW.T
def transport(v, l):
    return lens.transport(v, l) if l in lens.source_layers else v                     # the last layer's residual is the final one
CAP = {}
for l in range(L): layers[l].register_forward_hook(lambda mod, a, out, l=l: CAP.__setitem__(l, (out[0] if isinstance(out, tuple) else out).detach()))

def encode(batch):
    turns = [[Turn(probe_text(pairs[k], sw), LONG[f"{k}{s}"]["argument"])] for k, s, sw in batch]
    enc = [kit.encode_masked(t, response_prefix=kit.AB.prefix) for t in turns]
    Tn = max(len(i) for i, _, _ in enc); B = len(enc)
    ids = torch.full((B, Tn), tok.pad_token_id); att = torch.zeros((B, Tn), dtype=torch.long); doc = torch.zeros((B, Tn))
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)):
        ids[j, Tn - len(i):] = torch.tensor(i); att[j, Tn - len(i):] = 1; doc[j, Tn - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    return ids.to(DEV), att.to(DEV), doc.to(DEV)

def resid(ids, att, doc, beta):
    if beta: vec.set(torch.full((ids.shape[0],), beta), doc)
    m.model.model(input_ids=ids, attention_mask=att, use_cache=False); vec.clear()
    dm = doc > 0; return {l: CAP[l][dm].float() for l in range(L)}                    # (n_doc_tokens, d) per layer

acc = {}; t0 = time.time()
for s0 in range(0, len(items), BS):
    ids, att, doc = encode(items[s0:s0 + BS]); H0 = resid(ids, att, doc, 0.0)
    for beta in BETAS:
        H1 = resid(ids, att, doc, beta)
        for l in range(L):
            d = H1[l] - H0[l]; s = torch.zeros(UW.shape[0], device=DEV)
            for c0 in range(0, d.shape[0], CH): s += unembed(transport(d[c0:c0 + CH], l)).sum(0)
            S, n = acc.get((beta, l), (0, 0)); acc[(beta, l)] = (S + s, n + d.shape[0])
        del H1
    print(f"batch {s0 // BS + 1}/{(len(items) + BS - 1) // BS} ({time.time() - t0:.0f}s)", flush=True)

mean = {k: S / n for k, (S, n) in acc.items()}
own = {l: unembed(transport(T[l][None].to(DEV), l))[0] for l in range(L) if T[l].norm() > 0}   # the lens of t_l alone
cos = lambda a, b: round(float(torch.nn.functional.cosine_similarity(a, b, dim=0)), 4)
def top(v):
    up = torch.topk(v, TOPK).indices.tolist(); dn = torch.topk(-v, TOPK).indices.tolist()
    return {"raised": [[tok.decode([i]), round(float(v[i]), 3)] for i in up], "lowered": [[tok.decode([i]), round(float(v[i]), 3)] for i in dn]}
res = {"vec": os.environ["VEC"], "lens": os.environ["LENS"], "items": len(items), "betas": BETAS, "reading": {}, "cos_to_own_vector": {}, "cos_to_beta1": {}}
for (beta, l), v in sorted(mean.items()): res["reading"][f"beta {beta:g}, layer {l + 1}"] = top(v)
for l in range(L):
    if l in own: res["cos_to_own_vector"][f"layer {l + 1}"] = {f"{b:g}": cos(mean[(b, l)], own[l]) for b in BETAS}
    if 1.0 in BETAS: res["cos_to_beta1"][f"layer {l + 1}"] = {f"{b:g}": cos(mean[(b, l)], mean[(1.0, l)]) for b in BETAS}
out = P.MECH / "results" / "raw" / f"exp_jlens_cumulative{LABEL}"
json.dump(res, open(f"{out}.json", "w"), indent=1); torch.save({f"{b:g}|{l + 1}": v.half().cpu() for (b, l), v in mean.items()}, f"{out}.pt")
b0 = 1.0 if 1.0 in BETAS else BETAS[0]
print(f"\n### cumulative change at the document tokens, beta {b0:g}: top raised tokens per layer | cos with the lens of the layer's own vector")
for l in range(L):
    print(f"layer {l + 1:2d}: " + " ".join(repr(t) for t, _ in res["reading"][f"beta {b0:g}, layer {l + 1}"]["raised"][:10])
          + (f"  | cos {res['cos_to_own_vector'][f'layer {l + 1}'][f'{b0:g}']}" if l in own else ""))
print(f"wrote {out}.json and .pt ({time.time() - t0:.0f}s)\nJLENS_CUM_DONE", flush=True)
