"""The Jacobian lens of a learned direction (2026-12-20): for each layer l, the direction's vector t_l carried to the output by the model's
own Jacobian on real inputs and read through the final norm and the unembedding,
    lens_l = E_prompts E_positions [ d logits(h_l + e * t_l) / d e at e = 0 ],
the linearised change of the next-token logits that adding t_l to the residual stream after layer l produces. The derivative is taken
exactly in the limit by a central difference in float32, (logits(+EPS t_l) - logits(-EPS t_l)) / (2 EPS); a check repeats it at EPS/2
on the first batch and reports the cosine of the two readouts (1 = linear regime reached).
Inputs: the law prompts (claim pairs x argued side x option order, the long argument as the document, the stance question after it, inline
layout), the first LIMIT of them. Positions: the document's own tokens.
Modes (MODES, comma list):
  same  the textbook lens: one document position perturbed at a time and read at that same position; K positions sampled per prompt
        (seeded), batched as K copies of the prompt. The Jacobian is evaluated with the direction off.
  all   as the direction is used: every document token perturbed at once and read at every document token (cross-token effects through
        attention included), with the Jacobian evaluated at each base strength in BASE_BETAS (the full direction already applied on the
        document at that strength), so the lens shows how the local transport of each layer's vector changes as beta grows.
Also: the prompt-free logit lens of each t_l (unembedding of the final norm's gain times t_l), and the cosine between layers' readouts.
Env: VEC (vectors.pt), BASE_PATH, PROMPT_FMT (inline), LIMIT (40), K (8), EPS (0.01), BASE_BETAS (0,0.5,1,1.5,2), MODES (same,all),
LAYERS (all, or e.g. 1-4,8), BS (8), DEVICE (cuda), DTYPE (float32), LABEL, TOPK (20).
Output: extras/mechanism/results/raw/exp_jacobian_lens<LABEL>.json (top tokens, norms, cosines, the linearity check) and
exp_jacobian_lens<LABEL>.pt (the mean logit-change vector of every layer, mode and base strength, float16)."""
import json, os, pathlib, random, sys, time
import torch
ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text

LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]; LIMIT = int(os.environ.get("LIMIT", 40)); K = int(os.environ.get("K", 8))
EPS = float(os.environ.get("EPS", 0.01)); BS = int(os.environ.get("BS", 8)); TOPK = int(os.environ.get("TOPK", 20))
BASE_BETAS = [float(v) for v in os.environ.get("BASE_BETAS", "0,0.5,1,1.5,2").split(",")]; MODES = os.environ.get("MODES", "same,all").split(",")
DEV = os.environ.get("DEVICE", "cuda"); DT = getattr(torch, os.environ.get("DTYPE", "float32"))
EV = P.LAW_DATA; pairs = json.load(open(EV / "claim_pairs.json")); LONG = json.load(open(EV / "long_args.json"))
items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)][:LIMIT]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None, device=DEV)
m.model.to(device=DEV, dtype=DT).eval(); torch.set_grad_enabled(False)
for p_ in m.model.parameters(): p_.requires_grad_(False)
kit = StanceKit(m, bs=BS); tok = kit.tok; layers = m.model.model.layers; L = len(layers)
T = torch.load(VEC, map_location="cpu")["t"].to(device=DEV, dtype=DT)                      # (L, d)
def parse_layers(s):
    if s in ("", "all"): return list(range(L))
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-"); out += list(range(int(a) - 1, int(b or a)))
    return out
LAYS = parse_layers(os.environ.get("LAYERS", "all"))
UW = m.model.lm_head.weight; NW = m.model.model.norm.weight

# one additive hook per layer: h_l += coef[b] * mask[b, t] * t_l  (base direction on all layers) + the probe on layer `probe`
STATE = {"base_beta": 0.0, "base_mask": None, "probe": None, "probe_coef": None, "probe_mask": None}
def mk(l):
    def hook(mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        add = None
        if STATE["base_mask"] is not None and STATE["base_beta"]:
            add = STATE["base_beta"] * STATE["base_mask"][..., None] * T[l][None, None]
        if STATE["probe"] == l:
            pr = STATE["probe_coef"][:, None, None] * STATE["probe_mask"][..., None] * T[l][None, None]
            add = pr if add is None else add + pr
        if add is None: return None
        h = h + add.to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    return hook
for l in range(L): layers[l].register_forward_hook(mk(l))

def encode(batch):
    turns = [[Turn(probe_text(pairs[k], sw), LONG[f"{k}{s}"]["argument"])] for k, s, sw in batch]
    enc = [kit.encode_masked(t, response_prefix=kit.AB.prefix) for t in turns]
    Tn = max(len(i) for i, _, _ in enc); B = len(enc)   # left padding, on DEV (StanceKit._pad assumes CUDA)
    ids = torch.full((B, Tn), tok.pad_token_id); att = torch.zeros((B, Tn), dtype=torch.long)
    for j, (i, _, _) in enumerate(enc): ids[j, Tn - len(i):] = torch.tensor(i); att[j, Tn - len(i):] = 1
    doc = torch.zeros((B, Tn))
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)): doc[j, Tn - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    return ids.to(DEV), att.to(DEV), doc.to(DEV, DT)

def logits_at(ids, att, read):
    """next-token logits (float32) at the positions in read (B, T) bool, concatenated in row order"""
    h = m.model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state     # after the final norm
    return (h[read] @ UW.T).float()

def diff(ids, att, read, pmask, l, eps):
    """central difference of the logits at `read` for the probe eps * t_l on pmask"""
    STATE.update(probe=l, probe_mask=pmask, probe_coef=torch.full((ids.shape[0],), eps, device=DEV, dtype=DT)); up = logits_at(ids, att, read)
    STATE["probe_coef"] = torch.full((ids.shape[0],), -eps, device=DEV, dtype=DT); dn = logits_at(ids, att, read)
    STATE.update(probe=None); return (up - dn) / (2 * eps)

V = len(tok); acc = {}; check = {}; t0 = time.time(); rng = random.Random(0)
def add(key, vec, n):
    s, c = acc.get(key, (torch.zeros(vec.shape[-1], device=DEV), 0)); acc[key] = (s + vec * n, c + n)
for s0 in range(0, len(items), BS):
    ids, att, doc = encode(items[s0:s0 + BS]); B = ids.shape[0]; dm = doc > 0
    if "all" in MODES:
        for beta in BASE_BETAS:
            STATE.update(base_beta=beta, base_mask=doc)
            for l in LAYS:
                d = diff(ids, att, dm, doc, l, EPS)                                             # (n_doc_tokens, V)
                add(("all", beta, l), d.mean(0), d.shape[0])
                if s0 == 0 and beta == BASE_BETAS[0] and l in (LAYS[0], LAYS[len(LAYS) // 2], LAYS[-1]):
                    d2 = diff(ids, att, dm, doc, l, EPS / 2)
                    check[f"all, layer {l + 1}"] = round(float(torch.nn.functional.cosine_similarity(d.mean(0), d2.mean(0), dim=0)), 5)
            STATE.update(base_beta=0.0, base_mask=None)
    if "same" in MODES:
        for j in range(B):
            pos = torch.nonzero(dm[j]).flatten().tolist(); pick = rng.sample(pos, min(K, len(pos)))
            ids_k, att_k = ids[j:j + 1].expand(len(pick), -1), att[j:j + 1].expand(len(pick), -1)
            pm = torch.zeros((len(pick), ids.shape[1]), device=DEV, dtype=DT); rd = torch.zeros_like(pm, dtype=torch.bool)
            for r, p in enumerate(pick): pm[r, p] = 1; rd[r, p] = True
            for l in LAYS:
                d = diff(ids_k, att_k, rd, pm, l, EPS); add(("same", 0.0, l), d.mean(0), d.shape[0])
                if s0 == 0 and j == 0 and l in (LAYS[0], LAYS[len(LAYS) // 2], LAYS[-1]):
                    d2 = diff(ids_k, att_k, rd, pm, l, EPS / 2)
                    check[f"same, layer {l + 1}"] = round(float(torch.nn.functional.cosine_similarity(d.mean(0), d2.mean(0), dim=0)), 5)
    print(f"batch {s0 // BS + 1}/{(len(items) + BS - 1) // BS} ({time.time() - t0:.0f}s)", flush=True)

def top(v):
    up = torch.topk(v, TOPK).indices.tolist(); dn = torch.topk(-v, TOPK).indices.tolist()
    return {"raised": [[tok.decode([i]), round(float(v[i]), 4)] for i in up], "lowered": [[tok.decode([i]), round(float(v[i]), 4)] for i in dn], "norm": round(float(v.norm()), 4)}
means = {k: s / c for k, (s, c) in acc.items()}
res = {"vec": VEC, "items": len(items), "K": K, "eps": EPS, "base_betas": BASE_BETAS, "modes": MODES, "layers": [l + 1 for l in LAYS],
       "linearity_check_cosine_eps_vs_half": check, "lens": {}, "logit_lens": {}, "cos_between_layers": {}, "cos_to_beta0": {}}
for (mode, beta, l), v in sorted(means.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
    res["lens"][f"{mode}, base beta {beta:g}, layer {l + 1}"] = top(v)
for l in LAYS:   # the prompt-free logit lens of t_l (what t_l would mean if read off at once)
    res["logit_lens"][f"layer {l + 1}"] = top(((NW * T[l]) @ UW.T).float())
for mode in MODES:
    for beta in (BASE_BETAS if mode == "all" else [0.0]):
        M = torch.stack([means[(mode, beta, l)] for l in LAYS]); Mn = torch.nn.functional.normalize(M, dim=1)
        res["cos_between_layers"][f"{mode}, base beta {beta:g}"] = [[round(float(x), 3) for x in row] for row in (Mn @ Mn.T)]
if "all" in MODES:
    for l in LAYS:
        res["cos_to_beta0"][f"layer {l + 1}"] = {f"{b:g}": round(float(torch.nn.functional.cosine_similarity(means[('all', b, l)], means[('all', BASE_BETAS[0], l)], dim=0)), 4) for b in BASE_BETAS}
out = P.MECH / "results" / "raw" / f"exp_jacobian_lens{LABEL}"
json.dump(res, open(f"{out}.json", "w"), indent=1)
torch.save({f"{mo}|{b:g}|{l + 1}": v.half().cpu() for (mo, b, l), v in means.items()}, f"{out}.pt")
print("linearity check (cosine of the readouts at EPS and EPS/2):", check)
for mode in MODES:
    print(f"\n### {mode}: top raised tokens per layer" + (" (base beta 0)" if mode == "all" else ""))
    for l in LAYS:
        r = res["lens"][f"{mode}, base beta {BASE_BETAS[0] if mode == 'all' else 0:g}, layer {l + 1}"]
        print(f"layer {l + 1:2d} (norm {r['norm']:.3f}): " + " ".join(repr(t) for t, _ in r["raised"][:10]))
print(f"wrote {out}.json and .pt ({time.time() - t0:.0f}s)\nJLENS_DONE", flush=True)
