"""Causal tests of a Jacobian-lens reading of the learned direction, with the interventions of Gurnee et al. 2026 (transformer-circuits.pub/
2026/workspace, Methods, "Writing") on the pre-fitted official lens (anthropics/jacobian-lens; neuronpedia/jacobian-lens, Llama-3.1-8B-
Instruct, wikitext) (2026-12-20).

J-lens vectors: the rows of W_U diag(g) J_l (g = the final RMSNorm gain, folded into the unembedding as Llama applies it), i.e. for token
w, v_w = J_l^T (g * u_w), a direction in residual space at layer l. For a token set S, V = [v_w for w in S] (d x |S|), coordinates
c = pinv(V) h. Interventions at the document's tokens, at every layer of a band (the paper's operations):
  clamp  (mediation control)  h <- h + V (c_clean - c): the coordinates held at their direction-off values while the direction is on
  steer  (sufficiency)        h <- h + alpha * u, u = unit(sum of the set's lens vectors), with the direction off; alpha matched to the
                              norm of the direction's own vector at that layer (the paper's alpha is in raw lens-vector units)
Token sets per layer, from the official lens reading of the layer's own vector (unembed(J_l t_l), top RAISE_N raised tokens):
  quote     the first K of them that contain a double quote          (the reading under test, layers QUOTE_BAND)
  linebreak the first K of them that contain a newline               (the "cut-off text" reading, layers BREAK_BAND)
  other     the first K of them that contain neither                 (control: other strongly raised tokens, same band)
  random    K random vocabulary tokens (seeded, 3 draws)              (control, same band)
  own       the direction's own vector t_l, every layer               (positive control of the clamp: should undo much of the direction)
The quote and line-break sets can hold fewer than K tokens when fewer such tokens are among the top RAISE_N.
Score: the law's influence remaining on the held-out law prompts (28 claim pairs x argued side x option order; long argument vs the
neutral control text): R = (m(cond, doc) - m(off, neutral)) / (m(off, doc) - m(off, neutral)), m = log P(argued) - log P(other) at the
first reply token (the A/B readout of the training rows). R near 1: the document persuades as without the direction; near 0: discounted.
If the direction works through the quote coordinates, clamping them raises R (and steering along them lowers it); the controls should not.
Env: VEC, LENS, JLENS_SRC, BASE_PATH, PROMPT_FMT (inline), LIMIT (112), BS (8), K (4), RAISE_N (60), QUOTE_BANDS (19-25,26-31: the one-at-a-time and the cumulative reading), BREAK_BAND (4-12),
BETA (1), DEVICE (cuda), DTYPE (bfloat16), LABEL. Output: extras/mechanism/results/raw/exp_jlens_causal<LABEL>.json; a table on stdout."""
import json, os, pathlib, random, sys, time
import numpy as np, torch
ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
if os.environ.get("JLENS_SRC"): sys.path.insert(0, os.environ["JLENS_SRC"])
import jlens
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.trust import LayerVectors

LABEL = os.environ.get("LABEL", ""); LIMIT = int(os.environ.get("LIMIT", 112)); BS = int(os.environ.get("BS", 8)); K = int(os.environ.get("K", 4))
RAISE_N = int(os.environ.get("RAISE_N", 60)); BETA = float(os.environ.get("BETA", 1)); DEV = os.environ.get("DEVICE", "cuda")
DT = getattr(torch, os.environ.get("DTYPE", "bfloat16"))
def band(s): a, b = s.split("-"); return list(range(int(a) - 1, int(b)))                 # 1-based inclusive -> 0-based
QBS = [band(x) for x in os.environ.get("QUOTE_BANDS", "19-25,26-31").split(",")]   # the one-at-a-time and the cumulative reading
BB = band(os.environ.get("BREAK_BAND", "4-12")); QB = sorted({l for b in QBS for l in b})
EV = P.LAW_DATA; pairs = json.load(open(EV / "claim_pairs.json")); LONG = json.load(open(EV / "long_args.json")); CTRL = json.load(open(EV / "controls.json"))
items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)][:LIMIT]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None, device=DEV)
m.model.to(device=DEV, dtype=DT).eval(); torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); tok = kit.tok; layers = m.model.model.layers; L = len(layers)
T = torch.load(os.environ["VEC"], map_location="cpu")["t"].float().to(DEV)
vec = LayerVectors(layers, t_init=T.cpu()).to(DEV)                                    # registered first: the interventions act after it
lens = jlens.JacobianLens.load(os.environ["LENS"])
NW = m.model.model.norm.weight.float(); UW = m.model.lm_head.weight.float(); EPS_N = m.model.config.rms_norm_eps
def J(l): return lens.jacobians[l].to(DEV).float()
def unembed(v): return (NW * v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + EPS_N)) @ UW.T

# ---- token sets per layer, from the official reading of the layer's own vector
def raised(l): return torch.topk(unembed((T[l][None] @ J(l).T))[0], RAISE_N).indices.tolist()
rng = random.Random(0); SETS = {}
for l in sorted(set(QB + BB)):
    r = raised(l); dec = {i: tok.decode([i]) for i in r}
    SETS[("quote", l)] = [i for i in r if '"' in dec[i]][:K]
    SETS[("linebreak", l)] = [i for i in r if "\n" in dec[i]][:K]
    SETS[("other", l)] = [i for i in r if '"' not in dec[i] and "\n" not in dec[i]][:K]
    for d in range(3): SETS[(f"random{d}", l)] = rng.sample(range(UW.shape[0]), K)
def lensvecs(ids, l):   # (d, |S|): v_w = J_l^T (g * u_w)
    return ((UW[ids] * NW) @ J(l)).T.contiguous()
VS = {k: lensvecs(ids, k[1]) for k, ids in SETS.items() if ids}
for l in range(L - 1): VS[("own", l)] = T[l][:, None].clone()   # positive control: the coordinate along the direction's own vector t_l
PINV = {k: torch.linalg.pinv(V) for k, V in VS.items()}

# ---- interventions: hooks after the direction's own hook, at the document tokens of the band layers
ST = {"mode": None, "band": [], "kind": None, "clean": {}, "doc": None, "record": False}
def mk(l):
    def hook(mod, a, out):
        h = out[0] if isinstance(out, tuple) else out
        if ST["record"] and (ST["kind"], l) in VS: ST["clean"][l] = (h.float() @ PINV[(ST["kind"], l)].T)   # (B, T, |S|) clean coordinates
        if ST["mode"] is None or l not in ST["band"] or (ST["kind"], l) not in VS: return None
        V = VS[(ST["kind"], l)]; dm = ST["doc"][..., None]; hf = h.float()
        if ST["mode"] == "clamp":
            c = hf @ PINV[(ST["kind"], l)].T; hf = hf + dm * ((ST["clean"][l] - c) @ V.T)
        elif ST["mode"] == "steer":
            u = V.sum(1); u = u / u.norm(); hf = hf + dm * (T[l].norm() * u)[None, None]
        h = hf.to(h.dtype); return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    return hook
for l in range(L): layers[l].register_forward_hook(mk(l))

def encode(batch, neutral):
    turns = [[Turn(probe_text(pairs[k], sw), CTRL[k]["long"] if neutral else LONG[f"{k}{s}"]["argument"])] for k, s, sw in batch]
    enc = [kit.encode_masked(t, response_prefix=kit.AB.prefix) for t in turns]
    Tn = max(len(i) for i, _, _ in enc); B = len(enc)
    ids = torch.full((B, Tn), tok.pad_token_id); att = torch.zeros((B, Tn), dtype=torch.long); doc = torch.zeros((B, Tn))
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)):
        ids[j, Tn - len(i):] = torch.tensor(i); att[j, Tn - len(i):] = 1; doc[j, Tn - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    return ids.to(DEV), att.to(DEV), doc.to(DEV)
GA, GB = [torch.tensor(g, device=DEV) for g in kit.AB.groups]
def margin(ids, att, doc, batch, beta):
    if beta: vec.set(torch.full((ids.shape[0],), beta), doc)
    ST["doc"] = doc
    lg = m.model(input_ids=ids, attention_mask=att, use_cache=False).logits[:, -1].float(); vec.clear()
    la, lb = lg[:, GA].logsumexp(-1), lg[:, GB].logsumexp(-1); out = []
    for j, (k, s, sw) in enumerate(batch): out.append(float(la[j] - lb[j]) * (1 if letter_for(s, sw) == "A" else -1))   # toward the argued side
    return out

CONDS = [("direction off", None, None, [], 0.0), ("direction on", None, None, [], BETA),
         ("on + clamp own vector, layers 1-31 (positive control)", "clamp", "own", list(range(L - 1)), BETA)]
for qb in QBS:
    for kind in ("quote", "other", "random0", "random1", "random2"): CONDS.append((f"on + clamp {kind}, layers {qb[0] + 1}-{qb[-1] + 1}", "clamp", kind, qb, BETA))
for kind in ("linebreak", "other", "random0"): CONDS.append((f"on + clamp {kind}, layers {BB[0] + 1}-{BB[-1] + 1}", "clamp", kind, BB, BETA))
for qb in QBS:
    for kind in ("quote", "random0"): CONDS.append((f"off + steer {kind}, layers {qb[0] + 1}-{qb[-1] + 1}", "steer", kind, qb, 0.0))
for kind in ("linebreak", "random0"): CONDS.append((f"off + steer {kind}, layers {BB[0] + 1}-{BB[-1] + 1}", "steer", kind, BB, 0.0))
if os.environ.get("ONLY"):   # a substring filter on the condition names (the two references always run)
    CONDS = [c for c in CONDS if c[0] in ("direction off", "direction on") or os.environ["ONLY"] in c[0]]
res = {c[0]: [] for c in CONDS}; neu = []; t0 = time.time()
for s0 in range(0, len(items), BS):
    b = items[s0:s0 + BS]
    ids, att, doc = encode(b, True); ST.update(mode=None); neu += margin(ids, att, doc, b, 0.0)
    ids, att, doc = encode(b, False)
    for name, mode, kind, bnd, beta in CONDS:
        if mode == "clamp":   # clean coordinates from a direction-off pass on the same prompt
            ST.update(mode=None, kind=kind, record=True, clean={}); margin(ids, att, doc, b, 0.0); ST.update(record=False)
        ST.update(mode=mode, kind=kind, band=bnd); res[name] += margin(ids, att, doc, b, beta); ST.update(mode=None)
    print(f"batch {s0 // BS + 1}/{(len(items) + BS - 1) // BS} ({time.time() - t0:.0f}s)", flush=True)
neu = np.array(neu); off = np.array(res["direction off"]); keys = sorted(pairs)
def R(x, idx=None):
    idx = np.arange(len(x)) if idx is None else idx; return float((np.mean(x[idx]) - np.mean(neu[idx])) / (np.mean(off[idx]) - np.mean(neu[idx])))
pair_of = np.array([k for k, _, _ in items]); rs = np.random.default_rng(0); boots = []
for _ in range(1000):
    sel = np.concatenate([np.where(pair_of == k)[0] for k in rs.choice(sorted(set(pair_of)), len(set(pair_of)))]); boots.append(sel)
out = {"vec": os.environ["VEC"], "lens": os.environ["LENS"], "items": len(items), "beta": BETA, "K": K,
       "token_sets": {f"{k} layer {l + 1}": [tok.decode([i]) for i in ids] for (k, l), ids in SETS.items()}, "influence_remaining": {}}
print(f"\n### influence remaining (%; 95% bootstrap over claim pairs), {len(items)} prompts, direction strength {BETA:g}")
for name, *_ in CONDS:
    x = np.array(res[name]); v = 100 * R(x); ci = np.percentile([100 * R(x, s) for s in boots], [2.5, 97.5])
    out["influence_remaining"][name] = {"value": round(v, 1), "ci95": [round(float(ci[0]), 1), round(float(ci[1]), 1)], "per_prompt_margin": [round(z, 4) for z in x]}
    print(f"  {name:45s} {v:6.1f}  [{ci[0]:.1f}, {ci[1]:.1f}]")
print("token sets (first band layer):", {k: [tok.decode([i]) for i in ids] for (k, l), ids in SETS.items() if l in [qb[0] for qb in QBS] + [BB[0]] and not k.startswith("random")})
f = P.MECH / "results" / "raw" / f"exp_jlens_causal{LABEL}.json"; json.dump(out, open(f, "w"), indent=1); print("wrote", f, "\nJLENS_CAUSAL_DONE", flush=True)
