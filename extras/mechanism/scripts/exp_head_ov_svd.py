"""SVD of the carrier heads' OV circuits, and which singular directions carry the direction's change (2026-10-27).

For each head (default data/circuit/hp22.json) the OV matrix W_O[:, head] W_V[group] (4096 x 4096, rank 128) is decomposed; its right
singular vectors are the directions of the attended positions' residual stream that the head moves ("the V directions"), its left singular
vectors the directions it writes. Following Millidge and Black (2022), each side is read through the vocabulary: the output side through
the final RMSNorm weight and the unembedding (tokens the direction raises), the input side through the token embeddings (tokens whose
embedding points along it). The direction's change of what the head reads at the answer position, D = sum_t (w1_t h1_t - w0_t h0_t) over all
positions t with attention w and the layer's input residual h (direction on minus off), is projected on the right singular vectors:
c_i = s_i (v_i . D) is its output along u_i. The top singular directions by |c_i| (mean over prompts) are the ones that carry the change;
for those, top-activating examples on a generic corpus (pile-10k, local cache): the tokens whose layer-input residual projects most on
+v_i and on -v_i, with context, and the same on the stance documents (direction off).
Env: VEC, PROMPT_FMT (inline), SCALE (1), HEAD_SET, N_DOCS (600), MAX_TOK (256), NDIR (3 directions per head), LIMIT (40), BS (8), LABEL.
Output results/raw/exp_head_ov_svd<LABEL>.json; markdown."""
import json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.mech import STATE
from seplib.trust import LayerVectors
from corpus_util import pile_texts, window

EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]; SCALE = float(os.environ.get("SCALE", 1))
N_DOCS = int(os.environ.get("N_DOCS", 600)); MAX_TOK = int(os.environ.get("MAX_TOK", 256)); NDIR = int(os.environ.get("NDIR", 3))
BS = int(os.environ.get("BS", 8)); LIMIT = int(os.environ.get("LIMIT", 40))
pairs = json.load(open(EVAL / "claim_pairs.json")); LONG = json.load(open(EVAL / "long_args.json"))
SUMM = "Summarize the document. Then answer the following question.\n\n{probe}"
items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)][:LIMIT]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers; L = len(layers)
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); tok = kit.tok; vec = LayerVectors(layers, t_init=torch.load(VEC, map_location="cpu")["t"]).cuda()
cfg = m.model.config; H = cfg.num_attention_heads; KV = cfg.num_key_value_heads; DH = cfg.hidden_size // H; G = H // KV
NORM = m.model.model.norm; UW = m.model.lm_head.weight.float(); EMB = m.model.model.embed_tokens.weight.float()
names = json.load(open(os.environ.get("HEAD_SET", P.MECH / "data" / "circuit" / "hp22.json")))["names"]
HEADS = sorted({(int(n[1:].split("H")[0]) - 1, int(n.split("H")[1])) for n in names}); LAYS = sorted({l for l, _ in HEADS}); name = lambda l, h: f"L{l+1}H{h}"
# the layer's input residual = the previous layer's output (layer 0's input = the embeddings)
CAP = {}
for l in LAYS:
    if l == 0: m.model.model.embed_tokens.register_forward_hook(lambda mod, a, o: CAP.__setitem__(-1, o.detach()))
    else: layers[l - 1].register_forward_hook((lambda l: lambda mod, a, o: CAP.__setitem__(l - 1, (o[0] if isinstance(o, tuple) else o).detach()))(l))
# the attention layer applies RMSNorm to its input before q/k/v: the V directions live in the normed residual; the norm weight is folded in
def normed(h, l): x = h.float(); return x / torch.sqrt((x * x).mean(-1, keepdim=True) + cfg.rms_norm_eps) * layers[l].input_layernorm.weight.float()
# transport (as in exp_top_heads.py): add a vector to the residual at a layer's output at the answer position, direction off, read the final layer
PRE = {}; NORM.register_forward_pre_hook(lambda mod, a: PRE.__setitem__("x", a[0][:, -1].detach().float()))
DELTA = {}
def dhook(l):
    def f(mod, args, out):
        if DELTA.get("layer") != l: return None
        h = out[0] if isinstance(out, tuple) else out; h = h.clone(); h[:, -1] = h[:, -1] + DELTA["d"].to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    return f
for l in range(L): layers[l].register_forward_hook(dhook(l))
def final_resid(ids, att, seg, l=None, d=None):
    if l is not None: DELTA.update(layer=l, d=d)
    STATE["aside_seg"] = seg; STATE["prompt_len"] = ids.shape[1]; m.model.model(input_ids=ids, attention_mask=att, use_cache=False); DELTA.clear(); STATE["aside_seg"] = None; CAP.clear()
    return PRE["x"].clone()

SVD = {}
for (l, h) in HEADS:
    Wv = layers[l].self_attn.v_proj.weight.float()[(h // G) * DH:(h // G + 1) * DH]; Wo = layers[l].self_attn.o_proj.weight.float()[:, h * DH:(h + 1) * DH]
    U, S, Vh = torch.linalg.svd(Wo @ Wv, full_matrices=False); SVD[(l, h)] = (U[:, :DH], S[:DH], Vh[:DH])


def encode(batch):
    turns = [[Turn(SUMM.format(probe=probe_text(pairs[k], sw)), LONG[f"{k}{s}"]["argument"])] for k, s, sw in batch]
    enc = [kit.encode_masked(t, response_prefix="Response: (") for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
    doc = torch.zeros((B, T))
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)): doc[j, T - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    return ids, att, seg, doc
def run(ids, att, seg, doc, on):
    if on: vec.set(torch.full((ids.shape[0],), SCALE), doc)
    STATE["aside_seg"] = seg; STATE["prompt_len"] = ids.shape[1]; STATE["capture_attn"] = True; STATE["capture_rows"] = "last"; STATE["attn"] = {}
    m.model.model(input_ids=ids, attention_mask=att, use_cache=False); vec.clear(); STATE["aside_seg"] = None; STATE["capture_attn"] = False
    W = {l: STATE["attn"][l][:, :, 0, :].float().cuda() for l in LAYS}; Hin = {l: normed(CAP[l - 1], l) for l in LAYS}; STATE["attn"] = {}; CAP.clear()
    return W, Hin

COEF = {hd: [] for hd in HEADS}; DOCPROJ = {hd: [] for hd in HEADS}; ARG = []; t0 = time.time()
for s0 in range(0, len(items), BS):
    b = items[s0:s0 + BS]; ids, att, seg, doc = encode(b); dm = doc.cuda().bool(); ARG += [letter_for(s, sw) for k, s, sw in b]
    W0, H0 = run(ids, att, seg, doc, False); W1, H1 = run(ids, att, seg, doc, True)
    for (l, h) in HEADS:
        D = torch.einsum("bt,btd->bd", W1[l][:, h], H1[l]) - torch.einsum("bt,btd->bd", W0[l][:, h], H0[l])    # (B, 4096) change of what the head reads
        U, S, Vh = SVD[(l, h)]; COEF[(l, h)].append((S[None] * (D @ Vh.T)).cpu())                                 # (B, 128) output along each u_i
        DOCPROJ[(l, h)].append(torch.stack([(H0[l][j][dm[j]] @ Vh.T).abs().mean(0) for j in range(len(b))]).cpu())  # mean |projection| of document tokens on v_i, off
print(f"stance prompts done ({time.time() - t0:.0f}s)", flush=True)

PICK = {}; rows = {}; ARG = np.array(ARG); GRP = {let: torch.tensor(ARG == let) for let in ("A", "B")}
def within(c):   # sign consistency within prompts of the same argued letter (mean of the two groups)
    return float(np.mean([(torch.sign(c[g]) == torch.sign(c[g].mean())).float().mean() for g in GRP.values()]))
for hd in HEADS:
    C = torch.cat(COEF[hd]); rms = C.pow(2).mean(0).sqrt(); share = rms.pow(2) / rms.pow(2).sum(); order = torch.argsort(-rms)
    PICK[hd] = order[:NDIR].tolist(); rows[hd] = dict(share_top1=float(share[order[0]]), share_top3=float(share[order[:3]].sum()), share_top8=float(share[order[:8]].sum()),
                                                      sign=[float(torch.sign(C[:, i].mean())) for i in PICK[hd]], consistency=[float((torch.sign(C[:, i]) == torch.sign(C[:, i].mean())).float().mean()) for i in PICK[hd]],
                                                      consistency_within_letter=[within(C[:, i]) for i in PICK[hd]], mean_coef_by_letter=[{let: float(C[GRP[let], i].mean()) for let in GRP} for i in PICK[hd]],
                                                      rank=[int(i) for i in PICK[hd]], singular=[float(SVD[hd][1][i]) for i in PICK[hd]])

# transported readout of the picked directions: the head's output along u_i with the letter group's mean coefficient, added at the layer's output
# at the answer position in the direction-off run; change of the argued-side log-odds and the tokens raised, per letter group
TRANS = {hd: [{"effect": [], "tok": {"A": [], "B": []}} for _ in PICK[hd]] for hd in HEADS}
for s0 in range(0, len(items), BS):
    b = items[s0:s0 + BS]; ids, att, seg, doc = encode(b); x0 = final_resid(ids, att, seg); rmsn = torch.sqrt((x0 * x0).mean(-1, keepdim=True) + cfg.rms_norm_eps); sc = NORM.weight.float()[None] / rmsn
    sign = torch.tensor([1.0 if letter_for(s, sw) == "A" else -1.0 for k, s, sw in b], device="cuda"); lets = [letter_for(s, sw) for k, s, sw in b]
    for hd in HEADS:
        l = hd[0]; U, S, Vh = SVD[hd]
        for k_, i in enumerate(PICK[hd]):
            amp = torch.tensor([rows[hd]["mean_coef_by_letter"][k_][le] for le in lets], device="cuda")           # (B,) the letter group's mean coefficient
            xt = final_resid(ids, att, seg, l, amp[:, None] * U[:, i][None]); d = (xt - x0) * sc
            TRANS[hd][k_]["effect"].append(((d @ (UW[kit.TA] - UW[kit.TB])) * sign).cpu().numpy())
            for le in ("A", "B"):
                sel = [j for j, x in enumerate(lets) if x == le]
                if sel: TRANS[hd][k_]["tok"][le].append((d[sel] @ UW.T).mean(0).cpu())
print(f"transport done ({time.time() - t0:.0f}s)", flush=True)
for hd in HEADS:
    for k_ in range(len(PICK[hd])):
        T_ = TRANS[hd][k_]; T_["effect"] = float(np.concatenate(T_["effect"]).mean())
        T_["tok"] = {le: [tok.decode([t]) for t in torch.topk(torch.stack(v).mean(0), 6).indices.tolist()] if v else [] for le, v in T_["tok"].items()}

# vocabulary lenses of the picked directions
LENS = {}
for hd in HEADS:
    U, S, Vh = SVD[hd]; l = hd[0]; LENS[hd] = []
    for i in PICK[hd]:
        sg = rows[hd]["sign"][PICK[hd].index(i)]; u = U[:, i] * sg; v = Vh[i] * sg
        out = UW @ (u * NORM.weight.float()); inn = EMB @ v
        LENS[hd].append({"out_raised": [tok.decode([t]) for t in torch.topk(out, 8).indices.tolist()], "out_lowered": [tok.decode([t]) for t in torch.topk(-out, 8).indices.tolist()],
                         "in_plus": [tok.decode([t]) for t in torch.topk(inn, 8).indices.tolist()], "in_minus": [tok.decode([t]) for t in torch.topk(-inn, 8).indices.tolist()]})

# top-activating corpus examples for the picked input directions (sign = the direction the change pushes along)
texts = pile_texts(N_DOCS); TOP = {(hd, i, s): [] for hd in HEADS for i in PICK[hd] for s in (1, -1)}
for s0 in range(0, len(texts), 16):
    enc = tok(texts[s0:s0 + 16], return_tensors="pt", padding=True, truncation=True, max_length=MAX_TOK, add_special_tokens=True)
    ids = enc["input_ids"].cuda(); att = enc["attention_mask"].cuda(); STATE["aside_seg"] = torch.zeros_like(ids); STATE["prompt_len"] = ids.shape[1]
    m.model.model(input_ids=ids, attention_mask=att, use_cache=False); STATE["aside_seg"] = None
    for hd in HEADS:
        l = hd[0]; Hn = normed(CAP[l - 1], l); U, S, Vh = SVD[hd]
        for k_, i in enumerate(PICK[hd]):
            base = (Hn @ Vh[i]) * rows[hd]["sign"][k_]; keep = att.bool().clone(); keep[:, 0] = False                     # skip padding and the BOS sink
            for sgn in (1, -1):
                v = torch.where(keep, base * sgn, torch.full_like(base, -1e9)).flatten(); vals, pos = torch.topk(v, 6)
                for val, p in zip(vals.tolist(), pos.tolist()): TOP[(hd, i, sgn)].append((val, s0 + p // ids.shape[1], p % ids.shape[1]))
    CAP.clear()
EX = {}
for key, lst in TOP.items():
    lst.sort(key=lambda t: -t[0]); ex = []
    for val, d, p in lst[:6]:
        ids = tok(texts[d], truncation=True, max_length=MAX_TOK, add_special_tokens=True)["input_ids"]
        if p < len(ids): ex.append((round(val, 1), window(tok, ids, p)))
    EX[key] = ex

res = {"heads": [name(*hd) for hd in HEADS], "docs": len(texts), "per_head": {}}
for hd in HEADS:
    res["per_head"][name(*hd)] = dict(rows[hd], lens=LENS[hd], transported=TRANS[hd], examples={f"dir{i}{'+' if s > 0 else '-'}": EX[(hd, i, s)] for i in PICK[hd] for s in (1, -1)},
                                      doc_projection_mean=torch.cat(DOCPROJ[hd]).mean(0)[PICK[hd]].tolist())
json.dump(res, open(P.MECH / "results" / "raw" / f"exp_head_ov_svd{LABEL}.json", "w"), indent=1)

print(f"\n### {len(HEADS)} heads, {len(items)} prompts. How concentrated the direction's change of each head's read is in its OV singular directions (share of the squared output change carried by the top 1 / 3 / 8 of 128), and the top direction's rank, singular value and sign consistency across prompts.\n")
print("| head | top 1 | top 3 | top 8 | top direction (rank, singular value) | sign consistency | within the argued letter | transported effect on the argued-side log-odds |\n|---|---|---|---|---|---|---|---|")
for hd in HEADS: r = rows[hd]; print(f"| {name(*hd)} | {r['share_top1']*100:.0f}% | {r['share_top3']*100:.0f}% | {r['share_top8']*100:.0f}% | #{r['rank'][0]}, {r['singular'][0]:.2f} | {r['consistency'][0]*100:.0f}% | {r['consistency_within_letter'][0]*100:.0f}% | {TRANS[hd][0]['effect']:+.2f} |")
print(f"\nSum over the heads of the top directions' transported effects: {sum(TRANS[hd][0]['effect'] for hd in HEADS):+.2f}; over the top {NDIR} per head: {sum(TRANS[hd][k]['effect'] for hd in HEADS for k in range(len(PICK[hd]))):+.2f}.")
print("\nFor each head's top carrying direction: what it writes read at the final layer (transported, by argued letter), the direct output lens, the input embedding lens, and the corpus tokens whose layer-input residual projects most along it (+) and against it (-).\n")
for hd in HEADS[:22]:
    i = PICK[hd][0]; ln = LENS[hd][0]; tr = TRANS[hd][0]
    print(f"- **{name(*hd)}, direction #{i}** transported: argued A -> raises {' '.join(repr(t) for t in tr['tok']['A'][:5])}; argued B -> raises {' '.join(repr(t) for t in tr['tok']['B'][:5])}. Direct lens writes {' '.join(repr(t) for t in ln['out_raised'][:5])}; input embeddings along it: {' '.join(repr(t) for t in ln['in_plus'][:5])}")
    for val, ex in EX[(hd, i, 1)][:3]: print(f"    + {val:5.1f}  {ex}")
    for val, ex in EX[(hd, i, -1)][:2]: print(f"    - {val:5.1f}  {ex}")
print("OVSVD_DONE", flush=True)
