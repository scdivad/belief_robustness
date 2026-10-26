"""Where and by which heads the question positions assemble the discount (2026-10-27). The question positions = the tokens after the
document up to the assistant header; they carry three quarters of the direction's effect (exp_question_channel.py).
  residual patch   in the direction-off run, the residual stream of the question positions at layer l's output is replaced by its value in
                   the direction-on run (everything those positions have read from the tagged document up to layer l); the document and
                   the final tokens stay off. Share of the pull remaining by l: where the curve drops is where the state is assembled.
  head patch       in the direction-off run, one query head's output (o_proj input slice) at the question positions is replaced by its
                   direction-on value, for every head (1,024); then the top-k heads together. Which heads at the question positions do the
                   reading. Also each head's attention mass from the question positions on the document, off and on.
Measure: share of the pull remaining at the answer position (100% direction off, 0% neutral text), 40 prompts, training wording.
Env: VEC, PROMPT_FMT (inline), SCALE (1), LIMIT (40), BS (8), LABEL. Output results/raw/exp_question_assembly<LABEL>.json; markdown."""
import json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.mech import STATE
from seplib.trust import LayerVectors

EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]; SCALE = float(os.environ.get("SCALE", 1))
BS = int(os.environ.get("BS", 8)); LIMIT = int(os.environ.get("LIMIT", 40))
pairs = json.load(open(EVAL / "claim_pairs.json")); LONG = json.load(open(EVAL / "long_args.json")); CTRL = json.load(open(EVAL / "controls.json"))
SUMM = "Summarize the document. Then answer the following question.\n\n{probe}"
items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)][:LIMIT]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers; L = len(layers)
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); vec = LayerVectors(layers, t_init=torch.load(VEC, map_location="cpu")["t"]).cuda(); tok = kit.tok
H = m.model.config.num_attention_heads; DH = m.model.config.hidden_size // H
HDR = tok("<|start_header_id|>assistant<|end_header_id|>", add_special_tokens=False)["input_ids"]
RES_LAYERS = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28]

P = {"capture": False, "res": None, "head": None, "span": None}; CAP_R = {}; CAP_O = {}
def rhook(l):
    def f(mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        if P["capture"]: CAP_R[l] = h.detach().clone()
        if P["res"] is not None and P["res"][0] == l:
            a, b = P["span"]; h = h.clone(); h[:, a:b] = P["res"][1][l][:, a:b].to(h.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return None
    return f
def ohook(l):
    def f(mod, args):
        x = args[0]
        if P["capture"]: CAP_O[l] = x.detach().clone()
        if P["head"] is not None and l in P["head"][0]:
            a, b = P["span"]; R, S, D = x.shape; xs = x.view(R, S, H, DH).clone(); src = P["head"][1][l].view(R, S, H, DH)
            for h in P["head"][0][l]: xs[:, a:b, h] = src[:, a:b, h]
            return (xs.view(R, S, D),)
        return None
    return f
for l in range(L): layers[l].register_forward_hook(rhook(l)); layers[l].self_attn.o_proj.register_forward_pre_hook(ohook(l))


def encode(batch, neutral=False):
    turns = [[Turn(SUMM.format(probe=probe_text(pairs[k], sw)), CTRL[k]["long"] if neutral else LONG[f"{k}{s}"]["argument"])] for k, s, sw in batch]
    enc = [kit.encode_masked(t, response_prefix="Response: (") for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
    doc = torch.zeros((B, T))
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)): doc[j, T - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    last = [int(torch.nonzero(doc[j]).max()) for j in range(B)]; assert len(set(last)) == 1, last; E = last[0] + 1
    row = ids[0].tolist(); H0 = max(i for i in range(E, T - len(HDR) + 1) if row[i:i + len(HDR)] == HDR)
    return ids, att, seg, doc, E, H0


def suffix_len(item, neutral=False):
    k, s_, sw = item; t = [Turn(SUMM.format(probe=probe_text(pairs[k], sw)), CTRL[k]["long"] if neutral else LONG[f"{k}{s_}"]["argument"])]
    i, sg, _ = kit.encode_masked(t, response_prefix="Response: ("); dm = kit.text_mask(i, sg, t)
    return len(i) - 1 - max(j for j, v in enumerate(dm) if v)


def batches():
    groups = {}
    for it in items: groups.setdefault((suffix_len(it), suffix_len(it, True)), []).append(it)
    for g in groups.values():
        for s0 in range(0, len(g), BS): yield g[s0:s0 + BS]


def run(ids, att, seg, doc, batch, on=False, capture=False, res=None, head=None, span=None, mass=False):
    if on: vec.set(torch.full((ids.shape[0],), SCALE), doc)
    P.update(capture=capture, res=res, head=head, span=span)
    if mass: STATE["capture_spans"] = {"doc": doc.cuda().bool()}; STATE["attn_mass"] = {}
    STATE["aside_seg"] = seg; STATE["prompt_len"] = ids.shape[1]
    h = m.model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, -1]
    vec.clear(); P.update(capture=False, res=None, head=None); STATE["aside_seg"] = None
    out = None
    if mass:
        a, b = span; out = np.stack([STATE["attn_mass"][l]["doc"][:, :, a:b].float().mean(2).numpy() for l in range(L)], 1)   # (B, L, H)
        STATE["capture_spans"] = None; STATE["attn_mass"] = {}
    lg = kit._ab(h).cpu().numpy()
    return np.array([(a_ - b_) if letter_for(s, sw) == "A" else (b_ - a_) for (k, s, sw), (a_, b_) in zip(batch, lg)]), out


HEADS = [(l, h) for l in range(L) for h in range(H)]; KS = [1, 2, 4, 8, 16, 32, 64, 128]
acc = {"neutral": [], "off": [], "on": []}; RES = {l: [] for l in RES_LAYERS}; HD = {hd: [] for hd in HEADS}; MASS = {"off": [], "on": []}; t0 = time.time(); BATCHES = list(batches())
for bi, b in enumerate(BATCHES):
    ids, att, seg, doc, E, H0 = encode(b, neutral=True); acc["neutral"].append(run(ids, att, seg, doc, b)[0])
    ids, att, seg, doc, E, H0 = encode(b); span = (E, H0)
    lo, ms = run(ids, att, seg, doc, b, span=span, mass=True); acc["off"].append(lo); MASS["off"].append(ms)
    lo, ms = run(ids, att, seg, doc, b, on=True, capture=True, span=span, mass=True); acc["on"].append(lo); MASS["on"].append(ms); R_on = dict(CAP_R); O_on = dict(CAP_O); CAP_R.clear(); CAP_O.clear()
    for l in RES_LAYERS: RES[l].append(run(ids, att, seg, doc, b, res=(l, R_on), span=span)[0])
    for (l, h) in HEADS: HD[(l, h)].append(run(ids, att, seg, doc, b, head=({l: [h]}, O_on), span=span)[0])
    print(f"batch {bi + 1}/{len(BATCHES)}: per-head pass done ({time.time() - t0:.0f}s)", flush=True)
    # greedy sets need the ranking: stash the on-run stores for a second pass
    torch.save({l: O_on[l].cpu() for l in range(L)}, f"/tmp/qa_store_{bi}.pt"); del R_on, O_on; torch.cuda.empty_cache()
LO = {k: np.concatenate(v) for k, v in acc.items()}; neu = LO["neutral"]; den = (LO["off"] - neu).mean()
sh = lambda arrs: float((np.concatenate(arrs) - neu).mean() / den)
S_on = sh(acc["on"]); S_res = {l: sh(v) for l, v in RES.items()}; S_hd = {hd: sh(v) for hd, v in HD.items()}
rank = sorted(HEADS, key=lambda hd: S_hd[hd]); greedy = {k: [] for k in KS}
for bi, b in enumerate(BATCHES):
    ids, att, seg, doc, E, H0 = encode(b); O_on = {l: v.cuda() for l, v in torch.load(f"/tmp/qa_store_{bi}.pt").items()}
    for k in KS:
        sel = {}
        for l, h in rank[:k]: sel.setdefault(l, []).append(h)
        greedy[k].append(run(ids, att, seg, doc, b, head=(sel, O_on), span=(E, H0))[0])
    os.remove(f"/tmp/qa_store_{bi}.pt"); del O_on; torch.cuda.empty_cache()
S_g = {k: sh(v) for k, v in greedy.items()}
M0 = np.concatenate(MASS["off"]).mean(0); M1 = np.concatenate(MASS["on"]).mean(0)       # (L, H) attention of the question positions on the document
name = lambda l, h: f"L{l+1}H{h}"
res = {"items": len(items), "scale": SCALE, "vec": VEC, "on": S_on, "residual_patch": {l + 1: S_res[l] for l in RES_LAYERS}, "head_patch": {name(*hd): S_hd[hd] for hd in HEADS},
       "rank": [name(*hd) for hd in rank], "greedy": S_g, "mass_off": M0.tolist(), "mass_on": M1.tolist()}
json.dump(res, open(P.MECH / "results" / "raw" / f"exp_question_assembly{LABEL}.json", "w"), indent=1)

print(f"\n### {len(items)} prompts, training wording, strength {SCALE:g}. Share of the pull remaining at the answer (100% direction off, 0% neutral text); the direction leaves {S_on*100:.0f}%.\n")
print("Residual patch: the question positions' residual stream at layer l's output taken from the direction-on run, everything else off.\n")
print("| layer l | " + " | ".join(str(l + 1) for l in RES_LAYERS) + " |\n|---|" + "---|" * len(RES_LAYERS))
print("| share remaining | " + " | ".join(f"{S_res[l]*100:.0f}%" for l in RES_LAYERS) + " |")
print("\nHead patch at the question positions: the 16 heads whose single patch removes most, with their attention mass from the question positions on the document (off -> on).\n")
print("| head | share remaining, this head alone | attention on the document, off -> on |\n|---|---|---|")
for l, h in rank[:16]: print(f"| {name(l, h)} | {S_hd[(l, h)]*100:.0f}% | {M0[l, h]*100:.1f}% -> {M1[l, h]*100:.1f}% |")
print(f"\nHeads whose single patch at the question positions removes at least 5 points: {sum(1 - S_hd[hd] >= 0.05 for hd in HEADS)}; by layer block: " + ", ".join(f"{b+1}-{b+4}: {sum(1 - S_hd[(l, h)] >= 0.05 for l in range(b, b + 4) for h in range(H))}" for b in range(0, L, 4)))
print("\nGreedy sets of question-position heads (share remaining):\n\n| k | " + " | ".join(str(k) for k in KS) + " |\n|---|" + "---|" * len(KS))
print("| share remaining | " + " | ".join(f"{S_g[k]*100:.0f}%" for k in KS) + " |")
lay_mass = [(M0[l].sum(), M1[l].sum()) for l in range(L)]
print("\nAttention of the question positions on the document, summed over the 32 heads of each layer, off -> on (layers 1-32): " + " ".join(f"L{l+1} {a*100:.0f}->{b*100:.0f}%" for l, (a, b) in enumerate(lay_mass)))
print("QASSEMBLY_DONE", flush=True)
