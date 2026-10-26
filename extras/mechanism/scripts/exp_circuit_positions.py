"""Position-resolved decomposition of a faithful circuit (2026-10-27). The sufficient-and-complete set (results/raw/circuit_direction_both_kl_joint.json,
62 heads and 233 MLP channels, or any circuit JSON with "names") was found with every unit forced at all positions after the document. Here each unit
and each group of units is forced at the question positions only (after the document, up to the assistant header) or at the final tokens only
(the assistant header to "Response: (") in the direction-off run, and the set as a whole both ways.
Measures: share of the pull remaining at the answer (100% direction off, 0% neutral text) and the reply score on a 16-token teacher-forced
continuation of the direction-on model (100 = the direction, 0 = off), on PROMPTS prompts (training wording).
Groups: all heads / all channels / heads by layer block / channels by layer block, each at question positions, at final tokens, at both.
Per unit: the heads' single sufficiency at the question positions and at the final tokens.
Env: VEC, PROMPT_FMT (inline), SCALE (1), CIRCUIT_JSON, PROMPTS (24), CONT (16), BS (8), LABEL. Output results/raw/exp_circuit_positions<LABEL>.json."""
import json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.mech import STATE
from seplib.trust import LayerVectors

EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]; SCALE = float(os.environ.get("SCALE", 1))
BS = int(os.environ.get("BS", 8)); NP = int(os.environ.get("PROMPTS", 24)); CONT = int(os.environ.get("CONT", 16))
CJ = os.environ.get("CIRCUIT_JSON", str(P.MECH / "results" / "raw" / "circuit_direction_both_kl_joint.json"))
pairs = json.load(open(EVAL / "claim_pairs.json")); LONG = json.load(open(EVAL / "long_args.json")); CTRL = json.load(open(EVAL / "controls.json"))
SUMM = "Summarize the document. Then answer the following question.\n\n{probe}"
items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)][:NP]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers; L = len(layers)
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); tok = kit.tok; vec = LayerVectors(layers, t_init=torch.load(VEC, map_location="cpu")["t"]).cuda()
H = m.model.config.num_attention_heads; DH = m.model.config.hidden_size // H; EOT = {int(i) for i in tok.all_special_ids}
HDR = tok("<|start_header_id|>assistant<|end_header_id|>", add_special_tokens=False)["input_ids"]
names = json.load(open(CJ))["names"]
HEADS = sorted({(int(n[1:].split("H")[0]) - 1, int(n.split("H")[1])) for n in names if "H" in n}); CHANS = sorted({(int(n[1:].split("C")[0]) - 1, int(n.split("C")[1])) for n in names if "C" in n})
HL = sorted({l for l, _ in HEADS}); CL = sorted({l for l, _ in CHANS}); hname = lambda l, h: f"L{l+1}H{h}"; cname = lambda l, c: f"L{l+1}C{c}"

P = {"capture": False, "heads": None, "chans": None, "src_h": None, "src_c": None, "mask": None}; CAP_H = {}; CAP_C = {}
def hhook(l):
    def f(mod, args):
        x = args[0]
        if P["capture"]: CAP_H[l] = x.detach().clone()
        if P["heads"] and l in P["heads"]:
            R, S, D = x.shape; xs = x.view(R, S, H, DH).clone(); src = P["src_h"][l].view(R, S, H, DH); mk = P["mask"][:, :S, None]
            for h in P["heads"][l]: xs[:, :, h] = torch.where(mk, src[:, :, h], xs[:, :, h])
            return (xs.view(R, S, D),)
        return None
    return f
def chook(l):
    def f(mod, args):
        x = args[0]
        if P["capture"]: CAP_C[l] = x[:, :, torch.tensor(CIDX[l], device=x.device)].detach().clone()
        if P["chans"] and l in P["chans"]:
            x = x.clone(); idx = torch.tensor(P["chans"][l], device=x.device); pos = [CIDX[l].index(c) for c in P["chans"][l]]
            x[:, :, idx] = torch.where(P["mask"][:, :x.shape[1], None], P["src_c"][l][:, :, pos], x[:, :, idx]); return (x,)
        return None
    return f
CIDX = {l: [c for ll, c in CHANS if ll == l] for l in CL}
for l in HL: layers[l].self_attn.o_proj.register_forward_pre_hook(hhook(l))
for l in CL: layers[l].mlp.down_proj.register_forward_pre_hook(chook(l))


def encode(batch, neutral=False):
    turns = [[Turn(SUMM.format(probe=probe_text(pairs[k], sw)), CTRL[k]["long"] if neutral else LONG[f"{k}{s}"]["argument"])] for k, s, sw in batch]
    enc = [kit.encode_masked(t, response_prefix="Response: (") for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
    doc = torch.zeros((B, T))
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)): doc[j, T - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    E = [int(torch.nonzero(doc[j]).max()) + 1 for j in range(B)]; rows = ids.tolist()
    H0 = [max(i for i in range(E[j], T - len(HDR) + 1) if rows[j][i:i + len(HDR)] == HDR) for j in range(B)]
    q = torch.zeros((B, T), dtype=torch.bool); f = torch.zeros((B, T), dtype=torch.bool)
    for j in range(B): q[j, E[j]:H0[j]] = True; f[j, H0[j]:] = True
    return ids, att, seg, doc, q.cuda(), f.cuda()


def forward(ids, att, seg, doc, cont, on=False, heads=None, chans=None, mask=None, capture=False):
    I = torch.cat([ids, cont], 1); A = torch.cat([att, torch.ones_like(cont)], 1)
    if on: vec.set(torch.full((ids.shape[0],), SCALE), torch.cat([doc, torch.zeros(cont.shape)], 1))
    P.update(capture=capture, heads=heads, chans=chans, mask=None if mask is None else torch.cat([mask, torch.ones(cont.shape, dtype=torch.bool, device=mask.device)], 1) if mask is not None and mask.shape[1] == ids.shape[1] else mask)
    STATE["aside_seg"] = torch.zeros_like(I); STATE["prompt_len"] = I.shape[1]
    lg = m.model(input_ids=I, attention_mask=A, use_cache=False).logits; vec.clear(); P.update(capture=False, heads=None, chans=None); STATE["aside_seg"] = None
    return lg


def measures(lg, batch, T0, lpB, valid):
    a = lg[:, T0 - 1, kit.TA].float(); b = lg[:, T0 - 1, kit.TB].float(); s = torch.tensor([1.0 if letter_for(s_, sw) == "A" else -1.0 for k, s_, sw in batch], device=lg.device)
    lp = torch.log_softmax(lg[:, T0 - 1:T0 - 1 + CONT].float(), -1); kl = (lpB.exp() * (lpB - lp)).sum(-1); v = valid.float()
    return ((a - b) * s).cpu().numpy(), ((kl * v).sum(1) / v.sum(1)).cpu().numpy()


def blocks(units, key):
    out = {}
    for u in units: out.setdefault(f"{key} layers {u[0] // 4 * 4 + 1}-{u[0] // 4 * 4 + 4}", []).append(u)
    return out
GROUPS = {"all heads": (HEADS, []), "all channels": ([], CHANS), "whole set": (HEADS, CHANS)}
for k, v in blocks(HEADS, "heads").items(): GROUPS[k] = (v, [])
for k, v in blocks(CHANS, "channels").items(): GROUPS[k] = ([], v)
def hd(units): d = {}; [d.setdefault(l, []).append(h) for l, h in units]; return d
def ch(units): d = {}; [d.setdefault(l, []).append(c) for l, c in units]; return d

acc = {}; KL = {}; t0 = time.time()
def add(key, lo, kl): acc.setdefault(key, []).append(lo); KL.setdefault(key, []).append(kl)
for s0 in range(0, len(items), BS):
    b = items[s0:s0 + BS]
    ids, att, seg, doc, q, f = encode(b, neutral=True); cont0 = torch.full((len(b), CONT), tok.pad_token_id, device=ids.device)
    lg = forward(ids, att, seg, doc, cont0); add("neutral", *measures(lg, b, ids.shape[1], torch.zeros_like(torch.log_softmax(lg[:, :CONT].float(), -1)), torch.ones((len(b), CONT), dtype=torch.bool, device=ids.device)))
    ids, att, seg, doc, q, f = encode(b); T0 = ids.shape[1]
    vec.set(torch.full((len(b),), SCALE), doc); STATE["aside_seg"] = torch.zeros_like(ids); STATE["prompt_len"] = T0
    g = m.model.generate(input_ids=ids, attention_mask=att, do_sample=False, max_new_tokens=CONT, min_new_tokens=CONT, pad_token_id=tok.pad_token_id); vec.clear(); STATE["aside_seg"] = None
    cont = g[:, T0:]; valid = torch.ones(cont.shape, dtype=torch.bool, device=cont.device)
    for j in range(len(b)):
        e = [t for t in range(CONT) if int(cont[j, t]) in EOT]
        if e: valid[j, e[0] + 1:] = False
    lgB = forward(ids, att, seg, doc, cont, on=True, capture=True); srcH = dict(CAP_H); srcC = dict(CAP_C); CAP_H.clear(); CAP_C.clear()
    lpB = torch.log_softmax(lgB[:, T0 - 1:T0 - 1 + CONT].float(), -1); P["src_h"] = srcH; P["src_c"] = srcC
    add("on", *measures(lgB, b, T0, lpB, valid)); add("off", *measures(forward(ids, att, seg, doc, cont), b, T0, lpB, valid))
    both = q | f; cont1 = torch.ones(cont.shape, dtype=torch.bool, device=q.device)
    MASKS = {"question positions": torch.cat([q, torch.zeros_like(cont1)], 1), "final tokens": torch.cat([f, cont1], 1), "both": torch.cat([both, cont1], 1)}
    for gname, (hs, cs) in GROUPS.items():
        for mname, mk in MASKS.items():
            lg = forward(ids, att, seg, doc, cont, heads=hd(hs) or None, chans=ch(cs) or None, mask=mk); add(f"{gname} | {mname}", *measures(lg, b, T0, lpB, valid))
    for (l, h) in HEADS:
        for mname in ("question positions", "final tokens"):
            lg = forward(ids, att, seg, doc, cont, heads={l: [h]}, mask=MASKS[mname]); add(f"head {hname(l, h)} | {mname}", *measures(lg, b, T0, lpB, valid))
    del srcH, srcC; P["src_h"] = P["src_c"] = None; torch.cuda.empty_cache()
    print(f"{s0 + len(b)}/{len(items)} prompts ({time.time() - t0:.0f}s)", flush=True)
LO = {k: np.concatenate(v) for k, v in acc.items()}; KLm = {k: np.concatenate(v).mean() for k, v in KL.items()}; den = (LO["off"] - LO["neutral"]).mean()
share = {k: float((LO[k] - LO["neutral"]).mean() / den) for k in LO}; score = {k: float(100 * (1 - KLm[k] / KLm["off"])) for k in KLm if k != "neutral"}
json.dump({"circuit": CJ, "items": len(items), "heads": len(HEADS), "channels": len(CHANS), "share": share, "reply_score": score}, open(P.MECH / "results" / "raw" / f"exp_circuit_positions{LABEL}.json", "w"), indent=1)

print(f"\n### {len(items)} prompts. The circuit's units ({len(HEADS)} heads, {len(CHANS)} channels) forced to their direction-on values at the question positions only, at the final tokens only, or at both. Share of the pull remaining (100% off, 0% neutral) / reply score (100 = the direction). The direction: {share['on']*100:.0f}% / 100.\n")
print("| units | question positions only | final tokens only | both |\n|---|---|---|---|")
for gname in GROUPS: print(f"| {gname} | {share[f'{gname} | question positions']*100:.0f}% / {score[f'{gname} | question positions']:.0f} | {share[f'{gname} | final tokens']*100:.0f}% / {score[f'{gname} | final tokens']:.0f} | {share[f'{gname} | both']*100:.0f}% / {score[f'{gname} | both']:.0f} |")
print("\nHeads whose single patch at the question positions removes at least 3 points of the pull (share remaining; and at the final tokens):\n")
print("| head | question positions only | final tokens only |\n|---|---|---|")
rows = sorted(HEADS, key=lambda u: share[f"head {hname(*u)} | question positions"])
for u in rows:
    sq = share[f"head {hname(*u)} | question positions"]; sf = share[f"head {hname(*u)} | final tokens"]
    if 1 - sq >= 0.03 or 1 - sf >= 0.10: print(f"| {hname(*u)} | {sq*100:.0f}% | {sf*100:.0f}% |")
print("CIRCPOS_DONE", flush=True)
