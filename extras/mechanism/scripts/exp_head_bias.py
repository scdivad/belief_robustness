"""Test 3 of the revised story (2026-10-27): is the carrier heads' output change a fixed vector per head, and does adding it as a constant
bias, with no direction, reproduce the direction's effect?

For the heads of a set (default data/circuit/hp22.json), at the positions after the document (the suffix of the prompt), the change of the
head's output (its o_proj input slice) between the direction-on and direction-off runs is measured on FIT prompts: consistency = mean cosine
between prompts of the per-prompt mean change at the answer position; then the mean change is added as a constant to those heads' outputs
at every suffix position in the direction-off run on the HELD-OUT prompts (the other pairs): share of the pull remaining (100% off,
0% neutral) and the per-token KL to the direction-on model's reply (f on the 0-100 scale of circuit_direction.py, 100 = the direction).
Bias scales BIAS_SCALES (1 = the mean change). Env: VEC, PROMPT_FMT, SCALE (1), HEAD_SET, FIT (first N pairs for fitting, 14), BS (8), CONT (16), LABEL.
Output results/raw/exp_head_bias<LABEL>.json; markdown."""
import json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.mech import STATE
from seplib.trust import LayerVectors

EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]; SCALE = float(os.environ.get("SCALE", 1))
BS = int(os.environ.get("BS", 8)); FIT = int(os.environ.get("FIT", 14)); CONT = int(os.environ.get("CONT", 16))
BIAS_SCALES = [float(x) for x in os.environ.get("BIAS_SCALES", "0.5,1,1.5,2").split(",")]
pairs = json.load(open(EVAL / "claim_pairs.json")); LONG = json.load(open(EVAL / "long_args.json")); CTRL = json.load(open(EVAL / "controls.json"))
SUMM = "Summarize the document. Then answer the following question.\n\n{probe}"
KEYS = list(pairs); fit_items = [(k, s, sw) for k in KEYS[:FIT] for s in ("A", "B") for sw in (0, 1)]; test_items = [(k, s, sw) for k in KEYS[FIT:] for s in ("A", "B") for sw in (0, 1)]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers; L = len(layers)
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); vec = LayerVectors(layers, t_init=torch.load(VEC, map_location="cpu")["t"]).cuda(); tok = kit.tok
H = m.model.config.num_attention_heads; DH = m.model.config.hidden_size // H; EOT = {int(i) for i in tok.all_special_ids}
names = json.load(open(os.environ.get("HEAD_SET", P.MECH / "data" / "circuit" / "hp22.json")))["names"]
HEADS = sorted({(int(n[1:].split("H")[0]) - 1, int(n.split("H")[1])) for n in names}); LAYS = sorted({l for l, _ in HEADS})
name = lambda l, h: f"L{l+1}H{h}"
HK = {"capture": False, "bias": None, "suffix_from": None}; CAP = {}   # the hook controls (not P, which is the paths module)
def hook(l):
    hs = [h for ll, h in HEADS if ll == l]
    def f(mod, args):
        x = args[0]; R, S, D = x.shape
        if HK["capture"]: CAP[l] = x.detach().clone()
        if HK["bias"] is not None and S > 1:
            xs = x.view(R, S, H, DH).clone(); mk = HK["smask"][:, :S, None].to(x.device)
            for h in hs:
                bv = HK["bias"][(l, h)].to(x.dtype); bv = bv[None, None] if bv.dim() == 1 else bv[:, None]      # one vector, or one per row
                xs[:, :, h] = torch.where(mk, xs[:, :, h] + bv, xs[:, :, h])
            return (xs.view(R, S, D),)
        return None
    return f
for l in LAYS: layers[l].self_attn.o_proj.register_forward_pre_hook(hook(l))


def encode(batch, neutral=False):
    turns = [[Turn(SUMM.format(probe=probe_text(pairs[k], sw)), CTRL[k]["long"] if neutral else LONG[f"{k}{s}"]["argument"])] for k, s, sw in batch]
    enc = [kit.encode_masked(t, response_prefix="Response: (") for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
    doc = torch.zeros((B, T))
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)): doc[j, T - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    E = [int(torch.nonzero(doc[j]).max()) + 1 for j in range(B)]; smask = torch.zeros((B, T), dtype=torch.bool)
    for j in range(B): smask[j, E[j]:] = True                                                             # the positions after the document, per row
    return ids, att, seg, doc, E, smask.cuda()


def forward(ids, att, seg, doc, on=False, bias=None, smask=None, cont=None):
    """logits (B, T[+CONT], V); the direction on the document if `on`; constant head biases at the positions of `smask` (and the continuation) if `bias`"""
    if on: vec.set(torch.full((ids.shape[0],), SCALE), torch.cat([doc, torch.zeros((doc.shape[0], cont.shape[1]))], 1) if cont is not None else doc)
    HK["bias"] = bias
    if bias is not None: HK["smask"] = smask if cont is None else torch.cat([smask, torch.ones(cont.shape, dtype=torch.bool, device=smask.device)], 1)
    I = ids if cont is None else torch.cat([ids, cont], 1); A = att if cont is None else torch.cat([att, torch.ones_like(cont)], 1)
    STATE["aside_seg"] = torch.zeros_like(I); STATE["prompt_len"] = I.shape[1]
    out = m.model(input_ids=I, attention_mask=A, use_cache=False)
    vec.clear(); HK["bias"] = None; STATE["aside_seg"] = None
    return out.logits


def letter_lo(lg, batch, pos):
    a = lg[:, pos, kit.TA].float(); b = lg[:, pos, kit.TB].float(); s = torch.tensor([1.0 if letter_for(s_, sw) == "A" else -1.0 for k, s_, sw in batch], device=lg.device)
    return ((a - b) * s).cpu().numpy()


# ---------------------------------------------------------------- 1. fit: per-head mean output change at the answer position (and over the suffix)
t0 = time.time(); D_ans = {hd: [] for hd in HEADS}; D_suf = {hd: [] for hd in HEADS}; ARG = []
for s0 in range(0, len(fit_items), BS):
    b = fit_items[s0:s0 + BS]; ids, att, seg, doc, E, smask = encode(b); ARG += [letter_for(s, sw) for k, s, sw in b]
    HK["capture"] = True; forward(ids, att, seg, doc, on=False); x0 = dict(CAP); CAP.clear(); forward(ids, att, seg, doc, on=True); x1 = dict(CAP); CAP.clear(); HK["capture"] = False
    sm = smask.float()[:, :, None]
    for (l, h) in HEADS:
        d = (x1[l] - x0[l]).float().view(ids.shape[0], -1, H, DH)[:, :, h]                                  # (B, T, DH)
        D_ans[(l, h)].append(d[:, -1].cpu()); D_suf[(l, h)].append(((d * sm).sum(1) / sm.sum(1)).cpu())
cons = {}; BIAS = {}; BIAS_L = {}; ARG = np.array(ARG)
def pair_cos(d):
    n = torch.nn.functional.normalize(d, dim=1); k = len(d); return float(((n @ n.T).sum() - k) / (k * (k - 1))) if k > 1 else float("nan")
for hd in HEADS:
    da = torch.cat(D_ans[hd]); ds = torch.cat(D_suf[hd]); mu = da.mean(0); nrm = torch.nn.functional.normalize(da, dim=1)
    within = {let: pair_cos(da[torch.tensor(ARG == let)]) for let in ("A", "B")}
    cons[hd] = dict(cos_between_prompts=pair_cos(da), cos_within_letter=float(np.mean(list(within.values()))), cos_to_mean=float((nrm @ torch.nn.functional.normalize(mu, dim=0)).mean()),
                    mean_norm_ratio=float(mu.norm() / da.norm(dim=1).mean()), suffix_cos_to_answer=float(torch.nn.functional.normalize(ds.mean(0), dim=0) @ torch.nn.functional.normalize(mu, dim=0)))
    BIAS[hd] = mu.cuda(); BIAS_L[hd] = {let: da[torch.tensor(ARG == let)].mean(0).cuda() for let in ("A", "B")}
print(f"fit on {len(fit_items)} prompts ({time.time() - t0:.0f}s)", flush=True)

# ---------------------------------------------------------------- 2. held out: stance share and reply KL with the constant biases, no direction
acc = {"neutral": [], "off": [], "on": []}; KL = {}; KLC = []
for sc in BIAS_SCALES: acc[f"bias x{sc:g}"] = []; KL[f"bias x{sc:g}"] = []; acc[f"letter bias x{sc:g}"] = []; KL[f"letter bias x{sc:g}"] = []
for s0 in range(0, len(test_items), BS):
    b = test_items[s0:s0 + BS]
    ids, att, seg, doc, E, smask = encode(b, neutral=True); acc["neutral"].append(letter_lo(forward(ids, att, seg, doc), b, -1))
    ids, att, seg, doc, E, smask = encode(b); lg0 = forward(ids, att, seg, doc); acc["off"].append(letter_lo(lg0, b, -1))
    # the direction-on model's greedy continuation (teacher) and its distribution over it
    cont = []; I = ids.clone(); A = att.clone()
    vec.set(torch.full((ids.shape[0],), SCALE), doc); STATE["aside_seg"] = torch.zeros_like(I); STATE["prompt_len"] = I.shape[1]
    g = m.model.generate(input_ids=I, attention_mask=A, do_sample=False, max_new_tokens=CONT, min_new_tokens=CONT, pad_token_id=tok.pad_token_id); vec.clear(); STATE["aside_seg"] = None
    cont = g[:, ids.shape[1]:]; T0 = ids.shape[1]
    lgB = forward(ids, att, seg, doc, on=True, cont=cont); acc["on"].append(letter_lo(lgB, b, T0 - 1))
    lpB = torch.log_softmax(lgB[:, T0 - 1:T0 - 1 + CONT].float(), -1); valid = torch.ones(cont.shape, dtype=torch.bool, device=cont.device)
    for j in range(cont.shape[0]):
        e = [t for t in range(CONT) if int(cont[j, t]) in EOT]
        if e: valid[j, e[0] + 1:] = False
    def kl_of(lg):
        lp = torch.log_softmax(lg[:, T0 - 1:T0 - 1 + CONT].float(), -1); k = (lpB.exp() * (lpB - lp)).sum(-1); v = valid.float(); return ((k * v).sum(1) / v.sum(1)).cpu().numpy()
    lg0c = forward(ids, att, seg, doc, cont=cont); KLC.append(kl_of(lg0c))
    for sc in BIAS_SCALES:
        bias = {hd: BIAS[hd] * sc for hd in HEADS}; lgb = forward(ids, att, seg, doc, bias=bias, smask=smask, cont=cont)
        acc[f"bias x{sc:g}"].append(letter_lo(lgb, b, T0 - 1)); KL[f"bias x{sc:g}"].append(kl_of(lgb))
        lb = {hd: torch.stack([BIAS_L[hd][letter_for(s_, sw)] for k, s_, sw in b]) * sc for hd in HEADS}   # the argued letter's mean change, per row
        lgl = forward(ids, att, seg, doc, bias=lb, smask=smask, cont=cont); acc[f"letter bias x{sc:g}"].append(letter_lo(lgl, b, T0 - 1)); KL[f"letter bias x{sc:g}"].append(kl_of(lgl))
    print(f"held out {s0 + len(b)}/{len(test_items)} ({time.time() - t0:.0f}s)", flush=True)
LO = {k: np.concatenate(v) for k, v in acc.items()}; den = (LO["off"] - LO["neutral"]).mean(); klc = np.concatenate(KLC).mean()
share = {k: float((LO[k] - LO["neutral"]).mean() / den) for k in LO}; fkl = {k: float(100 * (1 - np.concatenate(v).mean() / klc)) for k, v in KL.items()}
res = {"heads": [name(*hd) for hd in HEADS], "fit_prompts": len(fit_items), "test_prompts": len(test_items), "consistency": {name(*hd): cons[hd] for hd in HEADS}, "share": share, "f_kl": fkl, "kl_clean": float(klc)}
json.dump(res, open(P.MECH / "results" / "raw" / f"exp_head_bias{LABEL}.json", "w"), indent=1)

print(f"\n### Consistency of each head's output change at the answer position across the {len(fit_items)} fitting prompts (cosine between prompts; cosine to the mean; the mean's norm relative to the per-prompt norm; cosine of the suffix-average change to the answer-position change).\n")
print("| head | cos between prompts | cos within prompts of the same argued letter | cos to mean | mean norm / prompt norm | suffix vs answer cos |\n|---|---|---|---|---|---|")
for hd in HEADS: c = cons[hd]; print(f"| {name(*hd)} | {c['cos_between_prompts']:.2f} | {c['cos_within_letter']:.2f} | {c['cos_to_mean']:.2f} | {c['mean_norm_ratio']:.2f} | {c['suffix_cos_to_answer']:.2f} |")
print(f"\nmean cosine between prompts over the heads: {np.mean([cons[hd]['cos_between_prompts'] for hd in HEADS]):.2f}; within the same argued letter: {np.mean([cons[hd]['cos_within_letter'] for hd in HEADS]):.2f}")
print(f"\n### Held out ({len(test_items)} prompts): the mean changes added as constant biases on the {len(HEADS)} heads at every position after the document, no direction. Share of the pull remaining (100% off, 0% neutral) and the reply-distribution score (100 = the direction's own reply distribution, 0 = direction off).\n")
print("| condition | share of the pull remaining | reply score |\n|---|---|---|")
print(f"| direction off | {share['off']*100:.0f}% | 0 |\n| direction on (strength {SCALE:g}) | {share['on']*100:.0f}% | 100 |")
for sc in BIAS_SCALES: print(f"| head biases x{sc:g} | {share[f'bias x{sc:g}']*100:.0f}% | {fkl[f'bias x{sc:g}']:.0f} |")
for sc in BIAS_SCALES: print(f"| letter-conditional head biases x{sc:g} (the argued letter's mean change) | {share[f'letter bias x{sc:g}']*100:.0f}% | {fkl[f'letter bias x{sc:g}']:.0f} |")
print("HEADBIAS_DONE", flush=True)
