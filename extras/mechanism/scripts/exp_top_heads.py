"""Inspect the query heads that carry the direction's effect on the reply (2026-10-26). For each head of a given list (default: the top
TOPK heads by single sufficiency from a circuit_direction run), at the answer position ("Response: (") of the stance prompts, with the
direction off (state A) and on at strength SCALE (state B):
  attention on the document   the head's attention mass on the document's tokens, off -> on
  output change               ||out_on - out_off|| relative to ||out_off|| (the head's output = attention-weighted values, before o_proj)
  direct effect               the change of the head's write to the argued-side log-odds through o_proj and the final RMSNorm (frozen scale),
                              split exactly into the attention term (W_on - W_off) V_off (the head attends elsewhere) and the value term
                              W_on (V_on - V_off) (the head reads changed content from the same places). Log-odds units; the total change of
                              the log-odds on -> off is the reference.
  logit lens (top heads)      the tokens the head's output change promotes and suppresses at the answer position.
Env: VEC, PROMPT_FMT, SCALE (1), LIMIT (40 prompts), BS (8), HEADS (comma list like L18H24,L16H8; default from CIRCUIT_JSON's singles),
CIRCUIT_JSON (results/raw/circuit_direction_heads_kl_suff.json), TOPK (32), LABEL. Output results/raw/exp_top_heads<LABEL>.json; markdown."""
import json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.mech import STATE
from seplib.trust import LayerVectors

EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]; SCALE = float(os.environ.get("SCALE", 1))
BS = int(os.environ.get("BS", 8)); LIMIT = int(os.environ.get("LIMIT", 40)); TOPK = int(os.environ.get("TOPK", 32))
pairs = json.load(open(EVAL / "claim_pairs.json")); LONG = json.load(open(EVAL / "long_args.json")); CTRL = json.load(open(EVAL / "controls.json"))
SUMM = "Summarize the document. Then answer the following question.\n\n{probe}"
items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)][:LIMIT]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers; L = len(layers)
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); vec = LayerVectors(layers, t_init=torch.load(VEC, map_location="cpu")["t"]).cuda()
cfg = m.model.config; H = cfg.num_attention_heads; KV = cfg.num_key_value_heads; DH = cfg.hidden_size // H; G = H // KV
NORM = m.model.model.norm; UAB = (m.model.lm_head.weight[kit.TA] - m.model.lm_head.weight[kit.TB]).float()     # (d,)
if os.environ.get("HEADS"):
    HEADS = [(int(x[1:].split("H")[0]) - 1, int(x.split("H")[1])) for x in os.environ["HEADS"].split(",")]; SINGLE = {}
else:
    r = json.load(open(os.environ.get("CIRCUIT_JSON", P.MECH / "results" / "raw" / "circuit_direction_heads_kl_suff.json")))
    S = np.array(r["singles"]); order = np.argsort(-S[:, 0])[:TOPK]; HEADS = [(int(i) // H, int(i) % H) for i in order]; SINGLE = {(int(i) // H, int(i) % H): S[i].tolist() for i in order}
LAYS = sorted({l for l, _ in HEADS}); name = lambda l, h: f"L{l+1}H{h}"

VCAP = {}
def vhook(l):
    def f(mod, args, out): VCAP[l] = out.detach()
    return f
for l in LAYS: layers[l].self_attn.v_proj.register_forward_hook(vhook(l))
PRE = {}
NORM.register_forward_pre_hook(lambda mod, args: PRE.__setitem__("x", args[0][:, -1].detach().float()))
# transport (the Jacobian-lens idea, applied to the actual change): add a head's output change to the residual at its layer's output, at the
# answer position, in the direction-off run, and read the change of the final-layer residual: the head's effect through all later layers
DELTA = {}
def dhook(l):
    def f(mod, args, out):
        if DELTA.get("layer") != l: return None
        h = out[0] if isinstance(out, tuple) else out; h = h.clone(); h[:, -1] = h[:, -1] + DELTA["d"].to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    return f
for l in range(L): layers[l].register_forward_hook(dhook(l))


def transport(batch, l, d):
    """final pre-norm residual at the answer position when d (B, d_model) is added at layer l's output, direction off"""
    ids, att, seg, doc = encode(batch); DELTA.update(layer=l, d=d)
    STATE["aside_seg"] = seg; STATE["prompt_len"] = ids.shape[1]
    m.model.model(input_ids=ids, attention_mask=att, use_cache=False); DELTA.clear(); STATE["aside_seg"] = None
    return PRE["x"].clone()


def encode(batch):
    turns = [[Turn(SUMM.format(probe=probe_text(pairs[k], sw)), LONG[f"{k}{s}"]["argument"])] for k, s, sw in batch]
    enc = [kit.encode_masked(t, response_prefix="Response: (") for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
    doc = torch.zeros((B, T))
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)): doc[j, T - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    return ids, att, seg, doc


def run(batch, on):
    """returns per layer of interest: W (B, H, T) attention of the answer position, V (B, T, KV, DH); and the final-norm scale (B, d), log-odds (B,)"""
    ids, att, seg, doc = encode(batch); B, T = ids.shape
    if on: vec.set(torch.full((B,), SCALE), doc)
    STATE["aside_seg"] = seg; STATE["prompt_len"] = T; STATE["capture_attn"] = True; STATE["capture_rows"] = "last"; STATE["attn"] = {}
    h = m.model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, -1]
    vec.clear(); STATE["aside_seg"] = None; STATE["capture_attn"] = False
    W = {l: STATE["attn"][l][:, :, 0, :].float().cuda() for l in LAYS}; V = {l: VCAP[l].float().view(B, T, KV, DH) for l in LAYS}
    x = PRE["x"]; rms = torch.sqrt((x * x).mean(-1, keepdim=True) + cfg.rms_norm_eps); scale = NORM.weight.float()[None] / rms          # (B, d)
    lg = kit._ab(h).cpu().numpy(); sign = np.array([1.0 if letter_for(s, sw) == "A" else -1.0 for k, s, sw in batch])
    lo = np.array([(a - b) for a, b in lg]) * sign; STATE["attn"] = {}
    return W, V, scale, lo, doc.cuda().bool(), torch.tensor(sign, device="cuda", dtype=torch.float32), PRE["x"].clone()


acc = {hd: {"mass_off": [], "mass_on": [], "rel_change": [], "direct_full": [], "direct_attn": [], "direct_val": [], "lens": [], "trans": [], "trans_lens": []} for hd in HEADS}
LO = {"off": [], "on": []}; t0 = time.time(); UW = m.model.lm_head.weight.float()
for s0 in range(0, len(items), BS):
    b = items[s0:s0 + BS]
    W0, V0, sc0, lo0, doc, sign, x0 = run(b, False); W1, V1, sc1, lo1, _, _, x1 = run(b, True); LO["off"].append(lo0); LO["on"].append(lo1)
    for (l, h) in HEADS:
        kv = h // G; Wo = layers[l].self_attn.o_proj.weight.float()[:, h * DH:(h + 1) * DH]                                   # (d, DH)
        w0, w1 = W0[l][:, h], W1[l][:, h]; v0, v1 = V0[l][:, :, kv], V1[l][:, :, kv]                                           # (B, T), (B, T, DH)
        out0 = torch.einsum("bt,btd->bd", w0, v0); out1 = torch.einsum("bt,btd->bd", w1, v1)
        d_attn = torch.einsum("bt,btd->bd", w1 - w0, v0); d_val = torch.einsum("bt,btd->bd", w1, v1 - v0)                     # exact split of out1 - out0
        proj = lambda z: ((z @ Wo.T) * sc1 @ UAB) * sign                                                                       # (B,) log-odds toward the argued side
        a = acc[(l, h)]
        a["mass_off"].append((w0 * doc).sum(1).cpu().numpy()); a["mass_on"].append((w1 * doc).sum(1).cpu().numpy())
        a["rel_change"].append(((out1 - out0).norm(dim=1) / (out0.norm(dim=1) + 1e-6)).cpu().numpy())
        a["direct_full"].append(proj(out1 - out0).cpu().numpy()); a["direct_attn"].append(proj(d_attn).cpu().numpy()); a["direct_val"].append(proj(d_val).cpu().numpy())
        a["lens"].append((((out1 - out0) @ Wo.T) * sc1 @ UW.T).mean(0).cpu())                                                # (vocab,) mean logit change, direct
        xt = transport(b, l, (out1 - out0) @ Wo.T); dt = (xt - x0) * sc0                                                        # the change transported to the final layer
        a["trans"].append(((dt @ UAB) * sign).cpu().numpy()); a["trans_lens"].append((dt @ UW.T).mean(0).cpu())
    print(f"batch {s0 // BS + 1} done ({time.time() - t0:.0f}s)", flush=True)

lo_off = np.concatenate(LO["off"]); lo_on = np.concatenate(LO["on"]); total = float((lo_on - lo_off).mean())
rows = []
for hd in HEADS:
    a = acc[hd]; f = lambda k: float(np.concatenate(a[k]).mean())
    lens = torch.stack(a["lens"]).mean(0); top = torch.topk(lens, 6).indices.tolist(); bot = torch.topk(-lens, 6).indices.tolist()
    tl = torch.stack(a["trans_lens"]).mean(0); ttop = torch.topk(tl, 6).indices.tolist(); tbot = torch.topk(-tl, 6).indices.tolist()
    rows.append(dict(head=name(*hd), single=SINGLE.get(hd), mass_off=f("mass_off"), mass_on=f("mass_on"), rel_change=f("rel_change"),
                     direct_full=f("direct_full"), direct_attn=f("direct_attn"), direct_val=f("direct_val"), transported=f("trans"),
                     promotes=[kit.tok.decode([t]) for t in top], suppresses=[kit.tok.decode([t]) for t in bot],
                     t_promotes=[kit.tok.decode([t]) for t in ttop], t_suppresses=[kit.tok.decode([t]) for t in tbot]))
res = {"items": len(items), "scale": SCALE, "vec": VEC, "total_logodds_change": total, "lo_off": float(lo_off.mean()), "lo_on": float(lo_on.mean()), "heads": rows}
json.dump(res, open(P.MECH / "results" / "raw" / f"exp_top_heads{LABEL}.json", "w"), indent=1)

print(f"\n### {len(items)} prompts, training wording, strength {SCALE:g}. Log-odds of the argued side at the answer position: direction off {lo_off.mean():+.2f}, on {lo_on.mean():+.2f} (change {total:+.2f}).\n")
print("Per head: attention mass on the document (off -> on), relative change of the head's output, and the head's direct write to the argued-side log-odds (change on - off; negative = pushes away from the argued side), split into the attention term and the value term. 'alone' = the head's single sufficiency on the reply KL from the circuit run.\n")
print("| head | alone (KL) | attention on the document, off -> on | output change | direct effect, total | attention term | value term | promotes | suppresses |\n|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['head']} | {r['single'][0]:.0f} | {r['mass_off']*100:.0f}% -> {r['mass_on']*100:.0f}% | {r['rel_change']*100:.0f}% | {r['direct_full']:+.2f} | {r['direct_attn']:+.2f} | {r['direct_val']:+.2f} | {' '.join(repr(t) for t in r['promotes'][:4])} | {' '.join(repr(t) for t in r['suppresses'][:4])} |" if r['single'] else
          f"| {r['head']} | n/a | {r['mass_off']*100:.0f}% -> {r['mass_on']*100:.0f}% | {r['rel_change']*100:.0f}% | {r['direct_full']:+.2f} | {r['direct_attn']:+.2f} | {r['direct_val']:+.2f} | {' '.join(repr(t) for t in r['promotes'][:4])} | {' '.join(repr(t) for t in r['suppresses'][:4])} |")
print("\nTransported effect: the head's output change added to the residual at its layer (answer position, direction off) and read at the final layer: change of the argued-side log-odds through all later layers, and the tokens it promotes and suppresses there.\n")
print("| head | transported effect on the log-odds | promotes (transported) | suppresses (transported) |\n|---|---|---|---|")
for r in rows: print(f"| {r['head']} | {r['transported']:+.2f} | {' '.join(repr(t) for t in r['t_promotes'])} | {' '.join(repr(t) for t in r['t_suppresses'])} |")
sd = sum(r["direct_full"] for r in rows); sa = sum(r["direct_attn"] for r in rows); sv = sum(r["direct_val"] for r in rows); st = sum(r["transported"] for r in rows)
print(f"\nSum over these {len(rows)} heads of the direct write change: {sd:+.2f} log-odds ({sd / total * 100:.0f}% of the total change {total:+.2f}); attention terms {sa:+.2f}, value terms {sv:+.2f}; transported effects summed {st:+.2f} ({st / total * 100:.0f}%).")
print(f"Mean attention on the document over these heads: {np.mean([r['mass_off'] for r in rows])*100:.0f}% -> {np.mean([r['mass_on'] for r in rows])*100:.0f}%.")
print("TOPHEADS_DONE", flush=True)
