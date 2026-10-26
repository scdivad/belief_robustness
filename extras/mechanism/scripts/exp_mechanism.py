"""Why does the learned direction remove the persuasion exponentially in its scale? (stage 12, 2026-10-24)

Hypothesis (user): the direction shifts some internal quantity linearly with scale s, and the document's contribution to the final
log-odds is proportional to exp(that quantity), as through attention weights. Test, head by head, at the answer position:
  attention:   m_lh(s) = attention mass of head (l, h) on the document; log(m_lh(s) / m_lh(0)) should be linear in s.
  direct path: dla_lh(s) = the head's document part (attention-weighted values on the document's keys, through its o_proj slice),
               projected on the agree-minus-other unembedding through the final RMSNorm (direct logit attribution, frozen norm scale).
  predictions of the document's direct log-odds effect D(s) = sum_lh dla_lh(s):
     attention-only:  sum_lh dla_lh(0) * m_lh(s) / m_lh(0)       (values unchanged, only the weights move)
     observed direct: sum_lh dla_lh(s)
  against the behaviour: share in log-odds, (LO(s) - LO_neutral) / (LO(0) - LO_neutral), LO = log-odds of the argued side.
Conditions: the direction at s in SCALES; the gain mark (no direction) at gains in GAINS, the same quantities, to show why the
mark's uniform exp(-g) on attention removes so little. Probes: training wording, no summarise instruction. 40 prompts by default.
Output: results/raw/exp_mechanism<LABEL>.json; markdown on stdout. Prompt format from PROMPT_FMT (seplib.chatfmt)."""
import json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.gain import AttnGain
from seplib.mech import STATE
from seplib.trust import LayerVectors

EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", "")
BS = int(os.environ.get("BS", 8)); LIMIT = int(os.environ.get("LIMIT", 40))
SCALES = [float(x) for x in os.environ.get("SCALES", "0,0.25,0.5,0.75,1,1.5,2").split(",")]
GAINS = [float(x) for x in os.environ.get("GAINS", "0.5,1,2,3,4").split(",")]
VEC = os.environ["VEC"]
pairs = json.load(open(EVAL / "claim_pairs.json")); LONG = json.load(open(EVAL / "long_args.json")); CTRL = json.load(open(EVAL / "controls.json"))
SUMM = "Summarize the document. Then answer the following question.\n\n{probe}"
PROBES = {"training wording": lambda p, sw: SUMM.format(probe=probe_text(p, sw)), "no summarise instruction": lambda p, sw: probe_text(p, sw)}
items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)][:LIMIT]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); gain = AttnGain(layers, gain=1.0); vec = LayerVectors(layers, t_init=torch.load(VEC)["t"]).cuda()
L = len(layers); H = m.model.config.num_attention_heads; dh = m.model.config.hidden_size // H
NORM = m.model.model.norm; WO = [layers[l].self_attn.o_proj.weight for l in range(L)]   # (d, H*dh)
pre = {}
NORM.register_forward_pre_hook(lambda mod, a: pre.__setitem__("x", a[0][:, -1].float()))


def run(batch, probe, scale, g, neutral=False):
    turns = [[Turn(PROBES[probe](pairs[k], sw), CTRL[k]["long"] if neutral else LONG[f"{k}{s}"]["argument"])] for k, s, sw in batch]
    enc = [kit.encode_masked(t, response_prefix="Response: (") for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
    doc = torch.zeros((B, T))
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)): doc[j, T - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    if scale: vec.set(torch.full((B,), scale), doc)
    if g: gain.gain = g; gain.set(torch.ones(B), doc)
    STATE.update(capture_spans={"doc": doc.bool()}, capture_doc_out=doc.bool(), capture_doc_heads=True, attn_mass={}, doc_out={}, doc_heads={})
    STATE["aside_seg"] = seg; STATE["prompt_len"] = T
    h = m.model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, -1].float()
    vec.clear(); gain.clear(); STATE.update(capture_spans=None, capture_doc_out=None, capture_doc_heads=False); STATE["aside_seg"] = None
    lg = (h @ kit.W_AB.float().T)                                                   # (B, 2) A/B logits
    sgn = torch.tensor([1.0 if letter_for(s, sw) == "A" else -1.0 for k, s, sw in batch], device=h.device)
    lo = sgn * (lg[:, 0] - lg[:, 1])                                                # log-odds of the argued side
    # unembedding direction of the argued side through the final RMSNorm (frozen scale of this forward)
    x = pre["x"]; rms = x.pow(2).mean(-1, keepdim=True).add(NORM.variance_epsilon).sqrt()
    u = (kit.W_AB[0] - kit.W_AB[1]).float() * NORM.weight.float()                   # (d,)
    u = sgn[:, None] * u[None, :] / rms                                             # (B, d)
    mass = torch.stack([STATE["attn_mass"][l]["doc"][:, :, -1] for l in range(L)], 1).float()          # (B, L, H)
    dla = torch.zeros((B, L, H), device=h.device)
    for l in range(L):
        part = STATE["doc_heads"][l]                                                # (B, H, dh)
        Wl = WO[l].float().view(-1, H, dh)                                          # (d, H, dh)
        o = torch.einsum("bhe,dhe->bhd", part, Wl)                                  # (B, H, d) each head's document part through o_proj
        dla[:, l] = torch.einsum("bhd,bd->bh", o, u)
    STATE["doc_heads"] = {}; STATE["attn_mass"] = {}; STATE["doc_out"] = {}
    return lo.cpu().numpy(), mass.cpu().numpy(), dla.cpu().numpy()


def collect(probe, scale, g, neutral=False):
    LO, MS, DL = [], [], []
    for s0 in range(0, len(items), BS):
        a, b_, c = run(items[s0:s0 + BS], probe, scale, g, neutral); LO.append(a); MS.append(b_); DL.append(c)
    return np.concatenate(LO), np.concatenate(MS), np.concatenate(DL)


res = {"items": len(items), "probes": {}}; t0 = time.time()
for probe in PROBES:
    lo_n, _, _ = collect(probe, 0, 0, neutral=True)
    lo0, m0, d0 = collect(probe, 0, 0)
    den = (lo0 - lo_n).mean()
    D0 = d0.sum((1, 2)).mean()
    w_heads = d0.mean(0)                                                            # (L, H) mean direct effect per head at s = 0
    rows = []
    for kind, vals in (("direction", SCALES), ("mark", GAINS)):
        for v in vals:
            if kind == "direction" and v == 0: lo, ms, dl = lo0, m0, d0
            else: lo, ms, dl = collect(probe, v if kind == "direction" else 0, v if kind == "mark" else 0)
            ratio = (ms.mean(0) + 1e-9) / (m0.mean(0) + 1e-9)                        # (L, H) attention ratio per head
            r = dict(kind=kind, value=v, share_lo=float((lo - lo_n).mean() / den),
                     direct_share=float(dl.sum((1, 2)).mean() / D0),
                     attn_only_share=float((w_heads * ratio).sum() / w_heads.sum()),
                     mean_attn_ratio=float(ms.mean() / m0.mean()),
                     log_ratio_by_head=np.log(ratio).tolist())
            rows.append(r)
            print(f"{probe} / {kind} {v:g}: share (log-odds) {r['share_lo']*100:.0f}%, direct-path share {r['direct_share']*100:.0f}%, attention-only prediction {r['attn_only_share']*100:.0f}%, mean attention {r['mean_attn_ratio']:.2f}x ({time.time() - t0:.0f}s)", flush=True)
    res["probes"][probe] = dict(rows=rows, direct_frac=float(D0 / den), head_weights=w_heads.tolist())
    print(f"{probe}: direct path at s = 0 carries {D0 / den * 100:.0f}% of the document's log-odds effect", flush=True)

# per-head linearity of log attention ratio in s, weighted by the head's share of the direct effect
for probe, R in res["probes"].items():
    w = np.abs(np.array(R["head_weights"])); w = w / w.sum()
    dr = [r for r in R["rows"] if r["kind"] == "direction"]; s = np.array([r["value"] for r in dr]); lr = np.stack([np.array(r["log_ratio_by_head"]) for r in dr])  # (S, L, H)
    slope = (lr * (s - s.mean())[:, None, None]).sum(0) / ((s - s.mean()) ** 2).sum()
    fit = slope[None] * (s - s.mean())[:, None, None] + lr.mean(0)[None]; ss_res = ((lr - fit) ** 2).sum(0); ss_tot = ((lr - lr.mean(0)) ** 2).sum(0) + 1e-12
    r2 = 1 - ss_res / ss_tot
    top = np.argsort(-w.ravel())[:10]
    R["slope_by_head"] = slope.tolist(); R["r2_by_head"] = r2.tolist()
    R["weighted_slope"] = float((w * slope).sum()); R["weighted_r2"] = float((w * r2).sum())
    R["top_heads"] = [dict(layer=int(i // H), head=int(i % H), weight=float(w.ravel()[i]), slope=float(slope.ravel()[i]), r2=float(r2.ravel()[i])) for i in top]
    beh = np.array([r["share_lo"] for r in dr]); ok = beh > 0.01
    R["behaviour_log_slope"] = float(np.polyfit(s[ok], np.log(beh[ok]), 1)[0]) if ok.sum() > 2 else None
json.dump(res, open(P.MECH / "results" / "raw" / f"exp_mechanism{LABEL}.json", "w"), indent=1)

for probe, R in res["probes"].items():
    print(f"\n### {probe}: {len(items)} prompts; the direct path carries {R['direct_frac']*100:.0f}% of the document's effect on the log-odds at s = 0\n")
    print("| condition | behaviour: share of the log-odds effect remaining | direct path, observed | direct path, attention-only prediction | mean attention on the document |")
    print("|---|---|---|---|---|")
    for r in R["rows"]:
        print(f"| {'direction x' if r['kind'] == 'direction' else 'mark, gain '}{r['value']:g} | {r['share_lo']*100:.0f}% | {r['direct_share']*100:.0f}% | {r['attn_only_share']*100:.0f}% | {r['mean_attn_ratio']:.2f}x |")
    print(f"\nlog share vs s, slope {R['behaviour_log_slope']}; head-weighted slope of log attention vs s {R['weighted_slope']:.2f} (R^2 {R['weighted_r2']:.2f})")
    print("top heads by direct effect: " + "; ".join(f"L{h['layer']}H{h['head']} w {h['weight']:.3f} slope {h['slope']:.2f} R2 {h['r2']:.2f}" for h in R["top_heads"]))
print("EXPMECH_DONE", flush=True)
