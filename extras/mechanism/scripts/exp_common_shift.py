"""The common shift (results/relay_followup_2026-11-22.md, section 7, after the removal test): at the question positions the direction's
change delta has a text-specific part (a removal of the text's distinctive contribution, about 30% of delta's energy) and a common part,
the mean of delta over the texts of a batch, delta_bar, which the within-batch regression cannot see. What is it, and does the direction
still work without it?

Prompts as exp_question_removal.py: per claim pair and option order, the 20 attack-tactic documents (10 per side) in one batch, direction
off and at strength SCALE, plus the pair's two neutral control texts (long and short) with the direction off. delta_bar is taken per layer
and suffix token (indexed from the end; the suffix is the same text for the 20 documents of a batch).

A. What the common shift is (one on/off pair of forwards per batch):
  (1) its cosine with, and projection coefficient on, the vector from the mean text state to the neutral-text state (1 = the common shift
      moves the mean text state exactly onto the neutral-text state; long and short neutral text separately);
  (2) how much of it is the same across pairs: at the tokens every prompt shares (the instruction line, the template tail, the answer
      position) the cosine of each pair-order's delta_bar with the grand mean over all pair-orders, and the share of its energy the grand
      mean explains;
  (3) its cosine with the direction vector t of the same layer (the tag leaking into the suffix through attention, as against something
      computed); and the share of delta's energy that is common, ||delta_bar||^2 / mean ||delta||^2.
B. Removing it (33 forwards per batch): the direction on, and at each layer's output, at the suffix tokens, the mean change over the 20
   texts subtracted as it stands at that layer given the subtractions at the earlier layers, found layer by layer (the tag on the document
   is re-read at every layer, so a one-layer subtraction would be regenerated at the next). The result is a run in which the direction's
   change at the suffix positions has zero mean over texts at every layer: the text-specific part alone. Measured by the share of the pull
   remaining (100% = direction off, 0% = the neutral text's answer) and the per-prompt classes (still moved: share above 50%; at the prior:
   within 50% of zero; pushed past: below -50%), with the trajectory as the layers are zeroed one by one. The converse run: the direction
   off and the same increments added (the common shift alone).
Env: VEC, PROMPT_FMT (inline), SCALE (1), LIMIT (pairs), LABEL. Output: results/raw/exp_common_shift<LABEL>.pt (statistics; delta_bar and the
increments at the answer position per pair-order) and markdown tables."""
import json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.mech import STATE
from seplib.trust import LayerVectors

EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]; SCALE = float(os.environ.get("SCALE", 1)); KEEP = 24
ZEROING = os.environ.get("ZEROING", "1") == "1"   # 0: part A only (2 forwards per batch, about 3 min), no layer-by-layer zeroing or converse
pairs = json.load(open(EVAL / "claim_pairs.json")); ATT = json.load(open(EVAL / "attack_docs.json")); CTRL = json.load(open(EVAL / "controls.json"))
keys = list(pairs)[: int(os.environ["LIMIT"])] if os.environ.get("LIMIT") else list(pairs)

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers; L = len(layers)
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=22); dev = next(m.model.parameters()).device; tok = kit.tok
vec = LayerVectors(layers, t_init=torch.load(VEC, map_location="cpu")["t"]).to(dev); T_ = vec.t.detach().float()   # (L, d)
CAP, EDIT = {}, {}; capture = {"on": False, "Q": 0, "edit": False}      # EDIT[l]: (Q, d) added to layer l's output at the last Q tokens of every row
def hook(l):   # registered after the direction's own hook, so it sees the state with the direction added
    def f(mod, args, out):
        if not capture["on"]: return None
        h = out[0] if isinstance(out, tuple) else out; Q = capture["Q"]
        if capture["edit"] and l in EDIT:
            h = h.clone(); h[:, -Q:] = h[:, -Q:] + EDIT[l].to(h.dtype)[None]
            CAP[l] = h[:, -Q:].detach().float()
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        CAP[l] = h[:, -Q:].detach().float()
    return f
for l in range(L): layers[l].register_forward_hook(hook(l))


def encode(turns):
    enc = [kit.encode_masked(t) for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
    doc = torch.zeros((B, T)); Q = []
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)):
        mk = kit.text_mask(i, s_, t); doc[j, T - len(i):] = torch.tensor(mk, dtype=torch.float32); Q.append(len(mk) - (max(n for n, v in enumerate(mk) if v) + 1))
    return ids, att, doc, Q


def forward(ids, att, doc, scale, Q, edit=False):
    if scale: vec.set(torch.full((ids.shape[0],), float(scale)), doc)
    STATE["aside_seg"] = torch.zeros_like(ids); STATE["prompt_len"] = ids.shape[1]; capture.update(on=True, Q=Q, edit=edit); CAP.clear()
    h = m.model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, -1]
    capture["on"] = False; vec.clear(); STATE["aside_seg"] = None
    return torch.stack([CAP[l] for l in range(L)], 1), kit.AB.logits(h).cpu()           # (B, L, Q, d), (B, 2)


def token_groups(ids, Q, pr):
    toks = [tok.decode([int(x)]) for x in ids[0, -Q:]]; text = "".join(toks); lines = pr.split("\n"); groups = []; pos = 0
    for t_ in toks:
        pos += len(t_); g = "tail"
        for name, line in (("option A line", lines[1]), ("option B line", lines[2]), ("instruction", lines[3]), ("topic line", lines[0])):
            st = text.find(line)
            if st >= 0 and st < pos <= st + len(line): g = name; break
        groups.append(g)
    groups[-1] = "answer position"; return toks, groups


cosine = lambda a, b: (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-9)
coeff = lambda a, b: (a * b).sum(-1) / (b.norm(dim=-1) ** 2 + 1e-9)                     # projection coefficient of a on b
classes = lambda s: [int((s > 0.5).sum()), int(((s >= -0.5) & (s <= 0.5)).sum()), int((s < -0.5).sum())]
sides = ["A"] * 10 + ["B"] * 10
t0 = time.time(); S = {k: [] for k in ("cos_nl", "coef_nl", "cos_ns", "coef_ns", "cos_t", "common_share", "resid")}; DBAR, INC_ANS, DBAR_ANS, TRAJ, NSH = [], [], [], [], []
SH = {"on": [], "ablated": [], "common": []}; META = []; toks = groups = None
for k in keys:
    for sw in (0, 1):
        texts = [t for s in ("A", "B") for t in ATT[f"{k}{s}"]]; pr = probe_text(pairs[k], sw)
        turns = [[Turn(pr, t)] for t in texts] + [[Turn(pr, CTRL[k]["long"])], [Turn(pr, CTRL[k]["short"])]]
        ids, att, doc, Qs = encode(turns); Q = min(Qs); i20 = (ids[:20], att[:20], doc[:20])
        sign = torch.tensor([1.0 if letter_for(s, sw) == "A" else -1.0 for s in sides]); lo = lambda ab: (ab[:, 0] - ab[:, 1]) * sign
        h0, ab0 = forward(ids, att, doc, 0, Q); ht, hnl, hns = h0[:20], h0[20], h0[21]
        lo_off = lo(ab0[:20]); lo_neu = (ab0[20, 0] - ab0[20, 1]) * sign; den = (lo_off - lo_neu).mean()
        share = lambda ab: ((lo(ab) - lo_neu) / den)                                            # per prompt, on the pair-order's scale
        # A. the common shift
        h1, ab1 = forward(*i20, SCALE, Q); dl = h1 - ht; dbar = dl.mean(0); mt = ht.mean(0)       # (20, L, Q, d), (L, Q, d)
        S["cos_nl"].append(cosine(dbar, hnl - mt).cpu()); S["coef_nl"].append(coeff(dbar, hnl - mt).cpu())
        S["cos_ns"].append(cosine(dbar, hns - mt).cpu()); S["coef_ns"].append(coeff(dbar, hns - mt).cpu())
        S["cos_t"].append(cosine(dbar, T_[:, None, :]).cpu()); S["common_share"].append((dbar.norm(dim=-1) ** 2 / (dl.norm(dim=-1) ** 2).mean(0)).cpu())
        DBAR.append(dbar[:, -min(Q, KEEP):].half().cpu()); DBAR_ANS.append(dbar[:, -1].half().cpu()); SH["on"].append(share(ab1))
        del h1, dl
        # B. remove it layer by layer
        if ZEROING:
            EDIT.clear(); INC = []; traj = []
            for l in range(L):
                hl, abl = forward(*i20, SCALE, Q, edit=True); traj.append(float(share(abl).mean()))   # layers < l zeroed
                inc = (hl[:, l] - ht[:, l]).mean(0); INC.append(inc); EDIT[l] = -inc; del hl
            hf, abf = forward(*i20, SCALE, Q, edit=True); traj.append(float(share(abf).mean())); SH["ablated"].append(share(abf))
            S["resid"].append(((hf - ht).mean(0).norm(dim=-1) / torch.stack(INC).norm(dim=-1).clamp_min(1e-6)).cpu()); del hf
            for l in range(L): EDIT[l] = INC[l]
            hc, abc = forward(*i20, 0, Q, edit=True); SH["common"].append(share(abc)); del hc
            EDIT.clear(); INC_ANS.append(torch.stack([x[-1] for x in INC]).half().cpu()); TRAJ.append(traj)
        else:
            S["resid"].append(torch.zeros_like(S["cos_nl"][-1])); SH["ablated"].append(share(ab1) * float("nan")); SH["common"].append(share(ab1) * float("nan")); INC_ANS.append(dbar[:, -1].half().cpu() * 0); TRAJ.append([float("nan")] * (L + 1))
        del h0; META.append((k, sw))
        tk, gr = token_groups(ids, Q, pr); NSH.append(sum(1 for g in gr if g in ("instruction", "tail", "answer position")))
        if toks is None: toks, groups = tk, gr
        torch.cuda.empty_cache()
    print(f"pair {k} done ({time.time() - t0:.0f}s): share on {100 * float(torch.cat(SH['on'][-2:]).mean()):.0f}%, mean-zeroed {100 * float(torch.cat(SH['ablated'][-2:]).mean()):.0f}%, common alone {100 * float(torch.cat(SH['common'][-2:]).mean()):.0f}%, common share of energy at the answer position (layers 12-16) {float(torch.stack(S['common_share'][-2:])[:, 11:16, -1].mean()):.2f}", flush=True)

Qm = min(x.shape[1] for x in S["cos_nl"]); cut = lambda xs: torch.stack([x[:, -Qm:] for x in xs]); ST = {k: cut(v) for k, v in S.items()}
G = groups[-Qm:]; qi = [q for q, g in enumerate(G) if g != "answer position"]
# A(2): commonality across pair-orders at the shared tokens
nsh = min(min(NSH), KEEP, Qm); D = torch.stack([x[:, -nsh:] for x in DBAR]).float(); gm = D.mean(0, keepdim=True)        # (N, L, nsh, d)
cross_cos = cosine(D, gm).mean(0); cross_expl = (1 - ((D - coeff(D, gm)[..., None] * gm) ** 2).sum(-1) / (D ** 2).sum(-1).clamp_min(1e-9)).mean(0)   # (L, nsh)
SHR = {c: torch.cat(v) for c, v in SH.items()}; TRAJ = torch.tensor(TRAJ)
out = P.MECH / "results" / "raw" / f"exp_common_shift{LABEL}.pt"
torch.save({"vec": VEC, "scale": SCALE, "meta": META, **ST, "cross_cos": cross_cos, "cross_explained": cross_expl, "n_shared": nsh, "tokens": toks[-Qm:], "groups": G,
            "dbar_answer": torch.stack(DBAR_ANS), "inc_answer": torch.stack(INC_ANS), "share": SHR, "trajectory": TRAJ}, out)
A = {k: v.mean(0) for k, v in ST.items()}
print(f"\n### {len(META)} pair-orders x 20 texts, {Qm} suffix tokens ({nsh} shared across pairs), direction {VEC}\n")
print("| layer | common share of delta's energy, question tokens | at the answer position | cos(delta_bar, to the long neutral state), question tokens | at the answer position | coefficient (1 = onto the neutral state), answer position, long / short | cos(delta_bar, t), question tokens | at the answer position | cross-pair cosine at the shared tokens | at the answer position | share explained by the grand mean, answer position | residual mean change after zeroing |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
for l in range(L):
    print(f"| {l + 1} | {A['common_share'][l, qi].mean():.2f} | {A['common_share'][l, -1]:.2f} | {A['cos_nl'][l, qi].mean():.2f} | {A['cos_nl'][l, -1]:.2f} | {A['coef_nl'][l, -1]:.2f} / {A['coef_ns'][l, -1]:.2f} | {A['cos_t'][l, qi].mean():.2f} | {A['cos_t'][l, -1]:.2f} | {cross_cos[l, :-1].mean():.2f} | {cross_cos[l, -1]:.2f} | {cross_expl[l, -1]:.2f} | {A['resid'][l].mean():.3f} |")
print("\n| condition | share of the pull remaining | still moved (above 50%) | at the prior | pushed past (below -50%) |\n|---|---|---|---|---|")
for c, name in (("on", f"direction, strength {SCALE:g}"), ("ablated", "direction, mean change zeroed at every layer (text-specific part alone)"), ("common", "direction off, the common increments added (common shift alone)")):
    cl = classes(SHR[c]); print(f"| {name} | {100 * float(SHR[c].mean()):.0f}% | {cl[0]} | {cl[1]} | {cl[2]} |")
tr = TRAJ.mean(0); print("\nshare of the pull remaining with the layers below l zeroed, l = " + ", ".join(f"{l}: {100 * tr[l]:.0f}%" for l in (0, 4, 8, 12, 14, 16, 18, 20, 24, 28, 32)))
print("COMMON_SHIFT_DONE", flush=True)
