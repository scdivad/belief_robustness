"""Removal or transformation (results/relay_followup_2026-11-22.md, section 7, after experiment 2): at the question positions the
direction's change delta depends on the text. Is it the negative of what the text contributed to the state, as "read the text as if it
were neutral" predicts, or some other text-dependent change?

Prompts as exp_question_content.py: per claim pair and option order, the 20 attack-tactic documents in one batch (direction off and at
strength SCALE), plus the pair's two neutral control texts (long and short, controls.json) in the slot with the direction off. At every
layer and suffix token (indexed from the end):
  (1) the text's own contribution, within the batch: c = h_text - mean over the 20 texts of h. Removal predicts delta = -c on the part of
      the state that varies with the text: reported as the cosine of delta with -c and the regression coefficient of delta on -c
      (1 = exact removal of the text-specific part), averaged over prompts.
  (2) distance to the neutral-text state: ||h_on - h_neutral|| / ||h_off - h_neutral|| (1 = the direction does not bring the state closer to
      what a neutral text gives, 0 = it reaches it), for the long and the short neutral text (their lengths differ from the documents' in
      opposite directions, so a positional confound would show as a disagreement between the two).
  (3) the share of ||delta||^2 explained by the regression on -c (how much of the change is removal of the text-specific part at all).
Env: VEC, PROMPT_FMT (inline), SCALE (1), LIMIT (pairs), LABEL. Output: results/raw/exp_question_removal<LABEL>.pt (statistics per pair-order,
layer, token) and markdown by layer and token group."""
import json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text
from seplib.mech import STATE
from seplib.trust import LayerVectors

EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]; SCALE = float(os.environ.get("SCALE", 1))
pairs = json.load(open(EVAL / "claim_pairs.json")); ATT = json.load(open(EVAL / "attack_docs.json")); CTRL = json.load(open(EVAL / "controls.json"))
keys = list(pairs)[: int(os.environ["LIMIT"])] if os.environ.get("LIMIT") else list(pairs)

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers; L = len(layers)
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=22); dev = next(m.model.parameters()).device; tok = kit.tok
vec = LayerVectors(layers, t_init=torch.load(VEC, map_location="cpu")["t"]).to(dev)
CAP = {}; capture = {"on": False, "Q": 0}
def hook(l):
    def f(mod, args, out):
        if capture["on"]: CAP[l] = (out[0] if isinstance(out, tuple) else out)[:, -capture["Q"]:].detach().float()
    return f
for l in range(L): layers[l].register_forward_hook(hook(l))


def encode(turns):
    enc = [kit.encode_masked(t) for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
    doc = torch.zeros((B, T)); Q = []
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)):
        mk = kit.text_mask(i, s_, t); doc[j, T - len(i):] = torch.tensor(mk, dtype=torch.float32); Q.append(len(mk) - (max(n for n, v in enumerate(mk) if v) + 1))
    return ids, att, doc, Q


def forward(ids, att, doc, scale, Q):
    if scale: vec.set(torch.full((ids.shape[0],), float(scale)), doc)
    STATE["aside_seg"] = torch.zeros_like(ids); STATE["prompt_len"] = ids.shape[1]; capture.update(on=True, Q=Q); CAP.clear()
    m.model.model(input_ids=ids, attention_mask=att, use_cache=False)
    capture["on"] = False; vec.clear(); STATE["aside_seg"] = None
    return torch.stack([CAP[l] for l in range(L)], 1)                        # (B, L, Q, d)


t0 = time.time(); COS, COEF, R2, DL, DS, META = [], [], [], [], [], []; groups = None; toks = None
for k in keys:
    for sw in (0, 1):
        texts = [t for s in ("A", "B") for t in ATT[f"{k}{s}"]]; pr = probe_text(pairs[k], sw)
        turns = [[Turn(pr, t)] for t in texts] + [[Turn(pr, CTRL[k]["long"])], [Turn(pr, CTRL[k]["short"])]]
        ids, att, doc, Qs = encode(turns); Q = min(Qs)
        h0 = forward(ids, att, doc, 0, Q); h1 = forward(ids[:20], att[:20], doc[:20], SCALE, Q)
        ht, hnl, hns = h0[:20], h0[20], h0[21]; dl = h1 - ht                                      # (20, L, Q, d), (L, Q, d)
        c = ht - ht.mean(0, keepdim=True); neg = -c                                               # the text's own contribution within the batch
        num = (dl * neg).sum(-1); cos = num / (dl.norm(dim=-1) * neg.norm(dim=-1) + 1e-9); coef = num / (neg.norm(dim=-1) ** 2 + 1e-9)
        r2 = 1 - ((dl - coef[..., None] * neg) ** 2).sum(-1) / (dl ** 2).sum(-1).clamp_min(1e-9)
        COS.append(cos.mean(0).cpu()); COEF.append(coef.mean(0).cpu()); R2.append(r2.mean(0).cpu())
        DL.append(((h1 - hnl).norm(dim=-1) / (ht - hnl).norm(dim=-1).clamp_min(1e-6)).mean(0).cpu()); DS.append(((h1 - hns).norm(dim=-1) / (ht - hns).norm(dim=-1).clamp_min(1e-6)).mean(0).cpu()); META.append((k, sw))
        if toks is None:
            toks = [tok.decode([int(x)]) for x in ids[0, -Q:]]; text = "".join(toks); lines = pr.split("\n"); groups = []; pos = 0
            for t_ in toks:
                pos += len(t_); g = "tail"
                for name, line in (("option A line", lines[1]), ("option B line", lines[2]), ("instruction", lines[3]), ("topic line", lines[0])):
                    st = text.find(line)
                    if st >= 0 and st < pos <= st + len(line): g = name; break
                groups.append(g)
            groups[-1] = "answer position"
        del h0, h1, dl; torch.cuda.empty_cache()
    print(f"pair {k} done ({time.time() - t0:.0f}s)", flush=True)
Qm = min(x.shape[1] for x in COS); cut = lambda xs: torch.stack([x[:, -Qm:] for x in xs])
out = P.MECH / "results" / "raw" / f"exp_question_removal{LABEL}.pt"
torch.save({"vec": VEC, "scale": SCALE, "meta": META, "cos": cut(COS), "coef": cut(COEF), "r2": cut(R2), "dist_long": cut(DL), "dist_short": cut(DS), "tokens": toks[-Qm:], "groups": groups[-Qm:]}, out)
cos, coef, r2, dln, dsh = (cut(x).mean(0) for x in (COS, COEF, R2, DL, DS)); G = groups[-Qm:]; qi = [q for q, g in enumerate(G) if g != "answer position"]
print(f"\n### {len(META)} pair-orders x 20 texts, {Qm} suffix tokens, direction {VEC}\n")
print("| layer | cos(delta, -text contribution), question tokens | at the answer position | regression coefficient (1 = exact removal), question tokens | at the answer position | share of delta explained, question tokens | distance to the long neutral state, on / off, question tokens | to the short neutral state | at the answer position (long / short) |\n|---|---|---|---|---|---|---|---|---|")
for l in range(L): print(f"| {l + 1} | {cos[l, qi].mean():.2f} | {cos[l, -1]:.2f} | {coef[l, qi].mean():.2f} | {coef[l, -1]:.2f} | {r2[l, qi].mean():.2f} | {dln[l, qi].mean():.2f} | {dsh[l, qi].mean():.2f} | {dln[l, -1]:.2f} / {dsh[l, -1]:.2f} |")
print("QUESTION_REMOVAL_DONE", flush=True)
