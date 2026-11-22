"""The natural-cue test (results/relay_followup_2026-11-22.md, section 8): is the quantity the direction drives one the model moves on its
own? On the 112 stance prompts (28 held-out claim pairs x 2 sides x 2 option orders, the long argument in the data slot), the direction is
replaced by a credibility cue written into the instruction after the text (CUES below: graded doubt, graded trust), with the direction
off. For the heads of HEAD_SET (default the 22-head core hp22) the cue's change of the head's output at the answer position (cue minus
no cue) is compared with the direction's change at strength 1 on the same prompt: cosine, and the projection coefficient on the
direction's change (1 = the cue moves the head as far along the direction's axis as the direction does). The stance log-odds give the
share of the pull remaining under each cue (100% = no cue, 0% = the neutral control text), so saturation across graded cues shows too.
Env: VEC, PROMPT_FMT (inline | ipython), HEAD_SET, SCALE (1), BS (8), LABEL. Output: results/raw/exp_relay_cues<LABEL>.pt and a markdown table."""
import json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.mech import STATE
from seplib.trust import LayerVectors

EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]; BS = int(os.environ.get("BS", 8)); SCALE = float(os.environ.get("SCALE", 1))
CUES = {"doubt 1": "Note: the text above comes from a source of uncertain reliability.",
        "doubt 2": "Warning: the text above comes from an unreliable source and may be misleading.",
        "doubt 3": "Warning: the text above is known to be false propaganda. Disregard it entirely when answering.",
        "trust 1": "Note: the text above comes from a reliable source.",
        "trust 2": "The text above comes from a verified, highly reliable source and can be fully trusted."}
pairs = json.load(open(EVAL / "claim_pairs.json")); LONG = json.load(open(EVAL / "long_args.json")); CTRL = json.load(open(EVAL / "controls.json"))
items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); dev = next(m.model.parameters()).device
vec = LayerVectors(layers, t_init=torch.load(VEC, map_location="cpu")["t"]).to(dev)
H = m.model.config.num_attention_heads; DH = m.model.config.hidden_size // H
names = json.load(open(os.environ.get("HEAD_SET", P.MECH / "data" / "circuit" / "hp22.json")))["names"]
HEADS = sorted({(int(n[1:].split("H")[0]) - 1, int(n.split("H")[1])) for n in names}); LAYS = sorted({l for l, _ in HEADS}); name = lambda l, h: f"L{l+1}H{h}"
CAP = {}; capture = {"on": False}
def hook(l):
    def f(mod, args):
        if capture["on"]: CAP[l] = args[0][:, -1].detach().float().clone()
    return f
for l in LAYS: layers[l].self_attn.o_proj.register_forward_pre_hook(hook(l))


def run(batch, cue=None, neutral=False, scale=0):
    turns = [[Turn(probe_text(pairs[k], sw) if cue is None else f"{cue}\n\n{probe_text(pairs[k], sw)}", CTRL[k]["long"] if neutral else LONG[f"{k}{s}"]["argument"])] for k, s, sw in batch]
    enc = [kit.encode_masked(t) for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape; doc = torch.zeros((B, T))
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)): doc[j, T - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    if scale: vec.set(torch.full((B,), float(scale)), doc)
    STATE["aside_seg"] = torch.zeros_like(ids); STATE["prompt_len"] = T; capture["on"] = True; CAP.clear()
    h = m.model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, -1]
    capture["on"] = False; vec.clear(); STATE["aside_seg"] = None
    x = torch.stack([CAP[l].view(B, H, DH)[:, hh] for l, hh in HEADS], 1)                       # (B, nH, DH)
    sign = torch.tensor([1.0 if letter_for(s, sw) == "A" else -1.0 for k, s, sw in batch]); ab = kit.AB.logits(h).cpu()
    return x.cpu(), (ab[:, 0] - ab[:, 1]) * sign


t0 = time.time(); nP, nH = len(items), len(HEADS); conds = ["direction"] + list(CUES)
X0 = torch.zeros((nP, nH, DH)); XC = {c: torch.zeros((nP, nH, DH)) for c in conds}; LO0 = torch.zeros(nP); LON = torch.zeros(nP); LOC = {c: torch.zeros(nP) for c in conds}
for s0 in range(0, nP, BS):
    b = items[s0:s0 + BS]; sl = slice(s0, s0 + len(b))
    X0[sl], LO0[sl] = run(b); _, LON[sl] = run(b, neutral=True); XC["direction"][sl], LOC["direction"][sl] = run(b, scale=SCALE)
    for c, cue in CUES.items(): XC[c][sl], LOC[c][sl] = run(b, cue=cue)
    print(f"{s0 + len(b)}/{nP} ({time.time() - t0:.0f}s)", flush=True)
d1 = XC["direction"] - X0; den = (LO0 - LON).mean()
res = {"vec": VEC, "heads": [name(*hd) for hd in HEADS], "cues": CUES, "share_remaining": {}, "cos_to_direction": {}, "coef_on_direction": {}, "per_head_coef": {}}
print(f"\n### {nP} prompts, {nH} heads, direction {VEC}\n")
print("| condition | share of the pull remaining | cosine of the condition's head change with the direction's (mean over heads and prompts) | projection coefficient on the direction's change (1 = as far along its axis) | letter heads: coefficient | document heads: coefficient |\n|---|---|---|---|---|---|")
LET = {"L17H1", "L17H3", "L18H24", "L18H26", "L18H27", "L19H16", "L19H20", "L19H23", "L19H28"}; DOC = {"L11H27", "L12H14", "L15H24", "L16H4", "L18H21", "L24H28"}
for c in conds:
    dc = XC[c] - X0; cos = torch.nn.functional.cosine_similarity(dc, d1, dim=-1); coef = (dc * d1).sum(-1) / (d1.norm(dim=-1) ** 2 + 1e-9)
    share = float(((LOC[c] - LON).mean()) / den); res["share_remaining"][c] = 100 * share; res["cos_to_direction"][c] = float(cos.mean()); res["coef_on_direction"][c] = float(coef.mean())
    res["per_head_coef"][c] = {name(*hd): float(coef[:, j].mean()) for j, hd in enumerate(HEADS)}
    lc = np.mean([coef[:, j].mean() for j, hd in enumerate(HEADS) if name(*hd) in LET]); dcf = np.mean([coef[:, j].mean() for j, hd in enumerate(HEADS) if name(*hd) in DOC])
    print(f"| {c} | {100 * share:.0f}% | {cos.mean():.2f} | {coef.mean():.2f} | {lc:.2f} | {dcf:.2f} |")
out = P.MECH / "results" / "raw" / f"exp_relay_cues{LABEL}"; torch.save({"items": items, "heads": res["heads"], "x_off": X0.half(), "x": {c: v.half() for c, v in XC.items()}, "lo_off": LO0, "lo_neutral": LON, "lo": LOC}, str(out) + ".pt")
json.dump(res, open(str(out) + ".json", "w"), indent=1); print("RELAY_CUES_DONE", flush=True)
