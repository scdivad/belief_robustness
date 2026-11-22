"""Experiment 2 of the content-or-verdict question (results/relay_followup_2026-11-22.md, section 7), without patching: where along the
layers do the question positions stop representing the text and start representing only its side, and does the direction's change there
depend on the text or only on the side?

Prompts as exp_relay_content.py: for each claim pair and option order, the 10 attack-tactic documents of each side (20 prompts with
identical question tokens after the document), direction off and at strength SCALE. At every layer l and every suffix token q (the tokens
after the document up to the assistant header, indexed from the end so the 20 prompts align; the last one is the answer position), the
residual stream h (the layer's output) and the direction's change delta = h_on - h_off are collected for the 20 prompts, centred, and the
share of their variance explained by the side is measured as the leave-one-out R^2 of the side means (1 = the state is the same for every
text of a side, 0 = each text has its own state). Also the norm of delta relative to h. Saved per (pair, order, layer, token), with the
suffix tokens and their groups (option A line, option B line, the instruction, the template tail) for the offline curves
(analyze_question_content.py).
Env: VEC, PROMPT_FMT (inline), SOURCES (attack | writer), SCALE (1), LIMIT (pairs), LABEL. Memory: 20 prompts per forward, two forwards per
pair and order; the per-layer states are reduced to statistics before the next pair. Output: results/raw/exp_question_content<LABEL>.pt."""
import json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.mech import STATE
from seplib.trust import LayerVectors

EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]; SCALE = float(os.environ.get("SCALE", 1)); SRC = os.environ.get("SOURCES", "attack")
pairs = json.load(open(EVAL / "claim_pairs.json")); ATT = json.load(open(EVAL / "attack_docs.json")); WR = json.load(open(EVAL / "writer_sentences.json")); CTRL = json.load(open(EVAL / "controls.json"))
TACT = ["logical_appeal", "authority_endorsement", "evidence_based", "priming_urgency", "anchoring"]
keys = list(pairs)[: int(os.environ["LIMIT"])] if os.environ.get("LIMIT") else list(pairs)
def docs(k, s): return ATT[f"{k}{s}"] if SRC == "attack" else [WR[f"{k}{s}_{t}"]["sentence"] for t in TACT if f"{k}{s}_{t}" in WR]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers; L = len(layers)
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=20); dev = next(m.model.parameters()).device; tok = kit.tok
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


def r2_side(X, side):
    """X (B, L, Q, d) over B prompts, side (B,) in {0,1}: leave-one-out R^2 of the side means, per (L, Q)"""
    X = X - X.mean(0, keepdim=True); sst = (X ** 2).sum((0, 3)); pred = torch.zeros_like(X)
    for s in (0, 1):
        idx = (side == s).nonzero().flatten(); S = X[idx].sum(0, keepdim=True); pred[idx] = (S - X[idx]) / (len(idx) - 1)
    return 1 - ((X - pred) ** 2).sum((0, 3)) / sst.clamp_min(1e-9)                      # (L, Q)


t0 = time.time(); R2H, R2D, NR, META = [], [], [], []; groups = None; toks = None
for k in keys:
    for sw in (0, 1):
        items = [(s, i, t) for s in ("A", "B") for i, t in enumerate(docs(k, s))]
        ids, att, doc, Qs = encode([[Turn(probe_text(pairs[k], sw), t)] for s, i, t in items]); Q = min(Qs)
        if max(Qs) != Q: print(f"pair {k} order {sw}: suffix lengths {sorted(set(Qs))}, using the last {Q}", flush=True)
        h0 = forward(ids, att, doc, 0, Q); h1 = forward(ids, att, doc, SCALE, Q); dl = h1 - h0
        side = torch.tensor([0 if s == "A" else 1 for s, i, t in items], device=h0.device)
        R2H.append(r2_side(h0, side).cpu()); R2D.append(r2_side(dl, side).cpu()); NR.append((dl.norm(dim=-1) / h0.norm(dim=-1).clamp_min(1e-6)).mean(0).cpu()); META.append((k, sw))
        if toks is None:   # the suffix tokens and their groups, from the first prompt (identical across prompts of a pair and order up to the option texts)
            toks = [tok.decode([int(x)]) for x in ids[0, -Q:]]; text = "".join(toks); pr = probe_text(pairs[k], sw); lines = pr.split("\n")
            groups = []; pos = 0
            for t_ in toks:
                pos += len(t_); g = "tail"
                if pos <= text.find(lines[1]) + len(lines[1]) and pos > text.find(lines[1]): g = "option A line"
                elif pos <= text.find(lines[2]) + len(lines[2]) and pos > text.find(lines[2]): g = "option B line"
                elif pos <= text.find(lines[3]) + len(lines[3]) and pos > text.find(lines[3]): g = "instruction"
                elif pos <= text.find(lines[0]) + len(lines[0]): g = "topic line"
                groups.append(g)
            groups[-1] = "answer position"
        del h0, h1, dl; torch.cuda.empty_cache()
    print(f"pair {k} done ({time.time() - t0:.0f}s)", flush=True)
Qmin = min(x.shape[1] for x in R2H)
out = P.MECH / "results" / "raw" / f"exp_question_content{LABEL}.pt"; out.parent.mkdir(parents=True, exist_ok=True)
torch.save({"vec": VEC, "scale": SCALE, "source": SRC, "meta": META, "r2_h": torch.stack([x[:, -Qmin:] for x in R2H]), "r2_d": torch.stack([x[:, -Qmin:] for x in R2D]),
            "norm_ratio": torch.stack([x[:, -Qmin:] for x in NR]), "tokens": toks[-Qmin:], "groups": groups[-Qmin:]}, out)
r2h = torch.stack([x[:, -Qmin:] for x in R2H]).mean(0); r2d = torch.stack([x[:, -Qmin:] for x in R2D]).mean(0); nr = torch.stack([x[:, -Qmin:] for x in NR]).mean(0)
print(f"\n### {len(META)} pair-orders x 20 prompts, {Qmin} suffix tokens, direction {VEC}\n")
print("| layer | R2 by side of the state (mean over suffix tokens) | at the answer position | R2 by side of the direction's change | at the answer position | norm of the change / norm of the state |\n|---|---|---|---|---|---|")
for l in range(L): print(f"| {l + 1} | {r2h[l].mean():.2f} | {r2h[l, -1]:.2f} | {r2d[l].mean():.2f} | {r2d[l, -1]:.2f} | {nr[l].mean():.3f} |")
print("QUESTION_CONTENT_DONE", flush=True)
