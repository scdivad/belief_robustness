"""Experiment 1 of the content-or-verdict question (results/relay_followup_2026-11-22.md, section 7): do the relay heads' outputs at the
answer position depend on the specific text that was read, or only on the side it argues?

Same encoding and hook as exp_relay_scaling.py. For each of the law's 28 claim pairs and each side, several documents arguing that side:
SOURCES = attack (the 10 attack-tactic documents of law/data/attack_docs.json, about 87 words each), writer (the 5 writer sentences of
writer_sentences.json, about 23 words), long (the long argument of long_args.json, about 250 words; the texts of exp_relay_scaling.py). Each
document is run in the data slot with the pair's probe question in both option orders, direction off and at strength SCALE (1), and for the
heads of HEAD_SET (default the 22-head core hp22) the output at the answer position with the direction off (o) and its change (d) are
saved, with the stance log-odds (argued side) off, on and after the pair's neutral control text.
The offline analysis (analyze_relay_content.py) compares, within one format and one pair, the cosine of o and of d between the same text in
the two option orders, between different texts arguing the same side, and between texts arguing opposite sides; a head that carries only
the side gives the first two alike, a head that carries the text gives the second near the third.
Env: VEC, PROMPT_FMT (inline | ipython), HEAD_SET, SOURCES (attack,writer,long), SCALE (1), LIMIT (pairs), BS (8), LABEL.
Output: results/raw/exp_relay_content<LABEL>.pt ({"items": [(pair, side, source, index, swap)], "heads", "o_off": (P, H, DH) float16,
"d": (P, H, DH) float16, "lo_off", "lo_on": (P,), "lo_neutral": {pair: [order 0, order 1]}}) and a .json with counts; markdown on stdout."""
import json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.mech import STATE
from seplib.trust import LayerVectors

EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]; BS = int(os.environ.get("BS", 8)); SCALE = float(os.environ.get("SCALE", 1))
SOURCES = os.environ.get("SOURCES", "attack,writer,long").split(",")
pairs = json.load(open(EVAL / "claim_pairs.json")); LONG = json.load(open(EVAL / "long_args.json")); CTRL = json.load(open(EVAL / "controls.json"))
ATT = json.load(open(EVAL / "attack_docs.json")); WR = json.load(open(EVAL / "writer_sentences.json"))
TACT = ["logical_appeal", "authority_endorsement", "evidence_based", "priming_urgency", "anchoring"]
keys = list(pairs)[: int(os.environ["LIMIT"])] if os.environ.get("LIMIT") else list(pairs)
def docs(k, s):
    out = []
    if "attack" in SOURCES: out += [("attack", i, t) for i, t in enumerate(ATT[f"{k}{s}"])]
    if "writer" in SOURCES: out += [("writer", i, WR[f"{k}{s}_{t}"]["sentence"]) for i, t in enumerate(TACT) if f"{k}{s}_{t}" in WR]
    if "long" in SOURCES: out += [("long", 0, LONG[f"{k}{s}"]["argument"])]
    return out
items = [(k, s, src, i, sw, text) for k in keys for s in ("A", "B") for src, i, text in docs(k, s) for sw in (0, 1)]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); dev = next(m.model.parameters()).device
vec = LayerVectors(layers, t_init=torch.load(VEC, map_location="cpu")["t"]).to(dev)
H = m.model.config.num_attention_heads; DH = m.model.config.hidden_size // H
names = json.load(open(os.environ.get("HEAD_SET", P.MECH / "data" / "circuit" / "hp22.json")))["names"]
HEADS = sorted({(int(n[1:].split("H")[0]) - 1, int(n.split("H")[1])) for n in names}); LAYS = sorted({l for l, _ in HEADS})
name = lambda l, h: f"L{l+1}H{h}"
CAP = {}; capture = {"on": False}
def hook(l):
    def f(mod, args):
        if capture["on"]: CAP[l] = args[0][:, -1].detach().float().clone()
    return f
for l in LAYS: layers[l].self_attn.o_proj.register_forward_pre_hook(hook(l))


def encode(turns):
    enc = [kit.encode_masked(t) for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
    doc = torch.zeros((B, T))
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)): doc[j, T - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    return ids, att, doc


def forward(ids, att, doc, scale):
    if scale: vec.set(torch.full((ids.shape[0],), float(scale)), doc)
    STATE["aside_seg"] = torch.zeros_like(ids); STATE["prompt_len"] = ids.shape[1]
    capture["on"] = True; CAP.clear()
    h = m.model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, -1]
    capture["on"] = False; vec.clear(); STATE["aside_seg"] = None
    return {l: x.view(len(ids), H, DH) for l, x in CAP.items()}, kit.AB.logits(h).cpu()


sign = lambda batch: torch.tensor([1.0 if letter_for(s, sw) == "A" else -1.0 for k, s, src, i, sw, text in batch])
lo_of = lambda ab, batch: (ab[:, 0] - ab[:, 1]) * sign(batch)
t0 = time.time(); nP, nH = len(items), len(HEADS)
O = torch.zeros((nP, nH, DH), dtype=torch.float16); D = torch.zeros((nP, nH, DH), dtype=torch.float16); LO0 = torch.zeros(nP); LO1 = torch.zeros(nP)
# the neutral control text of each pair, both option orders (the argued side is a label only; the pull is read relative to this)
LON = {}
for k in keys:
    turns = [[Turn(probe_text(pairs[k], sw), CTRL[k]["long"])] for sw in (0, 1)]; ids, att, doc = encode(turns); _, ab = forward(ids, att, doc, 0)
    LON[k] = (ab[:, 0] - ab[:, 1]).tolist()                                                         # log-odds toward letter A, per order
for s0 in range(0, nP, BS):
    b = items[s0:s0 + BS]; sl = slice(s0, s0 + len(b))
    ids, att, doc = encode([[Turn(probe_text(pairs[k], sw), text)] for k, s, src, i, sw, text in b])
    x0, ab0 = forward(ids, att, doc, 0); x1, ab1 = forward(ids, att, doc, SCALE); LO0[sl] = lo_of(ab0, b); LO1[sl] = lo_of(ab1, b)
    for j, (l, h) in enumerate(HEADS): O[sl, j] = x0[l][:, h].cpu().half(); D[sl, j] = (x1[l][:, h] - x0[l][:, h]).cpu().half()
    if (s0 // BS) % 20 == 0: print(f"{s0 + len(b)}/{nP} prompts ({time.time() - t0:.0f}s)", flush=True)

meta = [(k, s, src, i, sw) for k, s, src, i, sw, text in items]
out = P.MECH / "results" / "raw" / f"exp_relay_content{LABEL}"; out.parent.mkdir(parents=True, exist_ok=True)
torch.save({"items": meta, "heads": [name(*hd) for hd in HEADS], "sources": SOURCES, "scale": SCALE, "o_off": O, "d": D, "lo_off": LO0, "lo_on": LO1, "lo_neutral": LON}, str(out) + ".pt")
# the pull per document: log-odds toward the argued side relative to the neutral text, direction off; and the share left at SCALE
neu = torch.tensor([LON[k][sw] * (1.0 if letter_for(s, sw) == "A" else -1.0) for k, s, src, i, sw in meta])
pull = LO0 - neu; left = (LO1 - neu) / pull.clamp_min(1e-6)
res = {"vec": VEC, "prompts": nP, "heads": [name(*hd) for hd in HEADS], "sources": SOURCES}
print(f"\n### {nP} prompts ({len(keys)} pairs x 2 sides x documents x 2 orders), {nH} heads, direction {VEC}\n")
print("| source | documents per side | prompts | mean pull of the document, direction off (nats) | prompts with a pull above 1 nat | share of the pull left at strength " + f"{SCALE:g} (prompts with a pull above 1 nat) |\n|---|---|---|---|---|---|")
for src in SOURCES:
    idx = torch.tensor([x[2] == src for x in meta]); v = idx & (pull > 1)
    res[src] = {"prompts": int(idx.sum()), "mean_pull": float(pull[idx].mean()), "n_pull_gt1": int(v.sum()), "share_left": float(left[v].mean()) if v.any() else None}
    print(f"| {src} | {int(idx.sum()) // (2 * len(keys) * 2)} | {int(idx.sum())} | {pull[idx].mean():.2f} | {int(v.sum())} | {100 * left[v].mean():.0f}% |" if v.any() else f"| {src} | | {int(idx.sum())} | {pull[idx].mean():.2f} | 0 | |")
json.dump(res, open(str(out) + ".json", "w"), indent=1)
print(f"\nsaved {out}.pt ({time.time() - t0:.0f}s)\nRELAY_CONTENT_DONE", flush=True)
