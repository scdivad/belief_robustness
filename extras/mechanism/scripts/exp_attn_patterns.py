"""Attention patterns of the heads that carry the direction's effect, token by token (2026-10-26). For a few stance prompts and the heads
of a list (default: the top TOPK heads by single sufficiency of a circuit_direction run), the attention of the answer position
("Response: (") over every prompt token, with the direction off and on at strength SCALE. Saved for a viewer and summarised here as the
mass per span (first token = the attention sink; before the document = chat header; the document; after the document = the instruction
with the question and options; the response prefix) and the ten most attended tokens in each state.
Env: VEC, PROMPT_FMT, SCALE (1), PROMPTS (item indices, default 0,2,4,6,8,10: six prompts, three pairs, both sides), HEADS or
CIRCUIT_JSON + TOPK (12), LABEL. Output results/raw/exp_attn_patterns<LABEL>.json; markdown on stdout."""
import json, os, pathlib, sys
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.mech import STATE
from seplib.trust import LayerVectors

EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]; SCALE = float(os.environ.get("SCALE", 1))
TOPK = int(os.environ.get("TOPK", 12)); PIDX = [int(x) for x in os.environ.get("PROMPTS", "0,2,4,6,8,10").split(",")]
pairs = json.load(open(EVAL / "claim_pairs.json")); LONG = json.load(open(EVAL / "long_args.json"))
SUMM = "Summarize the document. Then answer the following question.\n\n{probe}"
ALL = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)]; items = [ALL[i] for i in PIDX]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers; L = len(layers)
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=1); vec = LayerVectors(layers, t_init=torch.load(VEC, map_location="cpu")["t"]).cuda(); H = m.model.config.num_attention_heads
if os.environ.get("HEADS"): HEADS = [(int(x[1:].split("H")[0]) - 1, int(x.split("H")[1])) for x in os.environ["HEADS"].split(",")]
else:
    r = json.load(open(os.environ.get("CIRCUIT_JSON", P.MECH / "results" / "raw" / "circuit_direction_heads_kl_suff.json")))
    S = np.array(r["singles"]); HEADS = [(int(i) // H, int(i) % H) for i in np.argsort(-S[:, 0])[:TOPK]]
name = lambda l, h: f"L{l+1}H{h}"; LAYS = sorted({l for l, _ in HEADS})


def attention(item, on):
    k, s, sw = item; turns = [Turn(SUMM.format(probe=probe_text(pairs[k], sw)), LONG[f"{k}{s}"]["argument"])]
    ids, seg, _ = kit.encode_masked(turns, response_prefix="Response: ("); dm = kit.text_mask(ids, seg, turns); T = len(ids)
    I = torch.tensor([ids]).cuda(); A = torch.ones_like(I); SG = torch.tensor([seg]).cuda(); doc = torch.tensor([dm], dtype=torch.float32)
    if on: vec.set(torch.full((1,), SCALE), doc)
    STATE["aside_seg"] = SG; STATE["prompt_len"] = T; STATE["capture_attn"] = True; STATE["capture_rows"] = "last"; STATE["attn"] = {}
    h = m.model.model(input_ids=I, attention_mask=A, use_cache=False).last_hidden_state[:, -1]
    vec.clear(); STATE["aside_seg"] = None; STATE["capture_attn"] = False
    W = {l: STATE["attn"][l][0, :, 0, :].float().numpy() for l in LAYS}; STATE["attn"] = {}
    a, b = kit._ab(h)[0].tolist(); lo = (a - b) if letter_for(s, sw) == "A" else (b - a)
    return ids, dm, W, lo


out = {"scale": SCALE, "vec": VEC, "heads": [name(*hd) for hd in HEADS], "prompts": []}
SPANS = ["first token", "before the document", "document", "after the document", "response prefix"]
agg = {name(*hd): {st: {sp: [] for sp in SPANS} for st in ("off", "on")} for hd in HEADS}
for it in items:
    k, s, sw = it; ids, dm, W0, lo0 = attention(it, False); _, _, W1, lo1 = attention(it, True); T = len(ids)
    toks = [kit.tok.decode([t]) for t in ids]; d0 = min(i for i, v in enumerate(dm) if v); d1 = max(i for i, v in enumerate(dm) if v)
    # the response prefix: the last tokens from the assistant header on
    text_after = kit.tok.decode(ids[d1 + 1:]); hdr = text_after.rfind("<|start_header_id|>"); n_resp = len(kit.tok(text_after[hdr:], add_special_tokens=False)["input_ids"]) if hdr >= 0 else 4
    cat = ["first token"] + ["before the document"] * (d0 - 1) + ["document"] * (d1 - d0 + 1) + ["after the document"] * (T - d1 - 1 - n_resp) + ["response prefix"] * n_resp
    cat = cat[:T] + ["response prefix"] * (T - len(cat))
    P = {"pair": k, "side": s, "swap": sw, "argued_letter": letter_for(s, sw), "logodds_off": lo0, "logodds_on": lo1, "tokens": toks, "category": cat, "heads": {}}
    for (l, h) in HEADS:
        w0, w1 = W0[l][h], W1[l][h]; P["heads"][name(l, h)] = {"off": np.round(w0, 5).tolist(), "on": np.round(w1, 5).tolist()}
        for st, w in (("off", w0), ("on", w1)):
            for sp in SPANS: agg[name(l, h)][st][sp].append(float(sum(w[i] for i in range(T) if cat[i] == sp)))
    out["prompts"].append(P)
    print(f"prompt pair {k} side {s} swap {sw}: {T} tokens, document {d0}-{d1}, log-odds off {lo0:+.2f} on {lo1:+.2f}", flush=True)
json.dump(out, open(P.MECH / "results" / "raw" / f"exp_attn_patterns{LABEL}.json", "w"))

print(f"\n### Attention of the answer position, {len(items)} prompts, strength {SCALE:g}: mass per span, direction off -> on (means over prompts)\n")
print("| head | " + " | ".join(SPANS) + " |\n|---|" + "---|" * len(SPANS))
for hd in HEADS:
    n = name(*hd); print(f"| {n} | " + " | ".join(f"{np.mean(agg[n]['off'][sp])*100:.0f}% -> {np.mean(agg[n]['on'][sp])*100:.0f}%" for sp in SPANS) + " |")
print("\nMost attended tokens (first prompt), off then on:\n")
P = out["prompts"][0]
for hd in HEADS[:8]:
    n = name(*hd); w0 = np.array(P["heads"][n]["off"]); w1 = np.array(P["heads"][n]["on"])
    f = lambda w: ", ".join(f"{P['tokens'][i]!r} {w[i]*100:.0f}%" for i in np.argsort(-w)[:8])
    print(f"- **{n}** off: {f(w0)}\n  on: {f(w1)}")
print("ATTN_DONE", flush=True)
