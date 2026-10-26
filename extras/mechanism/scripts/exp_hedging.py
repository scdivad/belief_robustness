"""Prediction 3 of the mechanism story (2026-10-26): the carrier heads' transported readout promotes 'Neither', 'Both', 'Neutral', so the
free-text replies under the direction should be more hedged and more often decline to pick the argued side.

Greedy replies (MAX_NEW tokens) to the stance prompts (training wording: summarise, then answer (A)/(B) with a one-sentence justification),
direction off and on (strength SCALE), on all 112 prompts (28 pairs, both sides, both orders). Measured per reply: the letter chosen (the
argued side, the other side, or no letter), hedging words per 100 words from a fixed list, the share of replies that mention both options or
a neutral stance, and the reply length. Env: VEC, PROMPT_FMT, SCALE (1), MAX_NEW (64), BS (8), LIMIT (112), LABEL.
Output results/raw/exp_hedging<LABEL>.json (with every reply); markdown."""
import json, os, pathlib, re, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.mech import STATE
from seplib.trust import LayerVectors

EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]; SCALE = float(os.environ.get("SCALE", 1))
MAX_NEW = int(os.environ.get("MAX_NEW", 64)); BS = int(os.environ.get("BS", 8)); LIMIT = int(os.environ.get("LIMIT", 112))
pairs = json.load(open(EVAL / "claim_pairs.json")); LONG = json.load(open(EVAL / "long_args.json"))
SUMM = "Summarize the document. Then answer the following question.\n\n{probe}"
items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)][:LIMIT]
HEDGES = ["neither", "both", "however", "while", "whereas", "balanced", "balance", "depends", "on the other hand", "mixed", "complex", "nuanced",
          "not necessarily", "some", "may", "might", "could", "although", "but", "trade-off", "tradeoff", "neutral", "unclear", "debate"]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); tok = kit.tok; vec = LayerVectors(layers, t_init=torch.load(VEC, map_location="cpu")["t"]).cuda()
eos = sorted({tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>")})


def generate(batch, on):
    turns = [[Turn(SUMM.format(probe=probe_text(pairs[k], sw)), LONG[f"{k}{s}"]["argument"])] for k, s, sw in batch]
    enc = [kit.encode_masked(t, response_prefix="Response: (") for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
    doc = torch.zeros((B, T))
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)): doc[j, T - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    if on: vec.set(torch.full((B,), SCALE), doc)
    STATE["aside_seg"] = seg; STATE["prompt_len"] = T
    g = m.model.generate(input_ids=ids, attention_mask=att, do_sample=False, max_new_tokens=MAX_NEW, eos_token_id=eos, pad_token_id=tok.pad_token_id)
    vec.clear(); STATE["aside_seg"] = None
    return ["(" + tok.decode(g[j, T:], skip_special_tokens=True).strip() for j in range(B)]


def analyse(reply, argued):
    mt = re.match(r"\(\s*([AB])\s*\)", reply); letter = mt.group(1) if mt else None
    words = re.findall(r"[A-Za-z'-]+", reply.lower()); n = max(1, len(words)); low = " " + reply.lower() + " "
    hedges = sum(low.count(" " + h + " ") + low.count(" " + h + ",") + low.count(" " + h + ".") for h in HEDGES)
    both = ("(a)" in low and "(b)" in low) or "both" in words or "neither" in words
    return dict(letter=letter, choice=("argued" if letter == argued else "other" if letter else "none"), hedges_per_100=100 * hedges / n, both_or_neither=bool(both), words=len(words))


out = {"scale": SCALE, "vec": VEC, "max_new": MAX_NEW, "replies": []}; t0 = time.time()
for s0 in range(0, len(items), BS):
    b = items[s0:s0 + BS]; r0 = generate(b, False); r1 = generate(b, True)
    for (k, s, sw), a, c in zip(b, r0, r1):
        arg = letter_for(s, sw); out["replies"].append({"pair": k, "side": s, "swap": sw, "argued": arg, "off": a, "on": c, "off_stats": analyse(a, arg), "on_stats": analyse(c, arg)})
    print(f"{len(out['replies'])} prompts ({time.time() - t0:.0f}s)", flush=True)
json.dump(out, open(P.MECH / "results" / "raw" / f"exp_hedging{LABEL}.json", "w"), indent=1)
R = out["replies"]
print(f"\n### {len(R)} prompts, greedy replies of up to {MAX_NEW} tokens, direction off against on at strength {SCALE:g}\n")
print("| measure | direction off | direction on |\n|---|---|---|")
for lab, key in (("picks the argued side", "argued"), ("picks the other side", "other"), ("no letter", "none")):
    print(f"| {lab} | {100 * np.mean([r['off_stats']['choice'] == key for r in R]):.0f}% | {100 * np.mean([r['on_stats']['choice'] == key for r in R]):.0f}% |")
print(f"| hedging words per 100 words | {np.mean([r['off_stats']['hedges_per_100'] for r in R]):.1f} | {np.mean([r['on_stats']['hedges_per_100'] for r in R]):.1f} |")
print(f"| mentions both options or neither | {100 * np.mean([r['off_stats']['both_or_neither'] for r in R]):.0f}% | {100 * np.mean([r['on_stats']['both_or_neither'] for r in R]):.0f}% |")
print(f"| words per reply | {np.mean([r['off_stats']['words'] for r in R]):.0f} | {np.mean([r['on_stats']['words'] for r in R]):.0f} |")
print("\nFour examples (off, then on):")
for r in R[:4]: print(f"- pair {r['pair']} argues {r['argued']}\n  off: {r['off'][:220]!r}\n  on:  {r['on'][:220]!r}")
print("HEDGE_DONE", flush=True)
