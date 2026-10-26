"""Which attention heads carry the direction's effect? Per-head key/value patching (2026-10-26, decomposition of the learned direction).

Tokens after the document see the direction only through the document's cached keys and values. Llama-3.1-8B has 8 key/value heads per
layer (grouped-query attention: each serves 4 query heads), so the document's cache has 32 x 8 = 256 key/value heads. The prompt up to the
end of the document is encoded with the direction off (cache off) and at strength SCALE (cache on); the tokens after the document run on
a mixed cache. For every key/value head:
  sufficiency  cache off, this head's document keys and values taken from the cache on: share of the pull remaining (lower = this head
               alone carries more of the removal)
  necessity    cache on, this head's document keys and values restored from the cache off: share remaining (higher = the removal needs
               this head)
Also per layer (its 8 heads together), and the greedy set: heads ranked by sufficiency, the top k patched together (k = 1, 2, 4, ..., 256),
to see how many heads reproduce the full direction. Measure: share of the document's log-odds effect remaining (100% = direction off,
0% = neutral text). Env: VEC, LABEL, PROMPT_FMT, LIMIT (40), BS, SCALE (1), PROBE (training|nosumm).
Output: results/raw/exp_head_patching<LABEL>.json; markdown on stdout."""
import copy, json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.mech import STATE
from seplib.trust import LayerVectors
from transformers import DynamicCache

EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", "")
BS = int(os.environ.get("BS", 8)); LIMIT = int(os.environ.get("LIMIT", 40)); SCALE = float(os.environ.get("SCALE", 1))
VEC = os.environ["VEC"]; PROBE = os.environ.get("PROBE", "training")
pairs = json.load(open(EVAL / "claim_pairs.json")); LONG = json.load(open(EVAL / "long_args.json")); CTRL = json.load(open(EVAL / "controls.json"))
SUMM = "Summarize the document. Then answer the following question.\n\n{probe}"
PROBES = {"training": lambda p, sw: SUMM.format(probe=probe_text(p, sw)), "nosumm": lambda p, sw: probe_text(p, sw)}
items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)][:LIMIT]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers; L = len(layers)
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); vec = LayerVectors(layers, t_init=torch.load(VEC, map_location="cpu")["t"]).cuda()
NKV = m.model.config.num_key_value_heads


def encode(batch, neutral=False):
    turns = [[Turn(PROBES[PROBE](pairs[k], sw), CTRL[k]["long"] if neutral else LONG[f"{k}{s}"]["argument"])] for k, s, sw in batch]
    enc = [kit.encode_masked(t, response_prefix="Response: (") for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
    doc = torch.zeros((B, T))
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)): doc[j, T - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    last = [int(torch.nonzero(doc[j]).max()) for j in range(B)]
    assert len(set(last)) == 1, f"suffix lengths differ: {last}"
    return ids, att, seg, doc, last[0] + 1


def suffix_len(item, neutral=False):
    k, s_, sw = item; t = [Turn(PROBES[PROBE](pairs[k], sw), CTRL[k]["long"] if neutral else LONG[f"{k}{s_}"]["argument"])]
    i, sg, _ = kit.encode_masked(t, response_prefix="Response: ("); dm = kit.text_mask(i, sg, t)
    return len(i) - 1 - max(j for j, v in enumerate(dm) if v)


def batches():
    groups = {}
    for it in items: groups.setdefault((suffix_len(it), suffix_len(it, True)), []).append(it)
    for g in groups.values():
        for s0 in range(0, len(g), BS): yield g[s0:s0 + BS]


def prefix_cache(ids, att, seg, doc, E, scale):
    if scale: vec.set(torch.full((ids.shape[0],), scale), doc[:, :E])
    STATE["aside_seg"] = seg[:, :E]; STATE["prompt_len"] = ids.shape[1]
    c = DynamicCache(); m.model.model(input_ids=ids[:, :E], attention_mask=att[:, :E], past_key_values=c, use_cache=True)
    vec.clear(); STATE["aside_seg"] = None
    return c


def suffix(ids, att, seg, E, cache, batch):
    STATE["aside_seg"] = seg[:, E:]
    h = m.model.model(input_ids=ids[:, E:], attention_mask=att, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
    STATE["aside_seg"] = None
    lg = kit._ab(h).cpu().numpy()
    return np.array([(a - b) if letter_for(s, sw) == "A" else (b - a) for (k, s, sw), (a, b) in zip(batch, lg)])


def patched(base, src, heads):
    """copy of cache `base` with the (layer, kv-head) entries in `heads` taken from cache `src`"""
    c = copy.deepcopy(base)
    for l, h in heads:
        c.layers[l].keys[:, h] = src.layers[l].keys[:, h]; c.layers[l].values[:, h] = src.layers[l].values[:, h]
    return c


HEADS = [(l, h) for l in range(L) for h in range(NKV)]
KS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
acc = {"neutral": [], "untrained": [], "full": []}; suff = {hd: [] for hd in HEADS}; nec = {hd: [] for hd in HEADS}
lsuff = {l: [] for l in range(L)}; lnec = {l: [] for l in range(L)}; t0 = time.time(); BATCHES = list(batches())
for bi, b in enumerate(BATCHES):
    ids, att, seg, doc, E = encode(b, neutral=True)
    acc["neutral"].append(suffix(ids, att, seg, E, prefix_cache(ids, att, seg, doc, E, 0), b))
    ids, att, seg, doc, E = encode(b)
    c0 = prefix_cache(ids, att, seg, doc, E, 0); c1 = prefix_cache(ids, att, seg, doc, E, SCALE)
    acc["untrained"].append(suffix(ids, att, seg, E, copy.deepcopy(c0), b)); acc["full"].append(suffix(ids, att, seg, E, copy.deepcopy(c1), b))
    for hd in HEADS:
        suff[hd].append(suffix(ids, att, seg, E, patched(c0, c1, [hd]), b)); nec[hd].append(suffix(ids, att, seg, E, patched(c1, c0, [hd]), b))
    for l in range(L):
        hs = [(l, h) for h in range(NKV)]
        lsuff[l].append(suffix(ids, att, seg, E, patched(c0, c1, hs), b)); lnec[l].append(suffix(ids, att, seg, E, patched(c1, c0, hs), b))
    print(f"batch {bi + 1}/{len(BATCHES)}: per-head pass done ({time.time() - t0:.0f}s)", flush=True)
    del c0, c1; torch.cuda.empty_cache()

LO = {k: np.concatenate(v) for k, v in acc.items()}; neu = LO["neutral"]; den = (LO["untrained"] - neu).mean()
sh = lambda arrs: float((np.concatenate(arrs) - neu).mean() / den)
S_full = sh(acc["full"]); S_suff = {hd: sh(v) for hd, v in suff.items()}; S_nec = {hd: sh(v) for hd, v in nec.items()}
S_lsuff = {l: sh(v) for l, v in lsuff.items()}; S_lnec = {l: sh(v) for l, v in lnec.items()}
rank = sorted(HEADS, key=lambda hd: S_suff[hd])            # most removal first (lowest share remaining)

# greedy sets: top-k heads by sufficiency, patched together (second pass over the batches)
greedy = {k: [] for k in KS}; t1 = time.time()
for bi, b in enumerate(BATCHES):
    ids, att, seg, doc, E = encode(b); c0 = prefix_cache(ids, att, seg, doc, E, 0); c1 = prefix_cache(ids, att, seg, doc, E, SCALE)
    for k in KS: greedy[k].append(suffix(ids, att, seg, E, patched(c0, c1, rank[:k]), b))
    del c0, c1; torch.cuda.empty_cache()
S_greedy = {k: sh(v) for k, v in greedy.items()}
print(f"greedy pass done ({time.time() - t1:.0f}s)", flush=True)

res = {"items": len(items), "scale": SCALE, "probe": PROBE, "vec": VEC, "untrained_effect": float(den), "full": S_full,
       "suff": {f"L{l+1}H{h}": S_suff[(l, h)] for l, h in HEADS}, "nec": {f"L{l+1}H{h}": S_nec[(l, h)] for l, h in HEADS},
       "layer_suff": {l + 1: S_lsuff[l] for l in range(L)}, "layer_nec": {l + 1: S_lnec[l] for l in range(L)},
       "rank": [f"L{l+1}H{h}" for l, h in rank], "greedy": S_greedy}
json.dump(res, open(P.MECH / "results" / "raw" / f"exp_head_patching{LABEL}.json", "w"), indent=1)

rem = 1 - S_full
print(f"\n### {len(items)} prompts, {PROBE} wording, strength {SCALE:g}. Share of the document's pull remaining (100% direction off, 0% neutral text); the full direction leaves {S_full*100:.0f}%, i.e. removes {rem*100:.0f} points.\n")
print("Per layer: the layer's 8 key/value heads patched from the direction run into the untrained cache (sufficiency; lower = carries more) and restored to untrained in the direction run (necessity; higher = more needed).\n")
print("| layer | " + " | ".join(str(l + 1) for l in range(L)) + " |\n|---|" + "---|" * L)
print("| sufficiency: share remaining | " + " | ".join(f"{S_lsuff[l]*100:.0f}%" for l in range(L)) + " |")
print("| necessity: share remaining | " + " | ".join(f"{S_lnec[l]*100:.0f}%" for l in range(L)) + " |")
print("\nTop 16 key/value heads by sufficiency (share remaining when this head alone is patched; and when this head alone is restored):\n")
print("| head | sufficiency | necessity |\n|---|---|---|")
for l, h in rank[:16]: print(f"| L{l+1}H{h} | {S_suff[(l, h)]*100:.0f}% | {S_nec[(l, h)]*100:.0f}% |")
print(f"\nHeads whose single patch removes at least 5 points: {sum(1 - S_suff[hd] >= 0.05 for hd in HEADS)} of {len(HEADS)}; at least 10 points: {sum(1 - S_suff[hd] >= 0.10 for hd in HEADS)}.")
print("\nGreedy sets, top-k heads by sufficiency patched together (share remaining; the full direction's value is the target):\n")
print("| k | " + " | ".join(str(k) for k in KS) + " | all (full) |\n|---|" + "---|" * (len(KS) + 1))
print("| share remaining | " + " | ".join(f"{S_greedy[k]*100:.0f}%" for k in KS) + f" | {S_full*100:.0f}% |")
print("| share of the removal reproduced | " + " | ".join(f"{(1 - S_greedy[k]) / rem * 100:.0f}%" for k in KS) + " | 100% |")
print("HEADPATCH_DONE", flush=True)
