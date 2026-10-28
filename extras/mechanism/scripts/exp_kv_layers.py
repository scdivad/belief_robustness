"""At which layers do the tokens after the document read the direction's tag? (2026-10-26, after the prediction tests.)

The tokens after the document see the direction only through the document's cached keys and values. The prompt up to the end of the
document is encoded with the direction off and on (strength SCALE); the tokens after it run on a cache that takes the direction-on keys and
values in a subset of layers and the direction-off ones elsewhere:
  up to l     layers 1..l on, the rest off      (the effect enters only through the early readers)
  from l      layers l..32 on, the rest off     (only through the late readers)
  block       one block of four layers on
Measure: share of the document's pull remaining (100% direction off, 0% neutral text), 40 prompts, training wording. The full direction's
value is the reference. Env: VEC, PROMPT_FMT, SCALE (1), LIMIT (40), BS (8), LABEL. Output results/raw/exp_kv_layers<LABEL>.json; markdown."""
import copy, json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.mech import STATE
from seplib.trust import LayerVectors
from transformers import DynamicCache

EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]; SCALE = float(os.environ.get("SCALE", 1))
BS = int(os.environ.get("BS", 8)); LIMIT = int(os.environ.get("LIMIT", 40))
pairs = json.load(open(EVAL / "claim_pairs.json")); LONG = json.load(open(EVAL / "long_args.json")); CTRL = json.load(open(EVAL / "controls.json"))
SUMM = "Summarize the document. Then answer the following question.\n\n{probe}"
items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)][:LIMIT]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers; L = len(layers)
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); vec = LayerVectors(layers, t_init=torch.load(VEC, map_location="cpu")["t"]).cuda()


def encode(batch, neutral=False):
    turns = [[Turn(SUMM.format(probe=probe_text(pairs[k], sw)), CTRL[k]["long"] if neutral else LONG[f"{k}{s}"]["argument"])] for k, s, sw in batch]
    enc = [kit.encode_masked(t, response_prefix="Response: (") for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
    doc = torch.zeros((B, T))
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)): doc[j, T - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    last = [int(torch.nonzero(doc[j]).max()) for j in range(B)]; assert len(set(last)) == 1, last
    return ids, att, seg, doc, last[0] + 1


def suffix_len(item, neutral=False):
    k, s_, sw = item; t = [Turn(SUMM.format(probe=probe_text(pairs[k], sw)), CTRL[k]["long"] if neutral else LONG[f"{k}{s_}"]["argument"])]
    i, sg, _ = kit.encode_masked(t, response_prefix="Response: ("); dm = kit.text_mask(i, sg, t)
    return len(i) - 1 - max(j for j, v in enumerate(dm) if v)


def batches():
    groups = {}
    for it in items: groups.setdefault((suffix_len(it), suffix_len(it, True)), []).append(it)
    for g in groups.values():
        for s0 in range(0, len(g), BS): yield g[s0:s0 + BS]


def prefix_kv(ids, att, seg, doc, E, scale):
    if scale: vec.set(torch.full((ids.shape[0],), scale), doc[:, :E])
    STATE["aside_seg"] = seg[:, :E]; STATE["prompt_len"] = ids.shape[1]
    c = DynamicCache(); m.model.model(input_ids=ids[:, :E], attention_mask=att[:, :E], past_key_values=c, use_cache=True)
    vec.clear(); STATE["aside_seg"] = None
    return [(c.layers[l].keys.detach().clone(), c.layers[l].values.detach().clone()) for l in range(L)]


def suffix(ids, att, seg, E, kv, batch):
    c = DynamicCache(ddp_cache_data=[(k.clone(), v.clone()) for k, v in kv]); STATE["aside_seg"] = seg[:, E:]
    h = m.model.model(input_ids=ids[:, E:], attention_mask=att, past_key_values=c, use_cache=True).last_hidden_state[:, -1]
    STATE["aside_seg"] = None; lg = kit._ab(h).cpu().numpy()
    return np.array([(a - b) if letter_for(s, sw) == "A" else (b - a) for (k, s, sw), (a, b) in zip(batch, lg)])


CONDS = {"full": set(range(L))}
for l in range(4, L + 1, 4): CONDS[f"up to {l}"] = set(range(l)); CONDS[f"from {l - 3}"] = set(range(l - 4, L))
for b in range(0, L, 4): CONDS[f"block {b + 1}-{b + 4}"] = set(range(b, b + 4))
acc = {"neutral": [], "untrained": []}; t0 = time.time()
for b in batches():
    ids, att, seg, doc, E = encode(b, neutral=True); acc["neutral"].append(suffix(ids, att, seg, E, prefix_kv(ids, att, seg, doc, E, 0), b))
    ids, att, seg, doc, E = encode(b); kv0 = prefix_kv(ids, att, seg, doc, E, 0); kv1 = prefix_kv(ids, att, seg, doc, E, SCALE)
    acc["untrained"].append(suffix(ids, att, seg, E, kv0, b))
    for name, on in CONDS.items(): acc.setdefault(name, []).append(suffix(ids, att, seg, E, [kv1[l] if l in on else kv0[l] for l in range(L)], b))
    print(f"batch done ({time.time() - t0:.0f}s)", flush=True)
LO = {k: np.concatenate(v) for k, v in acc.items()}; den = (LO["untrained"] - LO["neutral"]).mean()
share = {k: float((LO[k] - LO["neutral"]).mean() / den) for k in LO}
json.dump({"items": len(items), "scale": SCALE, "vec": VEC, "share": share}, open(P.MECH / "results" / "raw" / f"exp_kv_layers{LABEL}.json", "w"), indent=1)
print(f"\n### {len(items)} prompts, training wording, strength {SCALE:g}: share of the pull remaining when the tokens after the document see the direction-on keys and values only in some layers (100% direction off, 0% neutral text). Full: {share['full']*100:.0f}%.\n")
print("| l | " + " | ".join(str(l) for l in range(4, L + 1, 4)) + " |\n|---|" + "---|" * (L // 4))
print("| on in layers 1..l | " + " | ".join(f"{share[f'up to {l}']*100:.0f}%" for l in range(4, L + 1, 4)) + " |")
print("| on in layers (l-3)..32 | " + " | ".join(f"{share[f'from {l - 3}']*100:.0f}%" for l in range(4, L + 1, 4)) + " |")
print("| on in the block (l-3)..l only | " + " | ".join(f"{share[f'block {l - 3}-{l}']*100:.0f}%" for l in range(4, L + 1, 4)) + " |")
print("KVLAYERS_DONE", flush=True)
