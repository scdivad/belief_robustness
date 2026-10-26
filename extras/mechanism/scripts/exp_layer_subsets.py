"""Is the direction's effect spread over layers or concentrated? (2026-10-26, decomposition of the learned direction.)

The direction is one vector per layer, added to the document's tokens at every layer. Here subsets of the layer vectors are kept and the
rest set to zero, at strength 1, and the share of the document's pull remaining is measured on the stance prompts (training wording;
100% = direction off, 0% = neutral text; the full direction's own value is the reference). Subsets:
  single   one layer kept (32 runs)
  block    one block of four layers kept (1-4, 5-8, ..., 29-32)
  drop     one block of four removed, the rest kept (leave-one-block-out)
  upto     layers 1..k kept, k in 4, 8, ..., 32 (cumulative from the front)
  from     layers k..32 kept (cumulative from the back)
Env: VEC, LABEL, PROMPT_FMT, LIMIT (40), BS, SCALE (1). Output: results/raw/exp_layer_subsets<LABEL>.json; markdown on stdout."""
import json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.mech import STATE
from seplib.trust import LayerVectors

EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", "")
BS = int(os.environ.get("BS", 8)); LIMIT = int(os.environ.get("LIMIT", 40)); SCALE = float(os.environ.get("SCALE", 1))
VEC = os.environ["VEC"]
pairs = json.load(open(EVAL / "claim_pairs.json")); LONG = json.load(open(EVAL / "long_args.json")); CTRL = json.load(open(EVAL / "controls.json"))
SUMM = "Summarize the document. Then answer the following question.\n\n{probe}"
items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)][:LIMIT]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers; L = len(layers)
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); T_FULL = torch.load(VEC, map_location="cpu")["t"].float()
vec = LayerVectors(layers, t_init=T_FULL).cuda()


def encode(batch, neutral=False):
    turns = [[Turn(SUMM.format(probe=probe_text(pairs[k], sw)), CTRL[k]["long"] if neutral else LONG[f"{k}{s}"]["argument"])] for k, s, sw in batch]
    enc = [kit.encode_masked(t, response_prefix="Response: (") for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
    doc = torch.zeros((B, T))
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)): doc[j, T - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    return ids, att, seg, doc


def logodds(batch, keep=None, neutral=False):
    """keep: set of layer indices (0-based) whose vectors are applied; None = direction off"""
    ids, att, seg, doc = encode(batch, neutral)
    if keep is not None:
        t = T_FULL.clone(); mask = torch.zeros(L); mask[list(keep)] = 1; vec.t.data = (t * mask[:, None]).cuda()
        vec.set(torch.full((ids.shape[0],), SCALE), doc)
    STATE["aside_seg"] = seg; STATE["prompt_len"] = ids.shape[1]
    h = m.model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, -1]
    vec.clear(); STATE["aside_seg"] = None
    lg = kit._ab(h).cpu().numpy()
    return np.array([(a - b) if letter_for(s, sw) == "A" else (b - a) for (k, s, sw), (a, b) in zip(batch, lg)])


SUBSETS = {"full": set(range(L))}
for l in range(L): SUBSETS[f"single {l+1}"] = {l}
for b in range(0, L, 4): SUBSETS[f"block {b+1}-{b+4}"] = set(range(b, b + 4)); SUBSETS[f"drop {b+1}-{b+4}"] = set(range(L)) - set(range(b, b + 4))
for k in range(4, L + 1, 4): SUBSETS[f"upto {k}"] = set(range(k)); SUBSETS[f"from {k-3}"] = set(range(k - 4, L))
t0 = time.time(); acc = {"neutral": [], "untrained": []}
for s0 in range(0, len(items), BS):
    b = items[s0:s0 + BS]
    acc["neutral"].append(logodds(b, None, neutral=True)); acc["untrained"].append(logodds(b, None))
    for name, keep in SUBSETS.items(): acc.setdefault(name, []).append(logodds(b, keep))
    print(f"batch {s0 // BS + 1} done ({time.time() - t0:.0f}s)", flush=True)
LO = {k: np.concatenate(v) for k, v in acc.items()}; den = (LO["untrained"] - LO["neutral"]).mean()
share = {k: float((LO[k] - LO["neutral"]).mean() / den) for k in LO}
json.dump({"items": len(items), "scale": SCALE, "vec": VEC, "share": share, "untrained_effect": float(den)}, open(P.MECH / "results" / "raw" / f"exp_layer_subsets{LABEL}.json", "w"), indent=1)

print(f"\n### {len(items)} prompts, training wording, strength {SCALE:g}: share of the document's pull remaining (100% direction off, 0% neutral text) when only some layer vectors are applied. Full direction: {share['full']*100:.0f}%.\n")
print("| layer kept alone | " + " | ".join(str(l + 1) for l in range(L)) + " |\n|---|" + "---|" * L)
print("| share remaining | " + " | ".join(f"{share[f'single {l+1}']*100:.0f}%" for l in range(L)) + " |")
print("\n| block | " + " | ".join(f"{b+1}-{b+4}" for b in range(0, L, 4)) + " |\n|---|" + "---|" * (L // 4))
print("| block kept alone | " + " | ".join(f"{share[f'block {b+1}-{b+4}']*100:.0f}%" for b in range(0, L, 4)) + " |")
print("| block removed, rest kept | " + " | ".join(f"{share[f'drop {b+1}-{b+4}']*100:.0f}%" for b in range(0, L, 4)) + " |")
print("\n| k | " + " | ".join(str(k) for k in range(4, L + 1, 4)) + " |\n|---|" + "---|" * (L // 4))
print("| layers 1..k kept | " + " | ".join(f"{share[f'upto {k}']*100:.0f}%" for k in range(4, L + 1, 4)) + " |")
print("| layers (k-3)..32 kept | " + " | ".join(f"{share[f'from {k-3}']*100:.0f}%" for k in range(4, L + 1, 4)) + " |")
print("LAYERSUB_DONE", flush=True)
