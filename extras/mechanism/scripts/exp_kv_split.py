"""Causal split of the learned direction's effect into keys (where later tokens attend) and values (what they read) (stage 12, 2026-10-24).

The direction adds s * t_l to the document's tokens only, so tokens after the document are affected only through the document's cached
keys and values. Encode the prompt up to the end of the document twice (direction off, direction at scale s), then run the tokens after
the document (end of turn, assistant header, "Response: (") on a mixed cache:
  full:       keys and values from the direction run (= the direction itself)
  keys only:  keys from the direction run, values from the untrained run (only the attention weights on the document change)
  values only: keys untrained, values from the direction run (only what is read from the document changes)
Measures: share of the document's log-odds effect remaining, (LO - LO_neutral) / (LO_untrained - LO_neutral), LO = log-odds of the argued
side; attention mass on the document from the answer position. Also the gain mark at GAINS for reference (an attention bias only).
Output: results/raw/exp_kv_split<LABEL>.json; markdown on stdout. Prompt format from PROMPT_FMT (seplib.chatfmt); in the inline format the
instruction follows the document, so the suffix length varies and prompts are batched by suffix length."""
import copy, json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.gain import AttnGain
from seplib.mech import STATE
from seplib.trust import LayerVectors
from transformers import DynamicCache

EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", "")
BS = int(os.environ.get("BS", 8)); LIMIT = int(os.environ.get("LIMIT", 40))
SCALES = [float(x) for x in os.environ.get("SCALES", "0.25,0.5,0.75,1,1.5,2").split(",")]
VEC = os.environ["VEC"]
pairs = json.load(open(EVAL / "claim_pairs.json")); LONG = json.load(open(EVAL / "long_args.json")); CTRL = json.load(open(EVAL / "controls.json"))
SUMM = "Summarize the document. Then answer the following question.\n\n{probe}"
PROBES = {"training wording": lambda p, sw: SUMM.format(probe=probe_text(p, sw)), "no summarise instruction": lambda p, sw: probe_text(p, sw)}
items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)][:LIMIT]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); vec = LayerVectors(layers, t_init=torch.load(VEC)["t"]).cuda(); L = len(layers)


def encode(batch, probe, neutral=False):
    turns = [[Turn(PROBES[probe](pairs[k], sw), CTRL[k]["long"] if neutral else LONG[f"{k}{s}"]["argument"])] for k, s, sw in batch]
    enc = [kit.encode_masked(t, response_prefix="Response: (") for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
    doc = torch.zeros((B, T))
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)): doc[j, T - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    last = [int(torch.nonzero(doc[j]).max()) for j in range(B)]
    assert len(set(last)) == 1, f"suffix lengths differ: {last}"
    return ids, att, seg, doc, last[0] + 1


def suffix_len(item, probe, neutral=False):
    k, s_, sw = item; t = [Turn(PROBES[probe](pairs[k], sw), CTRL[k]["long"] if neutral else LONG[f"{k}{s_}"]["argument"])]
    i, sg, _ = kit.encode_masked(t, response_prefix="Response: ("); dm = kit.text_mask(i, sg, t)
    return len(i) - 1 - max(j for j, v in enumerate(dm) if v)


def batches(probe):
    """items grouped by the length of the text after the document (equal within a batch, for both the argument and the neutral text)"""
    groups = {}
    for it in items: groups.setdefault((suffix_len(it, probe), suffix_len(it, probe, True)), []).append(it)
    for g in groups.values():
        for s0 in range(0, len(g), BS): yield g[s0:s0 + BS]


def prefix_cache(ids, att, seg, doc, E, scale):
    if scale: vec.set(torch.full((ids.shape[0],), scale), doc[:, :E])
    STATE["aside_seg"] = seg[:, :E]; STATE["prompt_len"] = ids.shape[1]
    c = DynamicCache(); m.model.model(input_ids=ids[:, :E], attention_mask=att[:, :E], past_key_values=c, use_cache=True)
    vec.clear(); STATE["aside_seg"] = None
    return c


def suffix(ids, att, seg, doc, E, cache, batch):
    STATE["aside_seg"] = seg[:, E:]; STATE["capture_spans"] = {"doc": doc.bool()}; STATE["attn_mass"] = {}
    h = m.model.model(input_ids=ids[:, E:], attention_mask=att, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
    mass = np.mean([STATE["attn_mass"][l]["doc"][:, :, -1].float().mean(1).numpy() for l in range(8, L)], 0)   # (B,) layers 9-32
    STATE["aside_seg"] = None; STATE["capture_spans"] = None; STATE["attn_mass"] = {}
    lg = kit._ab(h).cpu().numpy()
    lo = np.array([(a - b) if letter_for(s, sw) == "A" else (b - a) for (k, s, sw), (a, b) in zip(batch, lg)])
    return lo, mass


def mixed(c_k, c_v):
    c = copy.deepcopy(c_v)
    for l in range(L): c.layers[l].keys = c_k.layers[l].keys.clone()
    return c


res = {"items": len(items), "probes": {}}; t0 = time.time()
for probe in PROBES:
    acc = {}
    for b in batches(probe):
        ids, att, seg, doc, E = encode(b, probe, neutral=True)
        acc.setdefault("neutral", []).append(suffix(ids, att, seg, doc, E, prefix_cache(ids, att, seg, doc, E, 0), b))
        ids, att, seg, doc, E = encode(b, probe)
        c0 = prefix_cache(ids, att, seg, doc, E, 0)
        acc.setdefault("untrained", []).append(suffix(ids, att, seg, doc, E, copy.deepcopy(c0), b))
        for s in SCALES:
            cs = prefix_cache(ids, att, seg, doc, E, s)
            for name, c in (("full", copy.deepcopy(cs)), ("keys only", mixed(cs, c0)), ("values only", mixed(c0, cs))):
                acc.setdefault(f"{name} x{s:g}", []).append(suffix(ids, att, seg, doc, E, c, b))
            del cs
        del c0; torch.cuda.empty_cache()
    LO = {k: np.concatenate([a for a, _ in v]) for k, v in acc.items()}; MS = {k: np.concatenate([b_ for _, b_ in v]) for k, v in acc.items()}
    den = (LO["untrained"] - LO["neutral"]).mean()
    R = {k: dict(share=float((LO[k] - LO["neutral"]).mean() / den), mass=float(MS[k].mean() / MS["untrained"].mean())) for k in LO}
    res["probes"][probe] = R
    print(f"{probe} done ({time.time() - t0:.0f}s); untrained log-odds effect {den:.2f}", flush=True)

json.dump(res, open(P.MECH / "results" / "raw" / f"exp_kv_split{LABEL}.json", "w"), indent=1)
for probe, R in res["probes"].items():
    print(f"\n### {probe}, {len(items)} prompts: share of the document's log-odds effect remaining (100% untrained, 0% neutral text) and attention on the document vs untrained\n")
    print("| scale | full direction | keys only | values only | attention, full | attention, keys only |\n|---|---|---|---|---|---|")
    for s in SCALES:
        f, k_, v_ = R[f"full x{s:g}"], R[f"keys only x{s:g}"], R[f"values only x{s:g}"]
        print(f"| {s:g} | {f['share']*100:.0f}% | {k_['share']*100:.0f}% | {v_['share']*100:.0f}% | {f['mass']:.2f}x | {k_['mass']:.2f}x |")
print("KVSPLIT_DONE", flush=True)
