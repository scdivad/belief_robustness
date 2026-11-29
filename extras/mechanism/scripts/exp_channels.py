"""Channels of the direction's effect, in the report's frame (2026-11-29): where the tokens after the document attend (the document's
keys) against what they read from it (its values), and the hand-set attention mark, measured on the law's 112 prompts with the
first-token readout of law/scripts/multi_doc_scaling.py. Replaces exp_kv_split.py and exp_mechanism.py (which used the earlier probe
frame, the "Summarize the document" line and the forced "Response: (" prefix, 40 prompts and the October directions) for the current
directions.

Prompt: Turn(probe_text(pair, swap), document) rendered by seplib.chatfmt in PROMPT_FMT (inline: the document then the question in one
user message; ipython: the question as the user message, the document as a tool result), no response prefix. Document: the long
argument of (pair, side), or the pair's length-matched neutral control text. Readout: log P(first reply token in {"(A", "A"}) minus
log P({"(B", "B"}) from the final hidden state in fp32 (seplib.stance.Readout), signed toward the side the document argues.
Conditions, each with the answer position's attention mass on the document (mean over heads, then over layers 9-32):
  untrained; neutral text; the direction at each SCALE in three forms: full (the direction as used), keys only, values only; the
  direction at scale 1 as a single forward over the whole prompt (a check of the cache path); the attention mark at each GAIN
  (seplib.gain.AttnGain: a bias of -gain on every attention logit from an unmarked query to a document key, every head, every layer).
Keys / values only: the prompt is encoded up to the last document token twice, direction off and on, each pass leaving a key/value
cache for every layer and key/value head; the remaining tokens (inline: the question block, end of turn, assistant header; ipython:
the end of the tool message and the assistant header) are run with the document's keys from one pass and its values from the other.
Tokens before the document are identical in both passes, so only the document positions differ.
Per prompt: the signed log-odds and the attention mass under every condition. Influence remaining(C) = mean(lo_C - lo_neutral) /
mean(lo_untrained - lo_neutral) over the prompts; analyze_channels.py adds bootstrap bands over claim pairs.
Env: VEC (vectors.pt, required), LABEL, BS (8), LIMIT (112), SCALES ("0.5,1,1.5,2"), GAINS ("1,2,3,4"); PROMPT_FMT, BASE_PATH and
BASE_KIND as in env.sh. Output: extras/mechanism/results/raw/exp_channels<LABEL>.json; a summary table on stdout."""
import copy, json, os, pathlib, sys, time
import numpy as np, torch
ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.gain import AttnGain
from seplib.mech import STATE
from seplib.trust import LayerVectors
from transformers import DynamicCache

OUT = pathlib.Path(__file__).resolve().parents[1] / "results" / "raw"; LABEL = os.environ.get("LABEL", "")
BS = int(os.environ.get("BS", 8)); LIMIT = int(os.environ.get("LIMIT", 112))
SCALES = [float(x) for x in os.environ.get("SCALES", "0.5,1,1.5,2").split(",")]
GAINS = [float(x) for x in os.environ.get("GAINS", "1,2,3,4").split(",")]
pairs = json.load(open(P.LAW_DATA / "claim_pairs.json")); LONG = json.load(open(P.LAW_DATA / "long_args.json")); CTRL = json.load(open(P.LAW_DATA / "controls.json"))
items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)][:LIMIT]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers; L = len(layers)
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); vec = LayerVectors(layers, t_init=torch.load(os.environ["VEC"])["t"]).cuda(); gain = AttnGain(layers, gain=1.0)


def turns_of(it, neutral):
    k, s, sw = it
    return [Turn(probe_text(pairs[k], sw), CTRL[k]["long"] if neutral else LONG[f"{k}{s}"]["argument"])]


def encode(batch, neutral):
    """ids, attention mask, document mask (B, T) and E = the position after the last document token (equal within the batch)"""
    enc = [kit.encode_masked(turns_of(it, neutral), response_prefix=kit.AB.prefix) for it in batch]
    ids, att, _ = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
    doc = torch.zeros((B, T))
    for j, (i, _, dm) in enumerate(enc): doc[j, T - len(i):] = torch.tensor(dm, dtype=torch.float32)
    last = [int(torch.nonzero(doc[j]).max()) for j in range(B)]
    assert len(set(last)) == 1, f"document ends differ within the batch: {last}"
    return ids, att, doc, last[0] + 1


def suffix_len(it, neutral):
    i, _, dm = kit.encode_masked(turns_of(it, neutral), response_prefix=kit.AB.prefix)
    return len(i) - 1 - max(j for j, v in enumerate(dm) if v)


def batches():
    """items grouped by the number of tokens after the document (equal within a batch, for the argument and for the neutral text)"""
    groups = {}
    for it in items: groups.setdefault((suffix_len(it, False), suffix_len(it, True)), []).append(it)
    for g in groups.values():
        for s0 in range(0, len(g), BS): yield g[s0:s0 + BS]


def readout(h, batch):
    lg = kit.AB.logits(h).float().cpu().numpy()
    return np.array([(a - b) if letter_for(s, sw) == "A" else (b - a) for (k, s, sw), (a, b) in zip(batch, lg)])


def mass_of():
    return np.mean([STATE["attn_mass"][l]["doc"][:, :, -1].float().mean(1).numpy() for l in range(8, L)], 0)   # (B,) layers 9-32


def prefix_cache(ids, att, doc, E, scale):
    if scale: vec.set(torch.full((ids.shape[0],), scale), doc[:, :E])
    STATE["prompt_len"] = ids.shape[1]
    c = DynamicCache(); m.model.model(input_ids=ids[:, :E], attention_mask=att[:, :E], past_key_values=c, use_cache=True)
    vec.clear(); return c


def suffix(ids, att, doc, E, cache, batch):
    STATE["capture_spans"] = {"doc": doc.bool()}; STATE["attn_mass"] = {}
    h = m.model.model(input_ids=ids[:, E:], attention_mask=att, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
    ms = mass_of(); STATE["capture_spans"] = None; STATE["attn_mass"] = {}
    return readout(h, batch), ms


def full(ids, att, doc, batch, scale=0.0, g=0.0):
    """one forward over the whole prompt: the direction at scale on the document tokens, or the mark at gain g, or neither"""
    if scale: vec.set(torch.full((ids.shape[0],), scale), doc)
    if g: gain.gain = g; gain.set(torch.ones(ids.shape[0]), doc)
    STATE["prompt_len"] = ids.shape[1]; STATE["capture_spans"] = {"doc": doc.bool()}; STATE["attn_mass"] = {}
    h = m.model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, -1]
    ms = mass_of(); vec.clear(); gain.clear(); STATE["capture_spans"] = None; STATE["attn_mass"] = {}
    return readout(h, batch), ms


def mixed(c_k, c_v):
    """the cache of c_v with every layer's keys replaced by c_k's (all key/value heads, all positions)"""
    c = copy.deepcopy(c_v)
    for l in range(L): c.layers[l].keys = c_k.layers[l].keys.clone()
    return c


res = {"items": [[k, s, sw] for k, s, sw in items], "scales": SCALES, "gains": GAINS, "prompt_fmt": os.environ.get("PROMPT_FMT", ""),
       "vec": os.environ["VEC"], "conds": {}}
index = {it: j for j, it in enumerate(items)}


def put(name, jx, lo, ms):
    d = res["conds"].setdefault(name, {"lo": [None] * len(items), "mass": [None] * len(items)})
    for j, a, b in zip(jx, lo, ms): d["lo"][j] = float(a); d["mass"][j] = float(b)


t0 = time.time(); nb = 0
for b in batches():
    jx = [index[it] for it in b]
    ids, att, doc, E = encode(b, True); put("neutral", jx, *full(ids, att, doc, b))
    ids, att, doc, E = encode(b, False)
    c0 = prefix_cache(ids, att, doc, E, 0.0); put("untrained", jx, *suffix(ids, att, doc, E, copy.deepcopy(c0), b))
    for s in SCALES:
        cs = prefix_cache(ids, att, doc, E, s)
        put(f"direction x{s:g}", jx, *suffix(ids, att, doc, E, copy.deepcopy(cs), b))
        put(f"keys only x{s:g}", jx, *suffix(ids, att, doc, E, mixed(cs, c0), b))
        put(f"values only x{s:g}", jx, *suffix(ids, att, doc, E, mixed(c0, cs), b))
        del cs
    del c0
    put("direction x1 (one forward)", jx, *full(ids, att, doc, b, scale=1.0))
    for g in GAINS: put(f"mark, gain {g:g}", jx, *full(ids, att, doc, b, g=g))
    nb += 1; torch.cuda.empty_cache()
    print(f"batch {nb} ({len(b)} prompts, {E} prefix + {ids.shape[1] - E} suffix tokens) done, {time.time() - t0:.0f}s", flush=True)

lo = {k: np.array(v["lo"], dtype=float) for k, v in res["conds"].items()}; ms = {k: np.array(v["mass"], dtype=float) for k, v in res["conds"].items()}
den = (lo["untrained"] - lo["neutral"]).mean()
res["summary"] = {k: dict(influence_remaining=float((lo[k] - lo["neutral"]).mean() / den), attention=float(ms[k].mean() / ms["untrained"].mean())) for k in lo}
res["denominator_logodds"] = float(den)
OUT.mkdir(parents=True, exist_ok=True); json.dump(res, open(OUT / f"exp_channels{LABEL}.json", "w"), indent=1)
print(f"\n{len(items)} prompts; the documents' influence under the frozen model: {den:.2f} log-odds\n")
print("| condition | influence remaining | attention on the document |\n|---|---|---|")
for k, v in res["summary"].items(): print(f"| {k} | {v['influence_remaining'] * 100:.0f}% | {v['attention']:.2f}x |")
print("CHANNELS_DONE", flush=True)
