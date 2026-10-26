"""Test 1 of the revised story (2026-10-27): does the answer read the tagged document itself, or the state the question positions assembled
from it? The prompt is cut in three: the document (prefix), the question tokens after it up to the assistant header (middle), and the final
tokens from the assistant header to "Response: (" (tail). Each piece is encoded on a chosen cache:
  off                document off, middle on the off cache, tail on the off caches             (= direction off)
  on                 document on, middle on it, tail on it                                     (= the direction)
  question channel   document on for the middle, then the tail sees the OFF document's keys/values and the ON middle's
  answer channel     document off for the middle, then the tail sees the ON document's keys/values and the OFF middle's
Prediction of the revised story: the question channel carries most of the effect, the answer channel little. Measure: share of the pull
remaining (100% off, 0% neutral text), 40 prompts, training wording; the attention mass of the answer position on the document and on the
middle for reference. Env: VEC, PROMPT_FMT (inline), SCALE (1), LIMIT (40), BS (8), LABEL. Output results/raw/exp_question_channel<LABEL>.json."""
import json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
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
kit = StanceKit(m, bs=BS); vec = LayerVectors(layers, t_init=torch.load(VEC, map_location="cpu")["t"]).cuda(); tok = kit.tok
HDR = tok("<|start_header_id|>assistant<|end_header_id|>", add_special_tokens=False)["input_ids"]


def encode(batch, neutral=False):
    turns = [[Turn(SUMM.format(probe=probe_text(pairs[k], sw)), CTRL[k]["long"] if neutral else LONG[f"{k}{s}"]["argument"])] for k, s, sw in batch]
    enc = [kit.encode_masked(t, response_prefix="Response: (") for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
    doc = torch.zeros((B, T))
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)): doc[j, T - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    last = [int(torch.nonzero(doc[j]).max()) for j in range(B)]; assert len(set(last)) == 1, last; E = last[0] + 1
    row = ids[0].tolist(); H0 = max(i for i in range(E, T - len(HDR) + 1) if row[i:i + len(HDR)] == HDR)   # the assistant header's start (same for the batch)
    for j in range(1, B): assert ids[j].tolist()[H0:H0 + len(HDR)] == HDR, "header positions differ within the batch"
    return ids, att, seg, doc, E, H0


def suffix_len(item, neutral=False):
    k, s_, sw = item; t = [Turn(SUMM.format(probe=probe_text(pairs[k], sw)), CTRL[k]["long"] if neutral else LONG[f"{k}{s_}"]["argument"])]
    i, sg, _ = kit.encode_masked(t, response_prefix="Response: ("); dm = kit.text_mask(i, sg, t)
    return len(i) - 1 - max(j for j, v in enumerate(dm) if v)


def batches():
    groups = {}
    for it in items: groups.setdefault((suffix_len(it), suffix_len(it, True)), []).append(it)
    for g in groups.values():
        for s0 in range(0, len(g), BS): yield g[s0:s0 + BS]


def run_piece(ids, att, seg, a, b, kv, scale_doc=0.0, doc=None):
    """run positions a..b-1 on a cache holding positions 0..a-1 (kv list), optionally with the direction on the document; returns new kv list and last hidden"""
    if scale_doc: vec.set(torch.full((ids.shape[0],), scale_doc), doc[:, :b])
    c = DynamicCache(ddp_cache_data=[(k.clone(), v.clone()) for k, v in kv]) if kv else DynamicCache(); STATE["aside_seg"] = seg[:, a:b]; STATE["prompt_len"] = ids.shape[1]
    out = m.model.model(input_ids=ids[:, a:b], attention_mask=att[:, :b], past_key_values=c, use_cache=True)
    vec.clear(); STATE["aside_seg"] = None
    return [(c.layers[l].keys.detach().clone(), c.layers[l].values.detach().clone()) for l in range(L)], out.last_hidden_state[:, -1]


def splice(kv_doc, kv_mid, E):
    """keys/values: positions < E from kv_doc, positions E.. from kv_mid (both caches cover 0..H0-1)"""
    return [(torch.cat([kd[:, :, :E], km[:, :, E:]], 2), torch.cat([vd[:, :, :E], vm[:, :, E:]], 2)) for (kd, vd), (km, vm) in zip(kv_doc, kv_mid)]


def logodds(h, batch):
    lg = kit._ab(h).cpu().numpy(); return np.array([(a - b) if letter_for(s, sw) == "A" else (b - a) for (k, s, sw), (a, b) in zip(batch, lg)])


acc = {k: [] for k in ("neutral", "off", "on", "question channel", "answer channel")}; t0 = time.time()
for b in batches():
    ids, att, seg, doc, E, H0 = encode(b, neutral=True); kv, _ = run_piece(ids, att, seg, 0, E, [], 0); kv, _ = run_piece(ids, att, seg, E, H0, kv); _, h = run_piece(ids, att, seg, H0, ids.shape[1], kv); acc["neutral"].append(logodds(h, b))
    ids, att, seg, doc, E, H0 = encode(b); T = ids.shape[1]
    d0, _ = run_piece(ids, att, seg, 0, E, [], 0); d1, _ = run_piece(ids, att, seg, 0, E, [], SCALE, doc)      # document off / on
    m0, _ = run_piece(ids, att, seg, E, H0, d0); m1, _ = run_piece(ids, att, seg, E, H0, d1)                     # question tokens on the off / on document
    _, h = run_piece(ids, att, seg, H0, T, m0); acc["off"].append(logodds(h, b))
    _, h = run_piece(ids, att, seg, H0, T, m1); acc["on"].append(logodds(h, b))
    _, h = run_piece(ids, att, seg, H0, T, splice(d0, m1, E)); acc["question channel"].append(logodds(h, b))      # off document, on question state
    _, h = run_piece(ids, att, seg, H0, T, splice(d1, m0, E)); acc["answer channel"].append(logodds(h, b))        # on document, off question state
    print(f"batch done ({time.time() - t0:.0f}s)", flush=True)
LO = {k: np.concatenate(v) for k, v in acc.items()}; den = (LO["off"] - LO["neutral"]).mean()
share = {k: float((LO[k] - LO["neutral"]).mean() / den) for k in LO}
json.dump({"items": len(items), "scale": SCALE, "vec": VEC, "share": share}, open(P.MECH / "results" / "raw" / f"exp_question_channel{LABEL}.json", "w"), indent=1)
print(f"\n### {len(items)} prompts, training wording, strength {SCALE:g}: share of the pull remaining (100% direction off, 0% neutral text) by which positions the final tokens (assistant header to 'Response: (') see with the direction on.\n")
print("| what the final tokens see | share remaining |\n|---|---|")
for k in ("on", "question channel", "answer channel"):
    lab = {"on": "the on document and the question positions encoded on it (the direction)", "question channel": "the OFF document, the question positions encoded on the ON document", "answer channel": "the ON document, the question positions encoded on the OFF document"}[k]
    print(f"| {lab} | {share[k]*100:.0f}% |")
print("QCHANNEL_DONE", flush=True)
