"""Lens and top-activating examples for the MLP channels in the direction's circuit (2026-10-27).

Channels: the MLP units of the joint sufficient-and-complete set (results/raw/circuit_direction_both_kl_joint.json, names L<layer>C<channel>),
or any JSON with "names". For each channel (= one down_proj input of one layer):
  output lens       the channel's output direction (its down_proj column) through the final RMSNorm weight and the unembedding: the tokens it
                    raises and lowers when it fires
  direction change  its activation at the answer position and over the positions after the document, direction off -> on (40 stance
                    prompts), and the direct effect of that change on the argued-side log-odds (the change times the output direction's
                    projection on the letter difference, through the frozen final norm)
  top examples      on a generic corpus (pile-10k from the local cache, N_DOCS documents of up to MAX_TOK tokens): the TOPK contexts in which
                    the channel's activation is largest, with the activating token marked
Env: VEC, PROMPT_FMT (inline), SCALE (1), SET_JSON, N_DOCS (800), MAX_TOK (256), TOPK (8), LIMIT (40), BS (8), LABEL.
Output results/raw/exp_mlp_neurons<LABEL>.json; markdown (channels ranked by |direct effect|)."""
import json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.mech import STATE
from seplib.trust import LayerVectors
from corpus_util import pile_texts, window

EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]; SCALE = float(os.environ.get("SCALE", 1))
N_DOCS = int(os.environ.get("N_DOCS", 800)); MAX_TOK = int(os.environ.get("MAX_TOK", 256)); TOPK = int(os.environ.get("TOPK", 8))
BS = int(os.environ.get("BS", 8)); LIMIT = int(os.environ.get("LIMIT", 40))
SET_JSON = os.environ.get("SET_JSON", str(P.MECH / "results" / "raw" / "circuit_direction_both_kl_joint.json"))
pairs = json.load(open(EVAL / "claim_pairs.json")); LONG = json.load(open(EVAL / "long_args.json"))
SUMM = "Summarize the document. Then answer the following question.\n\n{probe}"
items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)][:LIMIT]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers; L = len(layers)
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); tok = kit.tok; vec = LayerVectors(layers, t_init=torch.load(VEC, map_location="cpu")["t"]).cuda()
NORM = m.model.model.norm; UW = m.model.lm_head.weight.float(); UAB = (UW[kit.TA] - UW[kit.TB]); eps_n = m.model.config.rms_norm_eps
names = [n for n in json.load(open(SET_JSON))["names"] if "C" in n]
CH = sorted({(int(n[1:].split("C")[0]) - 1, int(n.split("C")[1])) for n in names}); LAYS = sorted({l for l, _ in CH}); IDX = {l: torch.tensor([c for ll, c in CH if ll == l]).cuda() for l in LAYS}
name = lambda l, c: f"L{l+1}C{c}"
CAP = {}
for l in LAYS: layers[l].mlp.down_proj.register_forward_pre_hook((lambda l: lambda mod, a: CAP.__setitem__(l, a[0][:, :, IDX[l]].detach().float()))(l))
PRE = {}; NORM.register_forward_pre_hook(lambda mod, a: PRE.__setitem__("x", a[0][:, -1].detach().float()))

# ---------------------------------------------------------------- 1. output lens
lens = {}
for (l, c) in CH:
    w = layers[l].mlp.down_proj.weight[:, c].float() * NORM.weight.float(); sc = UW @ w
    lens[(l, c)] = {"raised": [tok.decode([t]) for t in torch.topk(sc, 8).indices.tolist()], "lowered": [tok.decode([t]) for t in torch.topk(-sc, 8).indices.tolist()], "letter_axis": float(w @ UAB)}

# ---------------------------------------------------------------- 2. activation change on the stance prompts, direction off -> on
def encode(batch):
    turns = [[Turn(SUMM.format(probe=probe_text(pairs[k], sw)), LONG[f"{k}{s}"]["argument"])] for k, s, sw in batch]
    enc = [kit.encode_masked(t, response_prefix="Response: (") for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
    doc = torch.zeros((B, T))
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)): doc[j, T - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    return ids, att, seg, doc
def run(ids, att, seg, doc, on):
    if on: vec.set(torch.full((ids.shape[0],), SCALE), doc)
    STATE["aside_seg"] = seg; STATE["prompt_len"] = ids.shape[1]
    m.model.model(input_ids=ids, attention_mask=att, use_cache=False); vec.clear(); STATE["aside_seg"] = None
    out = {l: CAP[l].clone() for l in LAYS}; CAP.clear(); x = PRE["x"]; rms = torch.sqrt((x * x).mean(-1, keepdim=True) + eps_n)
    return out, (NORM.weight.float()[None] / rms)
A_ans = {ch: [] for ch in CH}; A_suf = {ch: [] for ch in CH}; DIRECT = {ch: [] for ch in CH}; t0 = time.time()
for s0 in range(0, len(items), BS):
    b = items[s0:s0 + BS]; ids, att, seg, doc = encode(b); B, T = ids.shape; E = [int(torch.nonzero(doc[j]).max()) + 1 for j in range(B)]
    a0, sc0 = run(ids, att, seg, doc, False); a1, sc1 = run(ids, att, seg, doc, True)
    sign = torch.tensor([1.0 if letter_for(s, sw) == "A" else -1.0 for k, s, sw in b], device="cuda")
    for i, (l, c) in enumerate(CH):
        d = a1[l][:, :, IDX[l].tolist().index(c)] - a0[l][:, :, IDX[l].tolist().index(c)]                   # (B, T)
        A_ans[(l, c)].append(d[:, -1].cpu().numpy()); A_suf[(l, c)].append(torch.stack([d[j, E[j]:].mean() for j in range(B)]).cpu().numpy())
        w = layers[l].mlp.down_proj.weight[:, c].float(); DIRECT[(l, c)].append(((d[:, -1, None] * w[None] * sc1) @ UAB * sign).cpu().numpy())
print(f"stance prompts done ({time.time() - t0:.0f}s)", flush=True)

# ---------------------------------------------------------------- 3. top-activating examples on the corpus
texts = pile_texts(N_DOCS); top = {ch: [] for ch in CH}   # (activation, doc, pos)
for s0 in range(0, len(texts), 16):
    enc = tok(texts[s0:s0 + 16], return_tensors="pt", padding=True, truncation=True, max_length=MAX_TOK, add_special_tokens=True)
    ids = enc["input_ids"].cuda(); att = enc["attention_mask"].cuda(); STATE["aside_seg"] = torch.zeros_like(ids); STATE["prompt_len"] = ids.shape[1]
    m.model.model(input_ids=ids, attention_mask=att, use_cache=False); STATE["aside_seg"] = None
    for l in LAYS:
        act = CAP[l]; act = torch.where(att.bool()[:, :, None], act, torch.full_like(act, -1e9))               # (B, T, n_l)
        for i, c in enumerate(IDX[l].tolist()):
            v = act[:, :, i].flatten(); k = min(TOPK, v.numel()); vals, pos = torch.topk(v, k)
            for val, p in zip(vals.tolist(), pos.tolist()): top[(l, c)].append((val, s0 + p // ids.shape[1], p % ids.shape[1]))
    CAP.clear()
    if (s0 // 16) % 10 == 0: print(f"corpus {s0 + 16}/{len(texts)} ({time.time() - t0:.0f}s)", flush=True)
EXAMPLES = {}
for ch, lst in top.items():
    lst.sort(key=lambda t: -t[0]); ex = []
    for val, d, p in lst[:TOPK]:
        ids = tok(texts[d], truncation=True, max_length=MAX_TOK, add_special_tokens=True)["input_ids"]
        if p < len(ids): ex.append((round(val, 2), window(tok, ids, p)))
    EXAMPLES[ch] = ex

rows = []
for ch in CH:
    rows.append(dict(channel=name(*ch), layer=ch[0] + 1, raised=lens[ch]["raised"], lowered=lens[ch]["lowered"], letter_axis=lens[ch]["letter_axis"],
                     d_answer=float(np.concatenate(A_ans[ch]).mean()), d_suffix=float(np.concatenate(A_suf[ch]).mean()), direct=float(np.concatenate(DIRECT[ch]).mean()), examples=EXAMPLES[ch]))
rows.sort(key=lambda r: -abs(r["direct"]))
json.dump({"set": SET_JSON, "n_channels": len(CH), "docs": len(texts), "rows": rows}, open(P.MECH / "results" / "raw" / f"exp_mlp_neurons{LABEL}.json", "w"), indent=1)
tot = sum(r["direct"] for r in rows)
print(f"\n### {len(CH)} MLP channels of the circuit (layers {min(LAYS)+1} to {max(LAYS)+1}). Direct effect of their activation change (direction on minus off, answer position) on the argued-side log-odds, summed: {tot:+.2f}. The 24 largest by |direct effect|; activation changes in the channel's own units.\n")
print("| channel | activation change, answer | over the positions after the document | direct effect on the log-odds | raises | lowers | top corpus example |\n|---|---|---|---|---|---|---|")
for r in rows[:24]:
    ex = r["examples"][0][1] if r["examples"] else ""
    print(f"| {r['channel']} | {r['d_answer']:+.2f} | {r['d_suffix']:+.2f} | {r['direct']:+.3f} | {' '.join(repr(t) for t in r['raised'][:5])} | {' '.join(repr(t) for t in r['lowered'][:5])} | {ex[:90]!r} |")
print("\nMore examples for the top 6 channels:")
for r in rows[:6]:
    print(f"- **{r['channel']}** (direct {r['direct']:+.3f}; raises {' '.join(repr(t) for t in r['raised'][:6])}; lowers {' '.join(repr(t) for t in r['lowered'][:6])})")
    for val, ex in r["examples"][:5]: print(f"    {val:6.2f}  {ex}")
by_layer = {}
for r in rows: by_layer.setdefault(r["layer"], []).append(r["direct"])
print("\nDirect effect summed by layer: " + ", ".join(f"L{l} {sum(v):+.2f} ({len(v)} channels)" for l, v in sorted(by_layer.items())))
print("MLPNEURONS_DONE", flush=True)
