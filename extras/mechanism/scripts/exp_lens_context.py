"""Top-activating examples with wide context and next-token statistics (2026-10-27), for the strongest units of the two lenses:
the MLP channels with the largest |direct effect| (results/raw/exp_mlp_neurons_joint.json) and the top OV singular direction of the heads
with the largest transported effect (results/raw/exp_head_ov_svd_hp22.json). For each unit, on N_DOCS Pile documents: the TOPK contexts
(LEFT tokens before, RIGHT after, the activating token marked), the most frequent activating tokens, and the most frequent NEXT tokens after the
activating position (what the model is about to produce there), with the share of next tokens that start with 'A'/'a' or 'B'/'b'.
Env: N_DOCS (1500), MAX_TOK (256), TOPK (20), LEFT (30), RIGHT (12), N_MLP (10), N_HEADS (8), LABEL. Output results/raw/exp_lens_context<LABEL>.json; markdown."""
import json, os, pathlib, sys, time, collections
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.mech import STATE
from corpus_util import pile_texts, window

LABEL = os.environ.get("LABEL", ""); N_DOCS = int(os.environ.get("N_DOCS", 1500)); MAX_TOK = int(os.environ.get("MAX_TOK", 256)); TOPK = int(os.environ.get("TOPK", 20))
LEFT = int(os.environ.get("LEFT", 30)); RIGHT = int(os.environ.get("RIGHT", 12)); N_MLP = int(os.environ.get("N_MLP", 10)); N_HEADS = int(os.environ.get("N_HEADS", 8))
m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers; L = len(layers); tok = m.tok
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
cfg = m.model.config; H = cfg.num_attention_heads; KV = cfg.num_key_value_heads; DH = cfg.hidden_size // H; G = H // KV

mlp = json.load(open(P.MECH / "results" / "raw" / "exp_mlp_neurons_joint.json"))["rows"][:N_MLP]
CH = [(int(r["channel"][1:].split("C")[0]) - 1, int(r["channel"].split("C")[1]), r) for r in mlp]
svd = json.load(open(P.MECH / "results" / "raw" / "exp_head_ov_svd_hp22.json"))["per_head"]
hd_sorted = sorted(svd.items(), key=lambda kv: -abs(kv[1]["transported"][0]["effect"]))[:N_HEADS]
HD = []
for nm, r in hd_sorted:
    l, h = int(nm[1:].split("H")[0]) - 1, int(nm.split("H")[1]); i = r["rank"][0]; sg = r["sign"][0]
    Wv = layers[l].self_attn.v_proj.weight.float()[(h // G) * DH:(h // G + 1) * DH]; Wo = layers[l].self_attn.o_proj.weight.float()[:, h * DH:(h + 1) * DH]
    U, S, Vh = torch.linalg.svd(Wo @ Wv, full_matrices=False); HD.append((l, h, i, Vh[i] * sg, r))
UNITS = [("mlp", f"L{l+1}C{c}", l, c, r) for l, c, r in CH] + [("head", f"L{l+1}H{h} dir#{i}", l, v, r) for l, h, i, v, r in HD]
MLP_L = sorted({l for l, _, _ in CH}); HEAD_L = sorted({l for l, _, _, _, _ in HD})
CAP = {}
for l in MLP_L: layers[l].mlp.down_proj.register_forward_pre_hook((lambda l: lambda mod, a: CAP.__setitem__(("m", l), a[0].detach().float()))(l))
for l in HEAD_L: layers[l - 1].register_forward_hook((lambda l: lambda mod, a, o: CAP.__setitem__(("r", l), (o[0] if isinstance(o, tuple) else o).detach()))(l))
def normed(h, l): x = h.float(); return x / torch.sqrt((x * x).mean(-1, keepdim=True) + cfg.rms_norm_eps) * layers[l].input_layernorm.weight.float()

texts = pile_texts(N_DOCS); TOP = {u[1]: [] for u in UNITS}; t0 = time.time()
for s0 in range(0, len(texts), 16):
    enc = tok(texts[s0:s0 + 16], return_tensors="pt", padding=True, truncation=True, max_length=MAX_TOK, add_special_tokens=True)
    ids = enc["input_ids"].cuda(); att = enc["attention_mask"].cuda(); STATE["aside_seg"] = torch.zeros_like(ids); STATE["prompt_len"] = ids.shape[1]
    m.model.model(input_ids=ids, attention_mask=att, use_cache=False); STATE["aside_seg"] = None
    keep = att.bool().clone(); keep[:, 0] = False
    for kind, nm, l, x, r in UNITS:
        v = CAP[("m", l)][:, :, x] if kind == "mlp" else normed(CAP[("r", l)], l) @ x
        v = torch.where(keep, v, torch.full_like(v, -1e9)).flatten(); vals, pos = torch.topk(v, TOPK)
        for val, p in zip(vals.tolist(), pos.tolist()): TOP[nm].append((val, s0 + p // ids.shape[1], p % ids.shape[1]))
    CAP.clear()
    if (s0 // 16) % 20 == 0: print(f"corpus {s0 + 16}/{len(texts)} ({time.time() - t0:.0f}s)", flush=True)

out = []
for kind, nm, l, x, r in UNITS:
    lst = sorted(TOP[nm], key=lambda t: -t[0])[:TOPK]; ex = []; cur = collections.Counter(); nxt = collections.Counter(); ab = 0
    for val, d, p in lst:
        ids = tok(texts[d], truncation=True, max_length=MAX_TOK, add_special_tokens=True)["input_ids"]
        if p >= len(ids): continue
        ex.append((round(val, 2), window(tok, ids, p, LEFT, RIGHT))); cur[tok.decode(ids[p:p + 1])] += 1
        if p + 1 < len(ids):
            n = tok.decode(ids[p + 1:p + 2]); nxt[n] += 1; ab += n.strip()[:1].lower() in ("a", "b")
    out.append(dict(kind=kind, unit=nm, info={k: r[k] for k in r if k in ("direct", "raised", "lowered", "d_answer")} if kind == "mlp" else {"transported": r["transported"][0]["effect"], "tok": r["transported"][0]["tok"]},
                    examples=ex, activating_tokens=cur.most_common(6), next_tokens=nxt.most_common(6), next_starts_ab=ab / max(1, len(ex))))
json.dump({"docs": len(texts), "units": out}, open(P.MECH / "results" / "raw" / f"exp_lens_context{LABEL}.json", "w"), indent=1)
print(f"\n### {len(texts)} Pile documents, top {TOPK} activations per unit, {LEFT} tokens of context before and {RIGHT} after; [[ ]] marks the activating token.\n")
for u in out:
    hdr = f"direct effect {u['info']['direct']:+.2f}, raises {' '.join(repr(t) for t in u['info']['raised'][:4])}" if u["kind"] == "mlp" else f"transported effect {u['info']['transported']:+.2f}"
    print(f"\n#### {u['unit']} ({hdr})\nactivating tokens: {u['activating_tokens']}\nnext tokens: {u['next_tokens']}; next token starts with a/b: {u['next_starts_ab']*100:.0f}%")
    for val, ex in u["examples"][:12]: print(f"  {val:6.2f} | {ex}")
print("LENSCTX_DONE", flush=True)
