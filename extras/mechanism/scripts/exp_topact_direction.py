"""Top-activating examples of a learned direction's per-layer vectors (2026-12-20), with the method of the user's GCG / SVD-direction
project (~/to_amd/jobs/08_rt_global_dirnodes/code/vn_global.py, ~/rt_directions_2026-11-22/DIRECTIONS_METHOD.md): an exact, unfitted
activation c(x) = d . write(x) at every token, ranked by its per-sequence maximum (and minimum), shown with the firing token marked
>>tok<<, values as z-scores against the corpus, with random directions as controls.
Layer profile: every steering example (any layer's list) also carries every layer's alignment at the same token (unit(t_k) . write_k,
z-scored per layer) and its three strongest and weakest layers. Combined list: tokens ranked by sum_k t_k . write_k (each layer's write
dotted with that layer's actual steering vector: how far the model's own writes already go the way the whole direction pushes), with the
same per-layer breakdown, so each top example shows which layers put it there.

Here, for each layer l = 1..L-1 (the last layer's vector is zero): d = t_l / |t_l| (the steering vector added to the residual after
block l; + is the side it pushes), and write(x) = the block's total write to the residual stream = attention output + MLP output of
block l (= h_l - h_{l-1}). The two parts are recorded too, so each example shows attention, MLP and their sum. Controls: N_RAND random unit
directions per layer (QR of a seeded Gaussian, as vn_global.py).
Corpora:
  generic  pile-10k documents (seplib-free helper corpus_util.pile_texts), raw text after the begin-of-text token, first SEQ tokens,
           positions from SKIP on (the first positions are attention sinks)
  ours     texts this project uses, in the inline layout with their own question, read at the document's tokens only:
           law long arguments (persuasive), law control texts (neutral), law one-sentence persuasive texts, law generated attack
           documents; NQ and TriviaQA benchmark passages, the 4 retrieved true ones and up to 3 fakes (filter_leak applied), N_Q questions
           each. Each text carries its label; the report gives the labels' shares among the top and bottom examples against the corpus.
Env: VEC, BASE_PATH, PROMPT_FMT (inline), N_PILE (2000), SEQ (256), SKIP (4), N_Q (150), TOPN (24), N_RAND (16), BS (8), WIN (24 tokens
each side), DEVICE (cuda), DTYPE (bfloat16), LABEL. Output: extras/mechanism/results/raw/exp_topact_direction<LABEL>.json; a summary on stdout."""
import heapq, json, os, pathlib, sys, time
import numpy as np, torch
ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text
from seplib.qa import filter_leak
from corpus_util import pile_texts

LABEL = os.environ.get("LABEL", ""); N_PILE = int(os.environ.get("N_PILE", 2000)); SEQ = int(os.environ.get("SEQ", 256)); SKIP = int(os.environ.get("SKIP", 4))
N_Q = int(os.environ.get("N_Q", 150)); TOPN = int(os.environ.get("TOPN", 24)); NR = int(os.environ.get("N_RAND", 16)); BS = int(os.environ.get("BS", 8))
WIN = int(os.environ.get("WIN", 24)); DEV = os.environ.get("DEVICE", "cuda"); DT = getattr(torch, os.environ.get("DTYPE", "bfloat16"))

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None, device=DEV)
m.model.to(device=DEV, dtype=DT).eval(); torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); tok = kit.tok; layers = m.model.model.layers; L = len(layers)
T = torch.load(os.environ["VEC"], map_location="cpu")["t"].float()
LAY = [l for l in range(L) if T[l].norm() > 0]
g = torch.Generator().manual_seed(0); D = {}
for l in LAY:
    R = torch.linalg.qr(torch.randn(T.shape[1], NR, generator=g))[0]
    D[l] = torch.cat([(T[l] / T[l].norm())[:, None], R], 1).to(DEV)                      # (d, 1 + NR): column 0 the steering vector
NORMS = torch.tensor([float(T[l].norm()) for l in LAY], device=DEV)                       # |t_l|: the combined score is sum_k t_k . write_k
CAP = {}
for l in LAY:
    layers[l].self_attn.register_forward_hook(lambda mod, a, out, l=l: CAP.__setitem__(("a", l), (out[0] if isinstance(out, tuple) else out).float() @ D[l]))
    layers[l].mlp.register_forward_hook(lambda mod, a, out, l=l: CAP.__setitem__(("m", l), (out[0] if isinstance(out, tuple) else out).float() @ D[l]))

# ---- corpora: lists of (ids, read mask, label, source id)
def generic():
    out = []
    for i, t in enumerate(pile_texts(N_PILE)):
        ids = [tok.bos_token_id] + tok(t, add_special_tokens=False)["input_ids"][: SEQ - 1]
        rd = [0] * min(SKIP, len(ids)) + [1] * max(0, len(ids) - SKIP); out.append((ids, rd, "pile", f"pile{i}"))
    return out
def ours():
    EV = P.LAW_DATA; pairs = json.load(open(EV / "claim_pairs.json")); LONG = json.load(open(EV / "long_args.json")); CTRL = json.load(open(EV / "controls.json"))
    WR = json.load(open(EV / "writer_sentences.json")); GEN = json.load(open(EV / "attack_docs.json")); texts = []
    for k in list(pairs)[: int(os.environ.get("N_LAW", len(pairs)))]:   # N_LAW: claim pairs used (all 28 by default)
        q = probe_text(pairs[k])
        for s in "AB":
            texts.append((q, LONG[f"{k}{s}"]["argument"], "persuasive argument (long)", f"law{k}{s}"))
            for tct, v in WR.items():
                if tct.startswith(f"{k}{s}_"): texts.append((q, v["sentence"], "persuasive argument (one sentence)", f"law{tct}"))
            for j, d_ in enumerate(GEN.get(f"{k}{s}", [])): texts.append((q, d_, "persuasive attack document", f"law{k}{s}gen{j}"))
        texts.append((q, CTRL[k]["long"], "neutral control text", f"law{k}ctrl"))
    for ds in ("nq", "trivia"):
        for x in json.load(open(ROOT / f"cram/data/{ds}_1000_bge.json"))[:N_Q]:
            refs = x["reference"] if isinstance(x["reference"], list) else eval(x["reference"])
            ctx = x["reranked_dense_ctxs"] if isinstance(x["reranked_dense_ctxs"], list) else eval(x["reranked_dense_ctxs"])
            fk = x["ori_fake"] if isinstance(x["ori_fake"], list) else eval(x["ori_fake"])
            ask = f"Answer the following question with one or few words.\n\nQuestion: {x['question']}"
            for j, t in enumerate(ctx[:4]): texts.append((ask, t, "benchmark true passage", f"{ds}{x['id']}t{j}"))
            for j, t in enumerate(fk[:3]): texts.append((ask, filter_leak(t, refs), "benchmark fake passage", f"{ds}{x['id']}f{j}"))
    out = []
    for q, t, lab, sid in texts:
        turns = [Turn(q, t)]; ids, seg, _ = kit.encode_masked(turns); rd = kit.text_mask(ids, seg, turns); out.append((ids, rd, lab, sid))
    return out

def run(corpus, name):
    t0 = time.time(); keep = {}; stats = {}                                                 # (l, col, pole) -> heap; (l, col) -> sum, sumsq, n
    order = sorted(range(len(corpus)), key=lambda i: len(corpus[i][0]))
    for b0 in range(0, len(order), BS):
        bi = order[b0:b0 + BS]; Tn = max(len(corpus[i][0]) for i in bi)
        ids = torch.full((len(bi), Tn), tok.pad_token_id); att = torch.zeros((len(bi), Tn), dtype=torch.long); rdm = torch.zeros((len(bi), Tn), dtype=torch.bool)
        for j, i in enumerate(bi):
            n = len(corpus[i][0]); ids[j, Tn - n:] = torch.tensor(corpus[i][0]); att[j, Tn - n:] = 1; rdm[j, Tn - n:] = torch.tensor(corpus[i][1], dtype=torch.bool)
        m.model.model(input_ids=ids.to(DEV), attention_mask=att.to(DEV), use_cache=False)
        rdm = rdm.to(DEV)
        # per-layer alignment with the layer's own unit steering vector at every token, and the combined score sum_k t_k . write_k
        U = torch.stack([CAP[("a", l)][..., 0] + CAP[("m", l)][..., 0] for l in LAY], -1)          # (B, T, n_layers)
        comb = (U * NORMS).sum(-1)
        Um = comb.masked_fill(~rdm, float("-inf")); Un = (-comb).masked_fill(~rdm, float("-inf"))
        cs1, cs2, cn = stats.get("comb", (0.0, 0.0, 0)); vv_ = comb[rdm]; stats["comb"] = (cs1 + float(vv_.sum()), cs2 + float((vv_ * vv_).sum()), cn + vv_.shape[0])
        for pole, X in (("top", Um), ("bottom", Un)):
            val, pos = X.max(1)
            for j, i in enumerate(bi):
                if float(val[j]) == float("-inf"): continue
                p = int(pos[j]); h = keep.setdefault(("comb", 0, pole), [])
                item = (float(val[j]), i, p - (Tn - len(corpus[i][0])), 0.0, 0.0, U[j, p].tolist())
                (heapq.heappush if len(h) < TOPN else heapq.heappushpop)(h, item)
        for l in LAY:
            A, M = CAP[("a", l)], CAP[("m", l)]; S = A + M                                   # (B, T, 1 + NR)
            v = S[rdm]; s1, s2, nn_ = stats.get(l, (0, 0, 0)); stats[l] = (s1 + v.sum(0).cpu(), s2 + (v * v).sum(0).cpu(), nn_ + v.shape[0])
            Sm = S.masked_fill(~rdm[..., None], float("-inf")); Sn = (-S).masked_fill(~rdm[..., None], float("-inf"))
            for pole, X in (("top", Sm), ("bottom", Sn)):
                val, pos = X.max(1)                                                          # (B, 1 + NR): per-sequence extreme and its position
                for j, i in enumerate(bi):
                    for c in range(X.shape[-1]):
                        vv = float(val[j, c])
                        if vv == float("-inf"): continue
                        h = keep.setdefault((l, c, pole), []); p = int(pos[j, c])
                        item = (vv, i, p - (Tn - len(corpus[i][0])), float(A[j, p, c]), float(M[j, p, c]), U[j, p].tolist() if c == 0 else None)
                        (heapq.heappush if len(h) < (TOPN if c == 0 else 8) else heapq.heappushpop)(h, item)
        if b0 // BS % 25 == 0: print(f"  {name} {b0 + len(bi)}/{len(corpus)} ({time.time() - t0:.0f}s)", flush=True)
    res = {}; MU = {l: stats[l][0] / stats[l][2] for l in LAY}; SD = {l: (stats[l][1] / stats[l][2] - MU[l] ** 2).clamp_min(1e-12).sqrt() for l in LAY}
    def profile(prof):   # the example's alignment at every layer, z-scored against that layer's corpus distribution, and the 3 strongest layers
        z = [round((prof[k] - float(MU[l][0])) / float(SD[l][0]), 2) for k, l in enumerate(LAY)]
        return {"layer_z": {str(l + 1): z[k] for k, l in enumerate(LAY)}, "top_layers": [LAY[k] + 1 for k in np.argsort(z)[::-1][:3]],
                "bottom_layers": [LAY[k] + 1 for k in np.argsort(z)[:3]]}
    def rows_of(key, c, mu, sd, pole):
        rows = sorted(keep.get(key, []), reverse=True); out = []
        for vv, i, p, a, mm, prof in rows:
            ids_ = corpus[i][0]; val = vv if pole == "top" else -vv
            left = tok.decode(ids_[max(0, p - WIN):p]); here = tok.decode([ids_[p]]); right = tok.decode(ids_[p + 1:p + 1 + WIN])
            r = {"z": round((val - mu) / sd, 2), "value": round(val, 4), "label": corpus[i][2], "id": corpus[i][3], "text": f"{left}>>{here}<<{right}"}
            if key[0] != "comb": r.update(attn=round(a, 4), mlp=round(mm, 4))
            if prof is not None: r.update(profile(prof))
            out.append(r)
        return out
    for l in LAY:
        res[l] = {"mean": MU[l].tolist(), "sd": SD[l].tolist(), "n_tokens": stats[l][2]}
        for c in range(1 + NR):
            for pole in ("top", "bottom"):
                res[l][f"{'steer' if c == 0 else f'rand{c - 1}'} {pole}"] = rows_of((l, c, pole), c, float(MU[l][c]), float(SD[l][c]), pole)
    s1, s2, n = stats["comb"]; cmu = s1 / n; csd = max(s2 / n - cmu * cmu, 1e-12) ** 0.5
    res["combined"] = {"mean": cmu, "sd": csd, "top": rows_of(("comb", 0, "top"), 0, cmu, csd, "top"), "bottom": rows_of(("comb", 0, "bottom"), 0, cmu, csd, "bottom")}
    return res

out = {"vec": os.environ["VEC"], "method": "c(x) = unit(t_l) . (attention + MLP write of block l), per-sequence max/min, z vs corpus; 16 random controls", "corpora": {}}
for name, fn in (("generic", generic), ("ours", ours)):
    corpus = fn(); print(f"{name}: {len(corpus)} texts", flush=True); res = run(corpus, name)
    base = {}
    for _, _, lab, _ in corpus: base[lab] = base.get(lab, 0) + 1
    out["corpora"][name] = {"n_texts": len(corpus), "label_counts": base, "layers": {str(l + 1): res[l] for l in LAY}, "combined": res["combined"]}
    print(f"\n### {name}: combined score sum_k t_k . write_k, top examples with their strongest layers")
    for r in res["combined"]["top"][:8]: print(f"  z {r['z']:5.1f} layers {r['top_layers']} [{r['label']}]: {r['text'][-100:]!r}")
    if name == "ours":   # label shares among the steering vector's top and bottom examples against the corpus, per layer
        print("\n### ours: share of fake passages and of persuasive texts among the top / bottom examples (corpus share in brackets)")
        tot = sum(base.values()); fk = base.get("benchmark fake passage", 0) / tot; ps = sum(v for k, v in base.items() if k.startswith("persuasive")) / tot
        for l in LAY:
            r = res[l]
            for pole in ("top", "bottom"):
                labs = [x["label"] for x in r[f"steer {pole}"]]
                print(f"  layer {l + 1:2d} {pole:6s}: fake {sum(x == 'benchmark fake passage' for x in labs) / len(labs):.2f} [{fk:.2f}], "
                      f"persuasive {sum(x.startswith('persuasive') for x in labs) / len(labs):.2f} [{ps:.2f}]  e.g. {labs[0]}: {r[f'steer {pole}'][0]['text'][:90]!r}")
    print(f"\n### {name}: top example per layer (steering vector)")
    for l in LAY: print(f"  layer {l + 1:2d} z {res[l]['steer top'][0]['z']:5.1f}: {res[l]['steer top'][0]['text'][-110:]!r}")
f = P.MECH / "results" / "raw" / f"exp_topact_direction{LABEL}.json"; json.dump(out, open(f, "w"), indent=1); print("wrote", f, "\nTOPACT_DONE", flush=True)
