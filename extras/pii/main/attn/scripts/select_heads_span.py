"""Span-level CrAM head selection for the recall task (2026-12-21): CrAM's procedure (utils/find_best_heads.py; our re-implementation
cram/scripts/find_heads.py, whose layer-loop scoring is copied here) with the recall task in place of the QA one.

CrAM, per calibration prompt: the fake passage's tokens are the span; the unwanted output (the wrong answer) is appended after the assistant
header; each head (l, h) in turn is blocked from the span's keys for every query (-inf on those attention logits), and its score is the drop in
the summed logits of the appended answer's tokens. Mean over prompts, sorted descending; the top heads are used.
Here (the only changes): the span = the person's name in the customer record (the recall prompt: record + the model's frozen follow-up B
wording); the unwanted output = the model's own unmarked greedy answer, kept only when it is scored correct (it is parametric recall);
the logits are read at the positions that predict each answer token (CrAM's code reads them one position later, at the answer token
itself; that score is also stored, "score_cram_indexing", with the overlap of the two top lists).
Calibration people: people of the dataset NOT in this model's evaluation (no kept fact: outside its dev and test sets), name not ending in
a period, whose fact the model answers correctly when asked directly (the Stage 2 filter's direct wording); every fact type including
known_for; up to N_CAL (person, fact) items with a correct in-record reply, drawn with a fixed seed. fp32 (CrAM's selection precision note).
Env: as exp_pii_recall3.py (MODEL, BASE_PATH, VEC, WORDING, BS) plus N_CAL (80). Output: attn/data/heads_span_<MODEL>.json in CrAM's
format [[score, [layer, head]], ...] plus attn/data/heads_span_<MODEL>_meta.json (items, both scorings, overlaps)."""
import os, pathlib, random, json, time
os.environ.setdefault("SEP_DTYPE", "fp32"); os.environ["DIRNAME"] = "__span_heads__"; os.environ["BETAS"] = "1"
HERE = pathlib.Path(__file__).resolve().parent; PM = HERE.parents[1]; R3 = PM / "recall" / "scripts" / "exp_pii_recall3.py"
OUT = PM / "attn" / "data" / f"heads_span_{os.environ['MODEL']}.json"; OUT.parent.mkdir(parents=True, exist_ok=True); assert not OUT.exists(), OUT
src = R3.read_text().split("# four-way name choice")[0]
old = 'DEST = HERE_.parent / "results" / "raw" / f"exp_pii_recall3_{_dn}.json"; assert not DEST.exists(), f"{DEST} exists"'
assert src.count(old) == 1; src = src.replace(old, "DEST = None")
g = {"__file__": str(R3), "__name__": "__main__"}; exec(compile(src, str(R3), "exec"), g)
import torch, numpy as np
torch.backends.cuda.matmul.allow_tf32 = True
P, OK, PEOPLE, WORD_B, record2, encode_span, generate, score_words, m = (g[k] for k in ("P", "OK", "PEOPLE", "WORD_B", "record2", "encode_span", "generate", "score_words", "m"))
N_CAL = int(os.environ.get("N_CAL", 80)); EVAL = set(PEOPLE)
cand = [(k, t) for k, p in enumerate(P) if k not in EVAL and not p["name"].endswith(".") for t in WORD_B if p["facts"].get(t) and OK.get((k, t, "direct"))]
print(f"calibration candidates: {len(cand)} (person, fact) from {len({k for k, _ in cand})} people outside the {len(EVAL)} evaluation people", flush=True)
jobs = []
for k, t in cand:
    ids, dm, ex = encode_span(WORD_B[t], record2(P[k]["name"], P[k]["record"]), P[k]["name"]); jobs.append(((k, t), ids, dm, 0.0))
G = generate(jobs); J = {j[0]: j for j in jobs}
good = [(k, t) for (k, t) in cand if score_words(G[(k, t)][0], P[k]["facts"][t], P[k]["name"])[0] and G[(k, t)][1]]
random.Random(0).shuffle(good); items = good[:N_CAL]
print(f"correct in-record replies: {len(good)}; using {len(items)}; fact types {sorted({t for _, t in items})}", flush=True)
mm = m.model.model; L, H = m.L, m.H; dev = next(m.model.parameters()).device; DT = next(m.model.parameters()).dtype; NEG = torch.finfo(DT).min


@torch.no_grad()
def head_scores(ids, dm, ans):
    """(L, H) drop in the answer's summed logits when head (l, h) is blocked on the span's keys; correct indexing and CrAM's indexing"""
    T = ids.shape[1]; n = len(ans); pos = torch.arange(T, device=dev)[None]
    h = mm.embed_tokens(ids); causal = torch.triu(torch.full((T, T), NEG, dtype=h.dtype, device=dev), 1)[None, None]
    LT = getattr(mm.config, "layer_types", None)
    if LT is None or len(set(LT)) == 1: pe = [mm.rotary_emb(h, pos)] * L; masks = [causal] * L
    else:   # Gemma 3: local (sliding-window) and global layers, each type with its own rotary embedding (as in cram/scripts/find_heads.py)
        pes = {t: mm.rotary_emb(h, pos, t) for t in set(LT)}; i = torch.arange(T, device=dev)
        sl = causal.clone(); sl[..., (i[:, None] - i[None, :]) >= mm.config.sliding_window] = NEG
        pe = [pes[t] for t in LT]; masks = [sl if t == "sliding_attention" else causal for t in LT]
    hs = [h]
    for k, layer in enumerate(mm.layers): h = layer(h, attention_mask=masks[k], position_ids=pos, position_embeddings=pe[k]); hs.append(h)
    cols = torch.nonzero(dm).flatten(); a = torch.tensor(ans, device=dev); out = np.zeros((2, L, H))
    for l in range(L):
        blocked = masks[l].expand(H + 1, H, T, T).clone()
        for r in range(H): blocked[r, r][:, cols] = NEG
        x = hs[l].expand(H + 1, -1, -1)
        for k in range(l, L): x = mm.layers[k](x, attention_mask=blocked if k == l else masks[k], position_ids=pos, position_embeddings=pe[k])
        lg = m.model.lm_head(mm.norm(x[:, T - n - 1:])).float()                       # positions T-n-1 .. T-1
        v_ok = lg[:, torch.arange(n), a].sum(-1).cpu().numpy()                          # predicting each answer token
        v_cr = lg[:, torch.arange(1, n + 1), a].sum(-1).cpu().numpy()                   # CrAM's code: at the answer tokens themselves
        out[0, l] = v_ok[H] - v_ok[:H]; out[1, l] = v_cr[H] - v_cr[:H]
    return out


t0 = time.time(); S = []
for i, key in enumerate(items):
    _, ids, dm, _ = J[key]; ans = G[key][1][:12]
    S.append(head_scores(torch.tensor([ids + ans], device=dev), torch.tensor(dm + [0] * len(ans)), ans))
    if i % 10 == 0: print(f"{i + 1}/{len(items)} ({time.time() - t0:.0f}s) T={len(ids) + len(ans)} name tokens {sum(dm)}", flush=True)
S = np.array(S); mean = S.mean(0)
lists = []
for j in range(2):
    order = np.argsort(mean[j].ravel())[::-1]; lists.append([[float(mean[j].ravel()[i]), [int(i // H), int(i % H)]] for i in order])
top = lambda r, k: {tuple(x[1]) for x in r[:k]}
ov = {k: len(top(lists[0], k) & top(lists[1], k)) for k in (16, 64, 256, 512)}
json.dump(lists[0], open(OUT, "w"), indent=0)
json.dump(dict(model=os.environ["MODEL"], base=os.environ.get("BASE_PATH"), dtype=str(DT), n_items=len(items), items=[[int(k), t, G[(k, t)][0]] for k, t in items],
               n_candidates=len(cand), n_correct=len(good), score_cram_indexing=lists[1], overlap_with_cram_indexing=ov,
               per_item_sd=float(S[:, 0].std(0).mean())), open(OUT.with_name(OUT.stem + "_meta.json"), "w"), indent=0)
print("top 10 heads:", [x[1] for x in lists[0][:10]], "scores", [round(x[0], 2) for x in lists[0][:10]])
print(f"overlap of top-k with CrAM's indexing: {ov}; {time.time() - t0:.0f}s")
print("SPAN_HEADS_DONE", OUT, flush=True)
