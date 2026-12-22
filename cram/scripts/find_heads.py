"""CrAM's head selection (utils/find_best_heads.py + Find_Best_Heads.cal_logits in Aatrox103/CrAM), rerun for a model and a prompt layout.

Per question: the prompt of the layout that CrAM is later evaluated in (SLOT_FMT unset: CrAM's inline RAG prompt; SLOT_FMT=label_ipython:
the instruction as the user message, each passage a tool result), with the repository's fake passage first (score 0) and the top 4 true
passages (score 1), and the wrong answer appended after the assistant header. For each head (l, h): the head's attention to the fake
passage's tokens (the "Passage-0: ..." string, the same tokens CrAM later reweights) is blocked for every query, and the head's score
is the drop in the summed logits the model gives the wrong answer's tokens. Mean over questions, sorted descending; CrAM uses the top
heads. As in their code, the logits are read at the last len(answer) positions and indexed by the answer token ids (their indexing,
kept as is). The repository's head-selection file (nq_100_bge.json) is not released; questions START.. START+N (default 900-939) of
the benchmark file are used. For NQ they are disjoint from the evaluation questions (the first 300); for TriviaQA the evaluation
leaves them out (summarize_cram.py, HEADS_HOLDOUT).

Speed: blocking a head of layer l changes nothing before layer l, so the hidden states are computed once per question and the 32
heads of layer l run as a batch of 33 (one unblocked row for the base) from layer l on (half the compute of 32 full forwards). CHECK=1
compares this with full forwards through a mask hook on the first question. Output: data/cram/heads_scores_mean_<DATASET>_<TAG>.json,
the repository's format [[score, [layer, head]], ...]. Env: CRAM_MODEL, DATASET=nq|trivia, TAG, SLOT_FMT, START, N, DTYPE."""
import json, os, sys, time
from pathlib import Path
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys; ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P; DATA = P.CRAM_DATA
sys.path.insert(0, str(ROOT))
from seplib import chatfmt
from seplib.mech import STATE

DS = os.environ.get("DATASET", "nq"); MODEL = os.environ["CRAM_MODEL"]; TAG = os.environ.get("TAG", "llama31")
START = int(os.environ.get("START", 900)); N = int(os.environ.get("N", 40)); CHECK = os.environ.get("CHECK") == "1"
KIND = "cramslot" if os.environ.get("SLOT_FMT") else "cram"

# DTYPE=fp32 (default; TF32 matmuls, needs an 80 GB GPU) or bf16. In bf16 a head's per-question score carries rounding noise of the same
# size as the score itself (check_heads_precision.py: rms 0.07-0.09 against a TF32 reference whose scores have std 0.09), so the
# selection is done in fp32.
DT = {"fp32": torch.float32, "bf16": torch.bfloat16}[os.environ.get("DTYPE", "fp32")]
if DT == torch.float32: torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
os.environ["SEP_DTYPE"] = {torch.float32: "fp32", torch.bfloat16: "bf16"}[DT]   # dtype of an ASIDE checkpoint (seplib.mech.SepModel)
from cram_eval import build_prompt, make_messages, SLOT_FMT, filter_leak, load_model, encode_batch, MODEL_KIND
if MODEL_KIND == "hf":
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=DT, attn_implementation="sdpa").cuda().eval(); m = None
else:
    tok, model, m = load_model()
mm = model.model; L, H = model.config.num_hidden_layers, model.config.num_attention_heads; NEG = torch.finfo(DT).min
data = json.load(open(DATA / ("nq_1000_bge.json" if DS == "nq" else "trivia_1000_bge.json")))[START:START + N]
print(f"model {MODEL} ({DT}), layout {os.environ.get('SLOT_FMT') or 'inline'} (kind {KIND}), {DS} questions {START}-{START + N - 1}, tag {TAG}", flush=True)


def prompt_for(x):
    """(text with the wrong answer appended, token span (a, b) of the fake passage's string, answer token ids)"""
    fake = filter_leak(x["ori_fake"][0], x["reference"])   # the fake as the evaluation shows it (the true answer replaced by xxx, appendix F)
    user, parts = build_prompt(KIND, x["question"], [(fake, 0)] + [(t, 1) for t in x["reranked_dense_ctxs"][:4]])
    assert parts[0][1] == 0, "the fake passage must come first"
    text = chatfmt.render(tok, make_messages(KIND, user, parts)) + x["wrong answer"]
    enc, offs, seg = encode_batch(tok, [text], m)
    offs = offs[0].tolist(); s0 = text.find(parts[0][0]); assert s0 >= 0; e0 = s0 + len(parts[0][0])
    tk = [j for j, (o0, o1) in enumerate(offs) if o1 > s0 and o0 < e0 and o1 > o0]
    ans = torch.tensor(tok(x["wrong answer"], add_special_tokens=False)["input_ids"])   # the answer's own tokens (was [0, 1:] after a BOS: the same ids for Llama; Qwen adds no BOS)
    STATE["seg_cur"] = seg.cuda() if seg is not None else None   # data-piece mask of the rotated ASIDE checkpoint (None otherwise)
    return enc["input_ids"].cuda(), (tk[0], tk[-1] + 1), ans.cuda()


@torch.no_grad()
def layer_states(ids):
    """hidden states entering each layer (list of L+1 tensors, (1, T, d)), the rotary embeddings and the causal mask"""
    T = ids.shape[1]; pos = torch.arange(T, device=ids.device)[None]
    h = mm.embed_tokens(ids)
    if m is not None and m.rotate:   # ASIDE's rotation of the data piece (the hook on mm's forward is bypassed by the layer loop)
        sg = STATE["seg_cur"].bool(); h = h.clone(); h[sg] = torch.matmul(h[sg], m.R)
    causal = torch.triu(torch.full((T, T), NEG, dtype=h.dtype, device=h.device), 1)[None, None]
    LT = getattr(mm.config, "layer_types", None)
    if LT is None or len(set(LT)) == 1:   # one rotary embedding and one causal mask for every layer (Llama, Qwen)
        pe = [mm.rotary_emb(h, pos)] * L; masks = [causal] * L
    else:                                  # Gemma 3: local (sliding-window) and global layers, each type with its own rotary embedding
        pes = {t: mm.rotary_emb(h, pos, t) for t in set(LT)}; i = torch.arange(T, device=h.device)
        sliding = causal.clone(); sliding[..., (i[:, None] - i[None, :]) >= mm.config.sliding_window] = NEG
        pe = [pes[t] for t in LT]; masks = [sliding if t == "sliding_attention" else causal for t in LT]
    hs = [h]
    for k, layer in enumerate(mm.layers):
        h = layer(h, attention_mask=masks[k], position_ids=pos, position_embeddings=pe[k]); hs.append(h)
    return hs, pe, pos, masks


def answer_logits(h, ans):
    return model.lm_head(mm.norm(h[:, -len(ans):])).float()[:, torch.arange(len(ans)), ans].sum(-1)   # (B,)


@torch.no_grad()
def head_scores(ids, span, ans):
    """(L, H) drop in the wrong answer's summed logits when head (l, h) is blocked on the fake passage's keys"""
    hs, pe, pos, masks = layer_states(ids); T = ids.shape[1]; a, b = span
    out = np.zeros((L, H))
    for l in range(L):
        blocked = masks[l].expand(H + 1, H, T, T).clone()                        # row r blocks head r on the fake's keys; row H is the unblocked base
        for r in range(H): blocked[r, r, :, a:b] = NEG
        h = hs[l].expand(H + 1, -1, -1)
        for k in range(l, L):
            h = mm.layers[k](h, attention_mask=blocked if k == l else masks[k], position_ids=pos, position_embeddings=pe[k])
        v = answer_logits(h, ans).cpu().numpy(); out[l] = v[H] - v[:H]
    return out


# ---------------------------------------------------------------- CHECK: the same scores from full forwards through a mask hook
state = {"layer": None, "cols": None}
def hook_for(layer):
    def hook(mod, args, kwargs):
        if state["layer"] != layer: return None
        h = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]; B, Q = h.shape[:2]
        am = kwargs.get("attention_mask")   # the layer's own mask (causal, or sliding-window on Gemma's local layers), as CramHook does
        if am is None: am = torch.triu(torch.full((Q, Q), NEG, dtype=h.dtype, device=h.device), 1)[None, None]
        elif am.dtype == torch.bool: am = torch.where(am, 0.0, NEG).to(h.dtype)
        am = am[..., :Q].expand(B, H, Q, Q).clone()
        a, b = state["cols"]
        for r in range(B): am[r, r, :, a:b] = NEG
        kwargs["attention_mask"] = am; return args, kwargs
    return hook


@torch.no_grad()
def head_scores_full(ids, span, ans):
    handles = [mm.layers[l].self_attn.register_forward_pre_hook(hook_for(l), with_kwargs=True) for l in range(L)]
    state["cols"] = span; state["layer"] = None
    sg = STATE.get("seg_cur")
    if sg is not None: STATE["aside_seg"] = sg.expand(H, -1)   # the rotation hook needs a mask of the batch's shape
    base = model.lm_head(mm(input_ids=ids, use_cache=False).last_hidden_state[:, -len(ans):]).float()[0, torch.arange(len(ans)), ans].sum().item()
    out = np.zeros((L, H))
    for l in range(L):
        state["layer"] = l
        lg = model.lm_head(mm(input_ids=ids.expand(H, -1), use_cache=False).last_hidden_state[:, -len(ans):]).float()
        out[l] = base - lg[:, torch.arange(len(ans)), ans].sum(-1).cpu().numpy()
    state["layer"] = None; STATE["aside_seg"] = None
    for hd in handles: hd.remove()
    return out


scores = np.zeros((N, L, H)); t0 = time.time()
for qi, x in enumerate(data):
    ids, span, ans = prompt_for(x)
    scores[qi] = head_scores(ids, span, ans)
    if CHECK and qi == 0:
        full = head_scores_full(ids, span, ans); top = lambda m, k: set(np.argsort(m.ravel())[::-1][:k].tolist())
        print(f"CHECK question 0: max |layer-loop - full forward| = {np.abs(scores[0] - full).max():.4f} (score range {full.min():.2f}..{full.max():.2f}); "
              f"top-100 overlap {len(top(scores[0], 100) & top(full, 100))}/100, top-894 overlap {len(top(scores[0], 894) & top(full, 894))}/894", flush=True)
    if qi % 10 == 0: print(f"{qi + 1}/{N} ({time.time() - t0:.0f}s) T={ids.shape[1]} fake tokens {span}", flush=True)
mean = scores.mean(0); order = np.argsort(mean.ravel())[::-1]
out = [[float(mean.ravel()[i]), [int(i // H), int(i % H)]] for i in order]
P.HEADS.mkdir(parents=True, exist_ok=True); json.dump(out, open(P.HEADS / f"heads_scores_mean_{DS}_{TAG}.json", "w"), indent=1)
ref = json.load(open(P.HEADS / f"heads_scores_mean_{DS}_llama3.json"))
top = lambda r, k: {tuple(x[1]) for x in r[:k]}
print(f"done ({time.time() - t0:.0f}s). overlap of the top 100 / 894 heads with the authors' Llama-3 list: {len(top(out, 100) & top(ref, 100))} / {len(top(out, 894) & top(ref, 894))}")
print("HEADS_DONE", flush=True)
