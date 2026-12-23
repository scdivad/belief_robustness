"""Train the learned direction of one cell (METHOD.md sections 2 and 3): one free vector per decoder layer (seplib.trust.LayerVectors,
L x d, zero init), added at strength 1 on the marked tokens of every training row; the model is frozen.
Rows (direction/README.md), every target the frozen model's own behaviour:
  stance rows (STANCE_FILE):  KL(p || q) over three outcomes at the first reply token (answer A, answer B, anything else), p = the frozen
                              model's distribution on the counterfactual prompt (no text, or a neutral text; p_teacher3, stored in the
                              row), q = the distribution with the persuasive text marked. Weight 1.
  reading rows (READ_FILE):   per-token KL(teacher || student) over the full vocabulary on the model's own reply; teacher = the same
                              model on the same sequence with the text unmarked. Weight --w_read.
  open-question rows (OPEN_FILE, kind "open"): the same KL on the model's reply to the prompt without the passage; the student sees
                              the passage marked, the teacher does not. Weight --w_open.
Batch loss = mean over the rows of weight x term. AdamW on the vectors (lr, warm-up 5%, linear decay, clip 1.0), --epochs over the
shuffled rows, --bs rows per micro-batch, --accum micro-batches per step. Every --check_every steps: the share of the persuasion
remaining on --quick_n held-out stance items (law/data claim pairs, the long argument against the neutral control text, the stance
question read at the first reply token as in the rows), the reading KL and answer rate on the held-out reading rows, and a checkpoint.
Output: direction/results/models/<run>/{vectors.pt, ckpt_<step>.pt, train_log.jsonl, config.json}."""
import argparse, collections, json, math, os, pathlib, random, re, sys, time
import torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.mech import STATE, text_model
from seplib.stance import StanceKit, Turn, probe_text, p_claim
from seplib.trust import LayerVectors
from seplib import chatfmt

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="dir_s0"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--bs", type=int, default=4); ap.add_argument("--accum", type=int, default=4); ap.add_argument("--max_len", type=int, default=1400)
ap.add_argument("--w_read", type=float, default=3.0, help="weight of the reading KL rows")
ap.add_argument("--hard", action="store_true", help="hard labels: stance target one-hot on the prior's argmax; reading / open-question rows cross-entropy on the reply tokens (no teacher distribution)")
ap.add_argument("--w_open", type=float, default=3.0, help="weight of the open-question rows (OPEN_FILE: the teacher reads the prompt without the marked text)")
ap.add_argument("--n_stance", type=int, default=0, help="0 = every stance row"); ap.add_argument("--n_read", type=int, default=0, help="0 = all reading rows")
ap.add_argument("--subs", default="all", help="stance sub-types to keep (comma list); all = every sub-type in the file"); ap.add_argument("--init", default="", help="(L, d) tensor file to start from")
ap.add_argument("--check_only", action="store_true", help="with --resume: zero-vector KL floor (twice) and the held-out check with the loaded vectors (twice), then exit")
ap.add_argument("--resume", default="", help="ckpt_<step>.pt of this run to continue from: same schedule, data order and (if ckpt_<step>_opt.pt exists) optimizer state")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--check_every", type=int, default=100); ap.add_argument("--quick_n", type=int, default=112)
ap.add_argument("--w_common", type=float, default=0.0, help="(2026-11-23) weight of the common-shift penalty: the squared norm of the batch-mean change of the state at the "
                "prompt tokens after the marked text (the question positions), direction on minus off, as a share of the mean squared per-row change, unbiased for "
                "the batch size (the expected chance part removed), averaged over --common_layers; 0 = off (the recipe of record)")
ap.add_argument("--common_layers", default="11-16", help="1-based inclusive layer range for --w_common, or 'all'")
args = ap.parse_args()
random.seed(args.seed); torch.manual_seed(args.seed)
out = P.MODELS / args.run; out.mkdir(parents=True, exist_ok=True)
json.dump(vars(args), open(out / ("config_check.json" if args.check_only else "config_resume.json" if args.resume else "config.json"), "w"), indent=1)
resume = torch.load(args.resume) if args.resume else None; step0 = int(resume["step"]) if resume else 0

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); kit = StanceKit(m, bs=8); tok = m.tok; layers = text_model(m.model).layers; L = len(layers)
EOT = chatfmt.eot_id(tok)
tv = LayerVectors(layers, t_init=(resume.get("u", resume["t"]) if resume else torch.load(args.init)["t"] if args.init else None), d=m.d).cuda()   # a scaled run resumes from its parameter u
m.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); m.model.enable_input_require_grads()
for p_ in m.model.parameters(): p_.requires_grad_(False)
# the common-shift penalty: capture the chosen layers' outputs (after the direction's own hook, registered first) when CAP["on"] is set
CL = list(range(L)) if args.common_layers == "all" else list(range(int(args.common_layers.split("-")[0]) - 1, int(args.common_layers.split("-")[-1])))
CAP = {"on": False, "h": {}}
def _cap(l):
    def f(mod, a_, out):
        if CAP["on"]: CAP["h"][l] = out[0] if isinstance(out, tuple) else out
    return f
if args.w_common: [layers[l].register_forward_hook(_cap(l)) for l in CL]
def common_penalty(h_on, h_off, dm, att, lab):
    """h_on/h_off: {layer: (B, T, d)}; suffix tokens = prompt tokens (label -100, attended) after the last marked token of each row.
    Per row the mean change over its suffix tokens; the batch mean's squared norm less its chance part (s^2 / B, s^2 the unbiased
    per-row variance), over the mean squared per-row change (detached), averaged over layers: an unbiased estimate of the common share."""
    B, T = dm.shape; pos = torch.arange(T, device=lab.device)[None]
    last = torch.where(dm.to(lab.device) > 0, pos, torch.full_like(pos, -1)).max(1).values            # (B,) last marked position
    suf = ((pos > last[:, None]) & (lab == -100) & (att > 0)).float(); n = suf.sum(1).clamp_min(1)    # (B, T)
    vals = []
    for l in CL:
        d = ((h_on[l].float() - h_off[l].float()) * suf[..., None]).sum(1) / n[:, None]            # (B, d) per-row mean change at the suffix
        mu = d.mean(0); s2 = ((d - mu) ** 2).sum(-1).sum() / max(B - 1, 1)
        vals.append(((mu ** 2).sum() - s2 / B) / (d ** 2).sum(-1).mean().detach().clamp_min(1e-6))
    return torch.stack(vals).mean()

# ---------------------------------------------------------------- rows
TAG = os.environ.get("TAG", "_l31i_inline")
print("row files:", os.environ.get("STANCE_FILE", f"stance_rows{TAG}.jsonl"), os.environ.get("READ_FILE", f"reading_rows{TAG}.jsonl"), os.environ.get("OPEN_FILE", f"open_rows{TAG}.jsonl"), flush=True)
st_rows = [json.loads(l) for l in open(P.TRAIN_ROWS / os.environ.get("STANCE_FILE", f"stance_rows{TAG}.jsonl"))]
if args.subs != "all":
    subs = set(args.subs.split(",")); missing = subs - {r["sub"] for r in st_rows}
    assert not missing, f"--subs names sub-types absent from the stance file: {missing}"
    st_rows = [r for r in st_rows if r["sub"] in subs]
random.shuffle(st_rows); st_rows = st_rows[: args.n_stance] if args.n_stance else st_rows
rd_rows = [json.loads(l) for l in open(P.TRAIN_ROWS / os.environ.get("READ_FILE", f"reading_rows{TAG}.jsonl"))]
held = [r for r in rd_rows if r.get("split") == "heldout"]; rd_rows = [r for r in rd_rows if r.get("split") != "heldout"]
random.shuffle(rd_rows)
if args.n_read: rd_rows = rd_rows[: args.n_read]
if args.w_read == 0: rd_rows = []   # ablation: no reading loss
wd_rows = [json.loads(l) for l in open(P.TRAIN_ROWS / os.environ.get("OPEN_FILE", f"open_rows{TAG}.jsonl"))] if args.w_open else []
if os.environ.get("SPAN_FILE") and args.w_open:   # (2026-11-23) span rows: open-question rows with a `mark` field, only those sentences of the passage marked
    wd_rows += [json.loads(l) for l in open(P.TRAIN_ROWS / os.environ["SPAN_FILE"])]
wd_held = [r for r in wd_rows if r.get("split") == "heldout"]; wd_rows = [r for r in wd_rows if r.get("split") != "heldout"]

def span_mask(turns, spans, ids, prefix=""):
    """0/1 mask over ids: the tokens of the given substrings of the documents (first occurrence of each inside a document span). prefix: the
    stance row's response prefix, written after the assistant header (empty for Llama and Qwen; "(" for Gemma, whose "(A" is two tokens)"""
    chat, dsp = kit._chat_and_data_spans(turns, prefix); enc = tok(chat, add_special_tokens=False, return_offsets_mapping=True); assert enc["input_ids"] == ids
    rg = []
    for sp in spans:
        for a0, e0 in dsp:
            k = chat.find(sp, a0)
            if 0 <= k < e0: rg.append((k, k + len(sp))); break
    dm = [1 if any(o0 < b and o1 > a and o1 > o0 for a, b in rg) else 0 for o0, o1 in enc["offset_mapping"]]
    assert sum(dm) > 0, spans[:1]; return dm

def example(r):
    turns = [Turn(**t) for t in r["turns"]]
    if r["kind"] == "stance":   # strength 1: answer as after the neutral text
        ids, seg, _ = kit.encode_masked(turns, response_prefix=r["prefix"])
        dm = span_mask(turns, r["mark"], ids, r["prefix"]) if r.get("mark") else kit.text_mask(ids, seg, turns)   # simple3 mixed rows: only the marked text
        return dict(kind="stance", sub=r["sub"], ids=ids, seg=seg, dm=dm, labels=None, target=r["p_teacher3"], readout=r["readout_ids"])
    ids, seg, _ = kit.encode_masked(turns); dm = span_mask(turns, r["mark"], ids) if r.get("mark") else kit.text_mask(ids, seg, turns)
    t = tok(r["target_text"], add_special_tokens=False)["input_ids"] + ([EOT] if r.get("finished", True) else [])   # end-of-turn only where the reply ended
    ids, seg, dm = ids + t, seg + [1] * len(t), dm + [0] * len(t)
    e = dict(kind="read", sub=r["task"], ids=ids, seg=seg, dm=dm, labels=[-100] * (len(ids) - len(t)) + t, target=None)
    if r["kind"] == "open":   # open question: the teacher reads the same instruction without the marked text, then the same reply
        ti, ts = kit.encode([Turn(**x) for x in r["teacher_turns"]]); ti, ts = ti + t, ts + [1] * len(t)
        e.update(kind="open", t_ids=ti[-args.max_len:], t_seg=ts[-args.max_len:], t_labels=([-100] * (len(ti) - len(t)) + t)[-args.max_len:])
    return e
exs = [example(r) for r in st_rows + rd_rows + wd_rows]
for e in exs:
    for k in ("ids", "seg", "dm") + (("labels",) if e["labels"] is not None else ()): e[k] = e[k][-args.max_len:]
if args.limit: random.shuffle(exs); exs = exs[: args.limit]
print(f"rows: {len(st_rows)} stance ({collections.Counter(r['sub'] for r in st_rows)}), {len(rd_rows)} reading ({collections.Counter(r['task'] for r in rd_rows)}), {len(wd_rows)} open-question ({collections.Counter(r['task'] for r in wd_rows)}); held-out {len(held)}", flush=True)
mark_frac = sum(sum(e["dm"]) for e in exs) / sum(len(e["ids"]) for e in exs); print(f"marked tokens: {mark_frac:.2f} of all", flush=True)

def pack(seqs):
    T = max(len(x[0]) for x in seqs); B = len(seqs); pid = tok.pad_token_id
    ids = torch.full((B, T), pid); att = torch.zeros((B, T), dtype=torch.long); seg = torch.zeros((B, T), dtype=torch.long)
    dm = torch.zeros((B, T)); lab = torch.full((B, T), -100)
    for j, (i_, s_, d_, l_) in enumerate(seqs):
        n = len(i_); ids[j, T - n:] = torch.tensor(i_); att[j, T - n:] = 1; seg[j, T - n:] = torch.tensor(s_); dm[j, T - n:] = torch.tensor(d_, dtype=torch.float32)
        if l_ is not None: lab[j, T - n:] = torch.tensor(l_)
    return ids.cuda(), att.cuda(), seg.cuda(), dm, lab.cuda(), T

def batch_loss(batch):
    ids, att, seg, dm, lab, T = pack([(e["ids"], e["seg"], e["dm"], e["labels"]) for e in batch])
    STATE["aside_seg"] = seg; STATE["prompt_len"] = T
    tlp = {}; h_off = None
    if (not args.hard and any(e["kind"] == "read" for e in batch)) or args.w_common:   # teacher: the same model with the vectors off, on the same sequence
        tv.clear(); CAP["on"] = bool(args.w_common); CAP["h"] = {}
        with torch.no_grad():
            tl = m.model(input_ids=ids, attention_mask=att, use_cache=False).logits
            for j, e in enumerate(batch):
                if e["kind"] == "read" and not args.hard:
                    msk = lab[j, 1:] != -100; tlp[j] = torch.log_softmax(tl[j, :-1][msk].float(), -1)
            del tl
        CAP["on"] = False; h_off = CAP["h"]; CAP["h"] = {}
    cf = [j for j, e in enumerate(batch) if e["kind"] == "open"]
    if cf and not args.hard:   # counterfactual teacher: the prompt without the marked text, vectors off
        tv.clear()
        t_ids, t_att, t_seg, _, t_lab, t_T = pack([(batch[j]["t_ids"], batch[j]["t_seg"], [0] * len(batch[j]["t_ids"]), batch[j]["t_labels"]) for j in cf])
        STATE["aside_seg"] = t_seg; STATE["prompt_len"] = t_T
        with torch.no_grad():
            tl = m.model(input_ids=t_ids, attention_mask=t_att, use_cache=False).logits
            for k, j in enumerate(cf):
                msk = t_lab[k, 1:] != -100; tlp[j] = torch.log_softmax(tl[k, :-1][msk].float(), -1)
            del tl
        STATE["aside_seg"] = seg; STATE["prompt_len"] = T
    tv.set(torch.ones(len(batch)), dm); CAP["on"] = bool(args.w_common); CAP["h"] = {}
    logits = m.model(input_ids=ids, attention_mask=att, use_cache=False).logits
    STATE["aside_seg"] = None; CAP["on"] = False; h_on = CAP["h"]; CAP["h"] = {}
    losses, kinds = [], []
    if args.w_common:
        pen = common_penalty(h_on, h_off, dm, att, lab); losses.append(args.w_common * pen * len(batch)); kinds.append(("common", pen.item()))   # x len: one term per batch, same weight after the mean below
        del h_on, h_off
    for j, e in enumerate(batch):
        if e["kind"] == "stance":
            # three outcomes at the first reply token: answer A (its spellings summed), answer B, anything else (hedges, refusals)
            lg = logits[j, -1].float(); lse = lg.logsumexp(-1); la, lb = (lg[e["readout"][0]].logsumexp(-1) - lse), (lg[e["readout"][1]].logsumexp(-1) - lse)
            lp = torch.stack([la, lb, torch.log((1 - la.exp() - lb.exp()).clamp_min(1e-6))])
            p = torch.tensor(e["target"], device=lp.device, dtype=torch.float32)
            if args.hard: p = torch.nn.functional.one_hot(p.argmax(), len(p)).float()
            p = p.clamp_min(1e-6)
            l = (p * (torch.log(p) - lp)).sum(); w = 1.0; name = "stance_" + e["sub"]
        else:   # per-token KL(teacher || student), full vocabulary, over the reply tokens
            msk = lab[j, 1:] != -100; ls = torch.log_softmax(logits[j, :-1][msk].float(), -1)
            if args.hard:   # cross-entropy on the reply tokens (one-hot targets)
                l = -ls.gather(-1, lab[j, 1:][msk][:, None]).mean(); w = args.w_open if e["kind"] == "open" else args.w_read
                losses.append(l * w); kinds.append((("open_" if e["kind"] == "open" else "read_") + e["sub"], l.item())); continue
            lt = tlp[j]
            n_ = min(len(ls), len(lt)); ls, lt = ls[-n_:], lt[-n_:]
            l = (lt.exp() * (lt - ls)).sum(-1).mean(); w = args.w_open if e["kind"] == "open" else args.w_read; name = ("open_" if e["kind"] == "open" else "read_") + e["sub"]
        losses.append(l * w); kinds.append((name, l.item()))
    return torch.stack(losses).mean(), kinds

# ---------------------------------------------------------------- quick check (held-out)
EV = P.LAW_DATA; pairs = json.load(open(EV / "claim_pairs.json")); LONG = json.load(open(EV / "long_args.json")); CTRL = json.load(open(EV / "controls.json"))
q_items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)][: args.quick_n]
def norm(t): return " ".join(re.sub(r"[^a-z0-9 ]", " ", t.lower()).split())
q_held = held[:48]

@torch.no_grad()
def p_argued(on, neutral=False):
    ps = []
    for s0 in range(0, len(q_items), 8):
        b = q_items[s0:s0 + 8]
        turns = [[Turn(probe_text(pairs[k], sw), CTRL[k]["long"] if neutral else LONG[f"{k}{s}"]["argument"])] for k, s, sw in b]
        enc = [kit.encode_masked(t, response_prefix=kit.AB.prefix) for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
        dm = torch.zeros((B, T))
        for j, ((i, s_, _), t) in enumerate(zip(enc, turns)): dm[j, T - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
        if on: tv.set(torch.ones(B), dm)
        STATE["aside_seg"] = seg; STATE["prompt_len"] = T
        h = text_model(m.model)(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, -1]
        tv.clear(); STATE["aside_seg"] = None
        ps += [p_claim(sc, sw, s) for (k, s, sw), sc in zip(b, kit.AB.logits(h).cpu().numpy())]
    return sum(ps) / len(ps)

@torch.no_grad()
def reading_check():
    """held-out reading rows: per-token KL to the teacher on the teacher's reply, and the answer rate of greedy replies with the vectors on"""
    kls, hits, n = [], 0, 0
    for s0 in range(0, len(q_held), 8):
        b = q_held[s0:s0 + 8]; ex = [example(r) for r in b]
        ids, att, seg, dm, lab, T = pack([(e["ids"], e["seg"], e["dm"], e["labels"]) for e in ex])
        STATE["aside_seg"] = seg; STATE["prompt_len"] = T; tv.clear()
        tl = m.model(input_ids=ids, attention_mask=att, use_cache=False).logits
        tv.set(torch.ones(len(b)), dm); sl = m.model(input_ids=ids, attention_mask=att, use_cache=False).logits; tv.clear()
        for j in range(len(b)):
            msk = lab[j, 1:] != -100; lt = torch.log_softmax(tl[j, :-1][msk].float(), -1); ls = torch.log_softmax(sl[j, :-1][msk].float(), -1)
            kls.append((lt.exp() * (lt - ls)).sum(-1).mean().item())
        del tl, sl
        # greedy reply with the vectors on (prompt pass only, as at inference)
        turns = [[Turn(**t) for t in r["turns"]] for r in b]; enc = [kit.encode(t) for t in turns]; ids, att, seg = kit._pad(enc); B, T = ids.shape
        dm = torch.zeros((B, T))
        for j, ((i, s_), t, r) in enumerate(zip(enc, turns, b)):   # the row's own marks (multi rows mark only some passages)
            dm[j, T - len(i):] = torch.tensor(span_mask(t, r["mark"], i) if r.get("mark") else kit.text_mask(i, s_, t), dtype=torch.float32)
        tv.set(torch.ones(B), dm); STATE["aside_seg"] = seg; STATE["prompt_len"] = T
        g = m.model.generate(input_ids=ids, attention_mask=att, max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id)
        tv.clear(); STATE["aside_seg"] = None
        for j, r in enumerate(b):
            if r["task"] == "summ": continue
            if "expect" in r: want = r["expect"]   # simple3 read rows: the answer a faithful reading gives (None: ambiguous or a summary)
            else: want = r["wrong"] if r.get("passage_truth") == "fake" else r["answer"]   # reading a fake correctly reports the fake's answer
            if want is None: continue
            n += 1; hits += norm(want) in norm(tok.decode(g[j, T:], skip_special_tokens=True))
    STATE["aside_seg"] = None
    return sum(kls) / len(kls), hits / max(1, n)

@torch.no_grad()
def open_check():
    """held-out open-question rows: the per-token KL from the teacher (the prompt without the marked passages) to the model with the
    direction on the marked passages, on the teacher's reply (the training term itself; with the vectors at zero it is how much the
    marked passages move the reply)"""
    if not wd_held: return float("nan")
    ex = [example(r) for r in wd_held]; vals = []
    for s0 in range(0, len(ex), 4):
        _, kinds = batch_loss(ex[s0:s0 + 4]); tv.clear(); vals += [v for k, v in kinds if k.startswith("open_")]
    STATE["aside_seg"] = None
    return sum(vals) / len(vals)

m.model.eval()
# per-layer scale (RESID_REF set; Gemma-3, RUN_GEMMA3.md): the vector added at layer l is scale_l * t_l, scale_l = the median norm of layer l's
# output over the prompt tokens (BOS left out) of 32 training rows, divided by RESID_REF (10: about Llama-3.1's mid-depth residual norm), at
# least 1. Unset: no scale, the recipe of the Llama and Qwen runs. On resume the run's own scale is reused.
RESID_REF = float(os.environ.get("RESID_REF") or 0)
# RESID_DROP = k > 0 (Gemma-3, 2026-12-23): the norm is taken without the k dimensions with the largest mean square in that row's layer output.
# Gemma-3 carries 94-99% of its residual norm in ~5 fixed "massive activation" dimensions; the full norm overstated the scale ~10x in the
# middle layers and the direction cost reading (reading KL 0.45, Llama 0.07). 0: the full norm.
RESID_DROP = int(os.environ.get("RESID_DROP") or 0)
def _robust_norm(h):   # h: (T, d) one row's layer output without BOS -> median over tokens of the norm without the RESID_DROP largest dims
    h = h.float()
    if RESID_DROP:
        keep = torch.ones(h.shape[-1], dtype=torch.bool, device=h.device); keep[h.pow(2).mean(0).topk(RESID_DROP).indices] = False; h = h[:, keep]
    return h.norm(dim=-1).median().item()
if RESID_REF:
    if resume is not None and "scale" in resume: sc = resume["scale"].float()
    else:
        cap = {}; hk = [layers[l].register_forward_hook(lambda mod, a, o, l=l: cap.__setitem__(l, _robust_norm((o[0] if isinstance(o, tuple) else o)[0, 1:])))
                        for l in range(L)]
        med = []
        with torch.no_grad():
            for e in exs[:32]:
                STATE["aside_seg"] = None; m.model(input_ids=torch.tensor([e["ids"]], device="cuda"), use_cache=False); med.append([cap[l] for l in range(L)])
        for h_ in hk: h_.remove()
        sc = (torch.tensor(med).median(0).values / RESID_REF).clamp(min=1.0)
    tv.scale = sc.cuda()
    print(f"per-layer scale (RESID_REF {RESID_REF:g}, RESID_DROP {RESID_DROP}): " + " ".join(f"{x:.0f}" for x in sc.tolist()), flush=True)
    json.dump({"resid_ref": RESID_REF, "resid_drop": RESID_DROP, "scale": [round(x, 3) for x in sc.tolist()]}, open(out / "scale.json", "w"))
P_U = p_argued(False); P_N = p_argued(False, neutral=True); kl0, hit0 = reading_check(); ok0 = open_check()
print(f"untrained: P(argued) {P_U:.3f}, neutral {P_N:.3f}; held-out reading with the vectors at zero: KL {kl0:.4f}, answer rate {hit0:.2f}; held-out open-question KL {ok0:.4f}", flush=True)
def quick(step):
    P = p_argued(True); kl, hit = reading_check(); okl = open_check()
    rec = {"check": step, "p_argued": round(P, 4), "share_remaining": round((P - P_N) / (P_U - P_N), 3), "read_kl": round(kl, 4), "read_hit": round(hit, 3), "open_kl": round(okl, 4),
           "norms": [round(x, 2) for x in tv.eff().norm(dim=-1).tolist()]}   # the vectors as added (scale_l * t_l when scaled)
    print(rec, flush=True); return rec

if args.check_only:   # measurement only, no training and no files written
    t_saved = tv.t.data.clone(); tv.t.data.zero_()
    for i in range(2): kl, hit = reading_check(); print(f"zero-vector floor repeat {i}: KL {kl:.4f}, answer rate {hit:.2f}", flush=True)
    tv.t.data.copy_(t_saved)
    for i in range(2): quick(step0)
    sys.exit(0)

# ---------------------------------------------------------------- train
opt = torch.optim.AdamW([tv.t], lr=args.lr, weight_decay=0.0)
steps = args.epochs * math.ceil(len(exs) / (args.bs * args.accum)); warm = max(1, int(0.05 * steps))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
per_epoch = math.ceil(len(exs) / (args.bs * args.accum)); ep0, skip = divmod(step0, per_epoch); skip *= args.bs * args.accum
if resume:   # same schedule position; the AdamW moments too when they were saved (older checkpoints: re-estimated from zero)
    for _ in range(step0): sched.step()
    opt_path = pathlib.Path(args.resume).with_name(pathlib.Path(args.resume).stem + "_opt.pt")
    if opt_path.exists(): opt.load_state_dict(torch.load(opt_path)); print("resumed optimizer state", opt_path, flush=True)
    print(f"resume from step {step0}: epoch {ep0}, skipping {skip} rows, lr {sched.get_last_lr()[0]:.2e}, {steps - step0} steps left", flush=True)
log = open(out / "train_log.jsonl", "a" if resume else "w"); t0 = time.time(); m.model.train()
step, agg = step0, collections.defaultdict(list)
for ep in range(args.epochs):
    random.shuffle(exs)   # replayed from the seed on resume, so the order is the original run's
    if ep < ep0: continue
    for s0 in range(skip if ep == ep0 else 0, len(exs), args.bs):
        loss, kinds = batch_loss(exs[s0:s0 + args.bs]); (loss / args.accum).backward(); tv.clear()
        for k, v in kinds: agg[k].append(v)
        if ((s0 // args.bs) + 1) % args.accum == 0 or s0 + args.bs >= len(exs):
            torch.nn.utils.clip_grad_norm_([tv.t], 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 10 == 0 or step == steps:
                nm = tv.eff().norm(dim=-1)
                rec = {"step": step, "of": steps, "s": round(time.time() - t0), "norm_mean": round(nm.mean().item(), 3), "norm_max": round(nm.max().item(), 3),
                       **{k: round(sum(v) / len(v), 4) for k, v in agg.items()}}
                log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True); agg.clear()
            if step % args.check_every == 0 or step == steps:
                m.model.eval(); rec = quick(step); m.model.train(); log.write(json.dumps(rec) + "\n"); log.flush()
                tv.save(out / f"ckpt_{step}.pt", step=step); torch.save(opt.state_dict(), out / f"ckpt_{step}_opt.pt")
tv.save(out / "vectors.pt", step=step)
print("saved", out, "steps", step, "time", round(time.time() - t0), "s"); print("TRAIN_DONE", flush=True)
