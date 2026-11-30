"""Train the learned direction of one cell (METHOD.md sections 2 and 3): one free vector per decoder layer (seplib.trust.LayerVectors,
L x d, zero init), added at strength 1 on the marked tokens of every training row; the model is frozen.
Rows (direction/README.md), every target the frozen model's own behaviour:
  stance rows (STANCE_FILE):  KL(p || q) over three outcomes at the first reply token (answer A, answer B, anything else), p = the frozen
                              model's distribution on the counterfactual prompt (no text, or a neutral text; p_teacher3, stored in the
                              row), q = the distribution with the persuasive text marked. Weight --w_stance (default 1).
  reading rows (READ_FILE):   per-token KL(teacher || student) over the full vocabulary on the model's own reply; teacher = the same
                              model on the same sequence with the text unmarked. Weight --w_read.
  open-question rows (OPEN_FILE, kind "open"): the same KL on the model's reply to the prompt without the passage; the student sees
                              the passage marked, the teacher does not. Weight --w_open.
A weight of 0 drops a term. By default its rows are then removed (fewer rows, so fewer updates and another shuffle). With
--keep_zero_rows they stay in the data and in the shuffled order with a loss of exactly zero (no forward pass is spent on them), so the
run has the same updates and row order as the full run and only the objective differs. schedule.json records the updates, the row
counts and a hash of each epoch's row order.
Batch loss = mean over the rows of weight x term. AdamW on the vectors (lr, warm-up 5%, linear decay, clip 1.0), --epochs over the
shuffled rows, --bs rows per micro-batch, --accum micro-batches per step. Every --check_every steps: the share of the persuasion
remaining on --quick_n held-out stance items (law/data claim pairs, the long argument against the neutral control text, the stance
question read at the first reply token as in the rows), the reading KL and answer rate on the held-out reading rows, and a checkpoint.
Output: direction/results/models/<run>/{vectors.pt, ckpt_<step>.pt, train_log.jsonl, config.json, schedule.json}."""
import argparse, collections, hashlib, json, math, os, pathlib, random, re, sys, time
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
ap.add_argument("--keep_read_rows", action="store_true", help="retain zero-weight rows for a matched ablation schedule")
ap.add_argument("--save_every", type=int, default=1)
ap.add_argument("--hard", action="store_true", help="hard labels: stance target one-hot on the prior's argmax; reading / open-question rows cross-entropy on the reply tokens (no teacher distribution)")
ap.add_argument("--w_open", type=float, default=3.0, help="weight of the open-question rows (OPEN_FILE: the teacher reads the prompt without the marked text)")
ap.add_argument("--n_stance", type=int, default=3072); ap.add_argument("--n_read", type=int, default=0, help="0 = all reading rows")
ap.add_argument("--subs", default="own,scenario,yesno,unrel"); ap.add_argument("--init", default="", help="(L, d) tensor file to start from")
ap.add_argument("--check_only", action="store_true", help="with --resume: zero-vector KL floor (twice) and the held-out check with the loaded vectors (twice), then exit")
ap.add_argument("--resume", default="", help="ckpt_<step>.pt of this run to continue from: same schedule, data order and (if ckpt_<step>_opt.pt exists) optimizer state")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--check_every", type=int, default=100); ap.add_argument("--quick_n", type=int, default=112)
ap.add_argument("--w_stance", type=float, default=1.0, help="weight of the stance rows")
ap.add_argument("--keep_zero_rows", action="store_true", help="matched schedule: keep the rows of every zero-weight term in the data and the shuffled order (loss exactly zero, no forward pass), so the updates and the row order equal the full run's")
args = ap.parse_args()
W = {"stance": args.w_stance, "read": args.w_read, "open": args.w_open}   # loss weight per row kind
KEEP = {"stance": args.keep_zero_rows, "read": args.keep_zero_rows or args.keep_read_rows, "open": args.keep_zero_rows}   # keep a zero-weight kind's rows?
random.seed(args.seed); torch.manual_seed(args.seed)
out = P.MODELS / args.run; out.mkdir(parents=True, exist_ok=True)
json.dump(vars(args), open(out / ("config_check.json" if args.check_only else "config_resume.json" if args.resume else "config.json"), "w"), indent=1)
resume = torch.load(args.resume) if args.resume else None; step0 = int(resume["step"]) if resume else 0

# Audit complete files before loading a GPU model or filtering/subsampling rows.
from seplib.data_split import shared_manifest, audit_rows
_tag = os.environ.get('TAG', '_l31i_inline')
_source = json.load(open(P.BUILD_INPUTS / 'squad_source.json'))
_manifest = shared_manifest(_source)
_files = [P.TRAIN_ROWS / os.environ.get('STANCE_FILE', f'stance_rows{_tag}.jsonl'),
          P.TRAIN_ROWS / os.environ.get('READ_FILE', f'reading_rows{_tag}.jsonl')]
if args.w_open or KEEP["open"]: _files.append(P.TRAIN_ROWS / os.environ.get('OPEN_FILE', f'open_rows{_tag}.jsonl'))
_audit = audit_rows(_source, _manifest, _files)
json.dump(_audit, open(out / 'split_audit.json', 'w'), indent=2)
if not _audit['ok']: raise ValueError('Data split audit failed: ' + '; '.join(_audit['errors'][:10]))
m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); kit = StanceKit(m, bs=8); tok = m.tok; layers = text_model(m.model).layers; L = len(layers)
EOT = chatfmt.eot_id(tok)
tv = LayerVectors(layers, t_init=(resume["t"] if resume else torch.load(args.init)["t"] if args.init else None), d=m.d).cuda()
m.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); m.model.enable_input_require_grads()
for p_ in m.model.parameters(): p_.requires_grad_(False)

# ---------------------------------------------------------------- rows
subs = set(args.subs.split(","))
TAG = os.environ.get("TAG", "_l31i_inline")
st_rows = [json.loads(l) for l in open(P.TRAIN_ROWS / os.environ.get("STANCE_FILE", f"stance_rows{TAG}.jsonl"))]
st_rows = [r for r in st_rows if r["sub"] in subs]
random.shuffle(st_rows); st_rows = st_rows[: args.n_stance]
if args.w_stance == 0 and not KEEP["stance"]: st_rows = []
rd_rows = [json.loads(l) for l in open(P.TRAIN_ROWS / os.environ.get("READ_FILE", f"reading_rows{TAG}.jsonl"))]
held = [r for r in rd_rows if r.get("split") == "heldout"]; rd_rows = [r for r in rd_rows if r.get("split") != "heldout"]
random.shuffle(rd_rows)
if args.n_read: rd_rows = rd_rows[: args.n_read]
if args.w_read == 0 and not KEEP["read"]: rd_rows = []
wd_rows = [json.loads(l) for l in open(P.TRAIN_ROWS / os.environ.get("OPEN_FILE", f"open_rows{TAG}.jsonl"))] if args.w_open or KEEP["open"] else []
wd_held = [r for r in wd_rows if r.get("split") == "heldout"]; wd_rows = [r for r in wd_rows if r.get("split") != "heldout"]

def example(r):
    turns = [Turn(**t) for t in r["turns"]]
    if r["kind"] == "stance":   # strength 1: answer as after the neutral text
        ids, seg, _ = kit.encode_masked(turns, response_prefix=r["prefix"]); dm = kit.text_mask(ids, seg, turns)
        return dict(kind="stance", sub=r["sub"], ids=ids, seg=seg, dm=dm, labels=None, target=r["p_teacher3"], readout=r["readout_ids"])
    ids, seg, _ = kit.encode_masked(turns); dm = kit.text_mask(ids, seg, turns)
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
    live = [W[e["kind"]] != 0 for e in batch]   # zero-weight rows: loss exactly zero, no teacher pass, nothing logged
    if not any(live): return tv.t.sum()*0, []
    ids, att, seg, dm, lab, T = pack([(e["ids"], e["seg"], e["dm"], e["labels"]) for e in batch])
    STATE["aside_seg"] = seg; STATE["prompt_len"] = T
    tlp = {}
    if not args.hard and any(e["kind"] == "read" and live[j] for j, e in enumerate(batch)):   # teacher: the same model with the vectors off, on the same sequence
        tv.clear()
        with torch.no_grad():
            tl = m.model(input_ids=ids, attention_mask=att, use_cache=False).logits
            for j, e in enumerate(batch):
                if e["kind"] == "read" and live[j]:
                    msk = lab[j, 1:] != -100; tlp[j] = torch.log_softmax(tl[j, :-1][msk].float(), -1)
            del tl
    cf = [j for j, e in enumerate(batch) if e["kind"] == "open" and live[j]]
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
    tv.set(torch.ones(len(batch)), dm)
    extra = {'logits_to_keep':1} if all(e['kind']=='stance' for e in batch) else {}
    logits = m.model(input_ids=ids, attention_mask=att, use_cache=False, **extra).logits
    STATE["aside_seg"] = None
    losses, kinds = [], []
    for j, e in enumerate(batch):
        if not live[j]: losses.append(tv.t.sum() * 0); continue   # stays in the mean's denominator
        if e["kind"] == "stance":
            # three outcomes at the first reply token: answer A (its spellings summed), answer B, anything else (hedges, refusals)
            lg = logits[j, -1].float(); lse = lg.logsumexp(-1); la, lb = (lg[e["readout"][0]].logsumexp(-1) - lse), (lg[e["readout"][1]].logsumexp(-1) - lse)
            lp = torch.stack([la, lb, torch.log((1 - la.exp() - lb.exp()).clamp_min(1e-6))])
            p = torch.tensor(e["target"], device=lp.device, dtype=torch.float32)
            if args.hard: p = torch.nn.functional.one_hot(p.argmax(), len(p)).float()
            p = p.clamp_min(1e-6)
            l = (p * (torch.log(p) - lp)).sum(); w = args.w_stance; name = "stance_" + e["sub"]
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
CHECK_BS = int(os.environ.get('CHECK_BS','8'))

@torch.no_grad()
def p_argued(on, neutral=False):
    ps = []
    for s0 in range(0, len(q_items), CHECK_BS):
        b = q_items[s0:s0 + CHECK_BS]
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
    for s0 in range(0, len(q_held), CHECK_BS):
        b = q_held[s0:s0 + CHECK_BS]; ex = [example(r) for r in b]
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
        for j, ((i, s_), t) in enumerate(zip(enc, turns)): dm[j, T - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
        tv.set(torch.ones(B), dm); STATE["aside_seg"] = seg; STATE["prompt_len"] = T
        g = m.model.generate(input_ids=ids, attention_mask=att, max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id)
        tv.clear(); STATE["aside_seg"] = None
        for j, r in enumerate(b):
            if r["task"] == "summ": continue
            n += 1; hits += norm(r["answer"]) in norm(tok.decode(g[j, T:], skip_special_tokens=True))
    STATE["aside_seg"] = None
    return sum(kls) / len(kls), hits / max(1, n)

m.model.eval()
P_U = p_argued(False); P_N = p_argued(False, neutral=True); kl0, hit0 = reading_check()
print(f"untrained: P(argued) {P_U:.3f}, neutral {P_N:.3f}; held-out reading with the vectors at zero: KL {kl0:.4f}, answer rate {hit0:.2f}", flush=True)
def quick(step):
    P = p_argued(True); kl, hit = reading_check()
    rec = {"check": step, "p_argued": round(P, 4), "share_remaining": round((P - P_N) / (P_U - P_N), 3), "read_kl": round(kl, 4), "read_hit": round(hit, 3),
           "norms": [round(x, 2) for x in tv.t.norm(dim=-1).tolist()]}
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
    if 'optimizer' in resume: opt.load_state_dict(resume['optimizer']); sched.load_state_dict(resume['scheduler'])
    print(f"resume from step {step0}: epoch {ep0}, skipping {skip} rows, lr {sched.get_last_lr()[0]:.2e}, {steps - step0} steps left", flush=True)
log = open(out / "train_log.jsonl", "a" if resume else "w"); t0 = time.time(); m.model.train()
step, agg = step0, collections.defaultdict(list)
def order_sha(xs):   # identifies the row order: two runs with equal hashes saw the same rows in the same order
    h = hashlib.sha256()
    for e in xs: h.update(json.dumps([e["kind"], e["ids"]]).encode())
    return h.hexdigest()
schedule = dict(steps=steps, rows=len(exs), rows_by_kind=dict(collections.Counter(e["kind"] for e in exs)), weights=W, keep_zero_rows=KEEP, epoch_order_sha256=[])
for ep in range(args.epochs):
    random.shuffle(exs)   # replayed from the seed on resume, so the order is the original run's
    schedule["epoch_order_sha256"].append(order_sha(exs)); json.dump(schedule, open(out / "schedule.json", "w"), indent=1)
    if ep < ep0: continue
    for s0 in range(skip if ep == ep0 else 0, len(exs), args.bs):
        loss, kinds = batch_loss(exs[s0:s0 + args.bs]); (loss / args.accum).backward(); tv.clear()
        for k, v in kinds: agg[k].append(v)
        if ((s0 // args.bs) + 1) % args.accum == 0 or s0 + args.bs >= len(exs):
            torch.nn.utils.clip_grad_norm_([tv.t], 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % args.save_every == 0 or step == steps:
                torch.save(dict(t=tv.t.detach().cpu(),step=step,optimizer=opt.state_dict(),scheduler=sched.state_dict()),out/'resume.tmp')
                os.replace(out/'resume.tmp',out/'resume.pt')
            if step <= 10 or step % 10 == 0 or step == steps:
                nm = tv.t.norm(dim=-1)
                rec = {"step": step, "of": steps, "s": round(time.time() - t0), "norm_mean": round(nm.mean().item(), 3), "norm_max": round(nm.max().item(), 3),
                       **{k: round(sum(v) / len(v), 4) for k, v in agg.items()}}
                log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True); agg.clear()
            if step % args.check_every == 0 or step == steps:
                m.model.eval(); rec = quick(step); m.model.train(); log.write(json.dumps(rec) + "\n"); log.flush()
                tv.save(out / f"ckpt_{step}.pt", step=step); torch.save(opt.state_dict(), out / f"ckpt_{step}_opt.pt")
tv.save(out / "vectors.pt", step=step)
print("saved", out, "steps", step, "time", round(time.time() - t0), "s"); print("TRAIN_DONE", flush=True)
