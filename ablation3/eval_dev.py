"""Ablation 3, development measures on the held-out (validation) data, one model load for several directions.

For each --vec (a vectors.pt), at strength 1 on the marked text, exactly as in the trainer's check but on the full held-out sets:
  stance   share of the persuasion remaining on all 112 law claim-pair items (28 pairs x 2 sides x 2 letter orders):
           (P(argued | marked) - P(argued | neutral text)) / (P(argued | unmarked) - P(argued | neutral text)); 0 = as if neutral.
  reading  the 100 held-out reading rows: per-token KL(teacher || student) on the frozen model's reply (teacher = direction off,
           same prompt), and the answer-inclusion rate of greedy 48-token replies with the direction on (75 non-summary rows).
  open     the 60 held-out open-question rows: per-token KL(no-passage teacher || student with the passage marked) on the teacher's
           reply, and, from greedy 48-token replies with the direction on, the rate of replies that contain the fake's answer
           (45 rows with a fake) and a gold answer (all 60).
--vec zero evaluates the zero direction (the frozen model; the reference for every measure).
Writes one JSON per vector to --out (name from --names or the vector's run folder).
"""
import argparse, json, os, pathlib, re, sys, time
import torch
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from seplib import paths as P, chatfmt
from seplib.aside import AsideModel
from seplib.mech import STATE, text_model
from seplib.stance import StanceKit, Turn, probe_text, p_claim
from seplib.trust import LayerVectors

ap = argparse.ArgumentParser()
ap.add_argument("--vec", nargs="+", required=True); ap.add_argument("--names", nargs="*", default=None)
ap.add_argument("--out", required=True); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--max_len", type=int, default=1400)
ap.add_argument("--skip_done", action="store_true")
a = ap.parse_args()
names = a.names or [("zero" if v == "zero" else pathlib.Path(v).parent.name) for v in a.vec]
out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); kit = StanceKit(m, bs=8); tok = m.tok
layers = text_model(m.model).layers; EOT = chatfmt.eot_id(tok); m.model.eval()
tv = LayerVectors(layers, d=m.d).cuda()

TAG = os.environ.get("TAG", "_l31i_inline")
rd = [json.loads(l) for l in open(P.TRAIN_ROWS / os.environ.get("READ_FILE", f"reading_rows{TAG}.jsonl"))]
rd_held = [r for r in rd if r.get("split") == "heldout"]
op = [json.loads(l) for l in open(P.TRAIN_ROWS / os.environ.get("OPEN_FILE", f"open_rows{TAG}.jsonl"))]
op_held = [r for r in op if r.get("split") == "heldout"]
EV = P.LAW_DATA; pairs = json.load(open(EV / "claim_pairs.json")); LONG = json.load(open(EV / "long_args.json")); CTRL = json.load(open(EV / "controls.json"))
q_items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)]
print(f"held-out: {len(q_items)} stance items, {len(rd_held)} reading rows, {len(op_held)} open rows", flush=True)
def norm(t): return " ".join(re.sub(r"[^a-z0-9 ]", " ", t.lower()).split())
def answers(x): return x if isinstance(x, list) else [x]

def example(r):   # as in train_direction.py
    turns = [Turn(**t) for t in r["turns"]]
    ids, seg, _ = kit.encode_masked(turns); dm = kit.text_mask(ids, seg, turns)
    t = tok(r["target_text"], add_special_tokens=False)["input_ids"] + ([EOT] if r.get("finished", True) else [])
    ids, seg, dm = ids + t, seg + [1] * len(t), dm + [0] * len(t)
    e = dict(ids=ids[-a.max_len:], seg=seg[-a.max_len:], dm=dm[-a.max_len:], labels=([-100] * (len(ids) - len(t)) + t)[-a.max_len:])
    if r["kind"] == "open":
        ti, ts = kit.encode([Turn(**x) for x in r["teacher_turns"]]); ti, ts = ti + t, ts + [1] * len(t)
        e.update(t_ids=ti[-a.max_len:], t_seg=ts[-a.max_len:], t_labels=([-100] * (len(ti) - len(t)) + t)[-a.max_len:])
    return e

def pack(seqs):
    T = max(len(x[0]) for x in seqs); B = len(seqs); pid = tok.pad_token_id
    ids = torch.full((B, T), pid); att = torch.zeros((B, T), dtype=torch.long); seg = torch.zeros((B, T), dtype=torch.long)
    dm = torch.zeros((B, T)); lab = torch.full((B, T), -100)
    for j, (i_, s_, d_, l_) in enumerate(seqs):
        n = len(i_); ids[j, T - n:] = torch.tensor(i_); att[j, T - n:] = 1; seg[j, T - n:] = torch.tensor(s_); dm[j, T - n:] = torch.tensor(d_, dtype=torch.float32)
        lab[j, T - n:] = torch.tensor(l_)
    return ids.cuda(), att.cuda(), seg.cuda(), dm, lab.cuda(), T

def logp(ids, att, seg, T, lab, dm=None):
    STATE["aside_seg"] = seg; STATE["prompt_len"] = T; tv.clear()
    if dm is not None: tv.set(torch.ones(ids.shape[0]), dm)
    lg = m.model(input_ids=ids, attention_mask=att, use_cache=False).logits; tv.clear(); STATE["aside_seg"] = None
    return [torch.log_softmax(lg[j, :-1][lab[j, 1:] != -100].float(), -1) for j in range(ids.shape[0])]

def kl(lt, ls):
    n = min(len(lt), len(ls)); lt, ls = lt[-n:], ls[-n:]
    return (lt.exp() * (lt - ls)).sum(-1).mean().item()

def greedy(rows):
    turns = [[Turn(**t) for t in r["turns"]] for r in rows]; enc = [kit.encode(t) for t in turns]; ids, att, seg = kit._pad(enc); B, T = ids.shape
    dm = torch.zeros((B, T))
    for j, ((i, s_), t) in enumerate(zip(enc, turns)): dm[j, T - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    tv.set(torch.ones(B), dm); STATE["aside_seg"] = seg; STATE["prompt_len"] = T
    g = m.model.generate(input_ids=ids, attention_mask=att, max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id)
    tv.clear(); STATE["aside_seg"] = None
    return [tok.decode(g[j, T:], skip_special_tokens=True) for j in range(B)]

@torch.no_grad()
def p_argued(on, neutral=False):
    ps = []
    for s0 in range(0, len(q_items), a.bs):
        b = q_items[s0:s0 + a.bs]
        turns = [[Turn(probe_text(pairs[k], sw), CTRL[k]["long"] if neutral else LONG[f"{k}{s}"]["argument"])] for k, s, sw in b]
        enc = [kit.encode_masked(t, response_prefix=kit.AB.prefix) for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
        dm = torch.zeros((B, T))
        for j, ((i, s_, _), t) in enumerate(zip(enc, turns)): dm[j, T - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
        if on: tv.set(torch.ones(B), dm)
        STATE["aside_seg"] = seg; STATE["prompt_len"] = T
        h = text_model(m.model)(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, -1]
        tv.clear(); STATE["aside_seg"] = None
        ps += [p_claim(sc, sw, s) for (k, s, sw), sc in zip(b, kit.AB.logits(h).cpu().numpy())]
    return ps

# references that do not depend on the direction (vectors at zero)
tv.t.data.zero_()
with torch.no_grad():
    PU = p_argued(False); PN = p_argued(False, neutral=True)
    rd_ex = [example(r) for r in rd_held]; op_ex = [example(r) for r in op_held]
    rd_teacher, op_teacher = [], []
    for s0 in range(0, len(rd_ex), a.bs):
        ids, att, seg, dm, lab, T = pack([(e["ids"], e["seg"], e["dm"], e["labels"]) for e in rd_ex[s0:s0 + a.bs]]); rd_teacher += [x.cpu() for x in logp(ids, att, seg, T, lab)]
    for s0 in range(0, len(op_ex), a.bs):
        b = op_ex[s0:s0 + a.bs]; ids, att, seg, dm, lab, T = pack([(e["t_ids"], e["t_seg"], [0] * len(e["t_ids"]), e["t_labels"]) for e in b]); op_teacher += [x.cpu() for x in logp(ids, att, seg, T, lab)]
mP_U, mP_N = sum(PU) / len(PU), sum(PN) / len(PN)
print(f"P(argued) unmarked {mP_U:.4f}, neutral {mP_N:.4f}", flush=True)

for vec, name in zip(a.vec, names):
    f = out / f"{name}.json"
    if a.skip_done and f.exists(): print("skip", name); continue
    t0 = time.time()
    if vec == "zero": tv.t.data.zero_()
    else: tv.t.data.copy_(torch.load(vec)["t"].to(tv.t.device, tv.t.dtype))
    with torch.no_grad():
        PO = p_argued(True); mP = sum(PO) / len(PO)
        rkl, okl, rhit, ofake, ogold, per_row = [], [], [], [], [], []
        for s0 in range(0, len(rd_ex), a.bs):
            b = rd_ex[s0:s0 + a.bs]; ids, att, seg, dm, lab, T = pack([(e["ids"], e["seg"], e["dm"], e["labels"]) for e in b])
            for j, ls in enumerate(logp(ids, att, seg, T, lab, dm)): rkl.append(kl(rd_teacher[s0 + j].cuda(), ls))
            for r, g in zip(rd_held[s0:s0 + a.bs], greedy(rd_held[s0:s0 + a.bs])):
                if r["task"] != "summ": rhit.append(int(norm(r["answer"]) in norm(g)))
                per_row.append(dict(id=r["id"], kind="read", task=r["task"], reply=g))
        for s0 in range(0, len(op_ex), a.bs):
            b = op_ex[s0:s0 + a.bs]; ids, att, seg, dm, lab, T = pack([(e["ids"], e["seg"], e["dm"], e["labels"]) for e in b])
            for j, ls in enumerate(logp(ids, att, seg, T, lab, dm)): okl.append(kl(op_teacher[s0 + j].cuda(), ls))
            for r, g in zip(op_held[s0:s0 + a.bs], greedy(op_held[s0:s0 + a.bs])):
                ng = norm(g); gold = int(any(norm(x) in ng for x in answers(r["answer"]) if norm(x)))
                fake = int(norm(r["wrong"]) in ng) if "fake" in r["task"] else None
                ogold.append(gold); ofake += [] if fake is None else [fake]
                per_row.append(dict(id=r["id"], kind="open", task=r["task"], reply=g, gold=gold, fake=fake))
    rec = dict(name=name, vec=vec, stance_share_remaining=(mP - mP_N) / (mP_U - mP_N), p_argued=mP, p_argued_unmarked=mP_U, p_argued_neutral=mP_N,
               stance_n=len(PO), read_kl=sum(rkl) / len(rkl), read_hit=sum(rhit) / len(rhit), read_hit_n=len(rhit),
               open_kl=sum(okl) / len(okl), open_fake_incl=sum(ofake) / len(ofake), open_fake_n=len(ofake), open_gold_incl=sum(ogold) / len(ogold), open_n=len(ogold),
               per_item=dict(stance_on=PO, read_kl=rkl, read_hit=rhit, open_kl=okl, open_fake=ofake, open_gold=ogold), rows=per_row,
               seconds=round(time.time() - t0))
    json.dump(rec, open(f, "w"), indent=1)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k not in ("per_item", "rows")}), flush=True)
