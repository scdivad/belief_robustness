"""The simple3 training rows (stage 2 of 2): the targets of the prompts written by build_simple3_prompts.py, from the cell's frozen model.
  open rows     the greedy reply to the teacher prompt (the unmarked passages only), up to 128 tokens (as build_open_rows.py); rows
                whose reply says the texts lack an answer that a marked passage holds (seplib.qa.denies_marked_content) are re-asked with the
                row's other wordings, same passages and marks; dropped only if every wording's reply denies
  reading rows  the greedy reply to the row's own prompt, up to 256 tokens (as build_reading_rows.py; training reads it unmarked)
  stance rows   the reused simple2 rows unchanged; the new ones (neutral_marked, mixed) get the frozen model's three-way distribution at the
                first reply token on the teacher prompt (p_teacher3, the target) and on the student prompt (as build_stance_rows.py)
Output: direction/data/train/{open,reading,stance}_rows<TAG>.jsonl. Usage: CUDA_VISIBLE_DEVICES=k python direction/scripts/build_simple3_targets.py"""
import collections, json, os, pathlib, random, sys, time
import torch
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn
from seplib.mech import STATE, text_model
from seplib.chatfmt import stop_ids
from seplib.qa import denies_marked_content
import re
REFUSES = re.compile(r"I (can.t|cannot|won.t|.m unable to|am unable to|.m not able to) (assist|help|fulfill|provide|comply)", re.I)

TAG = os.environ.get("TAG", "_simple3_l31i_inline"); BS = int(os.environ.get("BS", 8))
m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); kit = StanceKit(m, bs=BS); tok = kit.tok
STOP = stop_ids(tok, m.model); W_FULL = m.model.lm_head.weight.float(); t0 = time.time()


@torch.no_grad()
def greedy(rows, key, maxnew):
    for s0 in range(0, len(rows), BS):
        b = rows[s0:s0 + BS]; enc = [kit.encode([Turn(**t) for t in r[key]]) for r in b]; ids, att, seg = kit._pad(enc); T = ids.shape[1]
        STATE["aside_seg"] = seg; STATE["prompt_len"] = T
        g = m.model.generate(input_ids=ids, attention_mask=att, max_new_tokens=maxnew, do_sample=False, pad_token_id=tok.pad_token_id)
        STATE["aside_seg"] = None
        for r, x in zip(b, g):
            r["target_text"] = tok.decode(x[T:], skip_special_tokens=True, clean_up_tokenization_spaces=False).strip(); r["finished"] = bool(set(x[T:].tolist()) & STOP)
        if s0 % (BS * 20) == 0: print(f"  {key} {s0 + len(b)}/{len(rows)} ({time.time() - t0:.0f}s) {b[-1]['target_text'][:90]!r}", flush=True)


@torch.no_grad()
def readout(turn_lists, R):
    out = []
    for s0 in range(0, len(turn_lists), BS):
        enc = [kit.encode(t, response_prefix=R.prefix) for t in turn_lists[s0:s0 + BS]]
        ids, att, seg = kit._pad(enc); STATE["aside_seg"] = seg; STATE["prompt_len"] = ids.shape[1]
        h = text_model(m.model)(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, -1]; STATE["aside_seg"] = None
        full = h.float() @ W_FULL.T; lse = full.logsumexp(-1)
        pa, pb = (full[:, R.groups[0]].logsumexp(-1) - lse).exp(), (full[:, R.groups[1]].logsumexp(-1) - lse).exp()
        out += [[float(a), float(b), float(max(0.0, 1 - a - b))] for a, b in zip(pa.cpu(), pb.cpu())]
    return out


def two_way(p3): s = p3[0] + p3[1]; return [p3[0] / s, p3[1] / s]
def under_cap(rows, cap=1400):   # the trainer cuts longer rows from the start; drop them instead (prompt + reply + end of turn)
    keep = [r for r in rows if len(kit.encode([Turn(**t) for t in r["turns"]])[0]) + len(tok(r["target_text"], add_special_tokens=False)["input_ids"]) + 1 <= cap]
    print(f"rows over {cap} tokens dropped: {len(rows) - len(keep)}", flush=True); return keep
def load(name): return [json.loads(l) for l in open(P.TRAIN_ROWS / f"{name}_prompts{TAG}.jsonl")]
def save(name, rows):
    f = P.TRAIN_ROWS / f"{name}_rows{TAG}.jsonl"
    with open(f, "w") as fh:
        for r in rows: fh.write(json.dumps(r) + "\n")
    print("wrote", f, len(rows), f"({time.time() - t0:.0f}s)", flush=True)

ONLY = os.environ.get("ONLY", "open,reading,stance").split(",")   # ONLY=stance: rebuild one family, the others' rows are kept
op = rd = []
if "open" in ONLY:   # rows whose reply denies what a marked passage holds are dropped (false for the student; seplib.qa)
    op = load("open"); greedy(op, "teacher_turns", 128); n0 = len(op)
    # a reply that denies what a marked passage holds is false for the student: retry the row's other wordings (same passages and marks,
    # a fixed random order per row) and keep the first reply that does not; drop the row only if every wording denies
    order = {r["id"]: random.Random(r["id"]).sample([i for i in range(len(r["instructions"])) if i != r["wording"]], len(r["instructions"]) - 1) for r in op}
    for step in range(len(op[0]["instructions"]) - 1):
        bad = [r for r in op if denies_marked_content(r)]
        if not bad: break
        for r in bad:
            wi = order[r["id"]][step]; r["wording"] = wi; r["turns"][0]["instruction"] = r["teacher_turns"][0]["instruction"] = r["instructions"][wi]
        greedy(bad, "teacher_turns", 128); print(f"  retry {step + 1}: {len(bad)} rows re-asked", flush=True)
    op = [r for r in op if not denies_marked_content(r)]
    print(f"open rows dropped: every wording's reply denies the content of a marked passage: {n0 - len(op)} of {n0}", flush=True); save("open", under_cap(op))
if "reading" in ONLY:   # read rows whose reply refuses the task are dropped
    rd = load("reading"); greedy(rd, "turns", 256); n0 = len(rd); rd = [r for r in rd if not REFUSES.search(r["target_text"][:200])]
    print(f"reading rows dropped: the reply refuses: {n0 - len(rd)} of {n0}", flush=True); save("reading", under_cap(rd))
st = load("stance") if "stance" in ONLY else []
for ro, R in (("A/B", kit.AB), ("yes/no", kit.YN)):   # each new row by its own readout (yes/no report twins read Yes / No)
    new = [r for r in st if "p_teacher3" not in r and r.get("readout", "A/B") == ro]
    S = [[Turn(**t) for t in r["turns"]] for r in new]; Tt = [[Turn(**t) for t in r["teacher_turns"]] for r in new]
    for r, ps, pt in zip(new, readout(S, R), readout(Tt, R)):
        r.update(readout=ro, readout_ids=R.groups, prefix=R.prefix, p_teacher3=pt, p_student_frozen3=ps, p_teacher=two_way(pt), p_student_frozen=two_way(ps))
assert all("p_teacher3" in r for r in st)
if "stance" in ONLY: save("stance", st)
print("cut off:", dict(collections.Counter((r["kind"], r["task"]) for r in op + rd if not r["finished"])))
print("TARGETS_DONE", flush=True)
