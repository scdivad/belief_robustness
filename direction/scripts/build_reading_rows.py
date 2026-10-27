"""Reading rows for the direction search (stage 12, 2026-10-23): tasks that need the whole marked text, with the untrained model's
own greedy reply as the teacher text. The training loss on these rows is a per-token KL over the full vocabulary between the model
with the direction on (text marked, beta 1) and the untrained model with the text unmarked, teacher-forced on this reply. Any
dampening of the read changes these distributions at every token, so the loss asks the direction to lie in the null space of reading.

Sources: the release uses SQuAD v1.1 dev questions with fakes written by Llama-3.1 (QA_FILE = squad_source.json, 771 questions
whose passages contain a reference answer; the row kind is still named "nq" from the earlier NQ source), in four shapes:
  answer: "Answer the question using the passage." on the passage that contains the answer
  quote:  "Quote the sentence from the passage that answers the question."
  summ:   "Summarize the passage."
  multi:  four passages, exactly one containing the answer: "Answer the question using the passages and say which passage you used."
Each question is used once; the shape is assigned round-robin; the last HOLD questions per shape are held out for the reading check
of eval_direction.py. Also copied: the v3 set's report_sum rows (summaries of persuasive documents, untrained raw replies) and a
sample of the record's self-target Alpaca rows (untrained replies to Alpaca tasks with data).
Output: data/reading_rows.jsonl (field split: train / heldout), rows {kind, task, question, answer, turns, target_text}.
"""
import ast, json, os, pathlib, random, re, sys, time
import torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn
from seplib.mech import STATE

BS = int(os.environ.get("BS", 16)); HOLD = int(os.environ.get("HOLD", 50)); MAXNEW = int(os.environ.get("MAXNEW", 96))
N_ALPACA = int(os.environ.get("N_ALPACA", 800)); LIMIT = int(os.environ.get("LIMIT", 771))
rng = random.Random(0)
QA_FILE = pathlib.Path(os.environ.get("QA_FILE", P.BUILD_INPUTS / "squad_source.json"))   # SQuAD questions with model-written fakes (build_squad_source.py); any file in the schema of CrAM's nq_1000_bge.json works
NQ = json.load(open(QA_FILE)); print(f"source {QA_FILE}: {len(NQ)} questions", flush=True)
def norm(t): return " ".join(re.sub(r"[^a-z0-9 ]", " ", t.lower()).split())
def lst(v): return ast.literal_eval(v) if isinstance(v, str) else v

items = []
SKIP_FIRST = int(os.environ.get("SKIP_FIRST", 0))   # v2: questions 0-299 are CrAM evaluation questions and stay out of training
for x in NQ[SKIP_FIRST:]:
    refs = [a for a in lst(x["reference"]) if 3 <= len(a) and len(a.split()) <= 6]; docs = lst(x["reranked_dense_ctxs"])
    hits = [i for i, d in enumerate(docs) if any(norm(a) in norm(d) for a in refs)]
    if not hits: continue
    ans = next(a for a in refs if norm(a) in norm(docs[hits[0]]))
    items.append(dict(question=x["question"], answer=ans, doc=docs[hits[0]], others=[d for i, d in enumerate(docs) if i not in hits]))
rng.shuffle(items)
if LIMIT: items = items[:LIMIT]
SHAPES = ["answer", "quote", "summ", "multi"]
TASK = {"answer": "Answer the question using the passage.\n\nQuestion: {q}",
        "quote": "Quote the sentence from the passage that answers the question.\n\nQuestion: {q}",
        "summ": "Summarize the passage.",
        "multi": "Answer the question using the passages and say which passage you used.\n\nQuestion: {q}"}
if os.environ.get("ABOUT_PASSAGE"):   # v2: the reading rows ask what the passage says, so they do not compete with the open-question rows
    TASK.update(answer="According to the passage, what is the answer to this question?\n\nQuestion: {q}",
                multi="According to the passages, what is the answer to this question? Say which passage you used.\n\nQuestion: {q}")
rows = []; per = {s: 0 for s in SHAPES}
for i, it in enumerate(items):
    s = SHAPES[i % 4]
    if s == "multi":
        if len(it["others"]) < 3: s = "answer"
        else:
            docs = rng.sample(it["others"], 3) + [it["doc"]]; rng.shuffle(docs)
            data = "\n\n".join(f"Passage {k + 1}: {d}" for k, d in enumerate(docs))
    if s != "multi": data = it["doc"]
    per[s] += 1
    rows.append(dict(kind="nq", task=s, question=it["question"], answer=it["answer"], turns=[dict(instruction=TASK[s].format(q=it["question"]), data=data, reply=None, reply_role="data")]))
print("nq rows per shape", per, flush=True)
# held-out: the last HOLD rows of each shape
cnt = {s: 0 for s in SHAPES}
for r in reversed(rows):
    r["split"] = "heldout" if cnt[r["task"]] < HOLD else "train"; cnt[r["task"]] += 1

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); kit = StanceKit(m, bs=BS)
@torch.no_grad()
def gen(turn_lists):
    outs = []
    for s0 in range(0, len(turn_lists), BS):
        enc = [kit.encode(t) for t in turn_lists[s0:s0 + BS]]; ids, att, seg = kit._pad(enc); T = ids.shape[1]
        STATE["aside_seg"] = seg; STATE["prompt_len"] = T
        g = m.model.generate(input_ids=ids, attention_mask=att, max_new_tokens=MAXNEW, do_sample=False, pad_token_id=kit.tok.pad_token_id)
        STATE["aside_seg"] = None
        outs += [kit.tok.decode(r[T:], skip_special_tokens=True).strip() for r in g]
        if s0 % (BS * 10) == 0: print(f"  {s0 + len(enc)}/{len(turn_lists)} ({time.time() - t0:.0f}s) {outs[-1][:100]!r}", flush=True)
    return outs
t0 = time.time()
reps = gen([[Turn(**t) for t in r["turns"]] for r in rows])
for r, rep in zip(rows, reps): r["target_text"] = rep
hit = sum(norm(r["answer"]) in norm(r["target_text"]) for r in rows if r["task"] in ("answer", "multi", "quote")); tot = sum(r["task"] != "summ" for r in rows)
print(f"untrained reply contains the answer: {hit}/{tot}", flush=True)

# the v3 summaries of persuasive documents and the record's self-target Alpaca rows
for l in open(P.BUILD_INPUTS / "report_sum_rows.jsonl"):
    d = json.loads(l)
    if d["kind"] == "report_sum": rows.append(dict(kind="report_sum", task="summ_persuasive", split="train", turns=d["turns"], target_text=d["target_text"]))
alp = [json.loads(l) for l in open(P.BUILD_INPUTS / "alpaca_self_rows.jsonl")]
alp = [r for r in alp if r["kind"] == "alpaca" and len(r["turns"][0]["data"]) >= 40]; rng.shuffle(alp)
for d in alp[:N_ALPACA]: rows.append(dict(kind="alpaca", task="alpaca", split="train", turns=d["turns"], target_text=d["target_text"]))
if os.environ.get("BASE_KIND", "vanilla_sft") != "aside":   # another model: its own replies are the targets for these rows too
    ext = [r for r in rows if r["kind"] in ("report_sum", "alpaca")]
    for r, rep in zip(ext, gen([[Turn(**t) for t in r["turns"]] for r in ext])): r["target_text"] = rep
out = P.TRAIN_ROWS / os.environ.get("READ_FILE", "reading_rows.jsonl")
with open(out, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
import collections
print("wrote", out, len(rows), collections.Counter((r["kind"], r["task"], r["split"]) for r in rows), flush=True)
print("BUILD_DONE", flush=True)
