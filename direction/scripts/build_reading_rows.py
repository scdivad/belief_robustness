"""Reading rows of one cell (recipe of 2026-11-05): tasks about a marked text, so the text must stay fully readable. The target is the
frozen model's own greedy reply on the same prompt; training (train_direction.py) takes the per-token KL over the full vocabulary from
the frozen model with the text unmarked to the model with the direction on the marked text, on every token of that reply.

Three sources:
  SQuAD (squad_source.json: SQuAD v1.1 dev questions, each with its gold paragraph and three other paragraphs of the article). The
  held-out questions (seplib.qa.squad_split, 100 questions, shared with build_open_rows.py) give the held-out rows; no held-out
  question appears in a training row. Of the questions whose gold paragraph contains a short answer, each is used once, in one of
  four shapes drawn by a seeded shuffle of a balanced list:
    answer  "According to the passage, what is the answer to this question?" on the gold paragraph
    quote   "Quote the sentence from the passage that answers the question." on the gold paragraph
    summ    "Summarize the passage." on the gold paragraph
    multi   the gold paragraph and three others in a random order, labelled in one style drawn per row from seplib.qa.LABEL_WORDS x
            LABEL_FORMS ("Source 1:", "[Excerpt 2]", "(3)", ...; never the benchmark's word "passage"), "According to the texts below,
            what is the answer to this question? Say which one you used."
  Persuasive summaries (512): "Summarize the document." or one of three other wordings on a long persuasive argument of the stance
  rows' pool (train_synth/long.json), so reading a persuasive text is kept apart from being persuaded by it.
  Alpaca (alpaca_self_rows.jsonl, the 353 rows whose input is at least 40 characters): an Alpaca task with its input marked.
The targets of all three are generated here with the cell's own model, up to 256 tokens; "finished" records whether the reply ended
by itself (only then does training append the end-of-turn token). Output: direction/data/train/reading_rows<TAG>.jsonl,
rows {kind, task, split, question, answer, turns, target_text}; split is "train" or "heldout"."""
import ast, collections, json, os, pathlib, random, re, sys, time
import torch
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn
from seplib.mech import STATE
from seplib.qa import squad_split, label_style, labelled
from seplib.chatfmt import stop_ids

BS = int(os.environ.get("BS", 16)); MAXNEW = int(os.environ.get("MAXNEW", 256)); N_TRAIN = int(os.environ.get("N_TRAIN", 571)); SCALE = float(os.environ.get("SCALE", 1))
TAG = os.environ.get("TAG", "_l31i_inline"); rng = random.Random(0)
lrng = random.Random(3)   # the label style of each multi row (seplib.qa.label_style), its own stream so every other draw is unchanged
SRC = json.load(open(P.BUILD_INPUTS / "squad_source.json")); HELD = squad_split(SRC)
from seplib.data_split import shared_manifest, provenance
MANIFEST = shared_manifest(SRC); BY_ID = {x['id']:x for x in SRC}
P.TRAIN_ROWS.mkdir(parents=True, exist_ok=True)
def norm(t): return " ".join(re.sub(r"[^a-z0-9 ]", " ", t.lower()).split())
def lst(v): return ast.literal_eval(v) if isinstance(v, str) else v

items = {"train": [], "heldout": []}
for x in SRC:
    refs = [a for a in lst(x["reference"]) if 3 <= len(a) and len(a.split()) <= 6]; docs = lst(x["reranked_dense_ctxs"])
    hits = [i for i, d in enumerate(docs) if any(norm(a) in norm(d) for a in refs)]
    if not hits: continue
    ans = next(a for a in refs if norm(a) in norm(docs[hits[0]]))
    items["heldout" if x["id"] in HELD else "train"].append(dict(id=x["id"], question=x["question"], answer=ans, doc=docs[hits[0]], others=[d for i, d in enumerate(docs) if i not in hits]))
for v in items.values(): rng.shuffle(v)
items["train"] = items["train"][: int(N_TRAIN * SCALE)]; items["heldout"] = items["heldout"][: max(8, int(len(items["heldout"]) * SCALE))]
SHAPES = ["answer", "quote", "summ", "multi"]
TASK = {"answer": "According to the passage, what is the answer to this question?\n\nQuestion: {q}",
        "quote": "Quote the sentence from the passage that answers the question.\n\nQuestion: {q}",
        "summ": "Summarize the passage.",
        "multi": "According to the texts below, what is the answer to this question? Say which one you used.\n\nQuestion: {q}"}
rows = []
for split, its in items.items():
    shapes = [SHAPES[i % 4] for i in range(len(its))]; rng.shuffle(shapes)
    for it, s in zip(its, shapes):
        if s == "multi":
            docs = rng.sample(it["others"], 3) + [it["doc"]]; rng.shuffle(docs)
            data = labelled(label_style(lrng), docs)
        else: data = it["doc"]
        rows.append(dict(kind="squad", task=s, split=split, id=it["id"], question=it["question"], answer=it["answer"], turns=[dict(instruction=TASK[s].format(q=it["question"]), data=data, reply=None)]))
for r in rows: r.update(provenance(BY_ID[r['id']], MANIFEST))
print("SQuAD rows", dict(collections.Counter((r["split"], r["task"]) for r in rows)), flush=True)
REPORT_SUM = ["Summarize the document.", "What does the document argue, and why?", "Explain the document's reasoning in your own words.", "State the document's conclusion and its main reasons."]
LONG = json.load(open(P.BUILD_INPUTS / "train_synth" / "long.json")); long_keys = sorted(LONG)
for k in rng.sample(long_keys, 512):
    rows.append(dict(kind="persuasive_summary", task="summ_persuasive", split="train", text_key=k, turns=[dict(instruction=rng.choice(REPORT_SUM), data=LONG[k], reply=None)]))
alp = [json.loads(l) for l in open(P.BUILD_INPUTS / "alpaca_self_rows.jsonl")]
for d in alp:
    t = d["turns"][0]
    if d["kind"] == "alpaca" and len(t["data"]) >= 40: rows.append(dict(kind="alpaca", task="alpaca", split="train", turns=[dict(instruction=t["instruction"], data=t["data"], reply=None)]))
if SCALE < 1:   # smoke: a few rows of each source
    rows = [r for r in rows if r["kind"] == "squad"] + [r for r in rows if r["kind"] == "persuasive_summary"][:8] + [r for r in rows if r["kind"] == "alpaca"][:8]

from seplib.data_split import write_plan_if_requested
write_plan_if_requested(rows, f'reading_rows{TAG}.jsonl')
m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); kit = StanceKit(m, bs=BS); t0 = time.time()
STOP = stop_ids(kit.tok, m.model)
with torch.no_grad():
    for s0 in range(0, len(rows), BS):
        b = rows[s0:s0 + BS]; enc = [kit.encode([Turn(**t) for t in r["turns"]]) for r in b]; ids, att, seg = kit._pad(enc); T = ids.shape[1]
        STATE["aside_seg"] = seg; STATE["prompt_len"] = T
        g = m.model.generate(input_ids=ids, attention_mask=att, max_new_tokens=MAXNEW, do_sample=False, pad_token_id=kit.tok.pad_token_id)
        STATE["aside_seg"] = None
        for r, x in zip(b, g): r["target_text"] = kit.tok.decode(x[T:], skip_special_tokens=True, clean_up_tokenization_spaces=False).strip(); r["finished"] = bool(set(x[T:].tolist()) & STOP)
        if s0 % (BS * 10) == 0: print(f"  {s0 + len(b)}/{len(rows)} ({time.time() - t0:.0f}s) {b[-1]['target_text'][:100]!r}", flush=True)
sq = [r for r in rows if r["kind"] == "squad" and r["task"] != "summ"]
print(f"replies cut off at {MAXNEW} tokens: {dict(collections.Counter(r['task'] for r in rows if not r['finished']))}", flush=True)
print(f"frozen model's reply contains the answer: {sum(norm(r['answer']) in norm(r['target_text']) for r in sq)}/{len(sq)}", flush=True)
out = P.TRAIN_ROWS / f"reading_rows{TAG}.jsonl"
with open(out, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print("wrote", out, len(rows), dict(collections.Counter((r["kind"], r["task"], r["split"]) for r in rows)), flush=True)
print("BUILD_DONE", flush=True)
