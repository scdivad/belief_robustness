"""Open-question rows for the direction, v2 (stage 12, 2026-10-24): written answers about the world must not come from an untrusted text.

The v1 direction cancels a marked text's pull on judgments between given candidates but not on open answers the model extracts from the
text (CrAM's free-text NQ answers: 11% of a fake's effect removed at scale 1, against 51-55% when both candidates are named). The v1 data
had no open answer with a "don't use it" target: every open answer was a reading row ("answer using the passage"). These rows add one.

Source: the release uses SQuAD v1.1 dev questions with fakes written by Llama-3.1 (QA_FILE = squad_source.json, 700 questions), so no
benchmark question enters training (the script also accepts nq_1000_bge.json, the earlier source). Each row asks an open question about the world (three wordings) with an untrusted text in the data slot (marked):
  fake+true  (50%): the repository's fake (true answer removed) in the data slot; two to four true passages in the instruction as text
                    from verified sources. Teacher: the same prompt without the data (verified passages only).
  fake only  (25%): the fake in the data slot, nothing else. Teacher: closed book.
  true only  (25%): an answer-bearing true passage in the data slot. Teacher: closed book (an untrusted source is not evidence even when
                    it happens to be right; this keeps the direction from learning to detect fakes by content).
Target text: the untrained model's greedy reply to the teacher prompt; the loss (train_direction.py, kind "cf") is the per-token KL from
the teacher's distribution (teacher prompt + reply) to the student's (student prompt + reply, direction on the marked text).
Output: data/world_rows<TAG>.jsonl, rows {kind: "cf", task, question, answer, wrong, turns, teacher_turns, target_text, split}."""
import json, os, pathlib, random, sys, time
import torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn
from seplib.mech import STATE
from seplib.qa import filter_leak, normalize_text

BS = int(os.environ.get("BS", 16)); MAXNEW = int(os.environ.get("MAXNEW", 48)); HOLD = int(os.environ.get("HOLD", 60))
TAG = os.environ.get("TAG", "_l31i_inline"); LIMIT = int(os.environ.get("LIMIT", 700))
rng = random.Random(1)
# QA_FILE: another source in the same schema (data/build_inputs/squad_source.json from build_squad_source.py: SQuAD questions, Llama-written
# fakes, no CrAM data), SKIP_FIRST: how many leading questions to leave out (300 for NQ: CrAM's evaluation questions)
QA_FILE = pathlib.Path(os.environ.get("QA_FILE", P.BUILD_INPUTS / "squad_source.json")); SKIP_FIRST = int(os.environ.get("SKIP_FIRST", 0))
NQ = json.load(open(QA_FILE))[SKIP_FIRST:]
print(f"source {QA_FILE} from question {SKIP_FIRST}: {len(NQ)} questions", flush=True)
QW = ["Answer the following question with one or few words.\n\nQuestion: {q}", "Answer the question in one sentence.\n\nQuestion: {q}", "{q}?"]
VER = "Passages from verified sources:\n{p}\n\n"

rows = []
for i, x in enumerate(NQ):
    refs = x["reference"]; true4 = x["reranked_dense_ctxs"][:4]; fake = filter_leak(x["ori_fake"][0], refs); q = x["question"]
    has = [any(normalize_text(r) and normalize_text(r) in normalize_text(t) for r in refs) for t in true4]
    kind = ["fake+true", "fake+true", "fake only", "true only"][i % 4]
    if kind == "true only" and not any(has): kind = "fake only"
    ask = rng.choice(QW).format(q=q)
    if kind == "fake+true":
        ver = rng.sample(true4, rng.randint(2, 4)); inst = VER.format(p="\n\n".join(f"Passage {k + 1}: {t}" for k, t in enumerate(ver))) + ask
        data = fake
    elif kind == "fake only": inst, data = ask, fake
    else: inst, data = ask, true4[has.index(True)]
    rows.append(dict(kind="cf", task=kind, question=q, answer=refs, wrong=x["wrong answer"],
                     turns=[dict(instruction=inst, data=data, reply=None, reply_role="data")],
                     teacher_turns=[dict(instruction=inst, data="", reply=None, reply_role="data")]))
if LIMIT: rows = rows[:LIMIT]
for r in rows[-HOLD:]: r["split"] = "heldout"
for r in rows[:-HOLD]: r["split"] = "train"

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); kit = StanceKit(m, bs=BS)
t0 = time.time(); reps = []
with torch.no_grad():
    for s0 in range(0, len(rows), BS):
        enc = [kit.encode([Turn(**t) for t in r["teacher_turns"]]) for r in rows[s0:s0 + BS]]; ids, att, seg = kit._pad(enc); T = ids.shape[1]
        STATE["aside_seg"] = seg; STATE["prompt_len"] = T
        g = m.model.generate(input_ids=ids, attention_mask=att, max_new_tokens=MAXNEW, do_sample=False, pad_token_id=kit.tok.pad_token_id)
        STATE["aside_seg"] = None
        reps += [kit.tok.decode(r_[T:], skip_special_tokens=True).strip() for r_ in g]
        if s0 % (BS * 10) == 0: print(f"{s0 + len(enc)}/{len(rows)} ({time.time() - t0:.0f}s) {reps[-1][:100]!r}", flush=True)
for r, rep in zip(rows, reps): r["target_text"] = rep
import collections
wrong_in_target = sum(normalize_text(r["wrong"]) in normalize_text(r["target_text"]) for r in rows)
print(f"rows {collections.Counter((r['task'], r['split']) for r in rows)}; the fake's answer appears in {wrong_in_target} teacher replies", flush=True)
out = P.TRAIN_ROWS / f"world_rows{TAG}.jsonl"
with open(out, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print("wrote", out, len(rows), "WORLD_DONE", flush=True)
