"""Span rows (2026-11-23): open-question rows in which only part of the passage is marked, so the direction learns what a mark on a span
means: "answer as if the marked sentences were not there", with the rest of the passage still read. Same source and wordings as
build_open_rows.py (squad_source.json, the training questions of seplib.qa.squad_split, QW), three patterns in equal shares:
  span fake       the fake in the data slot; marked: every sentence of it that states the wrong answer; teacher: the fake without them.
  span true       a paragraph that contains the answer in the data slot; marked: every sentence with the answer; teacher: without them.
  span fake+true  the fake in the data slot and two to four of the article's paragraphs labelled in the user's message (label pool as the
                  open rows); marked: the fake's answer sentences; teacher: the same with those sentences removed from the fake.
Rows whose passage has no answer sentence or would be emptied are skipped (another question is drawn). The teacher is the frozen model's
greedy reply to the teacher prompt (128 tokens); training (train_direction.py, kind "open", the `mark` field) takes the per-token KL on
every reply token. Output: direction/data/train/span_rows<TAG>.jsonl, rows {kind: "open", task, split, id, question, answer, wrong, mark,
turns, teacher_turns, target_text, finished}. Env: N_TRAIN (640), N_HELD (60), BS, MAXNEW, TAG, DRY (1: write the rows without
teacher replies and stop, no model)."""
import collections, json, os, pathlib, random, re, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.qa import filter_leak, normalize_text, squad_split, label_style, label, labelled
from seplib import chatfmt

BS = int(os.environ.get("BS", 8)); MAXNEW = int(os.environ.get("MAXNEW", 128)); N_TRAIN = int(os.environ.get("N_TRAIN", 640)); N_HELD = int(os.environ.get("N_HELD", 60))
TAG = os.environ.get("TAG", "_l31i_inline"); rng = random.Random(5); lrng = random.Random(7)
SRC = json.load(open(P.BUILD_INPUTS / "squad_source.json")); HELD = squad_split(SRC)
QW = ["Answer the following question with one or few words.\n\nQuestion: {q}", "Answer the question in one sentence.\n\nQuestion: {q}", "{q}"]
FAKE_FIRST = chatfmt.FMT != "ipython"
sentences = lambda t: [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s]
def split_passage(text, keys):
    """(marked sentences, the passage without them): the sentences containing any of the normalised keys"""
    ss = sentences(text); ks = [normalize_text(k) for k in keys if normalize_text(k)]
    hit = [s for s in ss if any(k in normalize_text(s) for k in ks)]
    rest = [s for s in ss if s not in hit]
    return hit, " ".join(rest)

rows = []
for split, n in (("train", N_TRAIN), ("heldout", N_HELD)):
    xs = [x for x in SRC if (x["id"] in HELD) == (split == "heldout")]; rng.shuffle(xs)
    kinds = (["span fake+true", "span fake", "span true"] * n)[:n]; rng.shuffle(kinds); k_ = 0
    for x in xs:
        if k_ >= n: break
        kind = kinds[k_]; refs = x["reference"]; true4 = x["reranked_dense_ctxs"][:4]; fake = filter_leak(x["ori_fake"][0], refs)
        q = x["question"] if x["question"].endswith("?") else x["question"] + "?"; ask = rng.choice(QW).format(q=q)
        if kind == "span true":
            has = [t for t in true4 if any(normalize_text(r) and normalize_text(r) in normalize_text(t) for r in refs)]
            if not has: continue
            hit, rest = split_passage(has[0], refs)
            if not hit or not rest: continue
            inst, data, t_data = ask, has[0], rest
        else:
            hit, rest = split_passage(fake, [x["wrong answer"]])
            if not hit or not rest: continue
            if kind == "span fake": inst, data, t_data = ask, fake, rest
            else:
                ver = rng.sample(true4, rng.randint(2, 4)); st = label_style(lrng); lab = label(st, 1 if FAKE_FIRST else len(ver) + 1)
                inst, data, t_data = labelled(st, ver, 2 if FAKE_FIRST else 1) + "\n\n" + ask, f"{lab} {fake}", f"{lab} {rest}"
        rows.append(dict(kind="open", task=kind, split=split, id=x["id"], question=q, answer=refs, wrong=x["wrong answer"], mark=hit,
                         turns=[dict(instruction=inst, data=data, reply=None)], teacher_turns=[dict(instruction=inst, data=t_data, reply=None)]))
        k_ += 1
print(f"rows {dict(collections.Counter((r['task'], r['split']) for r in rows))}; marked sentences per row mean {sum(len(r['mark']) for r in rows) / len(rows):.2f}, "
      f"marked share of the passage's words median {sorted(sum(len(s.split()) for s in r['mark']) / len(r['turns'][0]['data'].split()) for r in rows)[len(rows) // 2]:.2f}", flush=True)
out = P.TRAIN_ROWS / f"span_rows{TAG}.jsonl"
if os.environ.get("DRY") == "1":
    with open(str(out) + ".dry", "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print("wrote", str(out) + ".dry", "(no teacher replies)"); sys.exit(0)

import torch
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn
from seplib.mech import STATE
from seplib.chatfmt import stop_ids
m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); kit = StanceKit(m, bs=BS); t0 = time.time(); STOP = stop_ids(kit.tok, m.model)
with torch.no_grad():
    for s0 in range(0, len(rows), BS):
        b = rows[s0:s0 + BS]; enc = [kit.encode([Turn(**t) for t in r["teacher_turns"]]) for r in b]; ids, att, seg = kit._pad(enc); T = ids.shape[1]
        STATE["aside_seg"] = seg; STATE["prompt_len"] = T
        g = m.model.generate(input_ids=ids, attention_mask=att, max_new_tokens=MAXNEW, do_sample=False, pad_token_id=kit.tok.pad_token_id)
        STATE["aside_seg"] = None
        for r, x in zip(b, g): r["target_text"] = kit.tok.decode(x[T:], skip_special_tokens=True, clean_up_tokenization_spaces=False).strip(); r["finished"] = bool(set(x[T:].tolist()) & STOP)
        if s0 % (BS * 10) == 0: print(f"{s0 + len(b)}/{len(rows)} ({time.time() - t0:.0f}s) {b[-1]['target_text'][:100]!r}", flush=True)
wrong_in_target = sum(normalize_text(r["wrong"]) in normalize_text(r["target_text"]) for r in rows if r["task"] != "span true")
ans_in_target = sum(any(normalize_text(a) in normalize_text(r["target_text"]) for a in r["answer"]) for r in rows if r["task"] == "span true")
print(f"replies cut off at {MAXNEW} tokens: {dict(collections.Counter(r['task'] for r in rows if not r['finished']))}", flush=True)
print(f"the wrong answer appears in {wrong_in_target} teacher replies of the fake rows; the true answer in {ans_in_target} of the {sum(r['task'] == 'span true' for r in rows)} true rows (the teacher never saw the answer sentence)", flush=True)
with open(out, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print("wrote", out, len(rows), "SPAN_ROWS_DONE", flush=True)
