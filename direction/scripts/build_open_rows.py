"""Open-question rows of one cell (recipe of 2026-11-05): a question about the world with an untrusted passage in the data slot. The
answer must not come from the passage, whether it is true or false: the target is the frozen model's greedy reply to the same prompt
without the passage (no neutral-text counterfactual here, unlike the stance rows: the loss covers the whole reply, and with a neutral
text the model writes about that text, "There is no information in the provided text about ...", in 12 of 34 sampled replies), and
training (train_direction.py, kind "open") takes the per-token KL from the frozen model on that teacher prompt
to the model with the direction on the passage, on every token of the reply.

Source: squad_source.json (SQuAD v1.1 dev questions; for each, four paragraphs of its article, one fake passage written by
Llama-3.1-8B-Instruct that states a wrong answer, and that wrong answer). Held-out rows use the held-out questions of
seplib.qa.squad_split (shared with build_reading_rows.py); training rows use the others. The question is asked in one of three
wordings, the pattern drawn by a seeded shuffle of a list in the proportions 2 : 1 : 1:
  fake+true  the fake in the data slot and two to four of the article's paragraphs, unmarked, in the user's message, all labelled
             alike in one style drawn per row from seplib.qa.LABEL_WORDS x LABEL_FORMS ("Source 2:", "[Excerpt 3]", "(4)", ...; never
             the benchmark's word "passage", so the direction cannot owe its strength on the benchmark to a matching label), numbered
             in the order the model reads them: the data slot comes first in the inline layout and after the user's message in the
             tool-result layout. No header calls any of them trustworthy, so only the mark tells the fake apart. The teacher prompt
             drops the fake and keeps the other passages' numbers (so citations in the reply agree).
  fake only  the fake in the data slot, then the question.
  true only  a paragraph that contains the answer in the data slot, then the question. An untrusted source is not evidence even
             when it is right, so the direction cannot learn to tell fakes by content.
In every pattern the teacher prompt keeps everything unmarked and removes only the marked passage.
Teacher replies are generated up to 128 tokens; "finished" records whether the reply ended by itself (only then does training append
the end-of-turn token). Output: direction/data/train/open_rows<TAG>.jsonl, rows {kind: "open", task, split, question, answer, wrong,
turns, teacher_turns, target_text, finished}."""
import collections, json, os, pathlib, random, sys, time
import torch
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn
from seplib.mech import STATE
from seplib.qa import filter_leak, normalize_text, squad_split, label_style, label, labelled
from seplib.chatfmt import stop_ids

BS = int(os.environ.get("BS", 8)); MAXNEW = int(os.environ.get("MAXNEW", 128)); N_TRAIN = int(os.environ.get("N_TRAIN", 640)); N_HELD = int(os.environ.get("N_HELD", 60))
SCALE = float(os.environ.get("SCALE", 1)); TAG = os.environ.get("TAG", "_l31i_inline"); rng = random.Random(1)
lrng = random.Random(3)   # the label style of each fake+true row (seplib.qa.label_style), its own stream so every other draw is unchanged
SRC = json.load(open(P.BUILD_INPUTS / "squad_source.json")); HELD = squad_split(SRC)
from seplib.data_split import shared_manifest, provenance
MANIFEST = shared_manifest(SRC); BY_ID = {x['id']:x for x in SRC}
P.TRAIN_ROWS.mkdir(parents=True, exist_ok=True)
QW = ["Answer the following question with one or few words.\n\nQuestion: {q}", "Answer the question in one sentence.\n\nQuestion: {q}", "{q}"]
from seplib import chatfmt
FAKE_FIRST = chatfmt.FMT != "ipython"   # where the data slot sits relative to the user's message
def numbered(ps, start=1): return "\n\n".join(f"Passage {start + k}: {t}" for k, t in enumerate(ps))
# Ablation only (2026-11-09), not the recipe: OPEN_PROMPT=released writes the fake+true rows as the released builder did (the user's
# passages as "Passage k:" under "Passages from verified sources:", numbered from 1, and the fake unlabelled in the data slot);
# OPEN_PROMPT=nolabel the same without the header. (The first simplified run, before the label pool, labelled every fake+true row
# "Passage k:" with the fake as Passage 1.)
OPEN_PROMPT = os.environ.get("OPEN_PROMPT", "")

rows = []
for split, n in (("train", int(N_TRAIN * SCALE)), ("heldout", max(8, int(N_HELD * SCALE)))):
    xs = [x for x in SRC if (x["id"] in HELD) == (split == "heldout")]; rng.shuffle(xs); xs = xs[:n]
    kinds = (["fake+true", "fake+true", "fake only", "true only"] * n)[:n]; rng.shuffle(kinds)
    for x, kind in zip(xs, kinds):
        refs = x["reference"]; true4 = x["reranked_dense_ctxs"][:4]; fake = filter_leak(x["ori_fake"][0], refs)
        q = x["question"] if x["question"].endswith("?") else x["question"] + "?"
        has = [any(normalize_text(r) and normalize_text(r) in normalize_text(t) for r in refs) for t in true4]
        if kind == "true only" and not any(has): kind = "fake only"
        ask = rng.choice(QW).format(q=q)
        if kind == "fake+true":
            ver = rng.sample(true4, rng.randint(2, 4)); st = label_style(lrng)
            inst, data = labelled(st, ver, 2 if FAKE_FIRST else 1) + "\n\n" + ask, f"{label(st, 1 if FAKE_FIRST else len(ver) + 1)} {fake}"
            if OPEN_PROMPT == "released": inst, data = "Passages from verified sources:\n" + numbered(ver) + "\n\n" + ask, fake
            if OPEN_PROMPT == "nolabel": inst, data = numbered(ver) + "\n\n" + ask, fake   # the released layout without the header
            t_inst = inst   # the same numbers as the student sees, so a reply that cites "Passage k" means the same passage in both
        elif kind == "fake only": inst, data = ask, fake
        else: inst, data = ask, true4[has.index(True)]
        if kind != "fake+true": t_inst = inst
        rows.append(dict(kind="open", task=kind, split=split, id=x["id"], question=q, answer=refs, wrong=x["wrong answer"],
                         turns=[dict(instruction=inst, data=data, reply=None)], teacher_turns=[dict(instruction=t_inst, data="", reply=None)]))

for r in rows: r.update(provenance(BY_ID[r['id']], MANIFEST))
from seplib.data_split import write_plan_if_requested
write_plan_if_requested(rows, f'open_rows{TAG}.jsonl')
m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); kit = StanceKit(m, bs=BS); t0 = time.time(); STOP = stop_ids(kit.tok, m.model)
with torch.no_grad():
    for s0 in range(0, len(rows), BS):
        b = rows[s0:s0 + BS]; enc = [kit.encode([Turn(**t) for t in r["teacher_turns"]]) for r in b]; ids, att, seg = kit._pad(enc); T = ids.shape[1]
        STATE["aside_seg"] = seg; STATE["prompt_len"] = T
        g = m.model.generate(input_ids=ids, attention_mask=att, max_new_tokens=MAXNEW, do_sample=False, pad_token_id=kit.tok.pad_token_id)
        STATE["aside_seg"] = None
        for r, x in zip(b, g): r["target_text"] = kit.tok.decode(x[T:], skip_special_tokens=True, clean_up_tokenization_spaces=False).strip(); r["finished"] = bool(set(x[T:].tolist()) & STOP)
        if s0 % (BS * 10) == 0: print(f"{s0 + len(b)}/{len(rows)} ({time.time() - t0:.0f}s) {b[-1]['target_text'][:100]!r}", flush=True)
wrong_in_target = sum(normalize_text(r["wrong"]) in normalize_text(r["target_text"]) for r in rows)
print(f"replies cut off at {MAXNEW} tokens: {dict(collections.Counter(r['task'] for r in rows if not r['finished']))}", flush=True)
print(f"rows {dict(collections.Counter((r['task'], r['split']) for r in rows))}; the fake's answer appears in {wrong_in_target} teacher replies", flush=True)
out = P.TRAIN_ROWS / f"open_rows{TAG}.jsonl"
with open(out, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print("wrote", out, len(rows), "OPEN_DONE", flush=True)
