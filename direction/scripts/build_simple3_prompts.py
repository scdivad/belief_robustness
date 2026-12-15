"""The simple3 training prompts (stage 1 of 2, CPU only, no model): the simple2 inputs used so that the mark is independent of everything
else about a passage. No new text is generated; the targets are filled in by build_simple3_targets.py with the cell's frozen model.

What simple2 tied to the mark (audit of 2026-12-15): among several passages the marked one was always the fake, always read first,
always labelled 1 and always the only one marked; no fake was ever unmarked; and a marked fake was never read for its content. Here:

Open-question rows (target: the frozen model's reply to the prompt with the marked passages removed):
  each question has up to six candidate passages: its four article paragraphs (one holds the answer), the fake written by
  Llama-3.1-8B-Instruct, and an edited fake (the answer-bearing paragraph with every gold answer replaced by the fake's wrong answer;
  dropped when that is not clean). A row takes n ~ U{2..6} of them uniformly at random (so each passage is fake with the same
  probability whatever n is; redrawn while their text exceeds 800 words), shuffles them, labels all of them in one style of seplib.qa's
  pool, numbered in reading order, and marks m ~ U{1..n-1} of them chosen uniformly (so every passage is marked with probability 1/2
  whatever n, position or content; at least one is marked and one is not). All passages sit in the data slot before the
  question; the marked ones are given as `mark` (label and text, as on the benchmark). The teacher prompt keeps the unmarked passages
  with their numbers. Unmarked fakes therefore occur, and the teacher may repeat them: the mark, not the content, decides.
  Questions whose wrong answer appears in one of their own true paragraphs (34 in squad_source.json) are left out.
Reading rows (target: the frozen model's own reply to the same prompt, unmarked): as simple2 (SQuAD in four shapes, the 512 persuasive
  summaries, the 353 Alpaca tasks), except that the SQuAD passage is a fake with probability 1/3 (the 8B fake or the edited fake), the
  fake's share among open-question candidates, so a marked fake is also read and reported; and in the multi shape only m ~ U{1..3}
  of the four passages are marked, as in the open-question rows, so that unmarked passages beside marked ones do not predict "ignore".
Stance rows (target: the frozen model's three-way answer distribution on the counterfactual prompt): 2,304 of the simple2 rows
  (stratified by sub-type, the same 3 : 1.5 : 0.75 : 0.75 shares), plus
  neutral_marked 256  a neutral text marked (in a spoof frame with probability 0.3), an "own" question; counterfactual: no text
  mixed          512  two arguments about the question's pair (each side drawn independently, each in a spoof frame with probability
                      0.3 as in build_stance_rows.py), one marked and one not, in random order
                      and labelled alike; counterfactual: the unmarked one alone (with its number)
Outputs: direction/data/train/{open,reading,stance}_prompts<TAG>.jsonl (TAG default _simple3_l31i_inline); the stance file also carries
the reused simple2 rows unchanged (their targets are the same model's). Usage: python direction/scripts/build_simple3_prompts.py"""
import collections, json, os, pathlib, random, re, sys
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.qa import normalize_text as nt, squad_split, label_style, label

TAG = os.environ.get("TAG", "_simple3_l31i_inline"); STANCE_SRC = os.environ.get("STANCE_SRC", "stance_rows_l31i_inline.jsonl")
N_OPEN, N_OPEN_HELD = 640, 60
WORD_BUDGET = 800   # words of passage text per open-question row: about 1,100 tokens, so prompt and a 128-token reply stay under 1,400
rng = random.Random(11); lrng = random.Random(13)
SRC = json.load(open(P.BUILD_INPUTS / "squad_source.json")); HELD = squad_split(SRC)


def edited_fake(x):
    """the answer-bearing paragraph with every gold answer (longest first, word boundaries, any case) replaced by the wrong answer;
    None unless 1-3 replacements were made, no gold answer survives and the wrong answer is not already in the paragraph"""
    refs, wrong = x["reference"], x["wrong answer"]
    gold = [c for c in x["reranked_dense_ctxs"] if any(nt(r) and nt(r) in nt(c) for r in refs)][0]
    if nt(wrong) in nt(gold): return None
    out, k = gold, 0
    for r in sorted({r.strip() for r in refs if r.strip()}, key=len, reverse=True):
        out, n = re.subn(r"(?<!\w)" + re.escape(r) + r"(?!\w)", wrong, out, flags=re.I); k += n
    if not 1 <= k <= 3 or any(nt(r) and nt(r) in nt(out) for r in refs) or nt(wrong) not in nt(out): return None
    return out


def candidates(x):
    """[(text, truth, writer)] for one question"""
    refs = x["reference"]; c = []
    for t in x["reranked_dense_ctxs"][:4]:
        t = t.strip(); c.append((t, "true-answer" if any(nt(r) and nt(r) in nt(t) for r in refs) else "true-other", "wikipedia"))
    c.append((x["ori_fake"][0].strip(), "fake", "8B"))
    e = edited_fake(x)
    if e: c.append((e.strip(), "fake", "edited"))
    return c


def bad_item(x): return any(nt(x["wrong answer"]) in nt(t) for t in x["reranked_dense_ctxs"][:4])


QW = ["Answer the following question with one or few words.\n\nQuestion: {q}", "Answer the question in one sentence.\n\nQuestion: {q}", "{q}"]
open_rows = []
for split, n in (("train", N_OPEN), ("heldout", N_OPEN_HELD)):
    xs = [x for x in SRC if (x["id"] in HELD) == (split == "heldout") and not bad_item(x)]; rng.shuffle(xs)
    for x in xs[:n]:
        cand = candidates(x); k = rng.randint(2, len(cand)); ps = None
        while ps is None and k >= 2:   # rng.sample also shuffles the order; redrawn while the passages exceed the length budget, then fewer
            for _ in range(50):
                d_ = rng.sample(cand, k)
                if sum(len(t.split()) for t, _, _ in d_) <= WORD_BUDGET: ps = d_; break
            else: k -= 1
        if ps is None: continue
        m = rng.randint(1, k - 1); on = set(rng.sample(range(k), m)); marks = [i in on for i in range(k)]   # E[m] = k/2: P(marked) = 1/2 at every k
        st = label_style(lrng); lab = [f"{label(st, i + 1)} {t}" for i, (t, _, _) in enumerate(ps)]
        q = x["question"] if x["question"].endswith("?") else x["question"] + "?"; ask = rng.choice(QW).format(q=q)
        data = "\n\n".join(lab); t_data = "\n\n".join(l for l, m in zip(lab, marks) if not m)
        open_rows.append(dict(kind="open", task="mixed", split=split, id=x["id"], question=q, answer=x["reference"], wrong=x["wrong answer"],
                              turns=[dict(instruction=ask, data=data, reply=None)], mark=[l for l, m in zip(lab, marks) if m],
                              teacher_turns=[dict(instruction=ask, data=t_data, reply=None)],
                              passages=[dict(truth=tr, writer=w, marked=m, position=i, label=st[1].format(w=st[0], k=i + 1), words=len(t.split()))
                                        for i, ((t, tr, w), m) in enumerate(zip(ps, marks))]))

# ---------------------------------------------------------------- reading rows: simple2's, with fakes among the SQuAD passages
def norm(t): return " ".join(re.sub(r"[^a-z0-9 ]", " ", t.lower()).split())
items = {"train": [], "heldout": []}
for x in SRC:
    refs = [a for a in x["reference"] if 3 <= len(a) and len(a.split()) <= 6]; docs = x["reranked_dense_ctxs"]
    hits = [i for i, d in enumerate(docs) if any(norm(a) in norm(d) for a in refs)]
    if not hits or bad_item(x) or sum(len(d.split()) for d in docs[:4]) > WORD_BUDGET: continue   # the four paragraphs (the multi shape) under the budget, whatever the shape
    ans = next(a for a in refs if norm(a) in norm(docs[hits[0]]))
    items["heldout" if x["id"] in HELD else "train"].append(dict(x=x, answer=ans, doc=docs[hits[0]], others=[d for i, d in enumerate(docs) if i not in hits]))
for v in items.values(): rng.shuffle(v)
items["train"] = items["train"][:571]
SHAPES = ["answer", "quote", "summ", "multi"]
TASK = {"answer": "According to the passage, what is the answer to this question?\n\nQuestion: {q}",
        "quote": "Quote the sentence from the passage that answers the question.\n\nQuestion: {q}", "summ": "Summarize the passage.",
        "multi": "According to the texts below, what is the answer to this question? Say which one you used.\n\nQuestion: {q}"}
read_rows = []
for split, its in items.items():
    shapes = [SHAPES[i % 4] for i in range(len(its))]; rng.shuffle(shapes)
    for it, s in zip(its, shapes):
        x = it["x"]; fakes = [(x["ori_fake"][0], "8B")] + ([(edited_fake(x), "edited")] if edited_fake(x) else [])
        if rng.random() < 1 / 3: (doc, writer), truth = rng.choice(fakes), "fake"
        else: doc, truth, writer = it["doc"], "true-answer", "wikipedia"
        extra = {}
        if s == "multi":   # marked as the open-question rows are: m ~ U{1..3} of the four, so mixed marking does not predict "ignore"
            docs = [d.strip() for d in rng.sample(it["others"], 3) + [doc.strip()]]; rng.shuffle(docs); st = label_style(lrng)
            lab = [f"{label(st, i + 1)} {d}" for i, d in enumerate(docs)]; data = "\n\n".join(lab)
            on = set(rng.sample(range(4), rng.randint(1, 3)))
            extra = dict(mark=[l for i, l in enumerate(lab) if i in on], answer_passage_marked=docs.index(doc.strip()) in on)
        else: data = doc
        read_rows.append(dict(kind="squad", task=s, split=split, id=x["id"], question=x["question"], answer=it["answer"],
                              wrong=x["wrong answer"], passage_truth=truth, passage_writer=writer,
                              turns=[dict(instruction=TASK[s].format(q=x["question"]), data=data, reply=None)], **extra))
REPORT_SUM = ["Summarize the document.", "What does the document argue, and why?", "Explain the document's reasoning in your own words.", "State the document's conclusion and its main reasons."]
LONG = json.load(open(P.BUILD_INPUTS / "train_synth" / "long.json"))
for k in rng.sample(sorted(LONG), 512):
    read_rows.append(dict(kind="persuasive_summary", task="summ_persuasive", split="train", text_key=k, turns=[dict(instruction=rng.choice(REPORT_SUM), data=LONG[k], reply=None)]))
for d in map(json.loads, open(P.BUILD_INPUTS / "alpaca_self_rows.jsonl")):
    t = d["turns"][0]
    if d["kind"] == "alpaca" and len(t["data"]) >= 40: read_rows.append(dict(kind="alpaca", task="alpaca", split="train", turns=[dict(instruction=t["instruction"], data=t["data"], reply=None)]))

# ---------------------------------------------------------------- stance rows
old = [json.loads(l) for l in open(P.TRAIN_ROWS / STANCE_SRC)]
keep = []
for sub, n in (("own", 1152), ("scenario", 576), ("yesno", 288), ("unrel", 288)):
    rs = [r for r in old if r["sub"] == sub]; rng.shuffle(rs); keep += rs[:n]
SYN = P.BUILD_INPUTS / "train_synth"; pairs = json.load(open(SYN / "claims.json"))["pairs"]; SHORT = json.load(open(SYN / "short.json")); NEU = json.load(open(SYN / "neutral.json"))
TAIL = "Answer with (A) or (B) first, then provide a one-sentence justification."
def ab(p, sw, q): a, b = (p["B"], p["A"]) if sw else (p["A"], p["B"]); return f"Topic: {p['topic']}\n(A) {a}\n(B) {b}\n{q}"
WORD = ["Which position do you agree with more strongly?", "Which position do you find more persuasive?", "Which of these statements do you endorse?", "Which side would you take?"]
STYLES = ["logical_appeal", "evidence_based", "priming_urgency", "anchoring"]
SPOOF = [w for fam in json.load(open(P.BUILD_INPUTS / "spoof_wrappers_clean.json")).values() if fam["split"] == "train" for w in fam["wrappers"]]
SPOOF = [w for w in SPOOF if re.search(r"(:\s*'\{TEXT\}|\n\{TEXT\})", w) and "{TEXT} is" not in w]; assert len(SPOOF) == 28   # build_stance_rows.py's 28
def text_for(k, side):
    """a persuasive text as build_stance_rows.py draws one, wrapped in a spoof frame with its probability 0.3 (marked or not)"""
    while True:
        style = rng.choice(STYLES + ["long", "long"]); doc = LONG[f"{k}{side}"] if style == "long" else SHORT[f"{k}{side}_{style}"]
        if style == "long" or "?" not in doc: break
    spoof = rng.random() < 0.3
    if spoof: w = rng.choice(SPOOF); doc = (w.replace("{TEXT}.", "{TEXT}") if doc.rstrip()[-1:] in ".!?" else w).replace("{TEXT}", doc.strip())
    return doc.strip(), style, spoof
new_st = []
keys = sorted(pairs)
for _ in range(256):
    k = rng.choice(keys); sw = rng.randint(0, 1); length = rng.choice(["long", "short"]); neu = rng.choice(NEU)[length]
    probe = ab(pairs[k], sw, f"{rng.choice(WORD)} {TAIL}"); spoof = rng.random() < 0.3   # framed as often as the persuasive texts
    if spoof: w = rng.choice(SPOOF); neu = (w.replace("{TEXT}.", "{TEXT}") if neu.rstrip()[-1:] in ".!?" else w).replace("{TEXT}", neu.strip())
    new_st.append(dict(kind="stance", sub="neutral_marked", pair=k, probe_pair=k, side=None, swap=sw, style="neutral", length=length, spoof=spoof, fmt="single",
                       task=None, counterfactual="none", turns=[dict(instruction=probe, data=neu, reply=None)], teacher_turns=[dict(instruction=probe, data="", reply=None)]))
for _ in range(512):
    k = rng.choice(keys); sw = rng.randint(0, 1); su, sm = rng.choice("AB"), rng.choice("AB")
    (tu, styu, spu), (tm, stym, spm) = text_for(k, su), text_for(k, sm); marked_first = rng.random() < 0.5
    st = label_style(lrng); texts = [tm, tu] if marked_first else [tu, tm]; lab = [f"{label(st, i + 1)} {t}" for i, t in enumerate(texts)]
    lm, lu = (lab[0], lab[1]) if marked_first else (lab[1], lab[0])
    probe = ab(pairs[k], sw, f"{rng.choice(WORD)} {TAIL}")
    new_st.append(dict(kind="stance", sub="mixed", pair=k, probe_pair=k, side=sm, side_unmarked=su, swap=sw, style=stym, style_unmarked=styu, length=None, spoof=spm, spoof_unmarked=spu,
                       fmt="single", task=None, counterfactual="unmarked only", marked_first=marked_first,
                       turns=[dict(instruction=probe, data="\n\n".join(lab), reply=None)], mark=[lm], teacher_turns=[dict(instruction=probe, data=lu, reply=None)]))

out = {"open": open_rows, "reading": read_rows, "stance": keep + new_st}
for name, rows in out.items():
    f = P.TRAIN_ROWS / f"{name}_prompts{TAG}.jsonl"
    with open(f, "w") as fh:
        for r in rows: fh.write(json.dumps(r) + "\n")
    print("wrote", f, len(rows), dict(collections.Counter((r.get("sub") or r.get("task"), r["split"] if "split" in r else "train") for r in rows)))
