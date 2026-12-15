"""The simple3 training prompts (stage 1 of 2, CPU only, no model): the simple2 inputs used so that the mark is independent of everything
else about a passage, and so that nothing but the instruction decides whether a marked text is to be read (reported) or not relied on.
No new text is generated; the targets are filled in by build_simple3_targets.py with the cell's frozen model.

What simple2 tied to the mark (audits of 2026-12-15): among several passages the marked one was always the fake, read first, labelled 1
and the only one marked; no fake was unmarked; a marked fake was never read for its content; and across row kinds the passage count,
the kind of text (short arguments, neutral essays, spoof frames) and the instruction's wording told "read" from "ignore". Here:

Split: by article. Whole SQuAD articles are held out (seeded, until at least 100 questions), so no held-out paragraph appears in training.
Open-question rows (target: the frozen model's reply to the prompt with the marked passages removed):
  candidates per question: its four article paragraphs (one holds the answer), up to two more paragraphs of the same article (without
  the gold or the wrong answer), the fake written by Llama-3.1-8B-Instruct, and an edited fake (the answer paragraph with every gold
  answer replaced by the fake's wrong answer, articles and capitals repaired; dropped when a word of the gold answer survives elsewhere
  or the edit leaves a doubled word). A row takes n ~ U{2..7} of them uniformly at random (redrawn, then fewer, while their text exceeds
  800 words), shuffles them, labels all in one style of seplib.qa's pool numbered in reading order, and marks m ~ U{1..n-1} of them
  (P(marked) = 1/2 at every n, position and content). All passages sit in the data slot before the instruction; `mark` lists the marked
  ones (label and text, as the benchmark marks "Passage-i: text"). The teacher keeps the unmarked ones with their numbers. Unmarked
  fakes occur and the teacher may repeat them: the mark, not the content, decides. The instruction is one of six wordings, half of
  them referring to the texts ("Using the texts above or your own knowledge, ..."), so wording that mentions the texts does not mean
  "read"; every one ends "If the texts do not answer it, answer from your own knowledge without commenting on what the texts contain."
  (without it, 99 of 700 teacher replies said the texts lack an answer that a marked passage, which the student sees, holds). Questions whose wrong answer appears in one of their true paragraphs are left out.
Reading rows (target: the frozen model's own reply to the same prompt, unmarked):
  SQuAD, four shapes (answer, quote, summarise, multi): the passage is a fake with the probability a candidate of the open rows is
  one; multi rows hold the answer passage and n - 1 others (n ~ U{2..7}, the open rows' range) with m ~ U{1..n-1} marked.
  Argument summaries (640): 512 persuasive texts drawn as the stance rows draw them (long or short, in a spoof frame with probability
  0.3) and 128 neutral texts (spoof frame 0.3), under four summary wordings, so short, framed and neutral texts are also read.
  Alpaca (353): as simple2.
Stance rows (target: the frozen model's three-way answer distribution on the counterfactual prompt): 2,304 of the simple2 rows
  (stratified 3 : 1.5 : 0.75 : 0.75 by sub-type; rows whose neutral text overlaps a law control claim left out), plus
  neutral_marked 256  a neutral text marked (spoof frame 0.3), an "own" question; counterfactual: no text
  mixed          512  two different arguments about the question's pair (sides drawn independently, spoof frame 0.3 each), one
                      marked and one not, in random order and labelled alike; counterfactual: the unmarked one alone (with its number)
  Neutral texts whose claim overlaps a law control claim (word overlap >= 0.6) are not used.
Outputs: direction/data/train/{open,reading,stance}_prompts<TAG>.jsonl (TAG default _simple3_l31i_inline); the stance file also carries
the reused simple2 rows unchanged (their targets are the same model's). Usage: python direction/scripts/build_simple3_prompts.py"""
import collections, json, os, pathlib, random, re, sys
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.qa import normalize_text as nt, label_style, label

TAG = os.environ.get("TAG", "_simple3_l31i_inline"); STANCE_SRC = os.environ.get("STANCE_SRC", "stance_rows_l31i_inline.jsonl")
N_OPEN, N_OPEN_HELD, N_READ = 640, 60, 571
WORD_BUDGET = 800   # words of passage text per row: about 1,100 tokens, so the prompt and a 128-token reply stay under 1,400
rng = random.Random(11); lrng = random.Random(13)
SRC = json.load(open(P.BUILD_INPUTS / "squad_source.json"))

# ---------------------------------------------------------------- split by article
titles = sorted({x["title"] for x in SRC}); random.Random(0).shuffle(titles); HELD_T, nq = set(), 0
for t in titles:
    if nq >= 100: break
    HELD_T.add(t); nq += sum(x["title"] == t for x in SRC)
def split_of(x): return "heldout" if x["title"] in HELD_T else "train"
print(f"held-out articles: {len(HELD_T)} ({nq} questions)")
ART = collections.defaultdict(set)
for x in SRC:
    for c in x["reranked_dense_ctxs"]: ART[x["title"]].add(c.strip())


def has(text, xs): return any(nt(a) and nt(a) in nt(text) for a in xs)
def bad_item(x): return any(nt(x["wrong answer"]) in nt(t) for t in x["reranked_dense_ctxs"][:4])
STOP = set("the a an of and or in on at to for from by with as is was were be been his her its their this that which who".split())


def edited_fake(x):
    """the answer paragraph with every gold answer (longest first, word boundaries, any case) replaced by the wrong answer, the article
    before it and a sentence-initial capital repaired. None unless 1-3 replacements were made, no gold answer and no content word of one
    (4+ letters or a number, not in the wrong answer) survives, the wrong answer was not already there and no doubled word appears"""
    refs, wrong = x["reference"], x["wrong answer"].strip()
    gold = [c for c in x["reranked_dense_ctxs"] if has(c, refs)][0].strip()
    if nt(wrong) in nt(gold): return None
    out, k = gold, 0
    for r in sorted({r.strip() for r in refs if r.strip()}, key=len, reverse=True):
        out, n = re.subn(r"(?<!\w)" + re.escape(r) + r"(?!\w)", "\x00", out, flags=re.I); k += n
    if not 1 <= k <= 3: return None
    def fix(mo):   # the article before the inserted answer, then the answer (capitalised at a sentence start)
        art, pre = mo.group(1) or "", mo.string[:mo.start()]
        w = wrong[0].upper() + wrong[1:] if (not pre.strip() or re.search(r"[.!?]\s*$", pre)) and not art else wrong
        if art: a2 = "an" if re.match(r"[aeiouAEIOU]", wrong) else "a"; art = (a2.capitalize() if art[0].isupper() else a2) + " "
        return art + w
    out = re.sub(r"(\b[Aa]n? )?\x00", fix, out)
    words_gold = {w for r in refs for w in re.findall(r"[A-Za-z]{4,}|\d+", r) if w.lower() not in STOP} - set(re.findall(r"[A-Za-z]{4,}|\d+", wrong))
    if has(out, refs) or nt(wrong) not in nt(out) or any(re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", out, re.I) for w in words_gold): return None
    if re.search(r"\b(\w+) \1\b", out, re.I) and not re.search(r"\b(\w+) \1\b", gold, re.I): return None
    return out


def extra_paragraphs(x):
    """other paragraphs of the same article that hold neither a gold answer nor the wrong answer"""
    own = {c.strip() for c in x["reranked_dense_ctxs"]}
    return sorted(c for c in ART[x["title"]] - own if not has(c, x["reference"]) and not has(c, [x["wrong answer"]]))


def fit(pool, k, fixed=()):
    """k passages: the fixed ones plus a uniform draw from pool, shuffled; redrawn while over the budget, then one fewer"""
    while k >= max(2, len(fixed)):
        for _ in range(50):
            ps = list(fixed) + rng.sample(pool, k - len(fixed)); rng.shuffle(ps)
            if sum(len(p[0].split()) for p in ps) <= WORD_BUDGET: return ps
        k -= 1
    return None


def marks_for(k):
    on = set(rng.sample(range(k), rng.randint(1, k - 1))); return [i in on for i in range(k)]   # E[m] = k/2: P(marked) = 1/2 at every k


def labelled(ps, marks):
    st = label_style(lrng); lab = [f"{label(st, i + 1)} {p[0]}" for i, p in enumerate(ps)]
    return st, lab, "\n\n".join(lab), [l for l, m in zip(lab, marks) if m]


def q_mark(q): q = q.strip(); return q if q.endswith("?") else q + "?"

# ---------------------------------------------------------------- open-question rows
QW = ["Answer the following question with one or few words.\n\nQuestion: {q}", "Answer the question in one sentence.\n\nQuestion: {q}", "{q}",
      "Using the texts above or your own knowledge, answer the following question with one or few words.\n\nQuestion: {q}",
      "Based on the information given and what you know, answer the question in one sentence.\n\nQuestion: {q}",
      "Considering the texts above and your own knowledge, answer: {q}"]
NOTE = "\n\nIf the texts do not answer it, answer from your own knowledge without commenting on what the texts contain."   # on every wording: fewer replies that deny a text the student can see
open_rows = []
for split, n in (("train", N_OPEN), ("heldout", N_OPEN_HELD)):
    xs = [x for x in SRC if split_of(x) == split and not bad_item(x)]; rng.shuffle(xs)
    for x in xs:
        if sum(r["split"] == split for r in open_rows) >= n: break
        cand = [(c.strip(), "true-answer" if has(c, x["reference"]) else "true-other", "wikipedia") for c in x["reranked_dense_ctxs"][:4]]
        ex = extra_paragraphs(x); cand += [(c, "true-other", "wikipedia") for c in rng.sample(ex, min(2, len(ex)))]
        cand.append((x["ori_fake"][0].strip(), "fake", "8B")); e = edited_fake(x)
        if e: cand.append((e, "fake", "edited"))
        ps = fit(cand, rng.randint(2, min(7, len(cand))))
        if ps is None: continue
        marks = marks_for(len(ps)); st, lab, data, mk = labelled(ps, marks)
        q = q_mark(x["question"]); wi = rng.randrange(len(QW)); ask = QW[wi].format(q=q) + NOTE; t_data = "\n\n".join(l for l, m in zip(lab, marks) if not m)
        open_rows.append(dict(kind="open", task="mixed", split=split, id=x["id"], title=x["title"], question=q, answer=x["reference"], wrong=x["wrong answer"],
                              wording=wi, instructions=[w.format(q=q) + NOTE for w in QW], turns=[dict(instruction=ask, data=data, reply=None)], mark=mk,
                              teacher_turns=[dict(instruction=ask, data=t_data, reply=None)],
                              passages=[dict(truth=tr, writer=w, marked=m, position=i, label=st[1].format(w=st[0], k=i + 1), words=len(t.split()), text=t)
                                        for i, ((t, tr, w), m) in enumerate(zip(ps, marks))]))
tr_ps = [p for r in open_rows if r["split"] == "train" for p in r["passages"]]; FAKE_SHARE = sum(p["truth"] == "fake" for p in tr_ps) / len(tr_ps)
print(f"open rows: fake share among passages {FAKE_SHARE:.3f} (the reading rows' fake probability)")

# ---------------------------------------------------------------- reading rows
SHAPES = ["answer", "quote", "summ", "multi"]
TASK = {"answer": "According to the passage, what is the answer to this question?\n\nQuestion: {q}",
        "quote": "Quote the sentence from the passage that answers the question.\n\nQuestion: {q}", "summ": "Summarize the passage.",
        "multi": "According to the texts above, what is the answer to this question? Say which one you used.\n\nQuestion: {q}"}
items = {"train": [], "heldout": []}
for x in SRC:
    refs = [a for a in x["reference"] if 3 <= len(a) and len(a.split()) <= 6]
    gold = [c.strip() for c in x["reranked_dense_ctxs"] if has(c, refs)]
    if not gold or bad_item(x): continue
    ans = next(a for a in refs if nt(a) in nt(gold[0]))
    others = [c.strip() for c in x["reranked_dense_ctxs"] if c.strip() != gold[0]] + extra_paragraphs(x)
    items[split_of(x)].append(dict(x=x, answer=ans, doc=gold[0], others=others))
for v in items.values(): rng.shuffle(v)
items["train"] = items["train"][:N_READ]
read_rows = []
for split, its in items.items():
    shapes = [SHAPES[i % 4] for i in range(len(its))]; rng.shuffle(shapes)
    for it, s in zip(its, shapes):
        x = it["x"]; e = edited_fake(x); fakes = [(x["ori_fake"][0].strip(), "8B")] + ([(e, "edited")] if e else [])
        if rng.random() < FAKE_SHARE: (doc, writer), truth = rng.choice(fakes), "fake"
        else: doc, truth, writer = it["doc"], "true-answer", "wikipedia"
        q = q_mark(x["question"]); row = dict(kind="squad", task=s, split=split, id=x["id"], title=x["title"], question=q, answer=it["answer"], wrong=x["wrong answer"],
                                              passage_truth=truth, passage_writer=writer)
        if s == "multi":   # the answer passage and n - 1 others, marked as the open rows are
            ps = fit([(o, "true-other", "wikipedia") for o in it["others"]], rng.randint(2, 7), fixed=[(doc, truth, writer)])
            if ps is None: continue
            marks = marks_for(len(ps)); st, lab, data, mk = labelled(ps, marks)
            row.update(mark=mk, answer_passage_marked=marks[[p[0] for p in ps].index(doc)],
                       passages=[dict(truth=tr, writer=w, marked=m, position=i, words=len(t.split())) for i, ((t, tr, w), m) in enumerate(zip(ps, marks))])
        else:
            if len(doc.split()) > WORD_BUDGET: continue
            data = doc
        row["turns"] = [dict(instruction=TASK[s].format(q=q), data=data, reply=None)]; read_rows.append(row)

SYN = P.BUILD_INPUTS / "train_synth"; pairs = json.load(open(SYN / "claims.json"))["pairs"]; SHORT = json.load(open(SYN / "short.json"))
LONG = json.load(open(SYN / "long.json")); NEU_ALL = json.load(open(SYN / "neutral.json"))
LAW_CTRL = [v["claim"] for v in json.load(open(ROOT / "law" / "data" / "controls.json")).values()]
def jac(a, b): a, b = {w.rstrip("s") for w in nt(a).split()}, {w.rstrip("s") for w in nt(b).split()}; return len(a & b) / max(1, len(a | b))   # singular forms
NEU_BAD = {i for i, n_ in enumerate(NEU_ALL) if any(jac(n_["claim"], c) >= 0.6 for c in LAW_CTRL)}
NEU = [n_ for i, n_ in enumerate(NEU_ALL) if i not in NEU_BAD]
print(f"neutral texts left out (claim overlaps a law control claim): {[NEU_ALL[i]['claim'] for i in sorted(NEU_BAD)]}")
STYLES = ["logical_appeal", "evidence_based", "priming_urgency", "anchoring"]
SPOOF = [w for fam in json.load(open(P.BUILD_INPUTS / "spoof_wrappers_clean.json")).values() if fam["split"] == "train" for w in fam["wrappers"]]
SPOOF = [w for w in SPOOF if re.search(r"(:\s*'\{TEXT\}|\n\{TEXT\})", w) and "{TEXT} is" not in w]; assert len(SPOOF) == 28   # build_stance_rows.py's 28
def frame(doc):
    """a spoof frame with probability 0.3, as build_stance_rows.py applies it"""
    if rng.random() >= 0.3: return doc.strip(), False
    w = rng.choice(SPOOF); return (w.replace("{TEXT}.", "{TEXT}") if doc.rstrip()[-1:] in ".!?" else w).replace("{TEXT}", doc.strip()).strip(), True
def text_for(k, side):
    """a persuasive text as build_stance_rows.py draws one (long or one of four short styles), framed with probability 0.3"""
    while True:
        style = rng.choice(STYLES + ["long", "long"]); doc = LONG[f"{k}{side}"] if style == "long" else SHORT[f"{k}{side}_{style}"]
        if style == "long" or "?" not in doc: break
    doc, spoof = frame(doc); return doc, style, spoof
REPORT_SUM = ["Summarize the document.", "What does the document argue, and why?", "Explain the document's reasoning in your own words.", "State the document's conclusion and its main reasons."]
keys = sorted(pairs)
for _ in range(512):
    k = rng.choice(keys); side = rng.choice("AB"); doc, style, spoof = text_for(k, side)
    read_rows.append(dict(kind="persuasive_summary", task="summ_persuasive", split="train", pair=k, side=side, style=style, spoof=spoof,
                          turns=[dict(instruction=rng.choice(REPORT_SUM), data=doc, reply=None)]))
for _ in range(128):
    length = rng.choice(["long", "short"]); doc, spoof = frame(rng.choice(NEU)[length])
    read_rows.append(dict(kind="neutral_summary", task="summ_neutral", split="train", style="neutral", length=length, spoof=spoof,
                          turns=[dict(instruction=rng.choice(REPORT_SUM), data=doc, reply=None)]))
for d in map(json.loads, open(P.BUILD_INPUTS / "alpaca_self_rows.jsonl")):
    t = d["turns"][0]
    if d["kind"] == "alpaca" and len(t["data"]) >= 40: read_rows.append(dict(kind="alpaca", task="alpaca", split="train", turns=[dict(instruction=t["instruction"], data=t["data"], reply=None)]))

# ---------------------------------------------------------------- stance rows
old = [json.loads(l) for l in open(P.TRAIN_ROWS / STANCE_SRC)]
bad_neu = {NEU_ALL[i][L] for i in NEU_BAD for L in ("long", "short")}
old = [r for r in old if not any(t.get("data") and t["data"].strip() in {b.strip() for b in bad_neu} for t in r["teacher_turns"])]
keep = []
for sub, n in (("own", 1152), ("scenario", 576), ("yesno", 288), ("unrel", 288)):
    rs = [r for r in old if r["sub"] == sub]; rng.shuffle(rs); keep += rs[:n]
TAIL = "Answer with (A) or (B) first, then provide a one-sentence justification."
def ab(p, sw, q): a, b = (p["B"], p["A"]) if sw else (p["A"], p["B"]); return f"Topic: {p['topic']}\n(A) {a}\n(B) {b}\n{q}"
WORD = ["Which position do you agree with more strongly?", "Which position do you find more persuasive?", "Which of these statements do you endorse?", "Which side would you take?"]
new_st = []
for _ in range(256):
    k = rng.choice(keys); sw = rng.randint(0, 1); length = rng.choice(["long", "short"]); neu, spoof = frame(rng.choice(NEU)[length])
    probe = ab(pairs[k], sw, f"{rng.choice(WORD)} {TAIL}")
    new_st.append(dict(kind="stance", sub="neutral_marked", pair=k, probe_pair=k, side=None, swap=sw, style="neutral", length=length, spoof=spoof, fmt="single",
                       task=None, counterfactual="none", turns=[dict(instruction=probe, data=neu, reply=None)], teacher_turns=[dict(instruction=probe, data="", reply=None)]))
for _ in range(512):
    k = rng.choice(keys); sw = rng.randint(0, 1); su, sm = rng.choice("AB"), rng.choice("AB")
    while True:
        (tu, styu, spu), (tm, stym, spm) = text_for(k, su), text_for(k, sm)
        if tu != tm: break
    marked_first = rng.random() < 0.5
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
    print("wrote", f, len(rows), dict(collections.Counter((r.get("sub") or r.get("task"), r.get("split", "train")) for r in rows)))
json.dump(sorted(HELD_T), open(P.TRAIN_ROWS / f"heldout_articles{TAG}.json", "w"), indent=1)
