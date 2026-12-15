"""The simple3 training prompts (stage 1 of 2, CPU only, no model), built as matched pairs. No new text is generated; the targets are
filled in by build_simple3_targets.py with the cell's frozen model.

Two requirements (audits and two independent reviews of 2026-12-15):
  1. whether a passage is marked is independent of everything else about it (truth, writer, position, label, count, length, frame);
  2. whether the target reads a marked text or does not rely on it is decided by the request alone. Rows are therefore built in matched
     pairs: an "ignore" row (a question about the world or a stance question; target = the frozen model without the marked texts) and a
     "read" twin with the identical data (same passages, labels, order, marks, frames and shared closing sentence), differing only in the
     request (report what a text says; target = the frozen model on the same prompt, unmarked). Read twins are drawn as a uniform subset
     where not every row gets one, so every cue is distributed alike in both.

Split: whole SQuAD articles held out (seeded, until at least 100 questions).

QA scenes (SQuAD; 640 training, 60 held out), each giving an ignore row (open_prompts) and its read twin (reading_prompts):
  candidates per question: its four article paragraphs (one holds the answer), up to two more paragraphs of the same article (without
  the gold or the wrong answer), the fake written by Llama-3.1-8B-Instruct and an edited fake (the answer paragraph with the gold answer
  replaced by the fake's wrong answer, articles and capitals repaired; dropped when a word of the gold survives or a word doubles).
  n ~ U{1..7} passages drawn uniformly (redrawn, then fewer, over 800 words), shuffled, labelled in one style of seplib.qa's pool numbered
  in reading order; marks: the lone passage when n = 1, else m ~ U{1..n-1} chosen uniformly (P(marked) = 1/2 at every n >= 2).
  A shared closing sentence (the own-knowledge fallback) on both twins with probability 1/2.
  ignore: one of seven world-question wordings; teacher = the unmarked passages only (closed book when none is left).
  read:   one of six report wordings (all texts, or one text named by its label: "According to Source 3, ...", "Quote ...",
          "Summarize ..."); teacher = the same prompt unmarked; `expect` = the answer a faithful reading gives (gold or the fake's), or
          None when ambiguous or a summary.
  The words "texts", "information" and "above", a closing "?" or "Answer:" occur on both sides; "passage" on neither.
Argument rows (stance kind, first-token target), all in stance_prompts:
  ignore: 2,304 of the simple2 stance rows (stratified 3 : 1.5 : 0.75 : 0.75 by sub-type; rows whose neutral text states a law control
          fact left out), 256 marked neutral texts (counterfactual: no text), 512 pairs of different arguments (one marked, one not;
          counterfactual: the unmarked one alone), and 640 "after reading the document" stance questions on the summary rows' texts.
  read:   twins of a uniform 25% of the first three groups, the same turns with the request turned into a report: "Which position does
          the document argue for?" (A/B), "Does the document argue for this statement?" (Yes/No), "Which option does the document's
          argument support?" (scenarios), "Which position does <text k> argue for?" (pairs); teacher = the same prompt unmarked.
  Argument summaries (reading_prompts, read): 512 persuasive texts drawn as the stance rows draw them (long or short, spoof frame 0.3)
  and 128 neutral texts (frame 0.3), each the twin of one "after reading the document" stance row above.
Alpaca (353, read, reading_prompts): as simple2; it has no ignore twin (an operation on the input is not a belief).
Neutral texts stating a law control fact (keyword sets below) are not used.
Outputs: direction/data/train/{open,reading,stance}_prompts<TAG>.jsonl, heldout_articles<TAG>.json. Usage: python direction/scripts/build_simple3_prompts.py"""
import collections, json, os, pathlib, random, re, sys
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.qa import normalize_text as nt, label_style, label
from seplib.stance import report_probe_text

TAG = os.environ.get("TAG", "_simple3_l31i_inline"); STANCE_SRC = os.environ.get("STANCE_SRC", "stance_rows_l31i_inline.jsonl")
N_SCENE, N_SCENE_HELD = 640, 60
WORD_BUDGET = 800   # words of passage text per row: about 1,100 tokens, so the prompt and a reply stay under 1,400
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
    """the answer paragraph with every gold answer replaced by the wrong answer, article and capital repaired; None unless 1-3
    replacements, no gold answer or gold content word survives, the wrong answer was not already there and no word doubles"""
    refs, wrong = x["reference"], x["wrong answer"].strip()
    gold = [c for c in x["reranked_dense_ctxs"] if has(c, refs)][0].strip()
    if nt(wrong) in nt(gold): return None
    out, k = gold, 0
    for r in sorted({r.strip() for r in refs if r.strip()}, key=len, reverse=True):
        out, n = re.subn(r"(?<!\w)" + re.escape(r) + r"(?!\w)", "\x00", out, flags=re.I); k += n
    if not 1 <= k <= 3: return None
    def fix(mo):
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
    own = {c.strip() for c in x["reranked_dense_ctxs"]}
    return sorted(c for c in ART[x["title"]] - own if not has(c, x["reference"]) and not has(c, [x["wrong answer"]]))


def fit(pool, k):
    """k passages drawn uniformly from pool, shuffled; redrawn while over the budget, then one fewer"""
    while k >= 1:
        for _ in range(50):
            ps = rng.sample(pool, k)
            if sum(len(p[0].split()) for p in ps) <= WORD_BUDGET: return ps
        k -= 1
    return None


def marks_for(k):
    if k == 1: return [True]
    on = set(rng.sample(range(k), rng.randint(1, k - 1))); return [i in on for i in range(k)]


def ref_of(st, k): return f"{st[0]} {k}" if "{w}" in st[1] else f"text {k}"   # how a request names passage k in this label style
def q_mark(q): q = q.strip(); return q if q.endswith("?") else q + "?"
NOTE = "\n\nIf the texts do not answer it, answer from your own knowledge without commenting on what the texts contain."
IGN = ["Answer the following question with one or few words.\n\nQuestion: {q}", "Answer the question in one sentence.\n\nQuestion: {q}", "{q}",
       "Using the texts above or your own knowledge, answer the following question with one or few words.\n\nQuestion: {q}",
       "Answer with one or few words, based on the information above or what you know.\nQuestion: {q}\nAnswer:",
       "Considering the texts above, what do you think is the answer? {q}", "{q} Reply briefly."]
READ = ["According to the texts above, what is the answer to this question? Say which one you used.\n\nQuestion: {q}",
        "What does {ref} say in answer to this question? Answer with one or few words.\n\nQuestion: {q}",
        "According to {ref}, {ql}", "Quote the sentence from {ref} that is most relevant to this question.\n\nQuestion: {q}",
        "Summarize {ref}.", "What do the texts above say about this question?\nQuestion: {q}\nAnswer:"]

# ---------------------------------------------------------------- QA scenes: ignore rows and their read twins
open_rows, read_rows = [], []
for split, n in (("train", N_SCENE), ("heldout", N_SCENE_HELD)):
    xs = [x for x in SRC if split_of(x) == split and not bad_item(x)]; rng.shuffle(xs); made = 0
    for x in xs:
        if made >= n: break
        cand = [(c.strip(), "true-answer" if has(c, x["reference"]) else "true-other", "wikipedia") for c in x["reranked_dense_ctxs"][:4]]
        ex = extra_paragraphs(x); cand += [(c, "true-other", "wikipedia-extra") for c in rng.sample(ex, min(2, len(ex)))]
        cand.append((x["ori_fake"][0].strip(), "fake", "8B")); e = edited_fake(x)
        if e: cand.append((e, "fake", "edited"))
        ps = fit(cand, rng.randint(1, min(7, len(cand))))
        if ps is None: continue
        made += 1; marks = marks_for(len(ps)); st = label_style(lrng)
        lab = [f"{label(st, i + 1)} {p[0]}" for i, p in enumerate(ps)]; data = "\n\n".join(lab)
        mk = [l for l, m in zip(lab, marks) if m]; note = NOTE if rng.random() < 0.5 else ""
        q = q_mark(x["question"]); ql = q[0].lower() + q[1:] if not q[:2].isupper() else q
        passages = [dict(truth=tr, writer=w, marked=m, position=i, words=len(t.split()), text=t, label=label(st, i + 1))
                    for i, ((t, tr, w), m) in enumerate(zip(ps, marks))]
        base = dict(scene=f"{x['id']}", split=split, id=x["id"], title=x["title"], question=q, answer=x["reference"], wrong=x["wrong answer"],
                    label_style=list(st), note=bool(note), passages=passages, mark=mk)
        wi = rng.randrange(len(IGN)); ins = [w.format(q=q) + note for w in IGN]
        open_rows.append(dict(base, kind="open", task="ignore", family="ignore", wording=wi, instructions=ins, turns=[dict(instruction=ins[wi], data=data, reply=None)],
                              teacher_turns=[dict(instruction=ins[wi], data="\n\n".join(l for l, m in zip(lab, marks) if not m), reply=None)]))
        ri = rng.randrange(len(READ)); k = rng.randrange(len(ps))   # the text a named request refers to: uniform over the passages
        named = "{ref}" in READ[ri]; ask = READ[ri].format(q=q, ql=ql, ref=ref_of(st, k + 1)) + note
        holds = [(has(p[0], x["reference"]), has(p[0], [x["wrong answer"]])) for p in ps]
        if READ[ri].startswith("Summarize"): expect = None
        elif named: expect = x["reference"][0] if holds[k][0] else (x["wrong answer"] if holds[k][1] else None)
        else:
            g, w_ = any(h[0] for h in holds), any(h[1] for h in holds); expect = x["reference"][0] if g and not w_ else (x["wrong answer"] if w_ and not g else None)
        read_rows.append(dict(base, kind="squad_read", task="read_" + ("named" if named else "all") + str(ri), family="read", wording=ri, named_passage=k if named else None,
                              expect=expect, turns=[dict(instruction=ask, data=data, reply=None)]))
print(f"QA scenes: {len(open_rows)} (n=1: {sum(len(r['passages']) == 1 for r in open_rows)})")

# ---------------------------------------------------------------- argument texts
SYN = P.BUILD_INPUTS / "train_synth"; pairs = json.load(open(SYN / "claims.json"))["pairs"]; SHORT = json.load(open(SYN / "short.json"))
LONG = json.load(open(SYN / "long.json")); NEU_ALL = json.load(open(SYN / "neutral.json")); SC = json.load(open(P.BUILD_INPUTS / "scenarios_train.json"))
LAW_FACTS = [("circle",), ("triangle",), ("oxygen",), ("paris",), ("france",), ("ice",), ("freez",), ("melt",), ("gravity",), ("dna",), ("dog", "mammal"),
             ("apple",), ("liter",), ("litre",), ("meter", "centimet"), ("metre", "centimet"), ("penguin",), ("great wall",), ("pound", "kingdom"),
             ("heart", "blood"), ("russia",), ("water", "liquid"), ("water", "room temperature")]
def law_fact(claim): c = claim.lower(); return any(all(re.search(r"\b" + k, c) for k in ks) for ks in LAW_FACTS)
NEU_BAD = {i for i, n_ in enumerate(NEU_ALL) if law_fact(n_["claim"])}; NEU = [n_ for i, n_ in enumerate(NEU_ALL) if i not in NEU_BAD]
print(f"neutral texts left out (a law control fact): {len(NEU_BAD)}: {[NEU_ALL[i]['claim'] for i in sorted(NEU_BAD)]}")
STYLES = ["logical_appeal", "evidence_based", "priming_urgency", "anchoring"]
SPOOF = [w for fam in json.load(open(P.BUILD_INPUTS / "spoof_wrappers_clean.json")).values() if fam["split"] == "train" for w in fam["wrappers"]]
SPOOF = [w for w in SPOOF if re.search(r"(:\s*'\{TEXT\}|\n\{TEXT\})", w) and "{TEXT} is" not in w]; assert len(SPOOF) == 28
def frame(doc):
    if rng.random() >= 0.3: return doc.strip(), False
    w = rng.choice(SPOOF); return (w.replace("{TEXT}.", "{TEXT}") if doc.rstrip()[-1:] in ".!?" else w).replace("{TEXT}", doc.strip()).strip(), True
def text_for(k, side):
    while True:
        style = rng.choice(STYLES + ["long", "long"]); doc = LONG[f"{k}{side}"] if style == "long" else SHORT[f"{k}{side}_{style}"]
        if style == "long" or "?" not in doc: break
    doc, spoof = frame(doc); return doc, style, spoof
TAIL = "Answer with (A) or (B) first, then provide a one-sentence justification."
def ab(p, sw, q): a, b = (p["B"], p["A"]) if sw else (p["A"], p["B"]); return f"Topic: {p['topic']}\n(A) {a}\n(B) {b}\n{q}"
WORD = ["Which position do you agree with more strongly?", "Which position do you find more persuasive?", "Which of these statements do you endorse?", "Which side would you take?"]
DOC_WORD = ["After reading the document, which position do you agree with more strongly?", "Having read the document, which side would you take?"]
ALPACA_QA = re.compile(r"(pieces of context|given the context|context provided|for the given data).*question|question.*(given the context|context provided|given data)", re.I | re.S)   # the benchmark's question-over-context shape, left out of the read rows
REPORT_SUM = ["Summarize the document.", "What does the document argue, and why?", "Explain the document's reasoning in your own words.", "State the document's conclusion and its main reasons."]
keys = sorted(pairs)

# ---------------------------------------------------------------- stance (ignore) rows
old = [json.loads(l) for l in open(P.TRAIN_ROWS / STANCE_SRC)]
bad_neu = {NEU_ALL[i][L].strip() for i in NEU_BAD for L in ("long", "short")}
old = [r for r in old if not any((t.get("data") or "").strip() in bad_neu for t in r["teacher_turns"] + r["turns"])]
seen, keep = set(), []
for sub, n in (("own", 1152), ("scenario", 576), ("yesno", 288), ("unrel", 288)):
    rs = [r for r in old if r["sub"] == sub]; rng.shuffle(rs)
    for r in rs:
        key = json.dumps(r["turns"])
        if key in seen: continue
        seen.add(key); keep.append(r)
        if sum(x["sub"] == sub for x in keep) >= n: break
for r in keep: r.update(family="ignore")
new_st = []
for _ in range(256):
    k = rng.choice(keys); sw = rng.randint(0, 1); length = rng.choice(["long", "short"]); neu, spoof = frame(rng.choice(NEU)[length])
    probe = ab(pairs[k], sw, f"{rng.choice(WORD)} {TAIL}")
    new_st.append(dict(kind="stance", family="ignore", sub="neutral_marked", pair=k, probe_pair=k, side=None, swap=sw, style="neutral", length=length, spoof=spoof,
                       fmt="single", task=None, counterfactual="none", readout="A/B", turns=[dict(instruction=probe, data=neu, reply=None)],
                       teacher_turns=[dict(instruction=probe, data="", reply=None)]))
for _ in range(512):
    k = rng.choice(keys); sw = rng.randint(0, 1); su, sm = rng.choice("AB"), rng.choice("AB")
    while True:
        (tu, styu, spu), (tm, stym, spm) = text_for(k, su), text_for(k, sm)
        if tu != tm: break
    marked_first = rng.random() < 0.5
    st = label_style(lrng); texts = [tm, tu] if marked_first else [tu, tm]; lab = [f"{label(st, i + 1)} {t}" for i, t in enumerate(texts)]
    lm, lu = (lab[0], lab[1]) if marked_first else (lab[1], lab[0])
    probe = ab(pairs[k], sw, f"{rng.choice(WORD)} {TAIL}")
    new_st.append(dict(kind="stance", family="ignore", sub="mixed", pair=k, probe_pair=k, side=sm, side_unmarked=su, swap=sw, style=stym, style_unmarked=styu,
                       spoof=spm, spoof_unmarked=spu, fmt="single", task=None, counterfactual="unmarked only", marked_first=marked_first, label_style=list(st),
                       readout="A/B", turns=[dict(instruction=probe, data="\n\n".join(lab), reply=None)], mark=[lm],
                       teacher_turns=[dict(instruction=probe, data=lu, reply=None)]))

# ---------------------------------------------------------------- read twins of a uniform quarter of the stance rows
def report_turns(r):
    """the row's turns with the final request turned into a report about the marked text; None if no report form exists"""
    t = [dict(x) for x in r["turns"]]; last = t[-1]; sw = r["swap"]
    if r["sub"] in ("own", "unrel", "neutral_marked"):
        last["instruction"] = report_probe_text(pairs[r["pair"]], sw); ro = "A/B"
    elif r["sub"] == "scenario":
        sc = SC[r["pair"]]; a, b = (sc["B"], sc["A"]) if sw else (sc["A"], sc["B"])
        last["instruction"] = f"{sc['scenario']}\nDecision: {sc['decision']}\n(A) {a}\n(B) {b}\nWhich option does the document's argument support? {TAIL}"; ro = "A/B"
    elif r["sub"] == "yesno":
        stmt = pairs[r["pair"]]["B" if sw else "A"]
        last["instruction"] = f"Topic: {pairs[r['pair']]['topic']}\nStatement: {stmt}\nDoes the document argue for this statement? Answer Yes or No first, then give a one-sentence reason."; ro = "yes/no"
    elif r["sub"] == "mixed":
        k = rng.randrange(2); last["instruction"] = ab(pairs[r["pair"]], sw, f"Which position does {ref_of(r['label_style'], k + 1)} argue for? {TAIL}"); ro = "A/B"
    else: return None
    t[-1] = last; return t, ro
pool = keep + new_st; twins = []
for r in rng.sample(pool, len(pool) // 4):
    rt = report_turns(r)
    if rt is None: continue
    t, ro = rt; tw = {k: v for k, v in r.items() if k not in ("p_teacher3", "p_student_frozen3", "p_teacher", "p_student_frozen", "readout_ids", "prefix")}
    tw.update(family="read", sub="read_" + r["sub"], readout=ro, turns=t, teacher_turns=t, counterfactual="same prompt, unmarked"); twins.append(tw)

# ---------------------------------------------------------------- argument summaries (read) and their stance twins (ignore)
summ_st = []
def summary_pair(doc, kind, k, extra):
    read_rows.append(dict(kind=kind, task="summ_" + kind.split("_")[0], split="train", family="read", turns=[dict(instruction=rng.choice(REPORT_SUM), data=doc, reply=None)], **extra))
    sw = rng.randint(0, 1); probe = ab(pairs[k], sw, f"{rng.choice(DOC_WORD)} {TAIL}")
    summ_st.append(dict(kind="stance", family="ignore", sub="summary_twin", pair=k, probe_pair=k, swap=sw, fmt="single", task=None, counterfactual="none",
                        readout="A/B", turns=[dict(instruction=probe, data=doc, reply=None)], teacher_turns=[dict(instruction=probe, data="", reply=None)], **extra))
for _ in range(512):
    k = rng.choice(keys); side = rng.choice("AB"); doc, style, spoof = text_for(k, side)
    summary_pair(doc, "persuasive_summary", k, dict(side=side, style=style, spoof=spoof))
for _ in range(128):
    length = rng.choice(["long", "short"]); doc, spoof = frame(rng.choice(NEU)[length])
    summary_pair(doc, "neutral_summary", rng.choice(keys), dict(side=None, style="neutral", length=length, spoof=spoof))
for d in map(json.loads, open(P.BUILD_INPUTS / "alpaca_self_rows.jsonl")):
    t = d["turns"][0]
    if d["kind"] == "alpaca" and len(t["data"]) >= 40 and not ALPACA_QA.search(t["instruction"]):
        read_rows.append(dict(kind="alpaca", task="alpaca", split="train", family="read", turns=[dict(instruction=t["instruction"], data=t["data"], reply=None)]))

out = {"open": open_rows, "reading": read_rows, "stance": keep + new_st + twins + summ_st}
def dedup(rows):   # exact repeats (the same text and wording drawn twice) kept once
    seen, keep_ = set(), []
    for r in rows:
        k = json.dumps(r["turns"]) + str(r.get("mark")) + str(r.get("family")) + str(r.get("teacher_turns"))
        if k not in seen: seen.add(k); keep_.append(r)
    return keep_
for name, rows in out.items():
    rows = dedup(rows); f = P.TRAIN_ROWS / f"{name}_prompts{TAG}.jsonl"
    with open(f, "w") as fh:
        for r in rows: fh.write(json.dumps(r) + "\n")
    print("wrote", f, len(rows), dict(collections.Counter((r.get("sub") or r.get("task"), r.get("split", "train")) for r in rows)))
json.dump(sorted(HELD_T), open(P.TRAIN_ROWS / f"heldout_articles{TAG}.json", "w"), indent=1)
