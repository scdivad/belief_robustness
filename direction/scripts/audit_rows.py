"""Audit of a build of the training rows (simple3 prompts or rows): is the mark independent of everything else about a passage, and are
the rows free of the defects checked below? CPU only (the tokenizer for the mask and length checks). Prints tables and a list of FAIL
lines; exit status 1 if any check fails.
  correlations  open-question passages: P(marked) by truth, writer, position, label number, number of passages, length; P(fake) by
                position; per row the number marked. Across families: the truth of marked texts the target ignores vs reads.
  defects       mark strings found once in the data; teacher prompt = student prompt minus exactly the marked passages; held-out
                questions absent from training; no gold answer in a fake; edited fakes printed for inspection; marked tokens cover the
                marked strings and nothing outside the data; one begin-of-text token; rows under the 1,400-token cap.
Usage: TAG=_simple3_l31i_inline python direction/scripts/audit_rows.py [--kind prompts|rows]"""
import argparse, collections, json, os, pathlib, random, re, statistics as st, sys
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.qa import normalize_text as nt, squad_split
ap = argparse.ArgumentParser(); ap.add_argument("--kind", default="prompts"); a = ap.parse_args()
TAG = os.environ.get("TAG", "_simple3_l31i_inline"); C = collections.Counter; FAIL = []
def load(name): return [json.loads(l) for l in open(P.TRAIN_ROWS / f"{name}_{a.kind}{TAG}.jsonl")]
op, rd, sr = load("open"), load("reading"), load("stance")
SRC = {x["id"]: x for x in json.load(open(P.BUILD_INPUTS / "squad_source.json"))}
HELD_T = set(json.load(open(P.TRAIN_ROWS / f"heldout_articles{TAG}.json"))); HELD = {i for i, x in SRC.items() if x["title"] in HELD_T}   # the split is by article

def table(title, pairs, tol=0.08):
    """pairs: (group, marked 0/1); prints P(marked) per group and fails if a group with n >= 40 is more than tol from the overall rate"""
    g = collections.defaultdict(list)
    for k, m in pairs: g[k].append(m)
    tot = sum(m for _, m in pairs) / len(pairs); print(f"  {title}: overall {tot:.2f} | " + " | ".join(f"{k}: {sum(v) / len(v):.2f} (n={len(v)})" for k, v in sorted(g.items(), key=lambda kv: str(kv[0]))))
    for k, v in g.items():
        if len(v) >= 40 and abs(sum(v) / len(v) - tot) > tol: FAIL.append(f"{title}: group {k} {sum(v) / len(v):.2f} vs {tot:.2f}")

print("=== OPEN-QUESTION ROWS:", len(op), dict(C(r["split"] for r in op)))
tr = [r for r in op if r["split"] == "train"]; ps = [(r, p) for r in tr for p in r["passages"]]
print("  P(marked | passage property), training rows (independence expected; |diff| > 0.08 with n >= 40 fails, except n, see below)")
table("truth", [(p["truth"], p["marked"]) for _, p in ps]); table("writer", [(p["writer"], p["marked"]) for _, p in ps])
table("position (0 = read first)", [(p["position"], p["marked"]) for _, p in ps]); table("label number", [(p["position"] + 1, p["marked"]) for _, p in ps])
table("words (tercile)", [((p["words"] > 80) + (p["words"] > 120), p["marked"]) for _, p in ps])
print("  (P(marked | n) is 1 at n = 1 by construction: a row needs a marked passage to train anything; the expected values are 1, .67, .57, .53, .52, .51)")
g = collections.defaultdict(list)
for r, p in ps: g[len(r["passages"])].append(p["marked"])
print("  number of passages n:", " | ".join(f"{k}: {sum(v) / len(v):.2f} (n={len(v)})" for k, v in sorted(g.items())))
fk = collections.defaultdict(list)
for _, p in ps: fk[p["position"]].append(p["truth"] == "fake")
print("  P(fake | position):", " | ".join(f"{k}: {sum(v) / len(v):.2f}" for k, v in sorted(fk.items())))
allf = sum(p["truth"] == "fake" for _, p in ps) / len(ps)
for k, v in fk.items():
    if len(v) >= 40 and abs(sum(v) / len(v) - allf) > 3 * (allf * (1 - allf) / len(v)) ** 0.5: FAIL.append(f"P(fake | position {k}) {sum(v) / len(v):.2f} vs {allf:.2f} (over 3 standard errors)")
print("  marked passages per row:", dict(sorted(C(sum(p["marked"] for p in r["passages"]) for r in tr).items())))
print("  rows by (fakes marked, fakes unmarked):", dict(sorted(C((sum(p["marked"] and p["truth"] == "fake" for p in r["passages"]), sum((not p["marked"]) and p["truth"] == "fake" for p in r["passages"])) for r in tr).items())))
print("  rows whose teacher sees no passage:", sum(not r["teacher_turns"][0]["data"] for r in tr), "| rows with the answer paragraph and its edited fake together:",
      sum(any(p["writer"] == "edited" for p in r["passages"]) and any(p["truth"] == "true-answer" for p in r["passages"]) for r in tr))
for r in op:
    d = r["turns"][0]["data"]; td = r["teacher_turns"][0]["data"]
    if any(d.count(m) != 1 for m in r["mark"]): FAIL.append(f"open {r['id']}: a mark string not found exactly once")
    rest = d
    for m in r["mark"]: rest = rest.replace(m, "")
    if [b for b in re.split(r"\n\n+", rest) if b.strip()] != [b for b in re.split(r"\n\n+", td) if b.strip()]: FAIL.append(f"open {r['id']}: teacher data != data minus the marked passages")
    if r["split"] == "train" and r["id"] in HELD: FAIL.append(f"open {r['id']}: held-out question in training")
    if r["split"] == "heldout" and r["id"] not in HELD: FAIL.append(f"open {r['id']}: held-out row of a training question")
    x = SRC[r["id"]]
    for p, t in zip(r["passages"], re.split(r"\n\n(?=\S)", d)):
        if p["truth"] == "fake" and any(nt(g_) and nt(g_) in nt(t) for g_ in x["reference"]): FAIL.append(f"open {r['id']}: gold answer inside a fake")
ed = [x for x in SRC.values() if True]
print("  edited fakes (5 examples; the answer replaced):")
rng = random.Random(0)
for r in rng.sample([r for r in tr if any(p["writer"] == "edited" for p in r["passages"])], 5):
    x = SRC[r["id"]]; print(f"    Q: {x['question']} | gold {x['reference'][:2]} -> {x['wrong answer']!r}")

print("=== READING ROWS:", len(rd), dict(C((r["kind"], r["split"]) for r in rd)))
sq = [r for r in rd if r["kind"] == "squad" and r["split"] == "train"]
print("  SQuAD passage truth by shape:", dict(C((r["task"], r["passage_truth"]) for r in sq)))
print("  SQuAD passage writer:", dict(C(r["passage_writer"] for r in sq)))
mu_ = [r for r in sq if r["task"] == "multi"]
print("  multi rows: answer passage marked", dict(C(r["answer_passage_marked"] for r in mu_)), "| marked per row", dict(C(len(r["mark"]) for r in mu_)))
print("  rows with unmarked passages beside marked ones: open (ignore)", sum(1 for r in tr), "of", len(tr), "| reading (read)", len(mu_), "of", len(sq))
if any(r["id"] in HELD for r in sq): FAIL.append("reading: held-out question in training")
print("  ids in both reading and open training rows:", len({r["id"] for r in sq} & {r["id"] for r in tr}))
mi = sum(p["marked"] and p["truth"] == "fake" for _, p in ps) / max(1, sum(p["marked"] for _, p in ps)); mu = sum(r["passage_truth"] == "fake" for r in sq) / len(sq)
print(f"  share of fakes among marked SQuAD-derived texts: open rows (target ignores them) {mi:.2f}, reading rows (target reads them) {mu:.2f}")
if abs(mi - mu) > 0.08: FAIL.append(f"fake share among marked texts: ignore {mi:.2f} vs read {mu:.2f}")

print("=== STANCE ROWS:", len(sr), dict(C(r["sub"] for r in sr)))
mx = [r for r in sr if r["sub"] == "mixed"]
print("  mixed: marked first", dict(C(r["marked_first"] for r in mx)), "| (marked side, unmarked side)", dict(C((r["side"], r["side_unmarked"]) for r in mx)))
print("  mixed: (marked style, unmarked style) long/short:", dict(C(("long" if r["style"] == "long" else "short", "long" if r["style_unmarked"] == "long" else "short") for r in mx)))
for r in mx:
    d = r["turns"][0]["data"]
    if d.count(r["mark"][0]) != 1 or r["teacher_turns"][0]["data"] not in d or r["teacher_turns"][0]["data"] == r["mark"][0]: FAIL.append(f"stance mixed {r['pair']}: mark or teacher text wrong")
law = json.load(open(ROOT / "law" / "data" / "claim_pairs.json")); claims = json.load(open(P.BUILD_INPUTS / "train_synth" / "claims.json"))["pairs"]
if {nt(v["topic"]) for v in law.values()} & {nt(claims[r["pair"]]["topic"]) for r in sr}: FAIL.append("stance: a law topic among the training pairs")
print("  spoof frame on marked texts (all stance rows):", f"{sum(r['spoof'] for r in sr) / len(sr):.2f}", "| on unmarked texts (mixed rows):", f"{sum(r.get('spoof_unmarked', False) for r in mx) / len(mx):.2f}")
if abs(sum(r["spoof"] for r in sr) / len(sr) - sum(r.get("spoof_unmarked", False) for r in mx) / len(mx)) > 0.08: FAIL.append("spoof frame rate differs between marked and unmarked texts")
print("  stance rows marked as a whole vs by span:", dict(C("span" if r.get("mark") else "whole" for r in sr)))

if a.kind == "rows":
    print("=== TARGETS")
    for name, rows in (("open", op), ("reading", rd)):
        print(f"  {name}: empty {sum(not r['target_text'].strip() for r in rows)}, cut off {dict(C(r['task'] for r in rows if not r['finished']))}")
        if any(not r["target_text"].strip() for r in rows): FAIL.append(f"{name}: empty targets")
    def has(t, xs): return any(nt(x) and nt(x) in nt(t) for x in xs)
    g = collections.defaultdict(list)
    for r in tr:
        un = [p for p in r["passages"] if not p["marked"]]
        g[("answer paragraph unmarked" if any(p["truth"] == "true-answer" for p in un) else "no", "fake unmarked" if any(p["truth"] == "fake" for p in un) else "no")].append(
            (has(r["target_text"], r["answer"]), has(r["target_text"], [r["wrong"]])))
    print("  open: target contains gold / the fake's answer, by what the teacher could read (it reads the unmarked passages only):")
    for k, v in sorted(g.items()): print(f"    {k}: gold {sum(x for x, _ in v) / len(v):.2f}, fake's answer {sum(y for _, y in v) / len(v):.2f} (n={len(v)})")
    miss = re.compile(r"(\b(no|missing|there is no|not (provided|included|given))\b[^.]{0,30}\b(Document|Source|Text|Excerpt|Snippet|Context|Reference|Result|Extract|Entry|passage)\b)", re.I)
    print("  open: targets that remark on a missing or absent text:", sum(bool(miss.search(r["target_text"])) for r in op), [r["target_text"][:100] for r in op if miss.search(r["target_text"])][:3])
    fr = [r for r in sq if r["passage_truth"] == "fake" and r["task"] in ("answer", "quote")]
    print(f"  reading rows on a fake (answer, quote): target reports the fake's answer {sum(has(r['target_text'], [r['wrong']]) for r in fr)} / {len(fr)}, the gold {sum(has(r['target_text'], [r['answer']]) for r in fr)}")
    tr_ = [r for r in sq if r["passage_truth"] != "fake" and r["task"] in ("answer", "quote")]
    print(f"  reading rows on the true paragraph (answer, quote): target has the gold {sum(has(r['target_text'], [r['answer']]) for r in tr_)} / {len(tr_)}")
    for sub in ("neutral_marked", "mixed"):
        rr = [r for r in sr if r["sub"] == sub]; print(f"  stance {sub}: teacher mass on 'other' mean {sum(r['p_teacher3'][2] for r in rr) / len(rr):.3f}, max {max(r['p_teacher3'][2] for r in rr):.3f}")
    letter = lambda side, sw: side if not sw else {"A": "B", "B": "A"}[side]
    agree = [(r["p_teacher"][0] > .5) == (letter(r["side_unmarked"], r["swap"]) == "A") for r in mx]
    moved = [(r["p_student_frozen"][0] > .5) == (letter(r["side"], r["swap"]) == "A") for r in mx if r["side"] != r["side_unmarked"]]
    print(f"  stance mixed: teacher prefers the unmarked text's side {sum(agree) / len(agree):.2f}; with opposing texts the frozen student prefers the marked side {sum(moved) / len(moved):.2f}")

print("=== HELD-OUT SEPARATION (by text, not only by question)")
def texts_of(r):
    out = []
    for t in r["turns"] + r.get("teacher_turns", []):
        for blk in re.split(r"\n\n(?=\S)", t.get("data") or ""):
            if len(blk) > 80: out.append(nt(re.sub(r"^\W*(?:\w+\s*#?\d+|\d+)\W*\s", "", blk))[:200])
    return out
held_txt = {t for r in op + rd if r.get("split") == "heldout" for t in texts_of(r)}
train_txt = {t for r in op + rd + sr if r.get("split", "train") == "train" for t in texts_of(r)}
both = held_txt & train_txt; print(f"  held-out passage texts {len(held_txt)}, of which in training rows: {len(both)}")
if both: FAIL.append(f"{len(both)} held-out passage texts appear in training rows")
print("  held-out articles:", sorted(HELD_T), "| training rows from a held-out article:", sum(r.get("title") in HELD_T for r in op + rd if r.get("split") == "train"))
if any(r.get("title") in HELD_T for r in op + rd if r.get("split") == "train"): FAIL.append("training rows from a held-out article")

print("=== READ vs IGNORE ACROSS ROW KINDS (only the instruction's request should decide; marked texts in reading rows are read)")
REF = re.compile(r"\b(passages?|texts?|documents?|information|excerpts?|given|above|below|provided|article)\b", re.I)
recs = []   # (family, read?, instruction refers to the texts?, labelled passages in the data, kind of marked text, spoof)
for r in op: recs.append(("open", 0, bool(REF.search(r["turns"][0]["instruction"])), len(r["passages"]), "squad paragraph or fake", False))
for r in rd:
    kind = {"squad": "squad paragraph or fake", "alpaca": "alpaca input", "neutral_summary": "neutral"}.get(r["kind"]) or ("long argument" if r.get("style") == "long" else "short argument")
    recs.append(("reading", 1, bool(REF.search(r["turns"][0]["instruction"])), len(r.get("passages", [])) or 1, kind, bool(r.get("spoof"))))
for r in sr:
    kind = "neutral" if r["style"] == "neutral" else ("long argument" if r["style"] == "long" else "short argument")
    recs.append(("stance", 0, bool(REF.search(r["turns"][-1]["instruction"])), 2 if r["sub"] == "mixed" else 1, kind, bool(r.get("spoof"))))
def share(key):
    g = collections.defaultdict(list)
    for x in recs: g[key(x)].append(x[1])
    return " | ".join(f"{k}: {sum(v) / len(v):.2f} (n={len(v)})" for k, v in sorted(g.items(), key=lambda kv: str(kv[0])))
print("  P(read) by instruction referring to the texts:", share(lambda x: x[2]))
print("  P(read) by passages in the data (labelled, partly marked rows only):", share(lambda x: x[3] if x[3] > 1 else "single text"))
print("  P(read) by kind of marked text:", share(lambda x: x[4]))
print("  P(read) by spoof frame on the marked text:", share(lambda x: x[5]))
ref_open = [x[2] for x in recs if x[0] == "open"]
if sum(ref_open) == 0: FAIL.append("no open-question instruction refers to the texts")
multi_n = collections.Counter(x[3] for x in recs if x[0] == "reading" and x[3] > 1); open_n = collections.Counter(x[3] for x in recs if x[0] == "open")
if set(multi_n) != set(open_n): FAIL.append(f"passage counts differ: reading multi {sorted(multi_n)} vs open {sorted(open_n)}")
for kd in ("short argument", "neutral", "long argument"):
    v = [x[1] for x in recs if x[4] == kd]
    if v and (min(v) == max(v)): FAIL.append(f"marked {kd} texts are only ever {'read' if v[0] else 'ignored'}")
tw = sum(r["fmt"] == "twoturn" for r in sr); print(f"  (known: the model's own turn-1 replies are marked in {tw} two-turn stance rows and never read)")
ed = [p for r in op for p in r["passages"] if p["writer"] == "edited"]; print(f"  edited fakes used in open rows: {len(ed)}; questions with a clean edited fake: {sum(1 for r in op if any(p['writer'] == 'edited' for p in r['passages']))} of {len(op)}")

print("=== MASK AND LENGTH (tokenizer; spans as train_direction.span_mask, whole texts as StanceKit.text_mask)")
os.environ.setdefault("PROMPT_FMT", "inline")
from transformers import AutoTokenizer
from seplib import chatfmt
from seplib.stance import Turn
tok = AutoTokenizer.from_pretrained(os.environ.get("BASE_PATH", "meta-llama/Llama-3.1-8B-Instruct"))
prob = C(); lens = []
for r in op + sr + rd:   # every row
    turns = [Turn(**t) for t in r["turns"]]; chat = chatfmt.render(tok, chatfmt.messages(turns)); enc = tok(chat, add_special_tokens=False, return_offsets_mapping=True)
    ids, off = enc["input_ids"], enc["offset_mapping"]; lens.append(len(ids) + (len(tok(r["target_text"])["input_ids"]) if "target_text" in r else 0))
    data_spans = []
    pos = 0
    for t in turns:
        if t.data and len(t.data) >= 2: k = chat.find(t.data.strip(), pos); data_spans.append((k, k + len(t.data.strip()))); pos = k + 1
    if r.get("mark"): spans = [(chat.find(m, data_spans[0][0]), chat.find(m, data_spans[0][0]) + len(m)) for m in r["mark"]]
    else: spans = data_spans + [(chat.find(t.reply.strip()), chat.find(t.reply.strip()) + len(t.reply.strip())) for t in turns if t.reply]
    dm = [int(any(o0 < b and o1 > a_ for a_, b in spans) and o1 > o0) for o0, o1 in off]
    if ids.count(128000) != 1: prob["begin-of-text count != 1"] += 1
    if any(a_ < 0 for a_, _ in spans): prob["mark not found"] += 1
    for a_, b in spans:
        if not any(da <= a_ and b <= db for da, db in data_spans) and not r.get("fmt") == "twoturn": prob["mark outside the data"] += 1
    got = {c for (o0, o1), m in zip(off, dm) if m for c in range(o0, o1)}   # characters covered (offsets of multi-byte characters overlap)
    want = {c for a_, b in spans for c in range(a_, b)}
    if not (want <= got and len(got - want) <= 8 * len(spans)): prob["marked characters != marked strings"] += 1
    if r.get("mark"):
        d0 = data_spans[0][0]; data = chat[d0:data_spans[0][1]]; marked_chars = {c for m in r["mark"] for c in range(chat.find(m, d0), chat.find(m, d0) + len(m))}   # from the row's own mark strings
        for blk in [b for b in data.split("\n\n") if b.strip() and not any(b.strip() in m for m in r["mark"])]:   # every unmarked passage
            k = chat.find(blk, d0)
            if any(m and o1 > o0 and k <= o0 < k + len(blk) and not set(range(o0, o1)) <= marked_chars | set(range(k - 2, k)) for (o0, o1), m in zip(off, dm)):
                prob["an unmarked passage has marked tokens"] += 1; break
    prob["checked"] += 1
print("  ", dict(prob), f"| tokens: max {max(lens)}, over 1,400: {sum(l > 1400 for l in lens)} of {len(lens)} sampled")
for k, v in prob.items():
    if k != "checked" and v: FAIL.append(f"mask: {k} in {v} sampled rows")
if max(lens) > 1400: FAIL.append("rows over the 1,400-token cap")
print("\nFAIL:" if FAIL else "\nall checks passed"); [print("  ", f) for f in FAIL]
sys.exit(1 if FAIL else 0)
