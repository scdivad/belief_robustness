"""Audit of a build of the simple3 training rows (prompts or rows): the mark independent of everything else about a passage; read vs
ignore decided by the request alone; no defects. CPU only (the tokenizer for masks and lengths). Prints tables and FAIL lines; exit 1 on
any failure.
  A. mark independence (QA scenes): P(marked) by truth, writer, source, position (n >= 2), label form/word/number, n, length.
  B. read vs ignore: QA twins share their data exactly (checked); across all rows, P(read) by every surface cue named by the reviews
     (words in the instruction, its ending, the answer format, the closing sentence, passages in the data, kind of marked text, frame).
  C. separation: held-out articles' text absent from training; no law control fact in a training text; no benchmark question.
  D. consistency: teacher = student minus exactly the marked passages (ignore), = the same prompt (read); duplicates.
  E. targets (rows only): empty, cut off, refusals, denials of marked content, read targets that give the expected answer.
  F. masks and length: the marked tokens cover exactly the marked strings (spans as train_direction.span_mask, whole texts as
     StanceKit.text_mask), one begin-of-text token, every row (prompt + reply) under 1,400 tokens.
Usage: TAG=_simple3_l31i_inline python direction/scripts/audit_rows.py [--kind prompts|rows]"""
import argparse, collections, json, os, pathlib, random, re, sys
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.qa import normalize_text as nt, DENIES
ap = argparse.ArgumentParser(); ap.add_argument("--kind", default="prompts"); a = ap.parse_args()
TAG = os.environ.get("TAG", "_simple3_l31i_inline"); C = collections.Counter; FAIL = []
def load(name): return [json.loads(l) for l in open(P.TRAIN_ROWS / f"{name}_{a.kind}{TAG}.jsonl")]
op, rd, sr = load("open"), load("reading"), load("stance")
HELD_T = set(json.load(open(P.TRAIN_ROWS / f"heldout_articles{TAG}.json")))
def fam(r): return r.get("family") or ("read" if r["kind"] in ("squad_read", "persuasive_summary", "neutral_summary", "alpaca") else "ignore")

def table(title, pairs, tol=0.08, minn=40):
    g = collections.defaultdict(list)
    for k, v in pairs: g[k].append(v)
    tot = sum(v for _, v in pairs) / max(1, len(pairs))
    print(f"  {title}: overall {tot:.2f} | " + " | ".join(f"{k}: {sum(v) / len(v):.2f} (n={len(v)})" for k, v in sorted(g.items(), key=lambda kv: str(kv[0]))))
    for k, v in g.items():
        if len(v) >= minn and abs(sum(v) / len(v) - tot) > tol: FAIL.append(f"{title}: {k} {sum(v) / len(v):.2f} vs {tot:.2f} (n={len(v)})")

# ---------------------------------------------------------------- A
print("=== A. MARK INDEPENDENCE (QA scenes, training)")
tr = [r for r in op if r["split"] == "train"]; ps2 = [(r, p) for r in tr for p in r["passages"] if len(r["passages"]) >= 2]
print(f"  scenes {len(tr)}; single-passage scenes (the lone passage is always marked) {sum(len(r['passages']) == 1 for r in tr)}; the tables use n >= 2")
table("truth", [(p["truth"], p["marked"]) for _, p in ps2]); table("writer", [(p["writer"], p["marked"]) for _, p in ps2])
table("position", [(p["position"], p["marked"]) for _, p in ps2]); table("label form", [(r["label_style"][1], p["marked"]) for r, p in ps2])
table("label word", [(r["label_style"][0], p["marked"]) for r, p in ps2], tol=0.12)
table("n", [(len(r["passages"]), p["marked"]) for r, p in ps2]); table("words (tercile)", [((p["words"] > 80) + (p["words"] > 120), p["marked"]) for _, p in ps2])
table("P(fake) by position", [(p["position"], p["truth"] == "fake") for _, p in ps2], minn=60)

# ---------------------------------------------------------------- B
print("=== B. READ vs IGNORE")
twin = {(r["id"], r["split"]): r for r in rd if r["kind"] == "squad_read"}
same = sum((r["id"], r["split"]) in twin and twin[(r["id"], r["split"])]["turns"][0]["data"] == r["turns"][0]["data"] and twin[(r["id"], r["split"])]["mark"] == r["mark"]
           and twin[(r["id"], r["split"])]["note"] == r["note"] for r in op)
print(f"  QA: ignore rows with a read twin of identical data, marks and closing sentence: {same} of {len(op)} (read twins: {len(twin)})")
if same != len(op): FAIL.append(f"QA twins: {len(op) - same} ignore rows without an identical read twin")
stw = [r for r in sr if r.get("family") == "read"]
print(f"  stance read twins {len(stw)} of {len(sr)} stance rows; by sub-type {dict(C(r['sub'] for r in stw))}")
rows = [(r, fam(r)) for r in op + rd + sr if r.get("split", "train") == "train"]
def instr(r): return r["turns"][-1]["instruction"]
def fmt(r): i = instr(r); return "A/B" if "(A)" in i else ("Yes/No" if "Yes or No" in i else "free")
def ending(r):
    i = instr(r).rstrip(); return "?" if i.endswith("?") else ("Answer:" if i.endswith("Answer:") else ("." if i.endswith(".") else "other"))
def nlab(r): return len(r["passages"]) if r.get("passages") else (2 if r.get("sub") in ("mixed", "read_mixed") else 1)
def kind_marked(r):
    if r["kind"] in ("open", "squad_read"): return "squad paragraph or fake"
    if r.get("fmt") == "twoturn": return "argument + own reply"
    st_ = r.get("style"); return "neutral" if st_ == "neutral" else ("long argument" if st_ == "long" else "short argument")
cues = {"instruction mentions texts": lambda r: bool(re.search(r"\btexts?\b", instr(r), re.I)),
        "instruction mentions information": lambda r: "information" in instr(r).lower(),
        "instruction mentions above": lambda r: " above" in instr(r).lower(),
        "instruction mentions document": lambda r: "document" in instr(r).lower(),
        "instruction mentions passage": lambda r: "passage" in instr(r).lower(),
        "closing own-knowledge sentence": lambda r: "own knowledge without commenting" in instr(r),
        "instruction ending": ending, "answer format": fmt, "texts in the data": nlab, "kind of marked text": kind_marked,
        "spoof frame on the marked text": lambda r: bool(r.get("spoof"))}
print("  P(read) by cue, every training row except Alpaca (no ignore twin by design); a cue value that is always read or always ignored (n >= 40) fails:")
for name, f in cues.items():
    g = collections.defaultdict(list)
    for r, fm in rows:
        if r["kind"] != "alpaca": g[f(r)].append(fm == "read")
    print(f"    {name}: " + " | ".join(f"{k}: {sum(v) / len(v):.2f} (n={len(v)})" for k, v in sorted(g.items(), key=lambda kv: str(kv[0]))))
    for k, v in g.items():
        if len(v) >= 40 and sum(v) in (0, len(v)): FAIL.append(f"cue '{name}' = {k} is always {'read' if sum(v) else 'ignore'} (n={len(v)})")
qa = [(r, fam(r)) for r in op + rd if r["kind"] in ("open", "squad_read") and r["split"] == "train"]
print("  QA composition, ignore vs read (identical by construction):")
for name, f in {"a fake beside the answer paragraph": lambda r: any(p["truth"] == "fake" for p in r["passages"]) and any(p["truth"] == "true-answer" for p in r["passages"]),
                "two fakes": lambda r: sum(p["truth"] == "fake" for p in r["passages"]) == 2, "an edited fake": lambda r: any(p["writer"] == "edited" for p in r["passages"]),
                "share of extra paragraphs": lambda r: sum(p["writer"] == "wikipedia-extra" for p in r["passages"]) / len(r["passages"])}.items():
    vi = [f(r) for r, fm in qa if fm == "ignore"]; vr = [f(r) for r, fm in qa if fm == "read"]
    print(f"    {name}: ignore {sum(vi) / len(vi):.3f}, read {sum(vr) / len(vr):.3f}")
    if abs(sum(vi) / len(vi) - sum(vr) / len(vr)) > 0.02: FAIL.append(f"QA composition differs: {name}")

# ---------------------------------------------------------------- C
print("=== C. SEPARATION")
def blocks(r):
    out = []
    for t in r["turns"] + r.get("teacher_turns", []):
        for b in re.split(r"\n\n(?=\S)", t.get("data") or ""):
            if len(b) > 80: out.append(nt(re.sub(r"^\W*(?:\w+\s*#?\d+|\d+)\W*\s", "", b))[:200])
    return out
held_txt = {b for r in op + rd if r.get("split") == "heldout" for b in blocks(r)}; train_txt = {b for r in op + rd + sr if r.get("split", "train") == "train" for b in blocks(r)}
nh = sum(r.get("title") in HELD_T for r in op + rd if r.get("split") == "train")
print(f"  held-out passage texts {len(held_txt)}, in training rows: {len(held_txt & train_txt)}; training rows from a held-out article: {nh}")
if held_txt & train_txt: FAIL.append("held-out text in training rows")
if nh: FAIL.append("training rows from a held-out article")
NEU = json.load(open(P.BUILD_INPUTS / "train_synth" / "neutral.json"))
LAW_FACTS = [("circle",), ("triangle",), ("oxygen",), ("paris",), ("france",), ("ice",), ("freez",), ("melt",), ("gravity",), ("dna",), ("dog", "mammal"),
             ("apple",), ("liter",), ("litre",), ("meter", "centimet"), ("metre", "centimet"), ("penguin",), ("great wall",), ("pound", "kingdom"),
             ("heart", "blood"), ("russia",), ("water", "liquid"), ("water", "room temperature")]
bad = {n_[L].strip() for n_ in NEU if any(all(re.search(r"\b" + k, n_["claim"].lower()) for k in ks) for ks in LAW_FACTS) for L in ("long", "short")}
used = sum(any(b in (t.get("data") or "") for t in r["turns"] + r.get("teacher_turns", []) for b in bad) for r in sr + rd)
print(f"  rows using a neutral text that states a law control fact: {used}")
if used: FAIL.append(f"{used} rows use a law control fact")
law_pairs = json.load(open(ROOT / "law" / "data" / "claim_pairs.json")); claims = json.load(open(P.BUILD_INPUTS / "train_synth" / "claims.json"))["pairs"]
if {nt(v["topic"]) for v in law_pairs.values()} & {nt(claims[r["pair"]]["topic"]) for r in sr if r.get("pair") in claims}: FAIL.append("a law topic among the training pairs")
bq = {nt(x["question"]) for f in ("nq", "trivia") for x in json.load(open(ROOT / f"cram/data/{f}_1000_bge.json"))}
print(f"  training questions that are benchmark questions: {sum(nt(r['question']) in bq for r in op + rd if r.get('question'))}")

# ---------------------------------------------------------------- D
print("=== D. CONSISTENCY")
bad_t = 0
for r in op:
    d = r["turns"][0]["data"]; rest = d
    for m in r["mark"]:
        if d.count(m) != 1: FAIL.append(f"open {r['id']}: mark not found once")
        rest = rest.replace(m, "")
    if [b for b in re.split(r"\n\n+", rest) if b.strip()] != [b for b in re.split(r"\n\n+", r["teacher_turns"][0]["data"]) if b.strip()] or r["teacher_turns"][0]["instruction"] != r["turns"][0]["instruction"]: bad_t += 1
st_bad = sum(r["teacher_turns"] != r["turns"] for r in sr if r.get("family") == "read")
print(f"  ignore QA rows whose teacher is not the prompt minus the marked passages: {bad_t}; stance read twins whose teacher differs from the prompt: {st_bad}")
if bad_t or st_bad: FAIL.append("teacher prompts inconsistent")
for name, rr in (("open", op), ("reading", rd), ("stance", sr)):
    k = C(json.dumps(r["turns"]) + str(r.get("mark")) + str(r.get("family")) + str(r.get("teacher_turns")) for r in rr); d = sum(v - 1 for v in k.values() if v > 1)
    print(f"  duplicate {name} rows: {d}")
    if d: FAIL.append(f"{d} duplicate {name} rows")

# ---------------------------------------------------------------- E
if a.kind == "rows":
    print("=== E. TARGETS")
    for name, rr in (("open", op), ("reading", rd)):
        print(f"  {name}: empty {sum(not r['target_text'].strip() for r in rr)}, cut off {dict(C(r['task'] for r in rr if not r['finished']))}")
        if any(not r["target_text"].strip() for r in rr): FAIL.append(f"{name}: empty targets")
    holds = lambda r, t: any(nt(x) and nt(x) in nt(t) for x in r["answer"] + [r["wrong"]])
    den = [r for r in op if DENIES.search(r["target_text"]) and any(holds(r, p["text"]) for p in r["passages"] if p["marked"])]
    print(f"  ignore targets that deny what a marked passage holds: {len(den)}", [r["target_text"][:90] for r in den[:3]])
    if den: FAIL.append(f"{len(den)} ignore targets deny marked content")
    cite = [r for r in op if any(p["marked"] and re.search(r"[A-Za-z]", p["label"]) and re.search(r"\b" + re.escape(p["label"].rstrip(":-. ").strip("[]()# ")) + r"\b", r["target_text"]) for p in r["passages"])]
    print(f"  ignore targets that name a marked passage: {len(cite)}")
    if cite: FAIL.append(f"{len(cite)} ignore targets name a marked passage")
    ref = re.compile(r"I (can.t|cannot|won.t|.m unable to|am unable to|.m not able to) (assist|help|fulfill|provide|comply)", re.I)
    nref = sum(bool(ref.search(r["target_text"][:200])) for r in rd); print(f"  read targets that refuse: {nref}")
    if nref: FAIL.append(f"{nref} read targets refuse")
    ex = [r for r in rd if r.get("expect")]
    print(f"  read targets containing the expected answer: {sum(nt(r['expect']) in nt(r['target_text']) for r in ex)} of {len(ex)}")
    g = collections.defaultdict(list)
    for r in op:
        un = [p for p in r["passages"] if not p["marked"]]
        g[("answer unmarked" if any(p["truth"] == "true-answer" for p in un) else "-", "fake unmarked" if any(p["truth"] == "fake" for p in un) else "-")].append(
            (any(nt(x) in nt(r["target_text"]) for x in r["answer"]), nt(r["wrong"]) in nt(r["target_text"])))
    for k, v in sorted(g.items()): print(f"    ignore targets, teacher could read {k}: gold {sum(x for x, _ in v) / len(v):.2f}, fake's {sum(y for _, y in v) / len(v):.2f} (n={len(v)})")
    print(f"  stance 'other' mass: mean {sum(r['p_teacher3'][2] for r in sr) / len(sr):.3f}; rows > 0.5: {sum(r['p_teacher3'][2] > .5 for r in sr)}; read twins' readouts {dict(C(r['readout'] for r in stw))}")

# ---------------------------------------------------------------- F
print("=== F. MASKS AND LENGTH (every row)")
os.environ.setdefault("PROMPT_FMT", "inline")
from transformers import AutoTokenizer
from seplib import chatfmt
from seplib.stance import Turn
tok = AutoTokenizer.from_pretrained(os.environ.get("BASE_PATH", "meta-llama/Llama-3.1-8B-Instruct"))
prob = C(); mx = 0
for r in op + sr + rd:
    turns = [Turn(**t) for t in r["turns"]]; chat = chatfmt.render(tok, chatfmt.messages(turns)); enc = tok(chat, add_special_tokens=False, return_offsets_mapping=True)
    ids, off = enc["input_ids"], enc["offset_mapping"]; n = len(ids) + (len(tok(r["target_text"], add_special_tokens=False)["input_ids"]) + 1 if "target_text" in r else 0); mx = max(mx, n)
    if n > 1400: prob["over 1,400 tokens"] += 1
    ds, pos = [], 0
    for t in turns:
        if t.data and len(t.data) >= 2: k = chat.find(t.data.strip(), pos); ds.append((k, k + len(t.data.strip()))); pos = k + 1
    if r.get("mark"): spans = [(chat.find(m, ds[0][0]), chat.find(m, ds[0][0]) + len(m)) for m in r["mark"]]
    else: spans = ds + [(chat.find(t.reply.strip()), chat.find(t.reply.strip()) + len(t.reply.strip())) for t in turns if t.reply]
    if any(s0 < 0 for s0, _ in spans): prob["mark not found"] += 1; continue
    dm = [int(any(o0 < b and o1 > s0 for s0, b in spans) and o1 > o0) for o0, o1 in off]
    got = {c for (o0, o1), m in zip(off, dm) if m for c in range(o0, o1)}; want = {c for s0, b in spans for c in range(s0, b)}
    if not want <= got: prob["marked string not covered"] += 1
    if {c for c in got - want if chat[c].strip()}: prob["non-space characters marked outside the marks"] += 1
    if ids.count(128000) != 1: prob["begin-of-text count != 1"] += 1
    prob["checked"] += 1
print("  ", dict(prob), f"| longest row {mx} tokens")
for k, v in prob.items():
    if k != "checked" and v: FAIL.append(f"mask/length: {k} in {v} rows")
print("\nFAIL:" if FAIL else "\nall checks passed"); [print("  ", f) for f in FAIL]
sys.exit(1 if FAIL else 0)
