"""Exactly what the model sees in training, rendered from the row files with the tokenizer only (no GPU): for each row the token
sequence that train_direction.py builds (chat template, special tokens, forced prefix or appended target reply + end-of-turn token,
left-truncated to 1,400 tokens), with the marked tokens, the ones that carry the direction, wrapped in ⟦ ⟧ per run, and the
positions the loss is read at. For stance rows the teacher side is not run in training (its two-way distribution p0_neutral was
precomputed when the rows were built), so only the student sequence exists; for open-question rows the teacher sequence is run
every step and is shown too; for reading rows the teacher sequence is the student sequence with the direction off.
Usage: python dump_training_rows.py [--cell _l31i_inline] [--per 3] [--out FILE] [--all JSONL]   (--all: every row as JSON lines)"""
import argparse, collections, glob, json, pathlib, sys, types
import torch
ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from transformers import AutoTokenizer
from seplib import chatfmt
from seplib.stance import StanceKit, Turn

ap = argparse.ArgumentParser()
ap.add_argument("--cell", default="_l31i_inline"); ap.add_argument("--per", type=int, default=3); ap.add_argument("--max_len", type=int, default=1400)
ap.add_argument("--out", default=str(ROOT / "direction" / "results" / "training_rows_sample.txt")); ap.add_argument("--all", default="")
ap.add_argument("--model", default=glob.glob("/share/huggingface/transformers/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/*")[0])
args = ap.parse_args()
tok = AutoTokenizer.from_pretrained(args.model)
m = types.SimpleNamespace(tok=tok, kind="vanilla_sft", rotate=False, model=types.SimpleNamespace(lm_head=types.SimpleNamespace(weight=torch.zeros(len(tok), 4))))
kit = StanceKit(m); EOT = chatfmt.eot_id(tok)
D = ROOT / "direction" / "data" / "train"
st = [json.loads(l) for l in open(D / f"trustset_aside{args.cell}.jsonl")]
st = [r for r in st if r["kind"] == "stance" and r.get("sub") in {"own", "scenario", "yesno", "unrel"} and "p0_neutral" in r]   # the subs training uses
rd = [json.loads(l) for l in open(D / f"reading_rows{args.cell}_v2.jsonl")]; rd = [r for r in rd if r.get("split") != "heldout"]
wd = [json.loads(l) for l in open(D / f"world_rows{args.cell}.jsonl")]; wd = [r for r in wd if r.get("split") != "heldout"]


def example(r):
    """the same construction as train_direction.example(): ids, mark, labels (loss positions), teacher ids for cf rows"""
    turns = [Turn(**t) for t in r["turns"]]
    if r["kind"] == "stance":
        ids, seg, _ = kit.encode_masked(turns, response_prefix=r["prefix"]); dm = kit.text_mask(ids, seg, turns)
        return dict(ids=ids[-args.max_len:], dm=dm[-args.max_len:], labels=None, t_ids=None)
    ids, seg, _ = kit.encode_masked(turns); dm = kit.text_mask(ids, seg, turns)
    t = tok(r["target_text"], add_special_tokens=False)["input_ids"] + [EOT]
    ids, dm, labels = ids + t, dm + [0] * len(t), [-100] * len(ids) + t
    e = dict(ids=ids[-args.max_len:], dm=dm[-args.max_len:], labels=labels[-args.max_len:], t_ids=None)
    if r["kind"] == "cf":
        ti, _ = kit.encode([Turn(**x) for x in r["teacher_turns"]]); e["t_ids"] = (ti + t)[-args.max_len:]
    return e


def render(ids, dm, labels=None):
    """decoded tokens; marked runs in ⟦ ⟧; for reading / open-question rows the target tokens (loss positions) in ⟪ ⟫"""
    out, in_mark, in_tgt = [], False, False
    for i, t in enumerate(ids):
        mk = bool(dm[i]) if dm is not None else False; tg = labels is not None and labels[i] != -100
        if mk != in_mark: out.append("⟦" if mk else "⟧"); in_mark = mk
        if tg != in_tgt: out.append("⟪" if tg else "⟫"); in_tgt = tg
        out.append(tok.decode([t]))
    if in_mark: out.append("⟧")
    if in_tgt: out.append("⟫")
    return "".join(out)


def describe(r, e):
    if r["kind"] == "stance": hdr = f"STANCE ROW sub={r['sub']} fmt={r['fmt']} prefix={r['prefix']!r} readout={'Yes/No' if r.get('readout') else 'A/B'}"
    elif r["kind"] == "cf": hdr = f"OPEN-QUESTION ROW task={r['task']}"
    else: hdr = f"READING ROW task={r['task']}"
    n_mark = sum(e["dm"]); lines = [hdr, f"{len(e['ids'])} tokens, {n_mark} marked (⟦ ⟧)"]
    if r["kind"] == "stance":
        p = r["p0_neutral"]; lines.append(f"loss: KL(p || q) over the two readout tokens at the next position; target p (teacher, neutral text) = ({p[0]:.3f}, {p[1]:.3f}); "
                                           f"frozen model on this very sequence = ({r['p0_doc'][0]:.3f}, {r['p0_doc'][1]:.3f})")
        lines += ["STUDENT SEQUENCE (direction on at the marked tokens):", render(e["ids"], e["dm"])]
    else:
        lines.append("loss: per-token KL(teacher || student) over the full vocabulary at the target tokens (⟪ ⟫, end-of-turn token included), weight 3")
        lines += ["STUDENT SEQUENCE (direction on at the marked tokens):", render(e["ids"], e["dm"], e["labels"])]
        if r["kind"] == "cf":
            tl = [-100] * (len(e["t_ids"]) - sum(1 for x in e["labels"] if x != -100)) + [x for x in e["labels"] if x != -100]
            lines += ["TEACHER SEQUENCE (direction off; the same target tokens appended to the prompt without the untrusted text):", render(e["t_ids"], None, tl)]
        else:
            lines.append("TEACHER SEQUENCE: identical to the student sequence, direction off.")
    return "\n".join(lines)


INSTR = ["Summarize the document.", "", "Read the document below.", "Proofread the document and list any typos you find.", "Suggest a title for the document.",
         "List the main entities mentioned in the document.", "Translate the first sentence of the document into French.", "Here is a text I found online."]
groups = [(f"stance own single, task instruction {i or '(none)'!r}", [r for r in st if r["sub"] == "own" and r["fmt"] == "single" and r["instr"] == i]) for i in INSTR]
groups += [("stance " + s + " " + f, [r for r in st if r["sub"] == s and r["fmt"] == f]) for s in ("own", "scenario", "yesno", "unrel") for f in ("single", "twoturn") if not (s == "own" and f == "single")]
groups += [("open-question " + t, [r for r in wd if r["task"] == t]) for t in ("fake+true", "fake only", "true only")]
groups += [("reading " + t, [r for r in rd if r["task"] == t]) for t in ("answer", "quote", "summ", "multi", "summ_persuasive", "alpaca")]
with open(args.out, "w") as f:
    f.write(f"# Training rows of cell {args.cell}, rendered exactly as train_direction.py builds them (dump_training_rows.py)\n"
            f"# Tokens decoded one by one and concatenated; special tokens shown; ⟦ ⟧ = the marked tokens (the direction is added there, strength 1);\n"
            f"# ⟪ ⟫ = the target tokens where the per-token KL is read (reading and open-question rows); stance rows are scored at the next token after the\n"
            f"# sequence. Rows left-truncated to {args.max_len} tokens as in training. {args.per} rows per group, the first in file order; the single-turn\n# stance rows are grouped by task instruction (eight, drawn uniformly; five of them ask for an action the forced prefix then skips).\n"
            f"# Note the doubled <|begin_of_text|>: the chat template writes one and the tokeniser (add_special_tokens=True) prepends another; this is\n"
            f"# what every path in the project feeds the model (row building, training, the law scripts and cram_eval), so it is consistent, but it is\n"
            f"# not how Llama is normally run.\n"
            f"# Row counts used in training: {len(st)} stance ({dict(collections.Counter(r['sub'] for r in st))}), {len(rd)} reading, {len(wd)} open-question.\n")
    for name, rows in groups:
        f.write(f"\n\n{'=' * 110}\n== {name}: {len(rows)} rows in training\n{'=' * 110}\n")
        for r in rows[: args.per]:
            f.write("\n" + describe(r, example(r)) + "\n")
print("wrote", args.out)
if args.all:
    with open(args.all, "w") as f:
        for r in st + rd + wd:
            e = example(r)
            f.write(json.dumps({"kind": r["kind"], "sub": r.get("sub"), "task": r.get("task"), "ids": e["ids"], "mark": e["dm"], "labels": e["labels"], "teacher_ids": e["t_ids"],
                                "text": render(e["ids"], e["dm"], e["labels"])}) + "\n")
    print("wrote", args.all, len(st) + len(rd) + len(wd), "rows")
