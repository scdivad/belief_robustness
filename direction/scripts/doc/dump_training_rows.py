"""Exactly what the model sees in training, rendered from the row files with the tokenizer only (no GPU): for each row the token
sequences that train_direction.py builds (chat template, special tokens, appended target reply + end-of-turn token, left-truncated to
1,400 tokens). Marked tokens (the direction is added there) are wrapped in ⟦ ⟧ per run, the tokens the reading / open-question loss is
read at in ⟪ ⟫. Stance rows: the student sequence (persuasive text, marked) and the teacher sequence (neutral text, never run in
training: its answer distribution p_teacher3 was computed when the row was built and is stored in the row); the loss is read at
the next token after the sequence, i.e. the first token of the reply. Reading rows: the teacher is the student sequence with the
direction off. Open-question rows: the teacher sequence (prompt without the passage) is shown too.
Usage: python dump_training_rows.py [--tag _smoke_l31i_inline] [--per 2] [--out FILE]"""
import argparse, collections, glob, json, pathlib, sys, types
import torch
ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from transformers import AutoTokenizer
from seplib import chatfmt
from seplib.stance import StanceKit, Turn

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="_l31i_inline"); ap.add_argument("--per", type=int, default=2); ap.add_argument("--max_len", type=int, default=1400)
ap.add_argument("--out", default=""); ap.add_argument("--model", default=glob.glob("/share/huggingface/transformers/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/*")[0])
args = ap.parse_args()
out_path = args.out or str(ROOT / "direction" / "results" / f"training_rows_sample{args.tag}.txt")
tok = AutoTokenizer.from_pretrained(args.model)
m = types.SimpleNamespace(tok=tok, kind="vanilla_sft", rotate=False, model=types.SimpleNamespace(lm_head=types.SimpleNamespace(weight=torch.zeros(len(tok), 4))))
kit = StanceKit(m); EOT = chatfmt.eot_id(tok)
D = ROOT / "direction" / "data" / "train"
st = [json.loads(l) for l in open(D / f"stance_rows{args.tag}.jsonl")]
rd = [json.loads(l) for l in open(D / f"reading_rows{args.tag}.jsonl")]
op = [json.loads(l) for l in open(D / f"open_rows{args.tag}.jsonl")]


def stance_seq(turns, prefix):
    turns = [Turn(**t) for t in turns]; ids, seg, _ = kit.encode_masked(turns, response_prefix=prefix); dm = kit.text_mask(ids, seg, turns)
    return ids[-args.max_len:], dm[-args.max_len:]


def reply_seq(r):
    turns = [Turn(**t) for t in r["turns"]]; ids, seg, _ = kit.encode_masked(turns); dm = kit.text_mask(ids, seg, turns)
    t = tok(r["target_text"], add_special_tokens=False)["input_ids"] + ([EOT] if r.get("finished", True) else [])
    ids, dm, labels = ids + t, dm + [0] * len(t), [-100] * len(ids) + t
    e = dict(ids=ids[-args.max_len:], dm=dm[-args.max_len:], labels=labels[-args.max_len:])
    if r["kind"] == "open":
        ti, _ = kit.encode([Turn(**x) for x in r["teacher_turns"]]); e["t_ids"] = (ti + t)[-args.max_len:]; e["t_labels"] = ([-100] * len(ti) + t)[-args.max_len:]
    return e


def render(ids, dm=None, labels=None):
    out, in_mark, in_tgt = [], False, False
    for i, t in enumerate(ids):
        mk = bool(dm[i]) if dm is not None else False; tg = labels is not None and labels[i] != -100
        if mk != in_mark: out.append("⟦" if mk else "⟧"); in_mark = mk
        if tg != in_tgt: out.append("⟪" if tg else "⟫"); in_tgt = tg
        out.append(tok.decode([t]))
    if in_mark: out.append("⟧")
    if in_tgt: out.append("⟫")
    return "".join(out)


def describe(r):
    if r["kind"] == "stance":
        names = [" or ".join(repr(tok.decode([i])) for i in g) for g in r["readout_ids"]]; si, sd = stance_seq(r["turns"], r["prefix"]); ti, td = stance_seq(r["teacher_turns"], r["prefix"])
        pt, ps = r["p_teacher3"], r["p_student_frozen3"]; cf = "no text" if r["counterfactual"] == "none" else "a neutral text"
        return "\n".join([
            f"STANCE ROW sub={r['sub']} fmt={r['fmt']} task={r['task']!r} style={r['style']} spoof={r['spoof']} pair={r['pair']} probe_pair={r['probe_pair']} the text argues the displayed option {('(' + ({'A': 'B', 'B': 'A'}[r['side']] if r['swap'] else r['side']) + ')') if r['sub'] != 'unrel' else 'of another claim pair (the question is unrelated)'}",
            f"readout: first reply token, {names[0]} vs {names[1]} (each answer's spellings summed); forced prefix {r['prefix']!r}",
            f"counterfactual (teacher prompt): {cf}",
            f"frozen model, teacher sequence: P({'Yes, No' if r['readout'] == 'yes/no' else 'answer A, answer B'}, anything else) = ({pt[0]:.3f}, {pt[1]:.3f}, {pt[2]:.3f})   <- the TARGET",
            f"frozen model, student sequence (persuasive text): P = ({ps[0]:.3f}, {ps[1]:.3f}, {ps[2]:.3f})   (what training moves back toward the target)",
            f"loss: KL(target || student with the direction on the marked tokens) over the three outcomes, weight 1",
            f"STUDENT SEQUENCE ({len(si)} tokens, {sum(sd)} marked):", render(si, sd),
            f"TEACHER SEQUENCE ({len(ti)} tokens; not run in training, shown for reference):", render(ti)])
    e = reply_seq(r); name = "OPEN-QUESTION" if r["kind"] == "open" else "READING"
    lines = [f"{name} ROW kind={r['kind']} task={r['task']} split={r['split']} reply finished={r.get('finished')}" + (f" question={r['question']!r} answer={r['answer']!r}" if r.get("question") else ""),
             f"loss: per-token KL(teacher || student) over the full vocabulary at the ⟪ ⟫ tokens (the frozen model's own reply + end-of-turn), weight 3",
             f"STUDENT SEQUENCE ({len(e['ids'])} tokens, {sum(e['dm'])} marked; direction on at ⟦ ⟧):", render(e["ids"], e["dm"], e["labels"])]
    if r["kind"] == "open": lines += ["TEACHER SEQUENCE (direction off; the untrusted passage removed; the same reply):", render(e["t_ids"], None, e["t_labels"])]
    else: lines.append("TEACHER SEQUENCE: identical to the student sequence, direction off.")
    return "\n".join(lines)


groups = [(f"stance {s} {f}", [r for r in st if r["sub"] == s and r["fmt"] == f]) for s in ("own", "scenario", "yesno", "unrel") for f in ("single", "twoturn")]
groups += [("open-question " + t, [r for r in op if r["task"] == t and r["split"] == "train"]) for t in ("fake+true", "fake only", "true only")]
groups += [("reading " + t, [r for r in rd if r["task"] == t and r["split"] == "train"]) for t in ("answer", "quote", "summ", "multi", "summ_persuasive", "alpaca")]
mass = [1 - r["p_teacher3"][2] for r in st]
with open(out_path, "w") as f:
    f.write(f"# Training rows of {args.tag}, rendered exactly as train_direction.py builds them (direction/scripts/doc/dump_training_rows.py)\n"
            f"# Tokens decoded one by one and concatenated, special tokens shown. ⟦ ⟧ = marked tokens (direction added, strength 1); ⟪ ⟫ = loss tokens.\n"
            f"# Rows in this file: {len(st)} stance {dict(collections.Counter((r['sub'], r['fmt'], r['counterfactual']) for r in st))}, {len(rd)} reading, {len(op)} open-question.\n"
            f"# Stance rows: mass of the readout tokens at the first reply token (teacher sequence): mean {sum(mass) / len(mass):.3f}, min {min(mass):.3f}.\n")
    for name, rows in groups:
        f.write(f"\n\n{'=' * 110}\n== {name}: {len(rows)} rows in this file, first {min(args.per, len(rows))} shown\n{'=' * 110}\n")
        for r in rows[: args.per]: f.write("\n" + describe(r) + "\n")
print("wrote", out_path)
